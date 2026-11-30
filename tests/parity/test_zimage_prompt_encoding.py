"""Compare cached mini-batches with diffusers' single-prompt path using a tiny CPU Qwen3."""

from __future__ import annotations

from copy import deepcopy
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from kitshot.core.prompt import Prompt
from kitshot.render.gpu import DenoiserOffload
from kitshot.render.prompt_cache import EmbeddingCache
from kitshot.render.zimage import MAX_TOKENS, ZImageRenderer

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
diffusers = pytest.importorskip("diffusers")


class Tokenizer:
    def __init__(self, padding_side: str, mask_dtype: Any, single_ids_dim: int) -> None:
        self.padding_side = padding_side
        self.mask_dtype = mask_dtype
        self.single_ids_dim = single_ids_dim

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: bool) -> str:
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
        return f"user {messages[0]['content']} assistant"

    @staticmethod
    def _ids(text: str) -> list[int]:
        return [1 + sum(map(ord, word)) % 30 for word in text.split()]

    def __call__(self, text: str | list[str], **kwargs: Any) -> Any:
        if isinstance(text, str):
            ids = torch.tensor(self._ids(text))
            return SimpleNamespace(input_ids=ids if self.single_ids_dim == 1 else ids.unsqueeze(0))
        assert kwargs == {
            "padding": "max_length",
            "max_length": MAX_TOKENS,
            "truncation": True,
            "return_tensors": "pt",
        }
        padded = torch.zeros((len(text), MAX_TOKENS), dtype=torch.long)
        mask = torch.zeros_like(padded, dtype=self.mask_dtype)
        for i, item in enumerate(text):
            ids = self._ids(item)[:MAX_TOKENS]
            start = MAX_TOKENS - len(ids) if self.padding_side == "left" else 0
            tokens = slice(start, start + len(ids))
            padded[i, tokens] = torch.tensor(ids)
            mask[i, tokens] = 1
        return SimpleNamespace(input_ids=padded, attention_mask=mask)


@pytest.mark.parametrize(
    "padding_side,mask_dtype,single_ids_dim", [("left", torch.int64, 2), ("right", torch.bool, 1)]
)
def test_cached_embeddings_match_single_text_including_padding_and_token_limit(
    padding_side: str, mask_dtype: Any, single_ids_dim: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = Tokenizer(padding_side, mask_dtype, single_ids_dim)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        model = transformers.Qwen3Model(
            transformers.Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                head_dim=8,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                use_cache=True,
            )
        ).eval()
    pipe = SimpleNamespace(tokenizer=tokenizer, text_encoder=model, scheduler=None)
    pipe._encode_prompt = MethodType(diffusers.ZImagePipeline._encode_prompt, pipe)
    r = object.__new__(ZImageRenderer)
    r.encoder = pipe
    r._torch = SimpleNamespace(device=lambda _: torch.device("cpu"), bfloat16=torch.bfloat16)
    r._encoder_on_gpu = torch.no_grad
    r._denoiser_offload = DenoiserOffload()
    r._texts = EmbeddingCache(8)
    prompts = [Prompt(text, "") for text in ("", "green kit", "football " * 510)]
    with torch.no_grad():
        expected = [
            pipe._encode_prompt([p.positive], device="cpu", max_sequence_length=512)[0]
            for p in prompts
        ]
    # Load a private copy through the production path, replacing disk I/O and
    # GPU quantization. Compare its cache-free batch with the original cached forward.
    monkeypatch.setattr(
        diffusers.ZImagePipeline,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(text_encoder=deepcopy(model)),
    )
    monkeypatch.setattr("kitshot.render.quantise.quantise_linears", lambda *a: 0)
    pipe.text_encoder = r._load_text_encoder()
    assert pipe.text_encoder.config.use_cache is False and model.config.use_cache is True
    for prompt, ref in zip(prompts, expected, strict=True):
        assert r.prepare([prompt]) == 1
        assert torch.equal(r._texts.get(prompt.positive), ref)
    r._texts.clear()
    assert r.prepare(prompts) == 3
    for prompt, ref, tokens in zip(prompts, expected, [2, 4, 512], strict=True):
        actual = r._texts.get(prompt.positive)
        assert actual.device.type == "cpu" and actual.dtype == ref.dtype
        assert r.prompt_tokens(prompt) == tokens and actual.shape == ref.shape == (tokens, 16)
        # At fixed width, single and batched rows have identical positions and
        # padding masks. FP32 batch-shape rounding first appeared in the Q/K/V
        # projections, before rotary positions or attention. On CPU the largest
        # embedding difference was 3.73e-9, including the left-padded rows.
        torch.testing.assert_close(actual, ref, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="the prompt is 513 tokens; Z-Image-Turbo reads 512"):
        r.prepare([Prompt("football " * 511, "")])
