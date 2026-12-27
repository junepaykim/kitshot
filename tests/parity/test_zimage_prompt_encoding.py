"""Compare cached mini-batches with diffusers' single-prompt path using a tiny CPU Qwen3."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import Prompt
from kitshot.core.shoot import DEFAULT_BACKDROP, MEDIA_ROLE
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_sheet
from kitshot.core.wardrobe import dress, staff_shot_for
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
            assert kwargs == {"truncation": False}
            ids = torch.tensor(self._ids(text))
            return SimpleNamespace(input_ids=ids if self.single_ids_dim == 1 else ids.unsqueeze(0))
        width = kwargs["max_length"]
        assert kwargs == {
            "padding": "max_length",
            "max_length": width,
            "truncation": True,
            "return_tensors": "pt",
        }
        padded = torch.zeros((len(text), width), dtype=torch.long)
        mask = torch.zeros_like(padded, dtype=self.mask_dtype)
        for i, item in enumerate(text):
            ids = self._ids(item)[:width]
            start = width - len(ids) if self.padding_side == "left" else 0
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
    r.pipe = SimpleNamespace(
        transformer=SimpleNamespace(rope_embedder=SimpleNamespace(axes_lens=[1536, 512, 512]))
    )
    r._torch = SimpleNamespace(device=lambda _: torch.device("cpu"), bfloat16=torch.bfloat16)
    r._encoder_on_gpu = torch.no_grad
    r._denoiser_offload = DenoiserOffload()
    r._texts = EmbeddingCache(8)
    prompts = [Prompt(text, "") for text in ("", "green kit", "football " * 510)]
    expected_tokens = [2, 4, 512]
    for gender in ("man", "woman"):
        sheet = sample_sheet("agent encoding", 25, 1)
        man = sample_man_sheet("agent encoding", 25, 1) if gender == "man" else None
        for framing in ("face", "varied"):
            outfit = dress(None, "intermediary", "leather jacket and knit", "portfolio")
            shot = staff_shot_for(
                outfit, sheet.base_seed, 1, framing=framing, role=MEDIA_ROLE, model="zimage_turbo"
            )
            agent = portrait_prompt(
                "zimage_turbo",
                gender,
                sheet=sheet,
                man=man,
                wording="W06",
                age=30,
                wear=outfit,
                pose=shot,
                backdrop=DEFAULT_BACKDROP,
                framing=framing,
            )
            assert agent is not None and not agent.negative
            assert "sports talent agent" in agent.positive
            assert ("portfolio" in agent.positive) == (framing == "varied")
            expected_tokens.append(len(Tokenizer._ids(f"user {agent.positive} assistant")))
            assert expected_tokens[-1] < MAX_TOKENS
            prompts.append(agent)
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
    assert r.prepare(prompts) == len(expected_tokens)
    for prompt, ref, tokens in zip(prompts, expected, expected_tokens, strict=True):
        actual = r._texts.get(prompt.positive)
        assert actual.device.type == "cpu" and actual.dtype == ref.dtype
        assert r.prompt_tokens(prompt) == tokens and actual.shape == ref.shape == (tokens, 16)
        # At fixed width, single and batched rows have identical positions and
        # padding masks. FP32 batch-shape rounding first appeared in the Q/K/V
        # projections, before rotary positions or attention. On CPU the largest
        # embedding difference was 3.73e-9, including the left-padded rows.
        torch.testing.assert_close(actual, ref, rtol=1e-6, atol=1e-7)
    long_prompts = [
        Prompt(" ".join([*(f"word{i}" for i in range(tokens - 3)), suffix]), "")
        for tokens, suffix in [
            (511, "blue"),
            (512, "blue"),
            (513, "blue"),
            (639, "blue"),
            (639, "green"),
            (1504, "blue"),
        ]
    ]
    r._texts.clear()
    # Independent, untruncated token IDs and direct model forward. Long rows
    # have no encoder padding; short rows retain the original Diffusers width.
    with torch.no_grad():
        references = []
        for prompt in long_prompts:
            ids = Tokenizer._ids(f"user {prompt.positive} assistant")
            width = max(512, len(ids))
            padding = [0] * (width - len(ids))
            padded = padding + ids if padding_side == "left" else ids + padding
            input_ids = torch.tensor([padded])
            mask = input_ids != 0
            reference = model(
                input_ids=input_ids, attention_mask=mask, output_hidden_states=True
            ).hidden_states[-2][0][mask[0]]
            references.append(reference)
    assert r.prepare([*long_prompts, long_prompts[3]]) == len(long_prompts)
    for prompt, reference in zip(long_prompts, references, strict=True):
        actual = r._texts.get(prompt.positive)
        assert actual.shape == reference.shape == (r.prompt_tokens(prompt), 16)
        assert actual.device.type == "cpu"
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    assert not torch.equal(references[3], references[4])
    assert not torch.equal(
        r._texts.get(long_prompts[3].positive), r._texts.get(long_prompts[4].positive)
    )
    rejected = Prompt("football " * 1503, "")
    with pytest.raises(
        ValueError, match="the prompt is 1505 tokens; Z-Image-Turbo supports 1–1504"
    ):
        r.prepare([rejected])
    assert not r.encoded(rejected)


def test_realism_photo_prompts_have_headroom_in_cached_qwen_tokenizer() -> None:
    from huggingface_hub import try_to_load_from_cache

    from kitshot.core.face_structure import resolve_face_realism
    from kitshot.core.kit_values import Kit
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.core.settings_values import IMAGE_MODELS
    from kitshot.core.shoot import DEFAULT_BACKDROP, KitLook, ResolvedShot
    from kitshot.core.style import portrait_prompt
    from kitshot.core.traits import sample_sheet
    from kitshot.core.wardrobe import dress

    config = try_to_load_from_cache(
        IMAGE_MODELS["zimage_turbo"].repo, "tokenizer/tokenizer_config.json"
    )
    if not isinstance(config, str):
        pytest.skip("Z-Image-Turbo tokenizer is unavailable in the local Hugging Face cache")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(Path(config).parent), local_files_only=True
    )
    renderer = object.__new__(ZImageRenderer)
    renderer.encoder = SimpleNamespace(tokenizer=tokenizer)
    kit = Kit(("navy", "claret", "sky"), "stripes", trim="navy", shorts="navy")
    wears = (
        kit,
        KitLook(kit, "open jacket", "armband"),
        dress(kit, "coach", "training vest"),
        dress(kit, "journalist", "press trench coat", "messenger bag", press_pass=True),
    )
    shot = ResolvedShot(
        "waist",
        "side",
        "above",
        "three_quarter",
        lean="forward",
        tilt="head_tilt",
        gesture="adjust_glasses",
    )
    profiles = {}
    for seed in range(200):
        realism = resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True)
        profiles.setdefault(realism, seed)
    assert len(profiles) == 10
    for seed, gender, wear, age, skin in product(
        profiles.values(), ("man", "woman"), wears, (17, 27), (5, 17)
    ):
        sheet = replace(
            sample_sheet("realism", 1, 1, palette_mode="free", fm_skin_tone=skin), base_seed=seed
        )
        man = replace(
            sample_man_sheet("realism", 1, 1, palette_mode="free", fm_skin_tone=skin),
            base_seed=seed,
        )
        result = portrait_prompt(
            "zimage_turbo",
            gender,
            sheet=sheet,
            man=man,
            wording="W07",
            age=age,
            wear=wear,
            pose="",
            backdrop=DEFAULT_BACKDROP,
            shot=shot,
            face_realism="realistic",
        )
        assert result is not None
        assert result.negative == ""
        assert renderer.prompt_tokens(result) < MAX_TOKENS - 100
