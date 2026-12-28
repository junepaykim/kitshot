"""Z-Image startup and lookahead encoding without torch or model files."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from kitshot.core.prompt import Prompt
from kitshot.render.gpu import DenoiserOffload
from kitshot.render.prompt_cache import EmbeddingCache
from kitshot.render.renderer import TEXT_CACHE_SIZE
from kitshot.render.zimage import ZImageRenderer, load_transformer_nf4


def test_standalone_nf4_loader_prepares_environment_before_model_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    libraries = ("torch", "accelerate", "diffusers", "huggingface_hub", "safetensors")
    for library in libraries:
        monkeypatch.setitem(sys.modules, library, None)
    prepare = Mock()
    monkeypatch.setattr("kitshot.render.zimage.prepare_environment", prepare)

    with pytest.raises(ModuleNotFoundError) as unavailable:
        load_transformer_nf4()
    assert unavailable.value.name in libraries
    prepare.assert_called_once_with()


class Tokenizer:
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: bool) -> str:
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
        (message,) = messages
        assert message["role"] == "user"
        return "user " + message["content"] + " assistant"

    def __call__(self, text: str, *, truncation: bool) -> Any:
        assert truncation is False
        if text == "user broken assistant":
            raise RuntimeError("tokenization failed")
        return SimpleNamespace(input_ids=text.split())


class Encoder:
    tokenizer = Tokenizer()

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.widths: list[int] = []
        self.text_encoder = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32768))
        self.fail_text: str | None = None
        self.drop_token = False
        self.padding_side = "right"
        self.token_rows: dict[str, list[str]] = {}
        self.max_batch_size: int | None = None
        self.batch_error = "CUDA out of memory"
        self.trips = 0
        self.active = False

    @contextmanager
    def session(self) -> Iterator[None]:
        self.trips += 1
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def _encode_prompt(self, texts: list[str], *, device: str, max_sequence_length: int) -> list:
        assert self.active and device == "cuda"
        self.widths.append(max_sequence_length)
        assert len(texts) * max_sequence_length <= 8 * 512
        self.batches.append(texts.copy())
        if self.fail_text in texts or (
            self.max_batch_size is not None and len(texts) > self.max_batch_size
        ):
            raise RuntimeError(self.batch_error)
        embeddings = []
        for text in texts:
            ids = self.tokenizer(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                ),
                truncation=False,
            ).input_ids[:max_sequence_length]
            padding = [None] * (max_sequence_length - len(ids))
            padded = padding + ids if self.padding_side == "left" else ids + padding
            mask = [token is not None for token in padded]
            selected = [token for token, keep in zip(padded, mask, strict=True) if keep]
            if self.drop_token:
                selected.pop()
            self.token_rows[text] = selected
            embeddings.append(
                SimpleNamespace(shape=(len(selected), 16), cpu=lambda text=text: ("cpu", text))
            )
        texts[:] = ["chat template"] * len(texts)  # diffusers mutates its input list
        return embeddings


@pytest.fixture
def renderer() -> ZImageRenderer:
    r = object.__new__(ZImageRenderer)
    r.encoder = Encoder()
    r.pipe = SimpleNamespace(
        transformer=SimpleNamespace(rope_embedder=SimpleNamespace(axes_lens=[1536, 512, 512]))
    )
    r._encoder_on_gpu = r.encoder.session
    r._torch = SimpleNamespace(device=str, cuda=SimpleNamespace(empty_cache=lambda: None))
    r._denoiser_offload = DenoiserOffload()
    r._texts = EmbeddingCache(TEXT_CACHE_SIZE)
    return r


@pytest.mark.parametrize(
    "count,batch_sizes", [(0, []), (1, [1]), (7, [2, 2, 2, 1]), (8, [2] * 4), (73, [2] * 36 + [1])]
)
def test_prepares_bounded_batches_in_one_trip(
    renderer: ZImageRenderer, count: int, batch_sizes: list[int]
) -> None:
    texts = [f"text {i}" for i in range(count)]
    assert renderer.prepare(Prompt(text, "unused") for text in texts) == count
    assert list(map(len, renderer.encoder.batches)) == batch_sizes
    assert renderer.encoder.trips == bool(count)
    assert [renderer._texts.get(text) for text in texts] == [("cpu", text) for text in texts]
    assert renderer.prepare(Prompt(text, "different negative") for text in reversed(texts)) == 0
    assert renderer.encoder.trips == bool(count)


@pytest.mark.parametrize("limit", [2, 1])
def test_oom_halves_batches_in_one_trip(renderer: ZImageRenderer, limit: int) -> None:
    renderer.encoder.max_batch_size = limit
    texts = [str(i) for i in range(19)]
    assert renderer.prepare(Prompt(text, "") for text in texts) == len(texts)
    sizes = list(map(len, renderer.encoder.batches))
    assert sizes == ([2] * 9 + [1] if limit == 2 else [2] + [1] * len(texts))
    assert [renderer._texts.get(text) for text in texts] == [("cpu", text) for text in texts]
    assert renderer.encoder.trips == 1 and not renderer.encoder.active


def test_fatal_cache_cleanup_stops_oom_backoff(renderer: ZImageRenderer) -> None:
    renderer.encoder.max_batch_size = 1
    fault = RuntimeError("CUDA error: illegal memory access")
    cleanup = RuntimeError("cache release failed")

    def empty_cache() -> None:
        raise cleanup from fault

    renderer._torch.cuda.empty_cache = empty_cache
    encoder = renderer.encoder
    with pytest.raises(RuntimeError) as caught:
        renderer.prepare(Prompt(str(i), "") for i in range(8))
    assert caught.value is cleanup and caught.value.__cause__ is fault
    assert any("CUDA out of memory" in note for note in caught.value.__notes__)
    assert list(map(len, encoder.batches)) == [2]
    assert not encoder.active and renderer._placement_failed


def test_nonfatal_cache_cleanup_allows_oom_backoff(renderer: ZImageRenderer) -> None:
    renderer.encoder.max_batch_size = 1

    def empty_cache() -> None:
        raise RuntimeError("cache release unavailable")

    renderer._torch.cuda.empty_cache = empty_cache
    assert renderer.prepare(Prompt(str(i), "") for i in range(8)) == 8
    assert list(map(len, renderer.encoder.batches)) == [2] + [1] * 8


@pytest.mark.parametrize(
    "error,attempts",
    [
        ("CUDA out of memory", [2, 1]),
        ("encoding failed", [2]),
        ("CUDA error: illegal memory access", [2]),
    ],
)
def test_encoding_error_propagates(
    renderer: ZImageRenderer, error: str, attempts: list[int]
) -> None:
    renderer.encoder.max_batch_size = 0
    renderer.encoder.batch_error = error
    encoder = renderer.encoder
    with pytest.raises(RuntimeError, match=error):
        renderer.prepare(Prompt(str(i), "") for i in range(8))
    assert list(map(len, encoder.batches)) == attempts
    assert encoder.trips == 1 and not encoder.active


def test_only_unique_misses_are_batched_and_hits_survive_eviction(renderer: ZImageRenderer) -> None:
    renderer._texts = EmbeddingCache(10)
    for key in ("hit", "old"):
        renderer._texts.put(key, ("prior", key))
    prompts = [Prompt(str(i), "") for i in range(9)]
    prompts[3:3] = [prompts[2], Prompt("hit", "")]
    assert renderer.prepare(prompts) == 9
    assert renderer.encoder.batches == [[str(i), str(i + 1)] for i in range(0, 8, 2)] + [["8"]]
    assert renderer._texts.get("hit") == ("prior", "hit")
    assert "old" not in renderer._texts
    with pytest.raises(ValueError, match="11 prompt texts, but the cache holds 10"):
        renderer.prepare([*prompts, Prompt("overflow", "")])
    assert renderer.encoder.trips == 1


@pytest.mark.parametrize(
    "invalid,error,message",
    [
        (
            "word " * 1503,
            ValueError,
            "the prompt is 1505 tokens; Z-Image-Turbo supports 1–1504 tokens",
        ),
        ("broken", RuntimeError, "tokenization failed"),
    ],
)
def test_invalid_text_keeps_valid_prefix_and_closes_session(
    renderer: ZImageRenderer, invalid: str, error: type[Exception], message: str
) -> None:
    valid = [Prompt(str(i), "") for i in range(8)] + [Prompt("word " * 510, "")]
    with pytest.raises(error, match=message):
        renderer.prepare([*valid, Prompt(invalid, ""), Prompt("later", "")])
    assert list(map(len, renderer.encoder.batches)) == [2] * 4 + [1]
    assert all(renderer.encoded(prompt) for prompt in valid)
    assert invalid not in renderer._texts and "later" not in renderer._texts
    assert not renderer.encoder.active


@pytest.mark.parametrize("tokens", [511, 512, 513, 639, 1504])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_full_width(renderer: ZImageRenderer, tokens: int, padding_side: str) -> None:
    renderer.encoder.padding_side = padding_side
    words = [f"word{i}" for i in range(tokens - 2)]
    prompt = Prompt(" ".join(words), "")
    assert renderer.prompt_tokens(prompt) == tokens
    assert renderer.prepare([prompt]) == 1
    assert renderer.encoder.widths == [max(512, tokens)]
    assert renderer.encoder.token_rows[prompt.positive] == ["user", *words, "assistant"]
    assert renderer._texts.get(prompt.positive) == ("cpu", prompt.positive)


def test_encoder_context_can_be_the_limiting_factor(renderer: ZImageRenderer) -> None:
    renderer.encoder.text_encoder.config.max_position_embeddings = 639
    renderer.prepare([Prompt("word " * 637, "")])
    with pytest.raises(ValueError, match="supports 1–639"):
        renderer.prepare([Prompt("word " * 638, "")])
    assert renderer.encoder.widths == [639]


def test_transformer_caption_limit_uses_loaded_axis(renderer: ZImageRenderer) -> None:
    renderer.pipe.transformer.rope_embedder.axes_lens[0] = 1024
    allowed = Prompt("word " * 990, "")
    rejected = Prompt("word " * 991, "")
    with pytest.raises(ValueError, match="supports 1–992"):
        renderer.prepare([allowed, rejected])
    assert renderer.encoder.widths == [992]
    assert renderer.encoded(allowed) and not renderer.encoded(rejected)


def test_mixed_lengths_duplicates_suffix_and_backoff(
    renderer: ZImageRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force an oversized batch to exercise backoff across short and long groups.
    monkeypatch.setattr("kitshot.render.zimage.ENCODE_BATCH_SIZE", 8)
    renderer.encoder.max_batch_size = 2
    long = "word " * 636
    texts = ["one", "two", "three", "four", long + "green", long + "blue", "five", "six"]
    assert renderer.prepare(Prompt(text, "") for text in [*texts, texts[4]]) == len(texts)
    assert renderer.encoder.batches == [
        texts[:4],
        texts[:2],
        texts[2:4],
        [texts[4]],
        [texts[5]],
        texts[6:],
    ]
    assert renderer.encoder.widths == [512, 512, 512, 639, 639, 512]
    green, blue = (renderer.encoder.token_rows[text] for text in texts[4:6])
    assert green[:512] == blue[:512]
    assert green[512:] != blue[512:]
    assert green[-2:] == ["green", "assistant"] and blue[-2:] == ["blue", "assistant"]
    assert [renderer._texts.get(text) for text in texts] == [("cpu", text) for text in texts]
    assert not renderer.encoder.active
    assert renderer.prepare([Prompt("next", "")]) == 1


def test_mixed_backoff_splits_trailing_short_group(
    renderer: ZImageRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force an oversized batch to exercise backoff across short and long groups.
    monkeypatch.setattr("kitshot.render.zimage.ENCODE_BATCH_SIZE", 8)
    renderer.encoder.max_batch_size = 2
    long = "word " * 637
    texts = ["one", "two", "three", "four", long, "five", "six", "seven", "eight", "nine"]
    assert renderer.prepare(Prompt(text, "") for text in texts) == len(texts)
    assert renderer.encoder.batches == [
        texts[:4],
        texts[:2],
        texts[2:4],
        [long],
        texts[5:7],
        texts[7:8],
        texts[8:],
    ]
    assert renderer.encoder.widths == [512, 512, 512, 639, 512, 512, 512]
    assert [renderer._texts.get(text) for text in texts] == [("cpu", text) for text in texts]
    assert renderer.encoder.trips == 1 and not renderer.encoder.active


def test_long_singleton_oom_keeps_prefix_and_allows_next_trip(renderer: ZImageRenderer) -> None:
    long = "word " * 637
    renderer.encoder.fail_text = long
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        renderer.prepare(Prompt(text, "") for text in ["first", long, "later"])
    assert renderer.encoder.batches == [["first"], [long]]
    assert renderer.encoded(Prompt("first", ""))
    assert not renderer.encoded(Prompt(long, ""))
    assert not renderer.encoder.active
    renderer.encoder.fail_text = None
    assert renderer.prepare([Prompt(long, ""), Prompt("later", "")]) == 2


def test_truncated_embedding_is_never_cached(renderer: ZImageRenderer) -> None:
    renderer.encoder.drop_token = True
    prompt = Prompt("word " * 637, "")
    with pytest.raises(RuntimeError, match="encoded 638 of 639"):
        renderer.prepare([prompt])
    assert not renderer.encoded(prompt)
    assert not renderer.encoder.active
