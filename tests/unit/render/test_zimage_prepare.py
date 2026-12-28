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

    def __call__(self, text: str) -> Any:
        if text == "user broken assistant":
            raise RuntimeError("tokenization failed")
        return SimpleNamespace(input_ids=list(range(len(text.split()))))


class Encoder:
    tokenizer = Tokenizer()

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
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
        assert self.active and device == "cuda" and max_sequence_length == 512
        self.batches.append(texts.copy())
        if self.max_batch_size is not None and len(texts) > self.max_batch_size:
            raise RuntimeError(self.batch_error)
        embeddings = [SimpleNamespace(cpu=lambda text=text: ("cpu", text)) for text in texts]
        texts[:] = ["chat template"] * len(texts)  # diffusers mutates its input list
        return embeddings


@pytest.fixture
def renderer() -> ZImageRenderer:
    r = object.__new__(ZImageRenderer)
    r.encoder = Encoder()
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
        ("word " * 511, ValueError, "the prompt is 513 tokens; Z-Image-Turbo reads 512"),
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
