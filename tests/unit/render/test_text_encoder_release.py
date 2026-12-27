"""Text encoders are let go of between trips (user, 2026-11-24): while pictures are drawn only
the prompt embeddings stay in system memory. The renderers' trip logic with stand-ins for
torch and the models; no GPU, no weights. That the encoders read for a trip are the very ones
kept before is checked on the GPU (tests/opt_in). The measurements are in
docs/research/graphics-and-models.md#system-memory-while-drawing-text-encoder-release-2026-11-24.
"""

from __future__ import annotations

import gc
import sys
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from kitshot.core.prompt import Prompt
from kitshot.render import renderer as sdxl
from kitshot.render.gpu import DenoiserOffload, is_fatal
from kitshot.render.prompt_cache import EmbeddingCache
from kitshot.render.renderer import TEXT_CACHE_SIZE, SdxlRenderer
from kitshot.render.zimage import ZImageRenderer


class FakeTorch:
    """`no_grad` and `cuda.empty_cache`, all the trips ask of torch."""

    def __init__(self) -> None:
        self.emptied = 0
        self.cuda = SimpleNamespace(empty_cache=self._empty)

    def _empty(self) -> None:
        self.emptied += 1

    @contextmanager
    def no_grad(self) -> Iterator[None]:
        yield


class Model:
    """A model that records where it is moved, in a shared list of events."""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def to(self, device: str) -> Model:
        self.events.append(f"{self.name} to {device}")
        return self


def _sdxl(events: list[str]) -> SdxlRenderer:
    r = object.__new__(SdxlRenderer)
    r._torch = FakeTorch()
    r.pipe = SimpleNamespace(unet=Model("unet", events), text_encoder=None, text_encoder_2=None)
    r.unet_cpu_offload = False
    r._denoiser_offload = DenoiserOffload()
    r.release_text_encoders = True
    r.offload_text_encoders = True
    r._texts = EmbeddingCache(TEXT_CACHE_SIZE)

    def load() -> tuple[Model, Model]:
        events.append("load")
        return Model("clip-l", events), Model("clip-g", events)

    r._load_text_encoders = load  # type: ignore[method-assign]
    return r


def test_sdxl_encoders_are_loaded_for_a_trip_and_let_go_of_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    r = _sdxl(events)
    seen: list[weakref.ref[Model]] = []

    def encode(pipe: Any, text: str) -> str:
        assert pipe.text_encoder is not None and pipe.text_encoder_2 is not None
        seen.extend((weakref.ref(pipe.text_encoder), weakref.ref(pipe.text_encoder_2)))
        return f"emb({text})"

    monkeypatch.setattr(sdxl, "_encode_text", encode)
    prompts = [Prompt("p1", "neg"), Prompt("p2", "neg")]
    assert r.prepare(prompts) == 4  # "", p1, neg, p2 in one trip
    assert events == ["load"]
    assert r.pipe.text_encoder is None and r.pipe.text_encoder_2 is None
    gc.collect()
    assert seen and all(ref() is None for ref in seen)  # nothing keeps them
    assert r._torch.emptied == 1

    assert r.prepare(prompts) == 0  # cached: no trip, nothing read from disk
    assert events == ["load"] and r.encoded(prompts[0])
    assert r.prepare([Prompt("p3", "neg")]) == 1
    assert events == ["load", "load"] and r.pipe.text_encoder is None


def test_sdxl_encoders_are_let_go_of_when_the_trip_fails() -> None:
    r = _sdxl([])
    with pytest.raises(RuntimeError, match="out of memory"), r._encoders_on_gpu():
        assert r.pipe.text_encoder is not None
        raise RuntimeError("CUDA out of memory")
    assert r.pipe.text_encoder is None and r.pipe.text_encoder_2 is None


def test_sdxl_moves_the_unet_once_per_uncached_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    r = _sdxl(events)

    class Unet(Model):
        def to(self, device: str) -> Model:
            assert r.pipe.text_encoder is None and r.pipe.text_encoder_2 is None
            return super().to(device)

    r.pipe.unet = Unet("unet", events)
    r.set_unet_cpu_offload(True)
    monkeypatch.setattr(sdxl, "_encode_text", lambda pipe, text: text)
    prompts = [Prompt("one", "neg"), Prompt("two", "neg")]
    assert r.prepare(prompts) == 4
    assert events == ["unet to cpu", "load", "unet to cuda"]
    assert r.prepare(prompts) == 0
    assert len(events) == 3
    r.set_unet_cpu_offload(False)
    assert r.prepare([Prompt("three", "neg")]) == 1
    assert events[3:] == ["load"]


@pytest.mark.parametrize("fail_during_load", [False, True])
def test_sdxl_restores_offloaded_unet_on_failure(fail_during_load: bool) -> None:
    events: list[str] = []
    r = _sdxl(events)
    r.set_unet_cpu_offload(True)

    def fail() -> None:
        raise RuntimeError("CUDA out of memory")

    if fail_during_load:
        r._load_text_encoders = fail  # type: ignore[method-assign, assignment]
    with pytest.raises(RuntimeError, match="out of memory"), r._encoders_on_gpu():
        fail()
    assert r.pipe.text_encoder is None and r.pipe.text_encoder_2 is None
    assert events[0] == "unet to cpu" and events[-1] == "unet to cuda"


def test_sdxl_kept_encoders_stay_when_release_is_off() -> None:
    """The previous behaviour, for comparisons: offloading off keeps them on the card."""
    events: list[str] = []
    r = _sdxl(events)
    r.release_text_encoders = False
    r.offload_text_encoders = False
    kept = Model("clip-l", events), Model("clip-g", events)
    r.pipe.text_encoder, r.pipe.text_encoder_2 = kept
    with r._encoders_on_gpu():
        pass
    assert (r.pipe.text_encoder, r.pipe.text_encoder_2) == kept and events == []


@pytest.mark.parametrize("fail_on", ["transfer", "encode"])
@pytest.mark.parametrize(
    "fatal_cleanup", [False, True], ids=["recoverable-cleanup", "fatal-cleanup"]
)
def test_sdxl_preparation_offloads_attempted_encoders_after_oom(
    monkeypatch: pytest.MonkeyPatch, fail_on: str, fatal_cleanup: bool
) -> None:
    events: list[str] = []
    renderer = _sdxl(events)
    renderer.release_text_encoders = False
    monkeypatch.setitem(sys.modules, "torch", renderer._torch)
    oom = RuntimeError("CUDA out of memory")
    cleanup = RuntimeError("CUDA error in cleanup" if fatal_cleanup else "encoder cleanup failed")

    class Encoder(Model):
        def to(self, device: str) -> Model:
            super().to(device)
            if fail_on and self.name == "clip-g":
                if fail_on == "transfer" and device == "cuda":
                    raise oom  # some parameters are on the card already
                if device == "cpu":
                    raise cleanup
            return self

    def encode(pipe: Any, text: str) -> str:
        if fail_on == "encode":
            raise oom
        return text

    renderer.pipe.text_encoder = Encoder("clip-l", events)
    renderer.pipe.text_encoder_2 = Encoder("clip-g", events)
    monkeypatch.setattr(sdxl, "_encode_text", encode)
    prompt = Prompt("player", "neg")
    with pytest.raises(RuntimeError) as caught:
        renderer.prepare([prompt])
    assert caught.value is (cleanup if fatal_cleanup else oom)
    assert is_fatal(caught.value) is fatal_cleanup
    assert events[:2] == ["clip-l to cuda", "clip-g to cuda"]
    assert sorted(events[2:]) == ["clip-g to cpu", "clip-l to cpu"]
    assert renderer._torch.emptied == 1

    if not fatal_cleanup:
        fail_on = ""
        assert renderer.prepare([prompt]) == 3
        assert renderer.encoded(prompt)
        assert renderer._torch.emptied == 2


def _zimage(events: list[str]) -> ZImageRenderer:
    r = object.__new__(ZImageRenderer)
    r._torch = FakeTorch()
    r.encoder = SimpleNamespace(text_encoder=None)
    r.release_text_encoder = True
    r.offload_text_encoder = True
    r.transformer_off_for_encoding = True
    r._denoiser_offload = DenoiserOffload()
    r._texts = EmbeddingCache(TEXT_CACHE_SIZE)

    class Transformer(Model):
        def to(self, device: str) -> Model:
            # Back on the card only once the encoder is gone: never both there at once.
            if device == "cuda":
                assert r.encoder.text_encoder is None, "the encoder is still held"
            return super().to(device)

    transformer = Transformer("transformer", events)
    transformer.rope_embedder = SimpleNamespace(axes_lens=[1536, 512, 512])
    r.pipe = SimpleNamespace(transformer=transformer)

    def load() -> Model:
        events.append("load")
        encoder = Model("qwen3", events)
        encoder.config = SimpleNamespace(max_position_embeddings=32768)
        return encoder

    r._load_text_encoder = load  # type: ignore[method-assign]
    return r


@pytest.mark.parametrize("tokens", [1, 639])
def test_zimage_encoder_is_read_for_a_trip_and_gone_before_the_transformer_returns(
    tokens: int,
) -> None:
    events: list[str] = []
    r = _zimage(events)
    seen: list[weakref.ref[Model]] = []

    def encode(texts: list[str], **kwargs: Any) -> list[Any]:
        encoder = r.encoder.text_encoder
        assert encoder is not None
        seen.extend(weakref.ref(encoder) for _ in texts)
        return [
            SimpleNamespace(shape=(tokens, 16), cpu=lambda value=text: f"emb({value})")
            for text in texts
        ]

    r.prompt_tokens = lambda prompt: tokens  # type: ignore[method-assign]
    r._torch.device = str
    r.encoder._encode_prompt = encode
    assert r.prepare([Prompt("p1", ""), Prompt("p2", "")]) == 2
    assert events == ["transformer to cpu", "load", "qwen3 to cuda", "transformer to cuda"]
    assert r.encoder.text_encoder is None
    gc.collect()
    assert len(seen) == 2 and all(ref() is None for ref in seen)

    assert r.prepare([Prompt("p1", "")]) == 0  # cached: nothing moves or loads
    assert len(events) == 4


def test_zimage_encoder_is_let_go_of_when_the_trip_fails() -> None:
    events: list[str] = []
    r = _zimage(events)
    r.prompt_tokens = lambda prompt: 1505  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="supports 1–1504"):
        r.prepare([Prompt("too long", "")])
    assert r.encoder.text_encoder is None
    assert events[-1] == "transformer to cuda"


def test_zimage_long_singleton_oom_releases_encoder_and_restores_transformer() -> None:
    events: list[str] = []
    r = _zimage(events)
    r.prompt_tokens = lambda prompt: 639  # type: ignore[method-assign]
    r._torch.device = str

    def fail(texts: list[str], **kwargs: Any) -> list[Any]:
        assert len(texts) == 1 and kwargs["max_sequence_length"] == 639
        raise RuntimeError("CUDA out of memory")

    r.encoder._encode_prompt = fail
    prompt = Prompt("long", "")
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        r.prepare([prompt])
    assert r.encoder.text_encoder is None and not r.encoded(prompt)
    assert events == ["transformer to cpu", "load", "qwen3 to cuda", "transformer to cuda"]
    r.encoder._encode_prompt = lambda texts, **kw: [
        SimpleNamespace(shape=(639, 16), cpu=lambda text=text: text) for text in texts
    ]
    assert r.prepare([prompt]) == 1
    assert r.encoded(prompt) and r.encoder.text_encoder is None


@pytest.mark.parametrize("model", ["sdxl", "zimage"])
def test_cached_retry_restores_denoiser_after_oom(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    if model == "sdxl":
        renderer = _sdxl(events)
        renderer.set_unet_cpu_offload(True)
        monkeypatch.setattr(sdxl, "_encode_text", lambda pipe, text: text)
        denoiser = renderer.pipe.unet
    else:
        renderer = _zimage(events)
        renderer.prompt_tokens = lambda prompt: 1
        renderer._torch.device = str
        renderer.encoder._encode_prompt = lambda texts, **kw: [
            SimpleNamespace(shape=(1, 16), cpu=lambda text=text: text) for text in texts
        ]
        denoiser = renderer.pipe.transformer

    tagger_resident = True
    move = denoiser.to

    def move_with_tagger(device: str) -> Model:
        if device == "cuda" and tagger_resident:
            raise RuntimeError("CUDA out of memory restoring denoiser")
        return move(device)

    monkeypatch.setattr(denoiser, "to", move_with_tagger)
    prompts = [Prompt("one", "neg"), Prompt("two", "neg")]
    with pytest.raises(RuntimeError, match="CUDA out of memory restoring denoiser"):
        renderer.prepare(prompts)
    assert all(renderer.encoded(prompt) for prompt in prompts)
    assert events[0] == f"{denoiser.name} to cpu"

    tagger_resident = False
    previous = events.copy()
    assert renderer.prepare(prompts) == 0
    assert events == [*previous, f"{denoiser.name} to cuda"]
    assert renderer.prepare(prompts) == 0
    assert events == [*previous, f"{denoiser.name} to cuda"]
