"""Synthetic Z-Image residency and tiling traces across shared pipelines."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from PIL import Image

from kitshot.core.prompt import Prompt
from kitshot.render.gpu import DenoiserOffload
from kitshot.render.prompt_cache import EmbeddingCache
from kitshot.render.renderer import Reference
from kitshot.render.zimage import ZImageRenderer


class Module:
    def __init__(self, name, events):
        self.name = name
        self.config = SimpleNamespace(max_position_embeddings=4096)
        self.rope_embedder = SimpleNamespace(axes_lens=[1536, 512, 512])
        self.events = events
        self.device = "cuda"
        self.failure = None

    def to(self, device):
        self.events.append((self.name, device))
        self.device = device
        if self.failure is not None:
            self.failure(device)
        return self


class Vae(Module):
    tile_sample_min_size = 1024
    tile_latent_min_size = 128
    use_tiling = use_slicing = False

    def enable_tiling(self):
        self.use_tiling = True

    def disable_tiling(self):
        self.use_tiling = False

    def enable_slicing(self):
        self.use_slicing = True

    def disable_slicing(self):
        self.use_slicing = False

    def encode(self):
        self.events.append(("encode", self.device))

    def decode(self):
        self.events.append(("decode", self.device))


@pytest.fixture
def renderer():
    r = object.__new__(ZImageRenderer)
    events = []
    vae = Vae("vae", events)
    transformer = Module("transformer", events)
    r.pipe = Mock(vae=vae, transformer=transformer)
    r.img2img = Mock(vae=vae, transformer=transformer)
    r._torch = SimpleNamespace(no_grad=nullcontext, Generator=Mock(), cuda=Mock())
    r._denoiser_offload = DenoiserOffload()
    r._texts = EmbeddingCache(10)
    r._embeds = {"portrait": "embedding"}
    r.encoder = SimpleNamespace(text_encoder=None)
    r.release_text_encoder = True
    r.vae_tiling = False
    r.detail_vae_tiling = True
    r.detail_strength = 0.35
    return r, vae, transformer, events


@pytest.mark.parametrize(
    "base_size,detail_size", [((1024, 1024), (1536, 1536)), ((896, 1152), (1344, 1728))]
)
def test_normal_reduced_normal_shared_placement(renderer, base_size, detail_size):
    r, vae, transformer, events = renderer
    prompt = Prompt("portrait", "")

    def check_vae():
        assert vae.device == "cuda"
        reduced = r.execution_mode == "reduced"
        assert transformer.device == ("cpu" if reduced else "cuda")
        assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (
            (512, 64) if vae.use_tiling else (1024, 128)
        )

    original_encode, original_decode = vae.encode, vae.decode

    def base(**kwargs):
        assert kwargs["prompt_embeds"] == ["embedding"]
        assert (kwargs["width"], kwargs["height"]) == base_size
        assert transformer.device == "cuda"
        assert vae.device == ("cpu" if r.execution_mode == "reduced" else "cuda")
        vae.decode()
        return SimpleNamespace(images=[Image.new("RGB", base_size)])

    def detail(**kwargs):
        assert kwargs["image"].size == detail_size
        vae.encode()
        assert transformer.device == "cuda"
        assert vae.device == ("cpu" if r.execution_mode == "reduced" else "cuda")
        vae.decode()
        return SimpleNamespace(images=[kwargs["image"]])

    def encode():
        check_vae()
        assert vae.use_tiling
        original_encode()

    def decode():
        check_vae()
        original_decode()

    vae.encode, vae.decode = encode, decode
    r.pipe.side_effect, r.img2img.side_effect = base, detail
    for mode in ("normal", "reduced", "normal"):
        events.clear()
        r._torch.Generator.reset_mock()
        base_generator, detail_generator = Mock(), Mock()
        base_generator.manual_seed.return_value = base_generator
        detail_generator.manual_seed.return_value = detail_generator
        r._torch.Generator.side_effect = [base_generator, detail_generator]
        r.set_execution_mode(mode)
        image = r.render(prompt, 42, size=base_size)
        assert r.detail(image, prompt, 43, size=detail_size).size == detail_size
        assert r._torch.Generator.call_args_list == [call("cuda"), call("cuda")]
        base_generator.manual_seed.assert_called_once_with(42)
        detail_generator.manual_seed.assert_called_once_with(43)
        assert r.pipe.call_args.kwargs["generator"] is base_generator
        assert r.img2img.call_args.kwargs["generator"] is detail_generator
        assert r.pipe.vae is r.img2img.vae is vae
        assert r.pipe.transformer is r.img2img.transformer is transformer
        assert vae.encode is encode and vae.decode is decode
        assert vae.device == transformer.device == "cuda"
        assert vae.use_tiling is (mode == "reduced")
        moves = [event for event in events if event[0] == "transformer"]
        assert moves == (
            [("transformer", "cpu"), ("transformer", "cuda")] * 3 if mode == "reduced" else []
        )
        assert r._embeds == {"portrait": "embedding"}
    r.set_vae_tiling(True)
    r.set_execution_mode("reduced")
    r.set_execution_mode("normal")
    assert vae.use_tiling
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)


@pytest.mark.parametrize("error", [ValueError("VAE failure"), KeyboardInterrupt()])
def test_vae_failure_restores_both_modules(renderer, error):
    r, vae, transformer, _ = renderer
    r.set_execution_mode("reduced")
    vae.decode = Mock(side_effect=error)
    r.pipe.side_effect = lambda **kwargs: vae.decode()
    with pytest.raises(type(error)) as caught:
        r.render(Prompt("portrait", ""), 42)
    assert caught.value is error
    assert vae.device == transformer.device == "cuda"
    assert not r._placement_failed


def test_fatal_decode_does_no_more_transfers(renderer):
    r, vae, _, events = renderer
    r.set_execution_mode("reduced")
    error = RuntimeError("CUDA error: illegal memory access")
    vae.decode = Mock(side_effect=error)
    r.pipe.side_effect = lambda **kwargs: vae.decode()
    with pytest.raises(RuntimeError) as caught:
        r.render(Prompt("portrait", ""), 42)
    assert caught.value is error
    assert events == [("vae", "cpu"), ("transformer", "cpu"), ("vae", "cuda")]
    assert r.pipe is r.img2img is None
    r._torch.cuda.empty_cache.assert_not_called()
    with pytest.raises(RuntimeError, match="reload"):
        r.prepare([Prompt("portrait", "")])


def test_partial_transfer_restoration_failure_unloads(renderer):
    r, vae, _, _ = renderer
    r.set_execution_mode("reduced")
    original = RuntimeError("CUDA out of memory")
    restoration = RuntimeError("restore failed")
    attempts = iter([None, original, restoration, None])

    def fail(device):
        error = next(attempts)
        if error is not None:
            raise error

    vae.failure = fail
    r.pipe.side_effect = lambda **kwargs: vae.decode()
    with pytest.raises(RuntimeError) as caught:
        r.render(Prompt("portrait", ""), 42)
    assert caught.value is original
    assert any("restore failed" in note for note in original.__notes__)
    assert r.pipe is r.img2img is None


def test_reduced_prepare_parks_both_modules_and_preserves_cache(renderer):
    r, vae, transformer, events = renderer
    r._torch.device = str
    r.transformer_off_for_encoding = True
    r.offload_text_encoder = True
    r.prompt_tokens = lambda prompt: 1
    batches = []

    def load():
        assert vae.device == transformer.device == "cpu"
        return Module("encoder", events)

    def encode(texts, **kwargs):
        assert vae.device == transformer.device == "cpu"
        assert r.encoder.text_encoder.device == "cuda"
        batches.append(texts.copy())
        if len(texts) > 1:
            raise RuntimeError("CUDA out of memory")
        return [
            SimpleNamespace(shape=(1, 16), cpu=lambda text=text: ("embedding", text))
            for text in texts
        ]

    r._load_text_encoder = load
    r.encoder._encode_prompt = encode
    prompts = [Prompt(str(i), "") for i in range(4)]
    r.set_execution_mode("reduced")
    assert r.prepare(prompts) == 4
    assert batches == [["0", "1"], ["0"], ["1"], ["2"], ["3"]]
    assert r.encoder.text_encoder is None
    assert vae.device == transformer.device == "cuda"
    assert events == [
        ("vae", "cpu"),
        ("transformer", "cpu"),
        ("encoder", "cuda"),
        ("transformer", "cuda"),
        ("vae", "cuda"),
    ]
    r.set_execution_mode("normal")
    before = events.copy()
    assert r.prepare(prompts) == 0
    assert events == before
    assert [r._texts.get(p.positive) for p in prompts] == [
        ("embedding", p.positive) for p in prompts
    ]


def test_partial_transfer_recovers_for_next_render(renderer):
    r, vae, transformer, _ = renderer
    r.set_execution_mode("reduced")
    error = RuntimeError("CUDA out of memory")
    failed = False

    def fail(device):
        nonlocal failed
        if device == "cuda" and not failed:
            failed = True
            raise error

    vae.failure = fail
    r.pipe.side_effect = lambda **kwargs: (
        vae.decode() or SimpleNamespace(images=[Image.new("RGB", (64, 64))])
    )
    prompt = Prompt("portrait", "")
    with pytest.raises(RuntimeError) as caught:
        r.render(prompt, 42)
    assert caught.value is error
    assert vae.device == transformer.device == "cuda"
    assert r.render(prompt, 43).size == (64, 64)


def test_detail_encode_failure_restores_mode_and_methods(renderer):
    r, vae, transformer, _ = renderer
    r.set_execution_mode("reduced")
    error = ValueError("detail encode failed")
    vae.encode = Mock(side_effect=error)
    original = vae.encode
    r.img2img.side_effect = lambda **kwargs: vae.encode()
    with pytest.raises(ValueError) as caught:
        r.detail(Image.new("RGB", (64, 64)), Prompt("portrait", ""), 42, size=(1280, 1280))
    assert caught.value is error
    assert vae.encode is original
    assert vae.device == transformer.device == "cuda"
    r.set_execution_mode("normal")
    assert not vae.use_tiling
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (1024, 128)


@pytest.mark.parametrize("mode", ["normal", "reduced"])
def test_reference_rejected_before_gpu_work(renderer, mode):
    r, _, _, events = renderer
    r.set_execution_mode(mode)
    prompt = Prompt("portrait", "")
    image = Image.new("RGB", (64, 64))
    reference = Reference("synthetic", image, 0.5)
    with pytest.raises(ValueError, match="no reference adapter"):
        r.render(prompt, 42, reference)
    with pytest.raises(ValueError, match="no reference adapter"):
        r.detail(image, prompt, 43, reference, size=(1280, 1280))
    assert events == []
    r._torch.Generator.assert_not_called()
    r.pipe.assert_not_called()
    r.img2img.assert_not_called()


@pytest.mark.parametrize("operation", ["prepare", "render"])
@pytest.mark.parametrize("restore_fails", [False, True])
def test_reduced_transformer_transfer_failure(renderer, operation, restore_fails):
    r, vae, transformer, events = renderer
    r.set_execution_mode("reduced")
    error = RuntimeError("CUDA out of memory")
    restoration = RuntimeError("transformer restore failed")
    r._load_text_encoder = Mock()
    vae.decode = Mock()
    r.pipe.side_effect = lambda **kwargs: vae.decode()

    def fail(device):
        if device == "cpu":
            raise error
        if restore_fails:
            raise restoration

    transformer.failure = fail
    with pytest.raises(RuntimeError) as caught:
        if operation == "prepare":
            r.prepare([Prompt("uncached", "")])
        else:
            r.render(Prompt("portrait", ""), 42)
    assert caught.value is error
    assert events == [
        ("vae", "cpu"),
        ("transformer", "cpu"),
        ("transformer", "cuda"),
        ("vae", "cuda"),
    ]
    r._load_text_encoder.assert_not_called()
    vae.decode.assert_not_called()
    if restore_fails:
        assert r.pipe is r.img2img is None
        assert any("transformer restore failed" in note for note in error.__notes__)
        with pytest.raises(RuntimeError, match="reload"):
            r.prepare([Prompt("portrait", "")])
    else:
        assert vae.device == transformer.device == "cuda"
        assert not r._placement_failed
        transformer.failure = None
        r.pipe.side_effect = lambda **kwargs: SimpleNamespace(images=[Image.new("RGB", (64, 64))])
        assert r.render(Prompt("portrait", ""), 42).size == (64, 64)


@pytest.mark.parametrize("fatal", [False, True])
def test_reduced_prepare_interruption(renderer, fatal, monkeypatch):
    r, vae, transformer, events = renderer
    r._torch.device = str
    r.prompt_tokens = lambda prompt: 1
    r._load_text_encoder = lambda: Module("encoder", events)
    release = Mock()
    monkeypatch.setattr("kitshot.render.zimage.release_free_memory", release)
    error = RuntimeError("CUDA error: illegal memory access") if fatal else KeyboardInterrupt()
    encoder = r.encoder
    encoder._encode_prompt = Mock(side_effect=error)
    r._texts.put("cached", "existing embedding")
    r.set_execution_mode("reduced")

    with pytest.raises(type(error)) as caught:
        r.prepare([Prompt("cached", ""), Prompt("uncached", "")])
    assert caught.value is error
    encoder._encode_prompt.assert_called_once_with(
        ["uncached"], device="cuda", max_sequence_length=512
    )
    assert encoder.text_encoder is None
    expected = [("vae", "cpu"), ("transformer", "cpu"), ("encoder", "cuda")]
    if fatal:
        assert r.pipe is r.img2img is r.encoder is None
        assert r._torch.cuda.mock_calls == []
        release.assert_not_called()
        with pytest.raises(RuntimeError, match="reload"):
            r.prepare([Prompt("uncached", "")])
        assert events == expected
    else:
        assert events == expected + [("transformer", "cuda"), ("vae", "cuda")]
        assert vae.device == transformer.device == "cuda"
        assert r._texts.get("cached") == "existing embedding"
        assert not r.encoded(Prompt("uncached", ""))
        assert not r._placement_failed
        encoder._encode_prompt.side_effect = None
        encoder._encode_prompt.return_value = [
            SimpleNamespace(shape=(1, 16), cpu=lambda: "new embedding")
        ]
        assert r.prepare([Prompt("cached", ""), Prompt("uncached", "")]) == 1
        assert r._texts.get("uncached") == "new embedding"
