"""VAE detail tiling around the real renderer calls, without model weights."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from support.sdxl import Vae, fake_sdxl

from kitshot.core.prompt import Prompt
from kitshot.render.renderer import ANIMAGINE, REALVIS, SdxlModel
from kitshot.render.rocm_diagnostics import RocmSnapshot, observing
from kitshot.render.zimage import ZImageRenderer


@pytest.mark.parametrize("size", [(1536, 1536), (1280, 1280), (1344, 1728), (1152, 1472)])
@pytest.mark.parametrize("configured", [False, True], ids=["base-off", "base-on"])
@pytest.mark.parametrize("spec", [ANIMAGINE, REALVIS], ids=["animagine", "realvis"])
def test_windows_rocm_detail_tiles_encode_and_decode_then_restores_base(
    monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], configured: bool, spec: SdxlModel
) -> None:
    renderer, vae = fake_sdxl(
        monkeypatch, spec, platform="win32", torch_version="2.15.0+rocm10.2.0"
    )
    renderer.set_vae_tiling(configured)
    prompt = Prompt("portrait", "negative")
    original = Image.new("RGB", (64, 64))

    def base(**kwargs: object) -> SimpleNamespace:
        assert vae.use_tiling is vae.use_slicing is configured
        return SimpleNamespace(images=[original])

    def detail(*, image: Image.Image, **kwargs: object) -> SimpleNamespace:
        assert image.size == size
        assert vae.use_tiling is vae.use_slicing is True  # encode
        if isinstance(error, ValueError):
            raise error
        assert vae.use_tiling is vae.use_slicing is True  # decode
        if error is not None:
            raise error
        return SimpleNamespace(images=[image])

    renderer.pipe.side_effect = base
    renderer.img2img.side_effect = detail
    renderer.render(prompt, 41)
    for error in (None, ValueError("input encoding failed"), RuntimeError("HIP out of memory")):
        if error is None:
            assert renderer.detail(original, prompt, 41, size=size).size == size
        else:
            with pytest.raises(type(error), match=str(error)) as caught:
                renderer.detail(original, prompt, 41, size=size)
            assert caught.value is error
        renderer.render(prompt, 42)
        assert renderer.settings()["vae_tiling"] is configured
        assert renderer.detail_settings()["vae_tiling"] is True
        expected_tiles = (512, 64) if spec is REALVIS else (1024, 128)
        assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == expected_tiles


@pytest.mark.parametrize(
    "platform,torch_version",
    [
        pytest.param("win32", "2.11.0+cu132", id="windows-cuda"),
        pytest.param("win32", "2.11.0+cpu", id="windows-cpu"),
        pytest.param("linux", "2.11.0+rocm7.2", id="linux-hip"),
        pytest.param("linux", "2.11.0+cpu", id="linux-cpu"),
    ],
)
@pytest.mark.parametrize("configured", [False, True], ids=["base-off", "base-on"])
def test_other_runtime_detail_follows_base_tiling(
    monkeypatch: pytest.MonkeyPatch, platform: str, torch_version: str, configured: bool
) -> None:
    renderer, vae = fake_sdxl(
        monkeypatch, ANIMAGINE, platform=platform, torch_version=torch_version
    )
    renderer.set_vae_tiling(configured)
    original = Image.new("RGB", (64, 64))

    def detail(*, image: Image.Image, **kwargs: object) -> SimpleNamespace:
        assert vae.use_tiling is vae.use_slicing is configured
        return SimpleNamespace(images=[image])

    renderer.img2img.side_effect = detail
    renderer.detail(original, Prompt("portrait", "negative"), 41, size=(128, 128))
    assert vae.use_tiling is vae.use_slicing is configured
    assert renderer.settings()["vae_tiling"] is configured
    assert renderer.detail_settings()["vae_tiling"] is configured


@pytest.mark.parametrize("configured", [False, True], ids=["base-off", "base-on"])
def test_zimage_detail_still_tiles_and_restores_base(
    monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    renderer = object.__new__(ZImageRenderer)
    vae = Vae()
    renderer.pipe = SimpleNamespace(vae=vae)
    renderer.vae_tiling = False
    renderer.detail_vae_tiling = True
    renderer.detail_strength = 0.35
    renderer._torch = SimpleNamespace(no_grad=nullcontext, Generator=Mock())
    seen = []
    with observing(seen.append, RocmSnapshot(renderer="SDXL", slicing=True)):
        renderer.set_vae_tiling(configured)
        with renderer._detail_tiling():
            assert renderer.vae_tiling
            assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)
    (applied,) = seen
    assert applied.renderer == "Z-Image" and applied.slicing is None
    assert applied.base_tiling is configured and applied.detail_tiling is True
    monkeypatch.setattr(renderer, "_embeddings", lambda _prompt: [])

    def detail(*, image: Image.Image, **kwargs: object) -> SimpleNamespace:
        assert vae.use_tiling is vae.use_slicing is True
        return SimpleNamespace(images=[image])

    renderer.img2img = detail
    original = Image.new("RGB", (64, 64))
    renderer.detail(original, Prompt("portrait", "negative"), 41, size=(128, 128))
    assert vae.use_tiling is vae.use_slicing is configured
    assert renderer.detail_settings()["vae_tiling"] is True
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (
        (512, 64) if configured else (1024, 128)
    )
