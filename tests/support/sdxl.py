"""CPU doubles for the SDXL pipelines, sharing a stateful VAE."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kitshot.render import gpu
from kitshot.render.renderer import SdxlModel, SdxlRenderer


class Vae:
    use_tiling = False
    use_slicing = False
    # Simulate a native checkpoint config distinct from RealVis's override.
    tile_sample_min_size = 1024
    tile_latent_min_size = 128

    def enable_tiling(self) -> None:
        self.use_tiling = True

    def disable_tiling(self) -> None:
        self.use_tiling = False

    def enable_slicing(self) -> None:
        self.use_slicing = True

    def disable_slicing(self) -> None:
        self.use_slicing = False


def fake_sdxl(
    monkeypatch: pytest.MonkeyPatch, spec: SdxlModel, *, platform: str, torch_version: str
) -> tuple[SdxlRenderer, Vae]:
    dtype = object()
    torch = SimpleNamespace(
        float16=dtype,
        no_grad=nullcontext,
        Generator=Mock(),
    )
    vae = Vae()
    vae.dtype = dtype
    vae.to = Mock()
    vae.register_to_config = Mock()
    pipe = Mock(vae=vae, unet=Mock(dtype=dtype))
    pipe.components = {"vae": vae, "unet": pipe.unet}
    img2img = Mock(vae=vae)
    diffusers = Mock()
    diffusers.StableDiffusionXLPipeline.from_pretrained.return_value = pipe
    diffusers.StableDiffusionXLImg2ImgPipeline.return_value = img2img
    with monkeypatch.context() as imports:
        imports.setattr(gpu, "prepare_environment", lambda: None)
        imports.setattr(
            gpu, "windows_rocm", partial(gpu.windows_rocm, platform, lambda _: torch_version)
        )
        imports.setitem(sys.modules, "torch", torch)
        imports.setitem(sys.modules, "diffusers", diffusers)
        result = SdxlRenderer(spec, int8_weights=False, fp16_accumulation=False)
    assert diffusers.StableDiffusionXLImg2ImgPipeline.call_args.kwargs["vae"] is vae

    monkeypatch.setattr(result, "encoded", lambda _prompt: True)
    monkeypatch.setattr(result, "_embeddings", lambda _prompt: (None, None, None, None, 1))
    monkeypatch.setattr(result, "prompt_chunks", lambda _prompt: 1)
    return result, vae
