"""The SDXL checkpoints' settings (render/renderer.py). No GPU and no weights."""

from __future__ import annotations

import builtins
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from support.sdxl import fake_sdxl

from kitshot.core.prompt import Prompt
from kitshot.render import gpu
from kitshot.render.renderer import ANIMAGINE, REALVIS, SdxlModel, SdxlRenderer


def test_realvis_decodes_in_tiles_of_animagines_size() -> None:
    """RealVisXL's VAE is Animagine's fp16-fix VAE with another config: `sample_size` 1024
    made its tiles barely smaller than a 896x1152 picture, so the low preset saved little
    in Phase 15i. Animagine keeps its own config (512). See
    docs/research/graphics-and-models.md#production-renderers-downloads--per-model-presets-phase-15b15k-2026-11-20--2026-11-21.
    """
    assert REALVIS.vae_tile == 512 and REALVIS.vae_upcast_off
    assert ANIMAGINE.vae_tile is None and not ANIMAGINE.vae_upcast_off


@pytest.mark.parametrize("spec", [ANIMAGINE, REALVIS], ids=["animagine", "realvis"])
def test_checkpoint_and_text_encoder_loads_are_offline(
    spec: SdxlModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = SimpleNamespace(float16=object())
    diffusers = Mock()
    load = diffusers.StableDiffusionXLPipeline.from_pretrained
    pipe = load.return_value
    pipe.components = {}
    pipe.unet.dtype = pipe.vae.dtype = torch.float16

    prepare = Mock()
    monkeypatch.setattr(gpu, "prepare_environment", prepare)
    libraries = {"torch": torch, "diffusers": diffusers}
    real_import = builtins.__import__

    def import_after_prepare(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in libraries:
            prepare.assert_called_once_with()
            return libraries[name]
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_after_prepare)
    renderer = SdxlRenderer(spec, int8_weights=False)
    assert load.call_count == 1
    pipe.unet.set_attn_processor.assert_not_called()
    pipe.enable_attention_slicing.assert_not_called()
    renderer._load_text_encoders()
    assert load.call_count == 2
    for request in load.call_args_list:
        assert request.args == (spec.repo,)
        assert request.kwargs["local_files_only"] is True


@pytest.mark.parametrize("spec", [ANIMAGINE, REALVIS], ids=["animagine", "realvis"])
def test_prompt_chunks_checks_both_tokenizers_without_loading_encoders(
    spec: SdxlModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use the real public method and replace only the checkpoint dependencies.
    with monkeypatch.context() as model:
        renderer, _ = fake_sdxl(model, spec, platform="linux", torch_version="2.11.0+cpu")

    def tokens(text: str, **kwargs: object) -> Any:
        ids = [1] * len(text.split())
        return SimpleNamespace(input_ids=ids)

    encoder_load = Mock()
    renderer.pipe.tokenizer = Mock(side_effect=tokens, model_max_length=77)
    renderer.pipe.tokenizer_2 = Mock(side_effect=tokens, model_max_length=77)
    for tokenizer in (renderer.pipe.tokenizer, renderer.pipe.tokenizer_2):
        tokenizer.convert_ids_to_tokens.side_effect = lambda ids: ["word</w>"] * len(ids)
    monkeypatch.setattr(renderer, "_load_text_encoders", encoder_load)

    prompt = Prompt("player", "unsafe " * 76)
    assert renderer.prompt_chunks(prompt) == 2
    assert prompt.negative in [call.args[0] for call in renderer.pipe.tokenizer_2.call_args_list]

    # Both still require two chunks. A different capacity is an incompatible layout.
    renderer.pipe.tokenizer_2.model_max_length = 76
    with pytest.raises(RuntimeError, match="chunks|layout|tokenizer"):
        renderer.prompt_chunks(prompt)
    encoder_load.assert_not_called()


@pytest.mark.parametrize("fail_at", ["load", "offload"])
def test_adapter_load_restores_unet_before_retry(fail_at: str) -> None:
    original_projection = object()
    original_processors = {"block": object()}
    unet = SimpleNamespace(
        attn_processors=original_processors.copy(),
        encoder_hid_proj=original_projection,
        config=SimpleNamespace(encoder_hid_dim_type="original"),
    )

    def set_processors(processors: dict[str, object]) -> None:
        assert unet.encoder_hid_proj is original_projection
        unet.attn_processors = {"block": processors.pop("block")}
        assert not processors  # diffusers consumes this mapping

    unet.set_attn_processor = set_processors
    pipe = SimpleNamespace(unet=unet, image_encoder=None, feature_extractor=None)
    renderer = object.__new__(SdxlRenderer)
    renderer.pipe = pipe
    renderer._adapter = None
    renderer._rocm_attention = None
    renderer._adapter_on = False
    renderer._plain_processors = {}
    adapter_processors = {"block": object(), "projection.block": object()}
    adapter_projection = object()
    failed = RuntimeError("CUDA out of memory")
    encoder = Mock()

    def load(*args: object, **kwargs: object) -> None:
        assert kwargs["local_files_only"] is True
        assert unet.attn_processors == original_processors
        assert unet.config.encoder_hid_dim_type == "original"
        assert pipe.image_encoder is None and pipe.feature_extractor is None
        unet.attn_processors.update(adapter_processors)
        unet.encoder_hid_proj = adapter_projection
        unet.config.encoder_hid_dim_type = "ip_image_proj"
        pipe.image_encoder = encoder
        pipe.feature_extractor = object()
        if pipe.load_ip_adapter.call_count == 1 and fail_at == "load":
            raise failed

    pipe.load_ip_adapter = Mock(side_effect=load)
    if fail_at == "offload":
        encoder.to.side_effect = [failed, None]
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        renderer._load_adapter()
    assert renderer._adapter is None and not renderer._adapter_on
    assert renderer._plain_processors == {}
    assert unet.encoder_hid_proj is original_projection

    renderer._load_adapter()
    assert renderer._adapter == (adapter_processors, adapter_projection)
    assert renderer._adapter_on and renderer._plain_processors == original_processors
    encoder.to.assert_called_with("cpu")


@pytest.mark.parametrize(
    ("steps", "guided"),
    [(28, 21), (30, 23), (9, 7), (10, 8), (3, 3), (1, 1)],
)
def test_cfg_cutoff_uses_the_number_of_executed_steps(steps: int, guided: int) -> None:
    renderer = object.__new__(SdxlRenderer)
    renderer.set_sdxl_late_cfg_skip(True)
    pipe = SimpleNamespace(
        num_timesteps=steps,
        do_classifier_free_guidance=True,
        guidance_scale=5.0,
        _guidance_scale=5.0,
    )
    scales = []
    with renderer._cfg_schedule(None) as schedule:
        names = schedule["callback_on_step_end_tensor_inputs"]
        assert set(names) == {"prompt_embeds", "add_text_embeds", "add_time_ids"}
        pair = SimpleNamespace(chunk=lambda n: ("negative", "positive"))
        tensors = dict.fromkeys(names, pair)
        for step in range(steps):
            scales.append(pipe._guidance_scale)
            assert all(x == (pair if step < guided else "positive") for x in tensors.values())
            tensors = schedule["callback_on_step_end"](pipe, step, None, tensors)
    assert scales == [5.0] * guided + [1.0] * (steps - guided)
    assert pipe._guidance_scale == 5.0

    renderer.set_sdxl_late_cfg_skip(False)
    with renderer._cfg_schedule(None) as schedule:
        assert schedule == {}
