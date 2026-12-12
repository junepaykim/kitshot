"""Use the installed SDXL attention processors with synthetic CPU tensors and weights."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from kitshot.render.renderer import ANIMAGINE, REALVIS, SdxlModel, SdxlRenderer
from kitshot.render.rocm_diagnostics import RocmSnapshot, observing

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from diffusers.models.attention_processor import (
    Attention,
    AttnProcessor2_0,
    IPAdapterAttnProcessor2_0,
    SlicedAttnProcessor,
)
from diffusers.models.embeddings import IPAdapterPlusImageProjection
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from kitshot.render import rocm_attention, sdxl_attention
from kitshot.render.quantise import Int8Linear


class RecordingSDPA(TorchFunctionMode):
    """Observe actual calls beneath the renderer's own processor-local mode."""

    def __init__(self, error: RuntimeError | None = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.error = error
        self.softmax_shapes: list[tuple[int, ...]] = []

    def __torch_function__(
        self, func: Any, types: tuple[type, ...], args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            self.calls.append((args, kwargs))
            if self.error:
                raise self.error
        elif func is torch.Tensor.softmax:
            self.softmax_shapes.append(tuple(args[0].shape))
        return func(*args, **kwargs)


class CpuPolicy:
    def __init__(self, *backends: str, eligible: bool = True) -> None:
        self.backends = backends
        self.eligible = eligible
        self.calls: list[tuple[Any, ...]] = []
        self.active = False

    @contextmanager
    def kernel(self, torch_module: Any, *tensors: Any) -> Iterator[bool]:
        assert torch_module is torch
        assert all(tensor.is_contiguous() for tensor in tensors)
        self.calls.append(tensors)
        self.active = self.eligible
        try:
            yield self.eligible
        finally:
            self.active = False


@pytest.fixture(autouse=True)
def deterministic_cpu() -> Iterator[None]:
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(83)
            yield
    finally:
        torch.set_num_threads(threads)


def _same_sdpa_inputs(unguarded: RecordingSDPA, guarded: RecordingSDPA) -> None:
    assert guarded.calls
    assert len(unguarded.calls) == len(guarded.calls)
    for (before, old_options), (after, options) in zip(unguarded.calls, guarded.calls, strict=True):
        assert any(not tensor.is_contiguous() for tensor in before)
        assert all(tensor.is_contiguous() for tensor in after)
        for original, target in zip(before, after, strict=True):
            torch.testing.assert_close(target, original, rtol=0, atol=0)
        assert options == old_options == {"attn_mask": None, "is_causal": False, "dropout_p": 0.0}


@pytest.mark.parametrize("cross", [False, True], ids=["self", "cross"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_plain_processor_contiguous_handoff_matches_diffusers(cross: bool, dtype: Any) -> None:
    policy = CpuPolicy("flash")
    attn = Attention(
        query_dim=8,
        cross_attention_dim=6 if cross else None,
        heads=2,
        dim_head=4,
        qk_norm="layer_norm",
        residual_connection=True,
        rescale_output_factor=1.5,
    ).to(dtype=dtype)
    hidden = torch.randn(2, 9, 8, dtype=dtype)
    encoder = torch.randn(2, 5, 6, dtype=dtype) if cross else None
    with RecordingSDPA() as before:
        expected = attn(hidden, encoder)
    attn.set_processor(sdxl_attention._RocmAttnProcessor(policy))
    with RecordingSDPA() as after:
        result = attn(hidden, encoder)
    _same_sdpa_inputs(before, after)
    torch.testing.assert_close(result, expected)
    assert len(policy.calls) == 1 and not policy.active


def test_int8_projections_run_under_the_attention_guard() -> None:
    attn = Attention(query_dim=320, cross_attention_dim=128, heads=5, dim_head=64).half()
    for name in ("to_q", "to_k", "to_v"):
        setattr(attn, name, Int8Linear(getattr(attn, name)))
    hidden = torch.randn(2, 16, 320, dtype=torch.float16)
    encoder = torch.randn(2, 11, 128, dtype=torch.float16)
    with RecordingSDPA() as before:
        expected = attn(hidden, encoder)
    policy = CpuPolicy("flash")
    attn.set_processor(sdxl_attention._RocmAttnProcessor(policy))
    with RecordingSDPA() as after:
        result = attn(hidden, encoder)
    _same_sdpa_inputs(before, after)
    torch.testing.assert_close(result, expected)
    assert len(policy.calls) == 1


def test_contiguous_inputs_keep_projection_storage() -> None:
    attn = Attention(query_dim=8, heads=1, dim_head=8)
    attn.to_q = attn.to_k = attn.to_v = torch.nn.Identity()
    hidden = torch.randn(2, 9, 8)
    policy = CpuPolicy("flash")
    attn.set_processor(sdxl_attention._RocmAttnProcessor(policy))
    with RecordingSDPA() as guard:
        attn(hidden)
    assert len(guard.calls) == 1
    assert all(tensor.data_ptr() == hidden.data_ptr() for tensor in guard.calls[0][0])


@pytest.mark.parametrize("boolean", [False, True], ids=["additive", "boolean"])
def test_masked_cross_attention_uses_bounded_math(
    monkeypatch: pytest.MonkeyPatch, boolean: bool
) -> None:
    policy = CpuPolicy("flash")
    attn = Attention(query_dim=8, cross_attention_dim=6, heads=2, dim_head=4)
    hidden = torch.randn(2, 9, 8)
    encoder = torch.randn(2, 5, 6)
    mask = torch.ones(2, 9, 5, dtype=torch.bool)
    mask[0, 2, :] = False
    mask[1, :, 1] = False
    if not boolean:
        mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(~mask, -torch.inf)
    expected = attn(hidden, encoder, attention_mask=mask)
    attn.set_processor(sdxl_attention._RocmAttnProcessor(policy))
    monkeypatch.setattr(sdxl_attention, "_MATH_SCORE_ELEMENTS", 40)
    with RecordingSDPA() as recorder:
        result = attn(hidden, encoder, attention_mask=mask)
    assert not recorder.calls and not policy.calls
    assert recorder.softmax_shapes == [(2, 2, 2, 5)] * 4 + [(2, 2, 1, 5)]
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("mask_images", [False, True], ids=["reference", "masked-reference"])
def test_reference_processor_preserves_weights_scales_and_masks(mask_images: bool) -> None:
    original = IPAdapterAttnProcessor2_0(hidden_size=8, cross_attention_dim=6, num_tokens=(4,))
    original.scale = [[0.25, -0.17]] if mask_images else [0.25]
    policy = CpuPolicy("efficient")
    guarded = sdxl_attention._RocmIPAdapterProcessor(original, policy)
    attn = Attention(
        query_dim=8,
        cross_attention_dim=6,
        heads=2,
        dim_head=4,
        processor=original,
        residual_connection=True,
        rescale_output_factor=1.6,
    )
    hidden = torch.randn(2, 9, 8)
    encoder = torch.randn(2, 5, 6), [torch.randn(2, 2 if mask_images else 1, 4, 6)]
    masks = [torch.rand(1, 2, 3, 3)] if mask_images else None
    with RecordingSDPA() as before:
        expected = attn(hidden, encoder, ip_adapter_masks=masks)
    attn.set_processor(guarded)
    with RecordingSDPA() as after:
        result = attn(hidden, encoder, ip_adapter_masks=masks)
    _same_sdpa_inputs(before, after)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
    assert guarded.to_k_ip is original.to_k_ip and guarded.to_v_ip is original.to_v_ip
    assert len(after.calls) == (3 if mask_images else 2)
    guarded.scale = [0.0]
    assert not torch.allclose(attn(hidden, encoder), expected)

    fallback = sdxl_attention._RocmIPAdapterProcessor(original, None)
    attn.set_processor(fallback)
    with RecordingSDPA() as recorder:
        result = attn(hidden, encoder, ip_adapter_masks=masks)
    assert not recorder.calls
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("error", "propagates"),
    [
        pytest.param(None, False, id="ineligible"),
        pytest.param(
            RuntimeError("No available kernel. Aborting execution."), False, id="no-kernel"
        ),
        pytest.param(
            RuntimeError(
                "No viable backend for scaled_dot_product_attention was found. "
                "This is likely due to turning off both the math kernel and the fused kernels."
            ),
            False,
            id="no-viable-backend",
        ),
        pytest.param(RuntimeError("HIP error: invalid argument"), True, id="hip-fault"),
        pytest.param(torch.OutOfMemoryError("HIP out of memory"), True, id="out-of-memory"),
    ],
)
def test_input_rejection_falls_back_and_device_faults_propagate(
    error: RuntimeError | None,
    propagates: bool,
) -> None:
    policy = CpuPolicy("flash", eligible=error is not None)
    attn = Attention(query_dim=8, heads=2, dim_head=4)
    hidden = torch.randn(2, 9, 8)
    expected = attn(hidden)
    attn.set_processor(sdxl_attention._RocmAttnProcessor(policy))
    with RecordingSDPA(error) as recorder:
        if propagates:
            with pytest.raises(type(error)) as caught:
                attn(hidden)
            assert caught.value is error
        else:
            torch.testing.assert_close(attn(hidden), expected)
    assert len(recorder.calls) == int(error is not None)
    assert len(policy.calls) == 1 and not policy.active


@pytest.mark.parametrize("spec", [ANIMAGINE, REALVIS], ids=["animagine", "realvis"])
@pytest.mark.parametrize(
    ("backends", "unknown_processors"),
    [
        pytest.param(("flash",), False, id="fused"),
        pytest.param((), False, id="safe"),
        pytest.param(("flash",), True, id="unknown-processor"),
    ],
)
def test_shared_unet_restores_plain_mode_after_adapter_failure_and_retry(
    monkeypatch: pytest.MonkeyPatch,
    spec: SdxlModel,
    backends: tuple[str, ...],
    unknown_processors: bool,
) -> None:
    policy = CpuPolicy(*backends)
    accelerated = bool(backends) and not unknown_processors
    unet = diffusers.UNet2DConditionModel(
        sample_size=8,
        block_out_channels=(8,),
        layers_per_block=1,
        down_block_types=("CrossAttnDownBlock2D",),
        up_block_types=("CrossAttnUpBlock2D",),
        cross_attention_dim=6,
        attention_head_dim=2,
        norm_num_groups=1,
    ).half()
    vae = diffusers.AutoencoderKL(block_out_channels=(4,), norm_num_groups=1).half()
    pipe = diffusers.StableDiffusionXLPipeline(
        vae=vae,
        unet=unet,
        scheduler=diffusers.EulerAncestralDiscreteScheduler(),
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        add_watermarker=False,
    )
    monkeypatch.setattr("kitshot.render.gpu.prepare_environment", lambda: None)
    monkeypatch.setattr(rocm_attention, "current_policy", lambda: policy)
    monkeypatch.setattr("kitshot.render.gpu.windows_rocm", lambda: True)
    monkeypatch.setattr(
        diffusers.StableDiffusionXLPipeline, "from_pretrained", lambda *a, **kw: pipe
    )
    for model in (unet, vae):
        move = model.to

        def stay_cpu(*args: Any, _model: Any = model, _move: Any = move, **kwargs: Any) -> Any:
            return _model if args == ("cuda",) else _move(*args, **kwargs)

        monkeypatch.setattr(model, "to", stay_cpu)

    class UnknownProcessor(AttnProcessor2_0):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("unexpected processor executed")

    if unknown_processors:
        processors = dict(unet.attn_processors)
        processors[next(iter(processors))] = UnknownProcessor()
        unet.set_attn_processor(processors)
    original = dict(unet.attn_processors)
    vae_processors = dict(vae.attn_processors)
    renderer = SdxlRenderer(spec, int8_weights=False)
    seen = []
    decision = RocmSnapshot(flash="passed" if backends else "failed", eligible=backends)
    with observing(seen.append, decision):
        renderer.set_vae_tiling(False)
        with renderer._detail_tiling():
            assert renderer.vae_tiling
        renderer.set_vae_tiling(True)
    base_off, base_on = seen
    assert base_off.renderer == "SDXL" and base_off.slicing is (not accelerated)
    assert base_off.eligible == backends
    assert base_off.base_tiling is False and base_off.detail_tiling is True
    assert base_on.base_tiling is base_on.detail_tiling is True
    renderer.set_vae_tiling(False)
    unet.float()
    plain = dict(unet.attn_processors)
    assert renderer.pipe.unet is renderer.img2img.unet is unet
    assert vae.attn_processors == vae_processors
    assert all(
        isinstance(p, sdxl_attention._RocmAttnProcessor if accelerated else SlicedAttnProcessor)
        for p in plain.values()
    )

    ip_weights = {}
    for key_id in range(1, len(plain), 2):
        ip_weights[f"{key_id}.to_k_ip.weight"] = torch.randn(8, 6)
        ip_weights[f"{key_id}.to_v_ip.weight"] = torch.randn(8, 6)
    state = {"image_proj": {"proj.weight": torch.empty(0)}, "ip_adapter": ip_weights}
    monkeypatch.setattr(
        unet,
        "_convert_ip_adapter_image_proj_to_diffusers",
        lambda *a, **kw: IPAdapterPlusImageProjection(
            embed_dims=6,
            output_dims=6,
            hidden_dims=8,
            depth=1,
            dim_head=4,
            heads=2,
            num_queries=4,
        ),
    )
    loaded = []
    failure = RuntimeError("adapter interrupted after attaching projection")

    def load(*args: Any, **kwargs: Any) -> None:
        assert kwargs["local_files_only"]
        if not unknown_processors:
            assert unet.attn_processors == original
        assert all(type(p) is AttnProcessor2_0 for p in unet.attn_processors.values())
        unet._load_ip_adapter_weights([state], low_cpu_mem_usage=False)
        loaded.append(dict(unet.attn_processors))
        pipe.image_encoder = torch.nn.Identity()
        pipe.feature_extractor = SimpleNamespace()
        if len(loaded) == 1:
            if not unknown_processors:
                raise failure
            # A processor supplied by a future adapter loader must not bypass the guard.
            processors = dict(unet.attn_processors)
            cross = next(name for name in processors if name.endswith(".attn2.processor"))
            processors[cross] = UnknownProcessor()
            unet.set_attn_processor(processors)

    monkeypatch.setattr(pipe, "load_ip_adapter", load)
    sample, text, images = torch.randn(2, 4, 8, 8), torch.randn(2, 5, 6), torch.randn(2, 1, 5, 6)

    def predict(pipeline: Any, reference: bool = False) -> Any:
        added = {"image_embeds": [images]} if reference else None
        return pipeline.unet(sample, 10, text, added_cond_kwargs=added).sample

    with RecordingSDPA() as base_sdpa:
        without_reference = predict(renderer.pipe)
    assert bool(base_sdpa.calls) is accelerated
    expected_error = "Unsupported SDXL IP-Adapter" if unknown_processors else "adapter interrupted"
    with pytest.raises(RuntimeError, match=expected_error):
        renderer._load_adapter()
    assert renderer._adapter is None and not renderer._adapter_on
    assert renderer.img2img.unet.attn_processors == plain
    assert pipe.image_encoder is pipe.feature_extractor is unet.encoder_hid_proj is None

    renderer._load_adapter()
    pipe.set_ip_adapter_scale(0.22)
    reference = dict(renderer.img2img.unet.attn_processors)
    for name, processor in reference.items():
        if name not in plain:
            assert name.startswith("encoder_hid_proj.") and processor is loaded[-1][name]
        elif name.endswith(".attn2.processor"):
            assert isinstance(processor, sdxl_attention._RocmIPAdapterProcessor)
            assert processor.scale == [0.22]
            assert processor.to_k_ip is loaded[-1][name].to_k_ip
        else:
            assert processor is plain[name]
    with RecordingSDPA() as detail_sdpa:
        with_reference = predict(renderer.img2img, True)
    if not accelerated:
        assert not policy.calls
        # The only SDPA call outside the bounded denoising blocks is the one-layer projection.
        assert len(detail_sdpa.calls) == 1
    torch.testing.assert_close(with_reference, predict(renderer.pipe, True))
    assert not torch.allclose(with_reference, without_reference)
    renderer._switch_adapter(False)
    assert renderer.pipe.unet.attn_processors == plain
    torch.testing.assert_close(predict(renderer.img2img), without_reference)
    renderer._switch_adapter(True)
    assert renderer.pipe.unet.attn_processors == reference and len(loaded) == 2
