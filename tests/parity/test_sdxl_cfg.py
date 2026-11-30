"""Exercise the two installed Diffusers SDXL loops on CPU, including IP-Adapter input.

The local models are tiny and untrained. The UNet records its conditioning batches
and returns synthetic noise. The schedulers, SDXL callbacks and projection calls are real.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from kitshot.core.prompt import Prompt
from kitshot.render.renderer import ANIMAGINE, REALVIS, Reference, SdxlModel, SdxlRenderer

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")


@pytest.fixture
def renderer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[SdxlRenderer, list[int]]]:
    from diffusers.models.embeddings import MultiIPAdapterImageProjection

    spec: SdxlModel = request.param
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(72)
            unet = diffusers.UNet2DConditionModel(
                sample_size=8,
                block_out_channels=(4,),
                down_block_types=("DownBlock2D",),
                up_block_types=("UpBlock2D",),
                mid_block_type=None,
                norm_num_groups=1,
                attention_head_dim=1,
                addition_embed_type="text_time",
                addition_time_embed_dim=1,
                projection_class_embeddings_input_dim=8,
            )
            vae = diffusers.AutoencoderKL(
                block_out_channels=(4,),
                norm_num_groups=1,
                mid_block_add_attention=False,
            )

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
        # Keep the pipeline on CPU during the renderer's normal construction.
        with monkeypatch.context() as init:
            init.setattr("kitshot.render.gpu.prepare_environment", lambda: None)
            for model in (vae, unet):
                model.half()
                init.setattr(model, "to", lambda device, m=model: m)
            init.setattr(
                diffusers.StableDiffusionXLPipeline, "from_pretrained", lambda *a, **kw: pipe
            )
            r = SdxlRenderer(spec, int8_weights=False, fp16_accumulation=False)
        vae.float()
        unet.float()
        r._torch = SimpleNamespace(
            no_grad=torch.no_grad, Generator=lambda device: torch.Generator("cpu")
        )
        pooled = torch.ones(1, 2)
        monkeypatch.setattr(
            r, "_embeddings", lambda p: (pooled[:, None], pooled, -pooled[:, None], -pooled, 1)
        )

        # The cached plus-face input has a negative and positive row, one image, and a sequence
        # of feature vectors. The identity projection lets the UNet check the actual rows.
        projection = MultiIPAdapterImageProjection([torch.nn.Identity()])
        r._plain_processors = dict(unet.attn_processors)
        r._adapter = (dict(unet.attn_processors), projection)
        r._reference_embeds = {"face": [torch.tensor([-1.0, 1.0]).reshape(2, 1, 1, 1)]}
        batches: list[int] = []

        def predict(
            sample: Any, t: Any, encoder_hidden_states: Any, added_cond_kwargs: dict, **kwargs: Any
        ) -> tuple[Any]:
            size = sample.shape[0]
            batches.append(size)
            expected = [-1, 1] if size == 2 else [1]
            assert encoder_hidden_states[:, 0, 0].tolist() == expected
            assert added_cond_kwargs["text_embeds"][:, 0].tolist() == expected
            assert added_cond_kwargs["time_ids"].shape[0] == size
            assert ("image_embeds" in added_cond_kwargs) == r._adapter_on
            if "image_embeds" in added_cond_kwargs:
                _, images = unet.process_encoder_hidden_states(
                    encoder_hidden_states, added_cond_kwargs
                )
                assert images[0].flatten().tolist() == expected
            return (sample * 0.01 + encoder_hidden_states[:, 0, 0, None, None, None] * 0.02,)

        monkeypatch.setattr(unet, "forward", predict)
        yield r, batches
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize(
    "renderer", [ANIMAGINE, REALVIS], indirect=True, ids=["animagine", "realvis"]
)
def test_render_and_detail_use_matching_cfg_batches_and_reproduce_the_seed(
    renderer: tuple[SdxlRenderer, list[int]],
) -> None:
    r, batches = renderer
    prompt = Prompt("portrait", "negative")
    ref = Reference("face", Image.new("RGB", (64, 64)), 0.1)
    guided = {28: (21, 7), 30: (23, 8)}
    render_guided, detail_guided = guided[r.spec.steps]

    def draw(reference: Reference | None, skip: bool, seed: int = 12345) -> tuple[bytes, bytes]:
        assert r.settings()["sdxl_late_cfg_skip"] is skip
        batches.clear()
        img = r.render(prompt, seed, reference, size=(64, 64))
        assert r._adapter_on == (reference is not None)
        assert batches == ([2] * render_guided + [1] * 7 if skip else [2] * r.spec.steps)
        batches.clear()
        detail = r.detail(img, prompt, seed, reference, size=(64, 64))
        assert batches == ([2] * detail_guided + [1] * 2 if skip else [2] * (detail_guided + 2))
        return img.tobytes(), detail.tobytes()

    with_ref = draw(ref, True)
    assert draw(ref, True) == with_ref
    assert draw(ref, True, 54321) != with_ref
    r.set_sdxl_late_cfg_skip(False)
    draw(ref, False)
    r.set_sdxl_late_cfg_skip(True)
    draw(None, True)
    assert r._reference_embeds["face"][0].flatten().tolist() == [-1, 1]


@pytest.mark.parametrize("renderer", [ANIMAGINE], indirect=True)
def test_error_in_the_tail_restores_guidance_and_reference_projection(
    renderer: tuple[SdxlRenderer, list[int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = renderer
    prompt = Prompt("portrait", "negative")
    ref = Reference("face", Image.new("RGB", (64, 64)), 0.1)
    predict = r.pipe.unet.forward

    def interrupt(sample: Any, *args: Any, **kwargs: Any) -> Any:
        if sample.shape[0] == 1:
            raise RuntimeError("tail interrupted")
        return predict(sample, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(r.pipe.unet, "forward", interrupt)
        with pytest.raises(RuntimeError, match="tail interrupted"):
            r.render(prompt, 1, ref, size=(64, 64))
    assert r.pipe.guidance_scale == r.spec.cfg
    # The shared UNet must receive both halves again on the next call.
    r.detail(ref.image, prompt, 1, ref, size=(64, 64))
