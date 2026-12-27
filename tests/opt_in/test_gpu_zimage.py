# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Z-Image-Turbo with NF4 transformer blocks and an INT8 text encoder, and the tagger. Opt-in:
KITSHOT_TEST_GPU=1 uv run --no-sync pytest tests/opt_in/test_gpu_zimage.py

Needs the GPU, Tongyi-MAI/Z-Image-Turbo (all of it) and the EVA02 tagger in the Hugging Face
cache, and FM27 closed. Draws one made-up man; the pictures stay in memory. Run with -s to see
the timings and memory.

The prompt is the one the worker gives Z-Image-Turbo for a man (core/style.py: the photo prompt
of his seeded sheet at his age, in his shoot's kit, without a negative, as it draws without
guidance), and the picture goes through the men's check (Phase 15k).
tests/opt_in/test_gpu_jobs.py runs whole jobs.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("KITSHOT_TEST_GPU") != "1", reason="set KITSHOT_TEST_GPU=1 to use the GPU"
    ),
]

SEED = 7_654_321


NATION = 38  # Nigeria: a West African look, as run `realistic`'s fixed prompt


def _case(age: int) -> tuple[Any, Any, Any]:
    """A made-up man at `age`: his sheet, what he wears and the prompt Z-Image-Turbo is given."""
    from kitshot.core.kit_values import Kit
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.core.shoot import shoot_for
    from kitshot.core.style import portrait_prompt, shoot_hair
    from kitshot.core.traits import sample_sheet

    sheet = sample_sheet("gpu-test-zimage", 1, 1)
    man = sample_man_sheet("gpu-test-zimage", 1, 1, nation=NATION)
    kit = Kit(shirt=("orange",), trim="black", shorts="black")
    shoot = shoot_for(kit, shoot_hair(sheet, man, age), sheet.base_seed, 1, age=age)
    prompt = portrait_prompt(
        "zimage_turbo",
        "man",
        sheet=sheet,
        man=man,
        wording="W07",
        age=age,
        wear=shoot.wear,
        pose=shoot.pose,
        backdrop=shoot.backdrop,
    )
    assert prompt is not None
    return man, shoot.wear, prompt


def _prompt(age: int) -> Any:
    return _case(age)[2]


def _men_check(tagger: Any, image: Any, age: int) -> Any:
    """The men's check (render/quality_checks.py) on one picture; prints what it saw."""
    from kitshot.render import quality_checks as qc

    man, wear, _ = _case(age)
    tags = tagger([image])[0]
    result = qc.check(tags, qc.man_expectation(man, age, wear), qc.head_top(image))
    print("  check:", result.to_json(tags) | {"tags": None}, _one_man(tags))
    return result


@pytest.fixture(scope="module")
def gpu() -> Iterator[tuple[Any, Any]]:
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    renderer = ZImageRenderer()
    tagger = Eva02Tagger()
    yield renderer, tagger
    print("memory:", renderer.memory())
    renderer.close()
    tagger.close()


def _difference(a: Any, b: Any) -> float:
    from PIL import ImageChops, ImageStat

    return max(ImageStat.Stat(ImageChops.difference(a.convert("RGB"), b.convert("RGB"))).mean)


def _one_man(tags: Any) -> dict[str, Any]:
    return {
        "rating": tags.rating,
        **{t: round(tags.p(t), 3) for t in ("1boy", "solo", "1girl", "realistic")},
    }


def test_render_and_detail(gpu: tuple[Any, Any]) -> None:
    import torch

    from kitshot.render.picture import crop_to_aspect
    from kitshot.render.renderer import HEIGHT, WIDTH
    from kitshot.render.zimage import MAX_TOKENS, ZIMAGE_REPO

    renderer, tagger = gpu
    assert renderer.model == ZIMAGE_REPO
    assert renderer.nf4_layers == 238
    assert renderer.pipe.transformer.dtype == renderer.pipe.vae.dtype == torch.bfloat16
    settings = renderer.settings()
    assert (settings["steps"], settings["cfg"]) == (9, 0.0)
    prompt = _prompt(27)
    assert prompt.positive.startswith("Professional studio headshot photograph of a 27-year-old")
    assert prompt.negative == ""  # it draws without guidance: no negative is given or stored
    assert 50 < renderer.prompt_tokens(prompt) < MAX_TOKENS

    image = renderer.render(prompt, SEED)
    assert image.size == (WIDTH, HEIGHT) == (896, 1152)
    result = _men_check(tagger, image, 27)
    assert result.rating == "general", result.failures
    assert not [f for f in result.failures if f.startswith("content")], result.failures
    # Seeded: the same seed draws the same picture (allowing for GPU rounding).
    assert _difference(renderer.render(prompt, SEED), image) < 2.0

    detailed = renderer.detail(image, prompt, SEED, size=(1344, 1728))
    assert detailed.size == (1344, 1728)
    assert crop_to_aspect(detailed).size == (1296, 1728)  # the 3:4 master
    assert _men_check(tagger, detailed, 27).rating == "general"
    assert renderer.detail_settings()["vae_tiling"] is True
    assert renderer.vae_tiling is False  # the detail pass's tiling does not stay on


def test_no_reference_and_no_overlong_prompt(gpu: tuple[Any, Any]) -> None:
    """No IP-Adapter for Z-Image: a reference is refused, never silently dropped. A prompt the
    loaded models cannot represent is refused too."""
    from PIL import Image

    from kitshot.core.prompt import Prompt
    from kitshot.render.renderer import Reference

    renderer, _ = gpu
    assert renderer.reference_adapter is False
    reference = Reference("gpu-test-zimage", Image.new("RGB", (64, 64)), 0.1)
    with pytest.raises(ValueError, match="no reference adapter"):
        renderer.render(_prompt(27), SEED, reference)
    with pytest.raises(ValueError, match="Z-Image-Turbo supports"):
        renderer.prepare([Prompt("football " * 2000, "")])
    assert renderer.encoder.text_encoder is None


def test_group_a_job_keeps_peak_vram_under_8_gib(gpu: tuple[Any, Any]) -> None:
    """A group A job as the worker runs it, with the encode trip for the next jobs: PyTorch's
    peak reserved memory stays under 8 GiB (user, 2026-11-11). Afterwards the tagger is back
    in system memory, the transformer on the card, and the text encoder is not kept at all
    (user, 2026-11-24)."""
    import torch

    renderer, tagger = gpu
    prompt = _prompt(19)  # new prompts: the encoder must load
    coming = [_prompt(age) for age in (23, 30, 34)]
    torch.cuda.reset_peak_memory_stats()
    assert renderer.prepare([prompt, *coming]) == 4  # the worker's trip for the next jobs
    candidates = [renderer.render(prompt, SEED + k) for k in range(3)]
    tagger(candidates)
    detailed = renderer.detail(candidates[0], prompt, SEED, size=(1344, 1728))
    tagger([detailed])
    reserved = torch.cuda.max_memory_reserved() / 2**30
    allocated = torch.cuda.max_memory_allocated() / 2**30
    print(f"Z-Image-Turbo group A job: peak reserved {reserved:.2f} GiB, allocated {allocated:.2f}")
    assert reserved < 8.0
    assert renderer.encoder.text_encoder is None
    assert next(tagger.model.parameters()).device.type == "cpu"
    assert renderer.pipe.transformer.device.type == "cuda"


def test_cached_prompts_draw_bit_for_bit_what_direct_encoding_draws(
    gpu: tuple[Any, Any],
) -> None:
    """Each row of a cached batch must match its single-prompt reference, and drawing
    with the cached portrait prompt must reproduce the reference pixels."""
    import torch
    from diffusers import ZImagePipeline

    from kitshot.core.prompt import Prompt
    from kitshot.render.quantise import quantise_linears
    from kitshot.render.renderer import HEIGHT, WIDTH
    from kitshot.render.zimage import GUIDANCE, MAX_TOKENS, STEPS, TEXT_SCOPE, ZIMAGE_REPO

    renderer, _ = gpu
    prompt = _prompt(31)
    prompts = [
        prompt,
        Prompt("Studio portrait of a footballer wearing a green kit.", ""),
        Prompt(
            prompt.positive + " Fully clothed in a football kit." * 100 + " Blue background.", ""
        ),
    ]
    assert renderer.prompt_tokens(prompts[-1]) > MAX_TOKENS
    assert renderer.prepare(prompts) == len(prompts)
    assert all(renderer.encoded(p) for p in prompts) and renderer.encoder.text_encoder is None
    transformer = renderer.pipe.transformer
    transformer.to("cpu")  # the two together would pass 8 GiB
    try:
        kept = ZImagePipeline.from_pretrained(
            ZIMAGE_REPO, transformer=None, vae=None, dtype=torch.bfloat16, local_files_only=True
        )
        quantise_linears(kept.text_encoder.eval(), TEXT_SCOPE, "cuda")
        kept.text_encoder.to("cuda")
        with torch.no_grad():
            expected = [
                kept._encode_prompt(
                    [p.positive],
                    device=torch.device("cuda"),
                    max_sequence_length=max(MAX_TOKENS, renderer.prompt_tokens(p)),
                )[0]
                for p in prompts
            ]
        del kept
        torch.cuda.empty_cache()
    finally:
        transformer.to("cuda")
    for p, ref in zip(prompts, expected, strict=True):
        (got,) = renderer._embeddings(p)
        assert got.device == ref.device and got.dtype == ref.dtype == torch.bfloat16
        assert torch.equal(got, ref)

    image = renderer.render(prompt, SEED)
    with torch.no_grad():
        direct = renderer.pipe(
            prompt_embeds=[expected[0]],
            width=WIDTH,
            height=HEIGHT,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            cfg_normalization=False,
            generator=torch.Generator("cuda").manual_seed(SEED),
        ).images[0]
    assert image.tobytes() == direct.tobytes()


def test_long_mixed_queue_and_detail(gpu: tuple[Any, Any]) -> None:
    """Real-tokenizer full-length conditioning, fixed seed suffix variants and memory."""
    import time

    import torch

    from kitshot.core.prompt import Prompt

    renderer, tagger = gpu
    short = _prompt(35)
    # Synthetic Korean descriptions of a fully clothed portrait. Keep the
    # visible change late enough that a 512-token truncation would lose it.
    description = "단정한 옷차림으로 정면을 바라보는 축구 감독의 자연스러운 모습. "
    prefix = short.positive
    while renderer.prompt_tokens(Prompt(prefix, "")) <= 544:
        prefix += " " + description
    prompts = [
        Prompt(prefix + suffix, "")
        for suffix in (
            " 배경은 짙은 파란색이다.",
            " 배경은 밝은 빨간색이다.",
        )
    ]
    lengths = [renderer.prompt_tokens(p) for p in prompts]
    assert all(512 < length <= 1504 for length in lengths)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    assert renderer.prepare([short, *prompts, prompts[0]]) == 3
    assert renderer.encoder.text_encoder is None
    embeddings = [renderer._texts.get(p.positive) for p in prompts]
    assert [embedding.shape[0] for embedding in embeddings] == lengths
    assert all(embedding.device.type == "cpu" for embedding in embeddings)
    assert not torch.equal(*embeddings)
    images = [renderer.render(prompt, SEED) for prompt in prompts]
    control = renderer.render(short, SEED)
    detailed = renderer.detail(images[0], prompts[0], SEED, size=(1344, 1728))
    for image in [*images, control, detailed]:
        result = _men_check(tagger, image, 35)
        assert result.rating == "general", result.failures
        assert not [f for f in result.failures if f.startswith("content")], result.failures
    assert _difference(*images) > 0
    print(
        "long queue:",
        torch.cuda.get_device_name(),
        lengths,
        renderer.memory(),
        "seconds",
        round(time.monotonic() - started, 2),
    )
    assert renderer.encoder.text_encoder is None
    assert renderer.pipe.transformer.device.type == "cuda"
    assert renderer.prepare([_prompt(36)]) == 1
    assert renderer.render(_prompt(36), SEED).size == control.size
    assert renderer.encoder.text_encoder is None
