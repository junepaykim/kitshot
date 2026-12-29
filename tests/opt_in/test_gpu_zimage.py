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

Separate Windows study (select only this node, with -s):
KITSHOT_TEST_GPU=1 KITSHOT_TEST_ZIMAGE_CAP=1 pytest -s \
    tests/opt_in/test_gpu_zimage.py::test_windows_5_gib_cap_and_paired_controls
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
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


def _case(age: int, unique_id: int = 1) -> tuple[Any, Any, Any]:
    """A made-up man at `age`: his sheet, what he wears and the prompt Z-Image-Turbo is given."""
    from kitshot.core.kit_values import Kit
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.core.shoot import shoot_for
    from kitshot.core.style import portrait_prompt, shoot_hair
    from kitshot.core.traits import sample_sheet

    sheet = sample_sheet("gpu-test-zimage", unique_id, 1)
    man = sample_man_sheet("gpu-test-zimage", unique_id, 1, nation=NATION)
    kit = Kit(shirt=("orange",), trim="black", shorts="black")
    shoot = shoot_for(
        kit,
        shoot_hair(sheet, man, age),
        sheet.base_seed,
        1,
        age=age,
        framing="face",
        model="zimage_turbo",
    )
    prompt = portrait_prompt(
        "zimage_turbo",
        "man",
        sheet=sheet,
        man=man,
        wording="W07",
        age=age,
        wear=shoot.wear,
        pose=shoot.pose,
        shot=shoot.shot,
        backdrop=shoot.backdrop,
    )
    assert prompt is not None
    return man, shoot.wear, prompt


def _prompt(age: int) -> Any:
    return _case(age)[2]


def _men_check(tagger: Any, image: Any, age: int, unique_id: int = 1) -> Any:
    """The men's check (render/quality_checks.py) on one picture; prints what it saw."""
    from kitshot.render import quality_checks as qc

    man, wear, _ = _case(age, unique_id)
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


@pytest.mark.skipif(
    not os.environ.get("KITSHOT_TEST_COMPACT_ZIMAGE"),
    reason="set KITSHOT_TEST_COMPACT_ZIMAGE to a validated local export",
)
def test_compact_export_parity() -> None:
    """Compare complete states and fixed-seed base/detail across sequential model loads."""
    import hashlib
    import time
    from pathlib import Path

    import torch

    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    def digest(model):
        return {
            name: hashlib.sha256(
                tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            ).hexdigest()
            for name, tensor in model.state_dict().items()
        }

    directory = Path(os.environ["KITSHOT_TEST_COMPACT_ZIMAGE"])
    tagger = Eva02Tagger()
    results = []
    try:
        for components in (
            {},
            {name: directory / name for name in ("transformer", "text_encoder")},
        ):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            r = ZImageRenderer(compact_components=components, cache_root=None)
            print("load seconds:", time.perf_counter() - start)
            try:
                state = digest(r.pipe.transformer)
                encoder_states = []
                for age in (24, 31):
                    start = time.perf_counter()
                    with r._encoder_on_gpu():
                        encoder_states.append(digest(r.encoder.text_encoder))
                    assert r.encoder.text_encoder is None
                    assert r.prepare([_prompt(age)]) == 1
                    print("encoder reload and prepare seconds:", time.perf_counter() - start)
                prompt = _prompt(24)
                start = time.perf_counter()
                plain = r.render(prompt, SEED)
                print("first picture seconds:", time.perf_counter() - start)
                detailed = r.detail(plain, prompt, SEED, size=(1344, 1728))
                images = (plain, detailed)
                checks = [_men_check(tagger, image, 24) for image in images]
                results.append(
                    (
                        state,
                        encoder_states,
                        tuple(hashlib.sha256(image.tobytes()).hexdigest() for image in images),
                        checks,
                    )
                )
                print("memory:", r.memory())
            finally:
                r.close()
        assert results[0] == results[1]
    finally:
        tagger.close()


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
    assert prompt.positive.startswith(
        "An editorial club media-day headshot photograph of a 27-year-old"
    )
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


def _published_fidelity(image: Any, reference: Any) -> tuple[float, float]:
    """RGB PSNR and luma SSIM (11-pixel Gaussian, sigma 1.5) at published size."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    x = np.asarray(image.convert("RGB"), dtype=np.float32)
    y = np.asarray(reference.convert("RGB"), dtype=np.float32)
    mse = float(((x - y) ** 2).mean())
    psnr = 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    u = torch.from_numpy(x @ weights)[None, None]
    v = torch.from_numpy(y @ weights)[None, None]
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5**2))
    g /= g.sum()

    def blur(t: Any) -> Any:
        return F.conv2d(F.conv2d(t, g.view(1, 1, 1, 11)), g.view(1, 1, 11, 1))

    mu, mv = blur(u), blur(v)
    su, sv = blur(u * u) - mu**2, blur(v * v) - mv**2
    suv = blur(u * v) - mu * mv
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu * mv + c1) * (2 * suv + c2)) / ((mu**2 + mv**2 + c1) * (su + sv + c2))
    return float(psnr), float(ssim.mean())


@pytest.mark.skipif(
    os.environ.get("KITSHOT_TEST_ZIMAGE_BENCHMARK") != "1",
    reason="set KITSHOT_TEST_ZIMAGE_BENCHMARK=1 for paired detail-size measurements",
)
def test_paired_detail_size_benchmark(gpu: tuple[Any, Any], tmp_path: Path) -> None:
    """Run with -s and both GPU opt-ins on Windows CUDA with cached weights.

    Compare each detail size from the same base/seed at both published shapes.
    Export synthetic PNGs to pytest's temporary directory for visual inspection.
    """
    import torch
    from PIL import Image

    from kitshot.core.settings_values import ASPECTS, RENDER_SIZES, detail_size
    from kitshot.render.picture import crop_to_aspect, published_size

    renderer, tagger = gpu
    renderer.set_execution_mode("reduced")
    total = torch.cuda.get_device_properties(0).total_memory
    previous_fraction = torch.cuda.get_per_process_memory_fraction(0)
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(min(1.0, 5 * 2**30 / total), 0)

    def timed(draw: Any) -> tuple[Any, dict[str, float]]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        image = draw()
        torch.cuda.synchronize()
        return image, {
            "seconds": time.perf_counter() - start,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }

    try:
        assert renderer.pipe.vae.tile_sample_min_size == 512
        cases = [
            (identity, age, _case(age, identity)[2])
            for identity, age in enumerate((22, 27, 34), start=1)
        ]
        renderer.prepare([prompt for _, _, prompt in cases])
        for identity, age, prompt in cases:
            seed = SEED + identity
            for aspect, ratio in ASPECTS.items():
                base, base_metrics = timed(
                    partial(renderer.render, prompt, seed, size=RENDER_SIZES[aspect])
                )
                variants = {"off": base}
                measurements = {"off": {"seconds": 0.0}}
                for choice in ("smaller", "x1.5"):
                    size = detail_size(choice, aspect)
                    assert size is not None
                    variants[choice], measurements[choice] = timed(
                        partial(renderer.detail, base, prompt, seed, size=size)
                    )
                published = {
                    choice: crop_to_aspect(image, ratio).resize(
                        published_size(1024, ratio), Image.Resampling.LANCZOS
                    )
                    for choice, image in variants.items()
                }
                for choice, image in published.items():
                    result = _men_check(tagger, image, age, identity)
                    psnr, ssim = _published_fidelity(image, published["x1.5"])
                    image.save(tmp_path / f"{identity}-{aspect.replace(':', 'x')}-{choice}.png")
                    print(
                        {
                            "identity": identity,
                            "aspect": aspect,
                            "detail": choice,
                            "base": base_metrics,
                            "detail_metrics": measurements[choice],
                            "qc_passed": result.passed,
                            "psnr_db": psnr,
                            "ssim": ssim,
                        }
                    )
        print("Visual comparison PNGs:", tmp_path)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous_fraction, 0)
        renderer.set_execution_mode("normal")


def _windows_ram_gib() -> dict[str, float]:
    """Current and process-lifetime peak working set, plus private committed bytes."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *[
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                    "PrivateUsage",
                )
            ],
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "working_set": round(counters.WorkingSetSize / 2**30, 3),
        "process_peak_working_set": round(counters.PeakWorkingSetSize / 2**30, 3),
        "private_commit": round(counters.PrivateUsage / 2**30, 3),
    }


def _image_metrics(a: Any, b: Any) -> tuple[float, float]:
    """RGB PSNR and mean local SSIM (uniform 11x11 valid windows, range 0–1)."""
    import math

    import numpy as np
    import torch
    from torch.nn.functional import avg_pool2d

    assert a.size == b.size
    x, y = [
        torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255
        for im in (a, b)
    ]
    mse = (x - y).square().mean().item()

    def mean(tensor: Any) -> Any:
        return avg_pool2d(tensor, kernel_size=11, stride=1)

    mx, my = mean(x), mean(y)
    vx, vy = (
        (mean(x.square()) - mx.square()).clamp_min(0),
        (mean(y.square()) - my.square()).clamp_min(0),
    )
    covariance = mean(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mx * my + c1) * (2 * covariance + c2)) / (
        (mx.square() + my.square() + c1) * (vx + vy + c2)
    )
    return (math.inf if mse == 0 else -10 * math.log10(mse), ssim.mean().item())


@pytest.mark.windows_only
@pytest.mark.skipif(os.name != "nt", reason="native Windows CUDA replay")
@pytest.mark.skipif(
    os.environ.get("KITSHOT_TEST_ZIMAGE_CAP") != "1",
    reason="set KITSHOT_TEST_ZIMAGE_CAP=1 and select this test alone for the allocator replay",
)
def test_windows_5_gib_cap_and_paired_controls() -> None:
    """Run alone with KITSHOT_TEST_GPU=1 and KITSHOT_TEST_ZIMAGE_CAP=1, using cached weights.

    The ceiling applies to PyTorch's allocator, and the measurements are a simulated budget.
    Uncapped controls reuse the same renderer, CPU-cached embeddings, seeds and detail input.
    Use a card with enough physical memory for the untiled 1536-square control.
    """
    import time

    from kitshot.render.gpu import prepare_environment

    prepare_environment()
    import torch

    from kitshot.platform.procs import run_quiet
    from kitshot.render import quality_checks as qc
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    assert torch.cuda.is_available() and torch.version.cuda is not None
    device = torch.cuda.current_device()
    assert torch.cuda.memory_allocated(device) == 0, "select the cap replay alone"
    properties = torch.cuda.get_device_properties(device)
    print("CUDA device:", properties.name, properties.total_memory / 2**30, torch.version.cuda)
    driver = run_quiet(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        timeout=10,
        capture_output=True,
        text=True,
        check=True,
    )
    print("GPU/driver:", driver.stdout.strip())
    cap = 5 * 2**30
    assert properties.total_memory >= cap
    previous_fraction = torch.cuda.get_per_process_memory_fraction(device)
    peaks = {}
    capped = True
    renderer = tagger = None

    def measure(label: str, operation: Any) -> Any:
        torch.cuda.synchronize(device)
        # Keep allocator retention across the capped job; start each uncapped
        # control phase with an empty free cache for comparable reserved peaks.
        if not capped:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print(f"Starting {label}", flush=True)
        started = time.perf_counter()
        result = operation()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        reserved = torch.cuda.max_memory_reserved(device)
        allocated = torch.cuda.max_memory_allocated(device)
        peaks[label] = (reserved, allocated)
        print(
            label,
            f"{elapsed:.2f}s, reserved={reserved / 2**30:.3f} GiB, "
            f"allocated={allocated / 2**30:.3f} GiB",
            "RAM GiB:",
            _windows_ram_gib(),
        )
        if capped:
            assert allocated <= cap and reserved <= cap, label
        return result

    age = 27
    man, wear, prompt = _case(age)
    prompts = [prompt, *[_prompt(other) for other in (23, 30, 34)]]
    expectation = qc.man_expectation(man, age, wear, photo=True)
    base_sizes = ((1024, 1024), (896, 1152))
    detail_size = (1536, 1536)
    seeds = (SEED, SEED + 1)

    def check_images(label: str, images: list[Any]) -> list[Any]:
        tags = measure(label, lambda: tagger(images))
        assert tagger.device == "cuda", "EVA02 fell back to CPU during the CUDA replay"
        assert next(tagger.model.parameters()).device.type == "cpu"
        results = [
            qc.check(tag, expectation, qc.head_top(image))
            for tag, image in zip(tags, images, strict=True)
        ]
        for result, tag in zip(results, tags, strict=True):
            print(label, result.to_json(tag))
        return results

    def draw(label: str) -> tuple[dict[Any, Any], dict[Any, Any]]:
        images, checks = {}, {}
        for size in base_sizes:
            batch = [
                measure(
                    f"{label}/{size}/{seed}",
                    lambda seed=seed, size=size: renderer.render(prompt, seed, size=size),
                )
                for seed in seeds
            ]
            assert all(image.size == size for image in batch)
            batch_checks = check_images(f"{label}/{size}/QC", batch)
            for seed, image, result in zip(seeds, batch, batch_checks, strict=True):
                images[size, seed] = image
                checks[size, seed] = result
        return images, checks

    try:
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(cap / properties.total_memory, device)
        renderer = measure("cap/cold renderer load", ZImageRenderer)
        tagger = measure("cap/cold tagger load", Eva02Tagger)
        measure("cap/select reduced", lambda: renderer.set_execution_mode("reduced"))
        vae = renderer.pipe.vae
        assert renderer.img2img.vae is vae
        assert renderer.pipe.transformer is renderer.img2img.transformer
        assert vae.use_tiling and vae.use_slicing
        assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)
        assert measure("cap/four prompt encode", lambda: renderer.prepare(prompts)) == 4
        assert renderer.encoder.text_encoder is None
        embeddings = [renderer._texts.get(p.positive).clone() for p in prompts]
        assert all(renderer.encoded(p) for p in prompts)
        assert renderer.prepare(prompts) == 0
        reduced_images, reduced_checks = draw("cap/reduced512")
        square_keys = [(base_sizes[0], seed) for seed in seeds]
        chosen = max(
            square_keys,
            key=lambda key: (reduced_checks[key].passed, reduced_checks[key].score),
        )
        source = reduced_images[chosen]
        detail_seed = chosen[1]
        reduced_detail = measure(
            "cap/reduced512/detail",
            lambda: renderer.detail(source, prompt, detail_seed, size=detail_size),
        )
        assert reduced_detail.size == detail_size
        reduced_detail_check = check_images("cap/reduced512/detail/QC", [reduced_detail])[0]
        print(
            "cap maximum reserved/allocated GiB:",
            [max(pair[i] for pair in peaks.values()) / 2**30 for i in (0, 1)],
        )

        torch.cuda.set_per_process_memory_fraction(1.0, device)
        capped = False
        divergences = []
        reduced_images[detail_size, detail_seed] = reduced_detail
        reduced_checks[detail_size, detail_seed] = reduced_detail_check

        for control in ("normal512", "reduced512", "reduced1024", "normal_untiled"):
            renderer.set_execution_mode("normal")
            renderer.set_vae_tiling(False)
            renderer.detail_vae_tiling = control != "normal_untiled"
            if control == "normal512":
                renderer.set_vae_tiling(True)
            elif control in ("reduced512", "reduced1024"):
                renderer.set_execution_mode("reduced")
                if control == "reduced1024":
                    # Historical threshold, expressly for the paired memory study.
                    vae.tile_sample_min_size = 1024
                    vae.tile_latent_min_size = 128
            expected_threshold = (
                (512, 64) if control in ("normal512", "reduced512") else (1024, 128)
            )
            assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == expected_threshold
            assert vae.use_tiling == (control != "normal_untiled")
            images, checks = draw(control)
            detail = measure(
                f"{control}/detail",
                lambda: renderer.detail(source, prompt, detail_seed, size=detail_size),
            )
            assert detail.size == detail_size
            images[detail_size, detail_seed] = detail
            checks[detail_size, detail_seed] = check_images(f"{control}/detail/QC", [detail])[0]
            for key, image in images.items():
                ref = reduced_images[key]
                equal = ref.tobytes() == image.tobytes()
                psnr, ssim = _image_metrics(ref, image)
                expected, actual = reduced_checks[key], checks[key]
                qc_equal = (expected.passed, expected.rating, expected.failures) == (
                    actual.passed,
                    actual.rating,
                    actual.failures,
                )
                print(
                    control,
                    key,
                    f"bytes={equal} PSNR={psnr:.4f} SSIM={ssim:.6f}",
                    f"QC parity={qc_equal} scores={expected.score:.6f}/{actual.score:.6f}",
                )
                if control in ("normal512", "reduced512") and not equal:
                    divergences.append((control, key, "pixels"))
                if control != "reduced1024" and not qc_equal:
                    divergences.append((control, key, "QC"))
            for p, embedding in zip(prompts, embeddings, strict=True):
                assert torch.equal(renderer._texts.get(p.positive), embedding)
            assert renderer.encoder.text_encoder is None

        for stage in [*[f"{base_sizes[0]}/{seed}" for seed in seeds], "detail"]:
            small, large = peaks[f"reduced512/{stage}"], peaks[f"reduced1024/{stage}"]
            print(
                f"square {stage} 512/1024 peak bytes (reserved, allocated):",
                small,
                large,
                "lower reserved/allocated:",
                (small[0] < large[0], small[1] < large[1]),
            )
        assert all(any(reduced_checks[size, seed].passed for seed in seeds) for size in base_sizes)
        assert reduced_detail_check.passed, reduced_detail_check.failures
        assert not divergences, divergences
    finally:
        try:
            if renderer is not None:
                renderer.close()
            if tagger is not None:
                tagger.close()
        finally:
            torch.cuda.set_per_process_memory_fraction(previous_fraction, device)
