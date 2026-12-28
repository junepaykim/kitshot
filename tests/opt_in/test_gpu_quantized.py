"""Combined local export parity and timings, using synthetic portraits only.

Run with -s, KITSHOT_TEST_GPU=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
KITSHOT_TEST_COMPACT_ZIMAGE and KITSHOT_TEST_COMPACT_ANIMAGINE pointing to the
validated local export roots. Requires the pinned upstream snapshots, RealVisXL,
IP-Adapter and the tagger in the local Hub cache. Keep FM27 closed.

Cold means the first renderer construction in this run, not an OS disk-cache flush.
Warm means a second construction after switching away. RAM is sampled process RSS
(including mapped weights); VRAM is PyTorch's peak allocated/reserved memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("KITSHOT_TEST_GPU") != "1"
        or any(
            not os.environ.get(key)
            for key in ("KITSHOT_TEST_COMPACT_ZIMAGE", "KITSHOT_TEST_COMPACT_ANIMAGINE")
        ),
        reason="requires GPU opt-in and both validated local compact exports",
    ),
]


def _timed[T, **P](label: str, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation(*args, **kwargs)
    torch.cuda.synchronize()
    print(f"{label}: {time.perf_counter() - start:.3f} s")
    return result


@contextmanager
def _memory(label: str) -> Iterator[None]:
    import psutil
    import torch

    process = psutil.Process()
    peak = process.memory_info().rss
    stop = Event()

    def sample() -> None:
        nonlocal peak
        while not stop.wait(0.05):
            peak = max(peak, process.memory_info().rss)

    torch.cuda.reset_peak_memory_stats()
    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield
    finally:
        stop.set()
        sampler.join()
        peak = max(peak, process.memory_info().rss)
        print(
            f"{label}: sampled peak RSS {peak} bytes, "
            f"peak CUDA allocated {torch.cuda.max_memory_allocated()} bytes, "
            f"reserved {torch.cuda.max_memory_reserved()} bytes"
        )


def _state(model: Any) -> dict[str, tuple[str, tuple[int, ...], str]]:
    import torch

    return {
        name: (
            str(tensor.dtype),
            tuple(tensor.shape),
            hashlib.sha256(
                tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            ).hexdigest(),
        )
        for name, tensor in model.state_dict().items()
    }


def _portrait_case(model: str, age: int) -> tuple[Any, Any]:
    from kitshot.core.kit_values import Kit
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.core.prompt import build_prompt
    from kitshot.core.shoot import shoot_for
    from kitshot.core.style import portrait_prompt, shoot_hair
    from kitshot.core.traits import sample_sheet
    from kitshot.render import quality_checks as qc

    sheet = sample_sheet("gpu-quantized", 1, 1)
    kit = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
    if model == "animagine":
        return build_prompt(sheet, "W07", kit, "crossed"), qc.expectation(sheet, kit)
    man = sample_man_sheet("gpu-quantized", 1, 1, nation=38)
    shoot = shoot_for(kit, shoot_hair(sheet, man, age), sheet.base_seed, 1, age=age)
    prompt = portrait_prompt(
        model,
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
    return prompt, qc.man_expectation(man, age, shoot.wear)


def _pictures(tagger: Any, images: tuple[Any, ...], expectation: Any) -> list[tuple[Any, ...]]:
    from kitshot.render import quality_checks as qc

    result = []
    for image in images:
        tags = tagger([image])[0]
        check = qc.check(tags, expectation, qc.head_top(image))
        result.append(
            (
                image.mode,
                image.size,
                hashlib.sha256(image.tobytes()).hexdigest(),
                check.to_json(tags),
            )
        )
    return result


def _payloads(model: str, components: dict[str, Path]) -> None:
    from kitshot.setup.model_catalog import COMPACT_SOURCE_REVISIONS, files_for
    from kitshot.setup.models import HubCache, hub_cache_root

    cache = HubCache(hub_cache_root())
    legacy = auxiliary = compact = 0
    for item in files_for(model):
        snapshot = cache.snapshot(item.repo)
        assert snapshot is not None
        if item == files_for(model)[0]:
            assert snapshot.name == COMPACT_SOURCE_REVISIONS[model]
        size = (snapshot / item.filename).stat().st_size
        legacy += size
        if item.repo != files_for(model)[0].repo or item.filename.split("/")[0] not in components:
            auxiliary += size
    for name, directory in components.items():
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for filename in ("config.json", "manifest.json", "weights.safetensors"):
            path = directory / filename
            compact += path.stat().st_size
            if filename == "weights.safetensors":
                start = time.perf_counter()
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                print(
                    f"{model}/{name} checksum: {time.perf_counter() - start:.3f} s, "
                    f"{path.stat().st_size} bytes, SHA-256 {digest}"
                )
                assert digest == manifest["file"]["sha256"]
                assert path.stat().st_size == manifest["file"]["bytes"]
    print(
        f"{model} legacy payload {legacy} bytes, compact components {compact} bytes, "
        f"auxiliary {auxiliary} bytes, compact total {compact + auxiliary} bytes"
    )


def test_combined_export_parity_and_model_switch(conn: Any, settings: Any) -> None:
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    from kitshot.render.gpu import prepare_environment

    prepare_environment()
    import torch

    from kitshot.core.job_records import Career
    from kitshot.pipeline.worker import Worker
    from kitshot.render.picture import crop_to_aspect, face_box
    from kitshot.render.renderer import REALVIS, AnimagineRenderer, Reference, SdxlRenderer
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    zimage = Path(os.environ["KITSHOT_TEST_COMPACT_ZIMAGE"])
    animagine = Path(os.environ["KITSHOT_TEST_COMPACT_ANIMAGINE"])
    exports = {
        "zimage_turbo": {name: zimage / name for name in ("transformer", "text_encoder")},
        "animagine": {"unet": animagine / "unet"},
    }
    compact = False

    def build(model: str) -> Any:
        components = exports[model] if compact and model in exports else {}
        if model == "zimage_turbo":
            return ZImageRenderer(compact_components=components)
        if model == "animagine":
            return AnimagineRenderer(compact_components=components)
        assert model == "realvis"
        return SdxlRenderer(REALVIS)

    print(
        f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}"
    )
    print(
        {name: version(name) for name in ("diffusers", "transformers", "safetensors", "accelerate")}
    )
    settings = replace(settings, render=replace(settings.render, tagger_keep_on_gpu=False))
    worker = Worker(
        conn,
        settings,
        {},
        Career(1, "synthetic", "Synthetic"),
        renderer_factory=build,
        tagger_factory=Eva02Tagger,
        fm_check=lambda: False,
    )
    seed = 7_654_321
    results: dict[str, Any] = {}
    reference = None
    realvis_prompt, realvis_expectation = _portrait_case("realvis", 24)

    def realvis_result() -> list[tuple[Any, ...]]:
        renderer = worker.renderer_for("realvis")
        return _pictures(
            worker.tagger, (renderer.render(realvis_prompt, seed),), realvis_expectation
        )

    try:
        baseline = realvis_result()
        for compact in (False, True):
            for model in exports:
                label = f"{model} {'compact' if compact else 'legacy'}"
                prompt, expectation = _portrait_case(model, 24)
                with _memory(label):
                    renderer = _timed(f"{label} cold load/switch", worker.renderer_for, model)
                    first = _timed(f"{label} first picture", renderer.render, prompt, seed)
                    denoiser = (
                        renderer.pipe.transformer if model == "zimage_turbo" else renderer.pipe.unet
                    )
                    state = _timed(f"{label} denoiser digest", _state, denoiser)
                    del denoiser
                    encoder_states = []
                    embeddings = []
                    if model == "zimage_turbo":
                        for age in (31, 34):
                            with renderer._encoder_on_gpu():
                                encoder_states.append(
                                    _timed(
                                        f"{label} encoder digest",
                                        _state,
                                        renderer.encoder.text_encoder,
                                    )
                                )
                            assert renderer.encoder.text_encoder is None
                            other, _ = _portrait_case(model, age)
                            assert (
                                _timed(
                                    f"{label} encoding trip {age}",
                                    renderer.prepare,
                                    [other],
                                )
                                == 1
                            )
                            assert renderer.encoder.text_encoder is None
                            (encoded,) = renderer._embeddings(other)
                            embeddings.append(
                                (
                                    tuple(encoded.shape),
                                    str(encoded.dtype),
                                    hashlib.sha256(
                                        encoded.detach()
                                        .cpu()
                                        .contiguous()
                                        .reshape(-1)
                                        .view(torch.uint8)
                                        .numpy()
                                    ).hexdigest(),
                                )
                            )
                            del encoded
                        assert renderer.nf4_layers == 238 and renderer.int8_text_layers == 252
                        images = (first, renderer.detail(first, prompt, seed, size=(1344, 1728)))
                    else:
                        assert renderer.int8_layers == 700
                        if reference is None:
                            existing = crop_to_aspect(renderer.render(prompt, seed + 1))
                            reference = Reference(
                                "synthetic", existing.crop(face_box(existing)), 0.1
                            )
                        redraw = renderer.render(prompt, seed, reference)
                        detail = renderer.detail(redraw, prompt, seed, reference, size=(1344, 1728))
                        again = renderer.render(prompt, seed)
                        assert first.tobytes() == again.tobytes()
                        assert first.tobytes() != redraw.tobytes()
                        images = (first, redraw, detail, again)
                    result = (
                        state,
                        encoder_states,
                        embeddings,
                        _pictures(worker.tagger, images, expectation),
                    )
                    if compact:
                        assert result == results[model]
                    else:
                        results[model] = result
                del renderer
                assert realvis_result() == baseline
                with _memory(f"{label} warm load"):
                    _timed(f"{label} warm load/switch", worker.renderer_for, model)
                assert realvis_result() == baseline
        for model, components in exports.items():
            _payloads(model, components)
    finally:
        worker.unload()
