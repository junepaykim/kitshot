# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Phase 15's exit test on the GPU: for every model and gender, a group A job as the worker runs
it passes the check, peaks under 8.0 GiB reserved, records the model, prompt, seed and settings,
and publishes. Opt-in: KITSHOT_TEST_GPU=1 uv run --no-sync pytest tests/opt_in/test_gpu_jobs.py

Needs the GPU, every model's files and the EVA02 tagger in the Hugging Face cache (with
h94/IP-Adapter for the SDXL models' re-draws), and FM27 closed. The real worker, prompts, checks
and publishing draw one made-up player of my club per model and gender, in a temporary data
folder and FM27 user folder: a first picture, then "new picture", which takes the first as a
reference on a model that takes one. One model is loaded at a time. Run with -s to see each
job's log and memory.

Separate Z-Image worker runs (cached Z-Image and EVA02 only, no FM access):
    KITSHOT_TEST_GPU=1 KITSHOT_TEST_ZIMAGE_WORKER=1 pytest -s \
        tests/opt_in/test_gpu_jobs.py::test_zimage_real_worker_smoke
    KITSHOT_TEST_GPU=1 KITSHOT_TEST_ZIMAGE_AC6=1 pytest -s \
        tests/opt_in/test_gpu_jobs.py::test_zimage_worker_ac6_short
    KITSHOT_TEST_GPU=1 KITSHOT_TEST_ZIMAGE_PRESSURE=1 pytest -s \
        tests/opt_in/test_gpu_jobs.py::test_zimage_worker_pressure_and_long_queue
The pressure runs need a 12+ GB native-BF16 NVIDIA card with at least 8 GiB initially free.
The short AC6 run targets the 16 GB tier.
The Windows CUDA driver allocations are synthetic pressure on that card, not a
physical 8/10 GB card qualification. Record Windows shared memory and RAM separately during the run.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("KITSHOT_TEST_GPU") != "1", reason="set KITSHOT_TEST_GPU=1 to use the GPU"
    ),
]

MODELS = ("animagine", "realvis", "zimage_turbo")
GENDERS = ("woman", "man")
UID = 1001  # a player of my club: group A
MASTER_SIZE = {True: (1296, 1728), False: (864, 1152)}
"""The 3:4 master: group A's detail pass at 1344x1728, or the 896x1152 candidate if the
detail pass failed the check."""


@pytest.fixture(scope="module")
def tagger() -> Iterator[Any]:
    from kitshot.render.tagger import Eva02Tagger

    tagger = Eva02Tagger()
    yield tagger
    tagger.close()


@pytest.fixture(scope="module", params=MODELS)
def loaded(request: pytest.FixtureRequest) -> Iterator[tuple[str, Any]]:
    """One model at a time, as the worker builds it from `style.model`; closed before the
    next is loaded, so each job's peak is its own model's."""
    from kitshot.platform.memory import release_free_memory
    from kitshot.runtime.dependencies import default_renderer

    renderer = default_renderer(request.param)
    yield request.param, renderer
    print(f"\n{request.param} memory:", renderer.memory())
    renderer.close()
    release_free_memory()


def _env(conn: sqlite3.Connection, settings: Any, tmp_path: Path, model: str, gender: str) -> Any:
    from factories import player, snapshot

    from kitshot.core.settings_values import PictureSettings, StyleSettings
    from kitshot.persistence.settings import Paths
    from kitshot.pipeline.sync import run_sync

    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
        style=StyleSettings(model=model, player_gender="male" if gender == "man" else "female"),
        # The 3:4 sizes this file checks; square pictures (the default since 2026-11-22) are
        # test_gpu_square.py's.
        picture=PictureSettings(aspect="3:4"),
    )
    run_sync(conn, snapshot([player(UID, name="Test Player", age=27)]), s, save_file="career.fm")
    return s


def _worker(conn: sqlite3.Connection, s: Any, model: str, renderer: Any, tagger: Any) -> Any:
    from kitshot.datasource.kits import load_kits
    from kitshot.persistence.jobs import load_career
    from kitshot.pipeline.worker import Worker

    def built(key: str) -> Any:
        assert key == model  # the worker asks for the model the settings name
        return renderer

    career = load_career(conn)
    assert career is not None
    return Worker(
        conn,
        s,
        load_kits(),
        career,
        renderer_factory=built,
        tagger_factory=lambda: tagger,
        fm_check=lambda: False,
        log=print,
    )


def _waiting(renderer: Any) -> list[Any]:
    """The models that wait in system memory between jobs: the IP-Adapter's image encoder,
    once loaded. The text encoders must not be kept between trips (user, 2026-11-24)."""
    if hasattr(renderer, "encoder"):  # Z-Image-Turbo: no image encoder
        assert renderer.encoder.text_encoder is None
        return []
    pipe = renderer.pipe
    assert pipe.text_encoder is None and pipe.text_encoder_2 is None
    image_encoder = getattr(pipe, "image_encoder", None)
    return [image_encoder] if image_encoder is not None else []


def _denoiser(renderer: Any) -> Any:
    pipe = renderer.pipe
    return pipe.transformer if hasattr(renderer, "encoder") else pipe.unet


def _run_one(w: Any, gender: str) -> tuple[Any, sqlite3.Row]:
    """Runs the queued job of UID; returns its preview and the picture it made current."""
    from kitshot.core.job_records import JobFilter

    mine = JobFilter(groups=frozenset({"a"}), my_club_only=True)
    (preview,) = [p for p in w.preview(mine) if p.job.unique_id == UID]
    summary = w.run(mine)
    assert not summary.failed, [o.message for o in summary.failed]
    assert [o.job.unique_id for o in summary.done] == [UID]
    assert summary.publish is not None
    image = w.conn.execute(
        "SELECT * FROM images WHERE unique_id = ? AND is_current = 1", (UID,)
    ).fetchone()
    assert image is not None and image["gender"] == gender
    return preview, image


def _check_record(
    model: str, image: sqlite3.Row, preview: Any, renderer: Any, data: Path
) -> dict[str, Any]:
    """The picture records the model, prompt, seed and settings, in the database and in
    the master's own metadata; it passed the check."""
    from PIL import Image

    from kitshot.core.settings_values import IMAGE_MODELS

    assert image["model"] == renderer.model
    assert (image["prompt"], image["negative_prompt"]) == (
        preview.prompt.positive,
        preview.prompt.negative,
    )
    render = json.loads(image["render"])
    settings = renderer.settings()
    assert {k: render[k] for k in settings} == settings
    detailed = render["detail"]["used"]
    print(f"  detail pass {'used' if detailed else 'rejected'}: {render['detail']}")
    check = json.loads(image["check_result"])
    assert check["passed"] is True and check["result"]["failures"] == []
    assert check["result"]["rating"] == "general"
    assert image["seed"] == check["chosen"]["seed"]
    with Image.open(data / image["master_path"]) as master:
        meta = json.loads(master.text["facegen"])
        assert master.size == MASTER_SIZE[detailed]
    assert (meta["model"], meta["prompt"], meta["negative"], meta["seed"]) == (
        image["model"],
        image["prompt"],
        image["negative_prompt"],
        image["seed"],
    )
    if not IMAGE_MODELS[model].negative:  # Z-Image-Turbo draws without one: none stored
        assert image["negative_prompt"] == ""
    else:
        assert image["negative_prompt"]
    return render


def _check_prompt(model: str, gender: str, positive: str) -> None:
    """The prompt branch the settings ask for (core/style.py)."""
    from kitshot.core.settings_values import IMAGE_MODELS

    if gender == "woman":
        assert "1girl" in positive  # the anime women's prompt, on every model for now
    elif IMAGE_MODELS[model].photo:
        assert positive.startswith("Professional studio headshot photograph of ")
        assert "He is the only person in the picture." in positive
    else:
        assert positive.startswith("1boy, solo, male focus")


def _check_published(fm: Path, career_key: str) -> None:
    from PIL import Image

    pack = fm / "graphics" / "kitshot" / career_key
    with Image.open(pack / f"{UID}.png") as published:
        assert published.size == (768, 1024)  # group A's published long edge
    xml = (pack / "config.xml").read_text()
    assert f'<record from="{UID}" to="graphics/pictures/person/{UID}/portrait"/>' in xml


@pytest.mark.parametrize("gender", GENDERS)
def test_a_group_a_job_and_its_redraw(
    loaded: tuple[str, Any],
    tagger: Any,
    gender: str,
    conn: sqlite3.Connection,
    settings: Any,
    tmp_path: Path,
) -> None:
    import torch

    from kitshot.core.settings_values import IMAGE_MODELS
    from kitshot.pipeline import manual

    model, renderer = loaded
    s = _env(conn, settings, tmp_path, model, gender)
    w = _worker(conn, s, model, renderer, tagger)
    torch.cuda.reset_peak_memory_stats()

    # The first picture: never a reference.
    preview, first = _run_one(w, gender)
    _check_prompt(model, gender, first["prompt"])
    render = _check_record(model, first, preview, renderer, s.paths.data_dir)
    assert render["reference"] is None
    _check_published(s.paths.fm_user_dir, w.career.key)

    # "New picture": the same sheet, with the first as a reference where the model takes one.
    manual.new_picture(conn, w.career.id, UID, s)
    preview, again = _run_one(w, gender)
    assert again["version"] == 2 and again["traits_version"] == first["traits_version"]
    render = _check_record(model, again, preview, renderer, s.paths.data_dir)
    info = render["reference"]
    if IMAGE_MODELS[model].reference:
        assert info["used"] is True and info["image_id"] == first["id"]
        assert info["scale"] == s.reference.scale
        assert (s.paths.data_dir / info["crop"]).is_file()
    else:
        assert info == {
            "used": False,
            "why": "Z-Image-Turbo takes no reference picture",
            "scale": s.reference.scale,
        }
    _check_published(s.paths.fm_user_dir, w.career.key)

    reserved = torch.cuda.max_memory_reserved() / 2**30
    allocated = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"{model}, {gender}: two group A jobs, peak reserved {reserved:.2f} GiB,"
        f" allocated {allocated:.2f}"
    )
    assert reserved < 8.0
    for part in (*_waiting(renderer), tagger.model):
        assert next(part.parameters()).device.type == "cpu"
    assert _denoiser(renderer).device.type == "cuda"


@pytest.fixture
def zimage_db(config_file):
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        yield conn


@pytest.fixture
def zimage_service(zimage_db, config_file, monkeypatch):
    """A real drawing service with a synthetic queue and no FM detection."""
    from kitshot.render.gpu import prepare_environment
    from kitshot.runtime.dependencies import default_renderer, default_tagger
    from kitshot.runtime.worker_service import WorkerService
    from kitshot.setup import hardware, models

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    prepare_environment()
    import torch

    from kitshot.persistence.settings import load_settings
    from kitshot.platform.procs import run_quiet

    card = hardware.detect(device=torch.cuda.current_device())
    assert hardware.recommend_zimage(card, allow_8gb=True).eligible, card
    assert models.status("zimage_turbo").ready, "cached Z-Image and tagger required"
    print("Drawing card:", card)
    driver = run_quiet(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        timeout=10,
        capture_output=True,
        text=True,
        check=True,
    )
    print("GPU/driver:", driver.stdout.strip())
    renderers = []
    trips = []

    def build(key):
        assert key == "zimage_turbo"
        renderer = default_renderer(key)
        renderers.append(renderer)
        prepare = renderer.prepare

        def record_trip(prompts):
            count = prepare(prompts)
            if count:
                trips.append(count)
            return count

        monkeypatch.setattr(renderer, "prepare", record_trip)
        return renderer

    fm_running = [False]
    service = WorkerService(
        load_settings(zimage_db, config_file).paths.db_path,
        conn=zimage_db,
        defaults_path=config_file,
        renderer_factory=build,
        tagger_factory=default_tagger,
        card_check=hardware.detect,
        models_ready=models.ready_now,
        fm_check=lambda: fm_running[0],
    )
    try:
        yield service, renderers, trips, fm_running
    finally:
        service.stop()
        if service._worker is not None:
            service._worker.unload()


def _zimage_settings(conn, config_file, preset, aspect):
    from kitshot.core.presets import QUALITY
    from kitshot.persistence.settings import set_overrides

    return set_overrides(
        conn,
        {
            **QUALITY[preset],
            "picture.aspect": aspect,
            "style.model": "zimage_turbo",
            "style.staff_model": "zimage_turbo",
            "style.player_gender": "male",
            "style.staff_gender": "male",
        },
        config_file,
    )


def _draw_zimage(service, settings, *, mode=None):
    """Measure one real service step and validate its committed master and pack."""
    import time

    import torch
    from PIL import Image

    from kitshot.core.job_records import JobFilter
    from kitshot.core.settings_values import ASPECTS, RENDER_SIZES
    from kitshot.persistence.jobs import load_career
    from kitshot.render.picture import crop_to_aspect

    conn = service._conn
    worker = service._worker_for(conn)
    previews = worker.preview(JobFilter(), limit=1)
    (preview,) = previews
    uid = preview.job.unique_id
    before = service.status()
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    delay = service.step()
    torch.cuda.synchronize(device)
    status = service.status()
    print(
        f"UID {uid}: {time.perf_counter() - started:.2f}s, "
        f"free/total before={free / 2**30:.3f}/{total / 2**30:.3f} GiB, "
        f"reserved before={reserved / 2**30:.3f} GiB, "
        f"peak allocated/reserved={torch.cuda.max_memory_allocated(device) / 2**30:.3f}/"
        f"{torch.cuda.max_memory_reserved(device) / 2**30:.3f} GiB, "
        f"mode={status.zimage}, failed={status.failed}, error={status.last_error}",
        flush=True,
    )
    for line in status.log:
        if line not in before.log:
            print(line)
    assert delay == 0 and status.failed == before.failed
    assert status.done == before.done + 1
    assert not status.gpu_fault
    assert status.zimage["device"] == device
    renderer = worker.renderer
    assert renderer.execution_mode == status.zimage["mode"]
    if mode is not None:
        assert status.zimage["mode"] == mode
    assert renderer.encoder.text_encoder is None
    assert worker._tagger is not None and worker._tagger.device == "cuda"
    assert (
        conn.execute("SELECT status FROM jobs WHERE id=?", (preview.job.id,)).fetchone()[0]
        == "done"
    )
    image = conn.execute(
        "SELECT * FROM images WHERE unique_id=? AND is_current=1", (uid,)
    ).fetchone()
    assert image is not None and image["model"] == renderer.model
    assert image["prompt"] == preview.prompt.positive and image["negative_prompt"] == ""
    assert image["aspect"] == settings.picture.aspect
    render = json.loads(image["render"])
    check = json.loads(image["check_result"])
    assert check["passed"] and check["result"]["rating"] == "general"
    assert check["result"]["failures"] == []
    assert check["chosen"]["seed"] == image["seed"]
    assert settings.groups.a.candidates == 3 and image["group_name"] == "a"
    assert len(check["candidates"]) >= 3
    assert {c["index"] for c in check["candidates"] if c["attempt"] == 0} == {0, 1, 2}
    aspect = settings.picture.aspect
    detail = settings.groups.a.detail_size(aspect)
    assert render["detail"]["target"] == list(detail)
    assert render["detail"]["used"] == render["detail"]["check"]["passed"]
    assert render["tagger_keep_on_gpu"] == settings.render.tagger_keep_on_gpu
    if mode == "reduced":
        assert renderer.vae_tiling and not worker._tagger.gpu_resident
    assert render["staff"] == preview.job.staff
    base = RENDER_SIZES[aspect]
    ratio = ASPECTS[aspect]
    candidate_size = crop_to_aspect(Image.new("RGB", base), ratio).size
    for candidate in check["candidates"]:
        with Image.open(settings.paths.data_dir / candidate["path"]) as picture:
            assert picture.size == candidate_size
    raw_size = detail if render["detail"]["used"] else base
    expected = crop_to_aspect(Image.new("RGB", raw_size), ratio).size
    with Image.open(settings.paths.data_dir / image["master_path"]) as master:
        assert master.size == expected
        meta = json.loads(master.text["facegen"])
        assert (meta["model"], meta["prompt"], meta["seed"]) == (
            image["model"],
            image["prompt"],
            image["seed"],
        )
    career = load_career(conn)
    pack = settings.paths.fm_user_dir / "graphics" / "kitshot" / career.key
    with Image.open(pack / f"{uid}.png") as published:
        edge = settings.groups.a.published_long_edge
        assert published.size == ((edge, edge) if aspect == "1:1" else (edge * 3 // 4, edge))
    assert (
        f'<record from="{uid}" to="graphics/pictures/person/{uid}/portrait"/>'
        in (pack / "config.xml").read_text()
    )
    return image


@pytest.mark.skipif(
    os.environ.get("KITSHOT_TEST_ZIMAGE_WORKER") != "1",
    reason="set KITSHOT_TEST_ZIMAGE_WORKER=1 for the FEAT-034 real worker smoke",
)
@pytest.mark.parametrize(("preset", "aspect"), [("high", "1:1"), ("medium", "3:4")])
def test_zimage_real_worker_smoke(zimage_db, config_file, zimage_service, preset, aspect):
    """Cold, warm and new-sheet jobs with each three-candidate preset (FEAT-034)."""
    from factories import player, snapshot, staff_member

    from kitshot.persistence.jobs import load_career
    from kitshot.pipeline import manual
    from kitshot.pipeline.sync import run_sync

    conn = zimage_db
    service, renderers, trips, _ = zimage_service
    s = _zimage_settings(conn, config_file, preset, aspect)
    run_sync(
        conn,
        snapshot([player(UID, age=27)], staff=[staff_member(UID + 1, age=45, female=False)]),
        s,
        save_file="synthetic.fm",
    )
    images = [_draw_zimage(service, s), _draw_zimage(service, s)]
    assert {json.loads(image["render"])["staff"] for image in images} == {False, True}
    assert len(renderers) == 1 and sum(trips) >= 2
    career = load_career(conn)
    count = len(trips)
    # The same synthetic adult changes from player to coach in a later snapshot.
    run_sync(
        conn,
        snapshot(
            staff=[
                staff_member(UID, age=45, female=False),
                staff_member(UID + 1, age=45, female=False),
            ],
        ),
        s,
        save_file="synthetic.fm",
    )
    assert load_career(conn).id == career.id
    assert manual.new_face(conn, career.id, UID, s).queued == [UID]
    again = _draw_zimage(service, s)
    assert again["unique_id"] == UID and again["version"] == 2
    assert json.loads(again["render"])["staff"] is True
    assert len(trips) > count and len(renderers) == 1


@contextmanager
def _gpu_pressure(target_gib):
    """Hold raw CUDA driver allocations in the drawing process's active context."""
    import ctypes

    import torch

    device = torch.cuda.current_device()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    driver = ctypes.WinDLL("nvcuda.dll")
    pointer = ctypes.c_uint64  # CUdeviceptr
    get_context = driver.cuCtxGetCurrent
    get_context.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    get_context.restype = ctypes.c_int
    allocate = driver.cuMemAlloc_v2
    allocate.argtypes = [ctypes.POINTER(pointer), ctypes.c_size_t]
    allocate.restype = ctypes.c_int
    memset = driver.cuMemsetD8_v2
    memset.argtypes = [pointer, ctypes.c_ubyte, ctypes.c_size_t]
    memset.restype = ctypes.c_int
    free_allocation = driver.cuMemFree_v2
    free_allocation.argtypes = [pointer]
    free_allocation.restype = ctypes.c_int

    def check(result, operation):
        assert result == 0, f"{operation} failed with CUDA driver result {result}"

    # The CUDA runtime calls above establish PyTorch's primary context on this
    # thread. Do not create a separate context with its own WDDM memory budget.
    context = ctypes.c_void_p()
    check(get_context(ctypes.byref(context)), "cuCtxGetCurrent")
    assert context.value is not None, "drawing thread has no active CUDA context"

    gib = 2**30
    target = int(target_gib * gib)
    headroom = 3 * gib // 2
    cap = 43 * gib // 4  # 10.75 GiB
    chunk = 128 * 2**20
    held = []
    allocated = 0
    try:
        for _ in range(cap // chunk + 2):
            free, total = torch.cuda.mem_get_info(device)
            reserved = torch.cuda.memory_reserved(device)
            effective = min(total, free + reserved)
            print(
                f"Pressure budget measured: {effective / gib:.3f} GiB, "
                f"raw free={free / gib:.3f}, reserved={reserved / gib:.3f}, "
                f"driver allocation={allocated / gib:.3f}, target={target_gib} GiB",
                flush=True,
            )
            assert free >= headroom, "desktop VRAM headroom exhausted"
            if effective <= target + chunk:
                break
            size = min(chunk, effective - target, free - headroom, cap - allocated)
            if size <= 0:
                break
            address = pointer()
            check(allocate(ctypes.byref(address), size), "cuMemAlloc_v2")
            held.append(address)
            allocated += size
            check(memset(address, 1, size), "cuMemsetD8_v2")
            torch.cuda.synchronize(device)
        else:
            pytest.fail("pressure allocation did not converge within the bounded budget")
        assert allocated > 0, "no raw CUDA pressure allocated"
        assert abs(effective / gib - target_gib) < 0.75, (
            "actual VRAM pressure could not be established"
        )
        yield
    finally:
        errors = []
        for address in reversed(held):
            result = free_allocation(address)
            if result:
                errors.append(result)
        assert not errors, f"cuMemFree_v2 failed with CUDA driver results {errors}"


@pytest.mark.skipif(os.name != "nt", reason="Windows CUDA driver pressure test")
@pytest.mark.skipif(
    os.environ.get("KITSHOT_TEST_ZIMAGE_AC6") != "1",
    reason="set KITSHOT_TEST_ZIMAGE_AC6=1 for the short 16 GB pressure and recovery run",
)
def test_zimage_worker_ac6_short(zimage_db, config_file, zimage_service):
    """AC6: three completed jobs, cancelled low-memory redraw, and service restart."""
    import torch
    from factories import player, snapshot, staff_member

    from kitshot.core.presets import QUALITY
    from kitshot.persistence import db
    from kitshot.persistence.jobs import load_career
    from kitshot.persistence.settings import load_settings
    from kitshot.pipeline import manual
    from kitshot.pipeline.sync import run_sync
    from kitshot.runtime.worker_service import WorkerService
    from kitshot.setup import hardware

    conn = zimage_db
    service, renderers, trips, fm_running = zimage_service
    card = hardware.detect(device=torch.cuda.current_device())
    assert card.memory_gb == 16 and card.free_bytes >= 8 * 2**30
    s = _zimage_settings(conn, config_file, "high", "1:1")
    run_sync(
        conn,
        snapshot(
            [player(UID, age=27), player(UID + 1, age=30)],
            staff=[staff_member(UID + 2, age=46, female=False)],
        ),
        s,
        save_file="synthetic.fm",
    )
    career = load_career(conn)
    fm_running[0] = True
    assert service.step() > 0 and not renderers
    assert service.generate_now(career.id)
    first = _draw_zimage(service, s, mode="normal")
    with _gpu_pressure(6.75):
        second = _draw_zimage(service, s, mode="reduced")
    s = _zimage_settings(conn, config_file, "medium", "3:4")
    third = _draw_zimage(service, s, mode="normal")
    assert len(renderers) == 1
    assert sum(trips) >= 3
    assert len({image["unique_id"] for image in (first, second, third)}) == 3
    assert {json.loads(image["render"])["staff"] for image in (first, second, third)} == {
        False,
        True,
    }

    service._worker.unload()
    assert manual.new_picture(conn, career.id, first["unique_id"], s).queued == [first["unique_id"]]
    redraw_id = conn.execute("SELECT id FROM jobs WHERE status='queued'").fetchone()[0]
    assert manual.new_picture(conn, career.id, second["unique_id"], s).queued == [
        second["unique_id"]
    ]
    assert service.generate_now(career.id)
    with _gpu_pressure(4.5):
        assert service.step() > 0
        assert service.status().zimage["mode"] == "waiting"
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='running'").fetchone()[0] == 0
        assert manual.cancel(conn, career.id, first["unique_id"], s)
        assert (
            conn.execute("SELECT status FROM jobs WHERE id=?", (redraw_id,)).fetchone()[0]
            == "cancelled"
        )
        assert service.step() > 0
        assert service.status().zimage["mode"] == "waiting"
        assert service.status().done == 3
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='running'").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 1
        assert manual.cancel(conn, career.id, second["unique_id"], s)
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 3
    assert service.status().failed == 0

    service.stop()
    fm_running[0] = False
    with closing(db.connect(s.paths.db_path)) as reopened:
        persisted = load_settings(reopened, config_file)
        assert persisted.style.model == persisted.style.staff_model == "zimage_turbo"
        assert all(persisted.values[k] == v for k, v in QUALITY["medium"].items())
        assert persisted.picture.aspect == "3:4"
        restarted = WorkerService(
            s.paths.db_path,
            conn=reopened,
            defaults_path=config_file,
            renderer_factory=service._renderer_factory,
            tagger_factory=service._tagger_factory,
            card_check=hardware.detect,
            models_ready=service._models_ready,
            fm_check=lambda: False,
        )
        try:
            assert restarted.step() > 0
            assert restarted.status().state == "idle"
            assert restarted._worker.settings.values == s.values
            assert restarted.status().done == 0
            assert len(renderers) == 1
        finally:
            restarted.stop()


@pytest.mark.skipif(os.name != "nt", reason="Windows CUDA driver pressure test")
@pytest.mark.skipif(
    os.environ.get("KITSHOT_TEST_ZIMAGE_PRESSURE") != "1",
    reason="set KITSHOT_TEST_ZIMAGE_PRESSURE=1 for physical pressure and long queue",
)
def test_zimage_worker_pressure_and_long_queue(zimage_db, config_file, zimage_service):
    """AC6 on 12+ GB: warm fallback, release/recovery, cancellation and >32 jobs."""
    import torch
    from factories import player, snapshot, staff_member

    from kitshot.core.presets import QUALITY
    from kitshot.persistence import db
    from kitshot.persistence.jobs import load_career
    from kitshot.persistence.settings import load_settings
    from kitshot.pipeline import manual
    from kitshot.pipeline.sync import run_sync
    from kitshot.pipeline.worker import PRE_ENCODE_JOBS
    from kitshot.setup import hardware

    conn = zimage_db
    service, renderers, trips, fm_running = zimage_service
    card = hardware.detect(device=torch.cuda.current_device())
    assert card.memory_gb >= 12 and card.free_bytes >= 8 * 2**30
    s = _zimage_settings(conn, config_file, "high", "1:1")
    players = [player(UID + i, age=24 + i % 15) for i in range(PRE_ENCODE_JOBS + 5)]
    staff = staff_member(UID + len(players), age=46, female=False)
    run_sync(conn, snapshot(players, staff=[staff]), s, save_file="synthetic.fm")
    career = load_career(conn)
    assert (
        conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0]
        == len(players) + 1
    )

    fm_running[0] = True
    assert service.step() > 0 and not renderers
    assert service.generate_now(career.id)
    first = _draw_zimage(service, s, mode="normal")
    with _gpu_pressure(6.75):
        _draw_zimage(service, s, mode="reduced")
        assert len(renderers) == 1
    _draw_zimage(service, s, mode="normal")
    assert len(renderers) == 1

    # Cancel a manual redraw while insufficient free memory keeps the queue unclaimed.
    service._worker.unload()
    manual.new_picture(conn, career.id, first["unique_id"], s)
    with _gpu_pressure(4.5):
        assert service.step() > 0
        assert service.status().zimage["mode"] == "waiting"
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='running'").fetchone()[0] == 0
        assert manual.cancel(conn, career.id, first["unique_id"], s)
        assert service.step() > 0
        assert service.status().zimage["mode"] == "waiting"
        assert service.status().done == 3
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='running'").fetchone()[0] == 0
    fm_running[0] = False
    # Keep pressure across twenty completed jobs, with a real preset/aspect change
    # while the same renderer and its CPU prompt cache remain resident.
    trips_before_reload = len(trips)
    with _gpu_pressure(6.75):
        for _ in range(10):
            _draw_zimage(service, s, mode="reduced")
        s = _zimage_settings(conn, config_file, "medium", "3:4")
        for _ in range(10):
            _draw_zimage(service, s, mode="reduced")
    remaining = len(players) + 1 - service.status().done
    for _ in range(remaining):
        _draw_zimage(service, s, mode="normal")
    assert len(renderers) == 2
    # More than one lookahead window ran after the sole deliberate unload, so
    # there must have been an additional uncached prompt trip on the warm worker.
    assert len(trips) >= trips_before_reload + 2
    assert service.status().done == len(players) + 1
    assert (
        conn.execute("SELECT count(*) FROM images WHERE is_current=1").fetchone()[0]
        == len(players) + 1
    )
    assert conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 0
    assert (
        conn.execute(
            "SELECT count(*) FROM images WHERE unique_id=?", (first["unique_id"],)
        ).fetchone()[0]
        == 1
    )
    assert len(trips) >= 2 and sum(trips) >= len(players) + 1
    staff_image = conn.execute(
        "SELECT render FROM images WHERE unique_id=? AND is_current=1", (staff.unique_id,)
    ).fetchone()
    assert json.loads(staff_image["render"])["staff"] is True
    service._worker.unload()
    with closing(db.connect(s.paths.db_path)) as reopened:
        persisted = load_settings(reopened, config_file)
    assert persisted.style.model == persisted.style.staff_model == "zimage_turbo"
    assert all(persisted.values[k] == v for k, v in QUALITY["medium"].items())
    assert persisted.picture.aspect == "3:4"
