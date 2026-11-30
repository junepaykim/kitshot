"""`kitshot serve`'s background work: the worker loop (driven step by step) and "sync now"."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from factories import ABROAD, MANUAL, NEWGEN, RIVAL, player, snapshot
from fakes import FakeRenderer, FakeTagger
from support.clock import Clock
from support.logs import Lines
from support.paths import ROOT
from support.tagger import TaggerBackend

from kitshot.core.records import Personality, Snapshot
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db
from kitshot.persistence.db import transaction
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Settings, load_settings, set_overrides
from kitshot.pipeline import manual
from kitshot.pipeline.publish import RELOAD_HINT
from kitshot.pipeline.reclassification import classify_and_plan
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import worker_lock
from kitshot.runtime.contracts import WORKER_REASONS, Exit, LogLine, WorkerStatus
from kitshot.runtime.policy import FM_POLL_SECONDS
from kitshot.runtime.poller_service import PollerService
from kitshot.runtime.sync_service import SyncService
from kitshot.runtime.worker_service import IDLE_UNLOAD_SECONDS, WorkerService

MINE = 1001  # my club: A
MINE_2 = 1002  # my club: A, arrived later, so drawn first
STAR = 1003  # pre-existing at another club: hand-picked only
B_NEWGEN = NEWGEN + 2  # rival, CA 90, PA 152: B
A_NEWGEN = NEWGEN + 4  # abroad, CA 160: A elsewhere


def world() -> list:
    from datetime import date

    return [
        player(MINE, name="Mine", age=29, join=date(2024, 7, 1)),
        player(MINE_2, name="Mine Two", age=22, join=date(2025, 7, 1)),
        player(STAR, name="Star", ca=180, pa=185, club_id=ABROAD),
        player(B_NEWGEN, name="B Newgen", ca=90, pa=152, club_id=RIVAL),
        player(A_NEWGEN, name="A Newgen", ca=160, pa=170, club_id=ABROAD),
    ]


@dataclass
class Gpu:
    """Counts model loads; every load gets a fresh fake."""

    renderers: list[FakeRenderer] = field(default_factory=list)
    taggers: list[FakeTagger] = field(default_factory=list)
    fail_first_render: BaseException | None = None

    def renderer(self, model: str = "animagine") -> FakeRenderer:
        fail = self.fail_first_render if not self.renderers else None
        r = FakeRenderer(model, fail_on_call=1, exc=fail) if fail else FakeRenderer(model)
        self.renderers.append(r)
        return r

    def tagger(self) -> FakeTagger:
        t = FakeTagger()
        self.taggers.append(t)
        return t

    @property
    def renders(self) -> int:
        return sum(r.renders for r in self.renderers)


@dataclass
class Env:
    conn: sqlite3.Connection
    settings: Settings
    config: Path
    gpu: Gpu
    fm: list[bool | None]
    clock: Clock

    def service(self, **kw: object) -> WorkerService:
        return WorkerService(
            self.settings.paths.db_path,
            renderer_factory=self.gpu.renderer,
            tagger_factory=self.gpu.tagger,
            defaults_path=self.config,
            kits=load_kits(),
            fm_check=lambda: self.fm[0],
            clock=self.clock,
            conn=self.conn,
            **kw,  # type: ignore[arg-type]
        )

    @property
    def cid(self) -> int:
        career = load_career(self.conn)
        assert career is not None
        return career.id

    def drawn(self) -> list[tuple[int, str]]:
        """Pictures in the order they were drawn: (player, why)."""
        return [
            (r[0], r[1])
            for r in self.conn.execute("SELECT unique_id, reason FROM images ORDER BY id")
        ]

    def queued(self) -> list[tuple[int, str, str]]:
        return [
            tuple(r)
            for r in self.conn.execute(
                "SELECT unique_id, kind, group_name FROM jobs WHERE status = 'queued'"
                " ORDER BY tier, rank, id"
            )
        ]


@pytest.fixture
def env(config_file: Path) -> Iterator[Env]:
    conn = db.connect(load_settings(defaults_path=config_file).paths.db_path)
    # My league's cutoffs as numbers: these tests are not about league shares (Phase 16).
    settings = set_overrides(conn, MANUAL, config_file)
    run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    yield Env(conn, settings, config_file, Gpu(), [False], Clock())
    conn.close()


def run_until_idle(svc: WorkerService, steps: int = 20) -> None:
    for _ in range(steps):
        if svc.step() > 0:
            return
    raise AssertionError("the worker never went idle")


def test_queue_filters_and_lookahead_apply_before_jobs_are_loaded(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter

    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs
    from kitshot.pipeline.worker import PRE_ENCODE_JOBS

    many = [player(10_000 + i) for i in range(PRE_ENCODE_JOBS + 5)]
    run_sync(env.conn, snapshot([*world(), *many]), env.settings, save_file="career.fm")
    manual.generate(env.conn, env.cid, [STAR], env.settings, "c")
    all_jobs = jobs.queued_jobs(env.conn, env.cid, JobFilter())
    decoded = 0
    original = jobs.personality_from_json

    def decode(value: str | None) -> Personality | None:
        nonlocal decoded
        decoded += 1
        return original(value)

    monkeypatch.setattr(jobs, "personality_from_json", decode)
    for groups in (None, frozenset(), frozenset({"a", "b"}), frozenset({"c"})):
        for mine in (True, False):
            for include_manual in (True, False):
                selection = JobFilter(groups, my_club_only=mine, manual_always=include_manual)
                expected = [job for job in all_jobs if selection.accepts(job)]
                decoded = 0
                assert jobs.queued_counts(env.conn, env.cid, selection) == Counter(
                    job.group for job in expected
                )
                assert jobs.queued_jobs(env.conn, env.cid, selection, limit=2) == expected[:2]
                assert decoded == len(expected[:2])

    decoded = 0
    svc = env.service(models_ready=lambda _model: False)
    svc.step()
    assert svc.status().values["count"] == len(all_jobs)
    assert decoded <= PRE_ENCODE_JOBS < len(all_jobs)


def test_draws_my_club_first_publishes_and_goes_idle(env: Env) -> None:
    svc = env.service()
    assert svc.step() == 0.0
    assert env.drawn() == [(MINE_2, "initial")]  # the newest arrival at my club first
    assert svc.status().state == "running" and svc.status().done == 1
    run_until_idle(svc)
    # Queue order (spec section 2): my club newest first, then the rest of A, then B.
    assert env.drawn() == [
        (MINE_2, "initial"),
        (MINE, "initial"),
        (A_NEWGEN, "initial"),
        (B_NEWGEN, "initial"),
    ]
    status = svc.status()
    assert status.state == "idle" and status.done == 4 and status.models_loaded
    assert env.queued() == []
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot"
    assert len(list(pack.glob("*/*.png"))) == 4
    # Each publish says only how many (Phase 17i); the Reload Skin hint comes once, at the end.
    texts = [line.text for line in status.log]
    assert "Published 1 picture(s)." in texts
    assert not any("Reload Skin" in t for t in texts if t.startswith("Published"))
    assert [t for t in texts if "Reload Skin" in t] == [f"Queue done. {RELOAD_HINT}"]
    assert texts.index(f"Queue done. {RELOAD_HINT}") > max(
        i for i, t in enumerate(texts) if t.startswith("Published")
    )
    assert {line.level for line in status.log} == {"info"}


def test_waits_while_fm27_runs_and_generate_now_overrides(env: Env) -> None:
    env.fm[0] = True
    svc = env.service()
    assert svc.step() == FM_POLL_SECONDS
    status = svc.status()
    assert status.state == "waiting" and "FM27 is running" in status.detail
    assert env.gpu.renderers == []  # the model was never loaded
    env.fm[0] = None  # cannot tell: the safe side is to wait as well
    assert svc.step() == FM_POLL_SECONDS and "cannot tell" in svc.status().detail

    svc.generate_now()
    run_until_idle(svc)
    assert {uid for uid, _ in env.drawn()} == {MINE, MINE_2, A_NEWGEN, B_NEWGEN}
    assert svc.status().generate_now is False  # lasts only until the queue is empty
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    env.fm[0] = True
    assert svc.step() == FM_POLL_SECONDS  # a new request waits for FM27 again
    assert svc.status().models_loaded is False  # and the GPU was freed for the game
    assert env.gpu.renderers[0].closed == 1


def test_generate_now_does_not_follow_a_newer_career(env: Env) -> None:
    env.fm[0] = True
    svc = env.service()
    svc.generate_now()
    assert svc.step() == 0 and svc.status().generate_now

    other = snapshot(world(), career="two", file_name="two.fm")
    run_sync(env.conn, other, env.settings, save_file="two.fm", save_mtime=100)
    assert svc.step() == FM_POLL_SECONDS
    assert svc.status().reason == "fm_running" and not svc.status().generate_now
    assert len(env.drawn()) == 1
    assert svc.generate_now()
    assert svc.step() == 0 and len(env.drawn()) == 2


def test_empty_queue_read_cannot_consume_a_concurrent_generate_now(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline.worker import Worker

    set_overrides(env.conn, {"schedule.auto_groups": []}, env.config)
    svc = env.service()
    runnable = Worker.runnable

    def click_after_queue_read(worker, *args, **kwargs):
        ready = runnable(worker, *args, **kwargs)
        assert not ready
        svc.generate_now()
        return ready

    with monkeypatch.context() as patch:
        patch.setattr(Worker, "runnable", click_after_queue_read)
        svc.step()
    assert svc.status().generate_now
    assert svc.step() == 0 and len(env.drawn()) == 1


def test_a_threshold_change_requeues_and_a_new_face_is_drawn_next(env: Env) -> None:
    """Phase 3 exit test, without the browser: both while the worker is running."""
    svc = env.service()
    svc.step()
    assert env.drawn() == [(MINE_2, "initial")]

    # Meanwhile, in the UI: lower group A's CA bar so the B newgen (CA 90) reaches A ...
    ui = db.connect(env.settings.paths.db_path)
    with transaction(ui):
        applied = set_overrides(ui, {"cutoffs.everywhere.a_ca": 85}, env.config)
        classify_and_plan(ui, env.cid, applied)
    # ... and ask for a new face for the player just drawn.
    manual.new_face(ui, env.cid, MINE_2, applied)
    ui.close()

    svc.step()
    assert env.drawn()[-1] == (MINE_2, "reroll")
    run_until_idle(svc)
    assert (B_NEWGEN, "initial") in env.drawn()
    group = env.conn.execute(
        "SELECT group_name FROM images WHERE unique_id = ? AND is_current = 1", (B_NEWGEN,)
    ).fetchone()[0]
    assert group == "a"


def test_hand_picked_players_of_any_group_are_drawn(env: Env) -> None:
    manual.generate(env.conn, env.cid, [STAR, B_NEWGEN], env.settings, "b")
    svc = env.service()
    svc.step()
    svc.step()
    assert env.drawn() == [(STAR, "initial"), (B_NEWGEN, "initial")]


def test_pause_frees_the_gpu_and_resume_goes_on(env: Env) -> None:
    svc = env.service()
    svc.step()
    svc.pause()
    assert svc.step() > 0
    status = svc.status()
    assert status.state == "paused" and not status.models_loaded
    assert env.gpu.renderers[0].closed == 1 and env.gpu.taggers[0].closed == 1
    assert len(env.drawn()) == 1
    svc.resume()
    svc.step()
    assert len(env.drawn()) == 2 and len(env.gpu.renderers) == 2  # loaded again


@pytest.fixture
def tagging(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(env.gpu, "tagger", backend.load)
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    svc = env.service()
    for _ in range(2):
        assert svc.step() == 0
    # Both group A jobs checked candidates and detail. One weight transfer covered all four.
    assert backend.batches == [("cuda", 3), ("cuda", 1)] * 2
    assert backend.moves == ["cpu", "cuda"]
    backend.empty_cache.assert_not_called()
    return svc, backend


def test_idle_offloads_tagger_and_the_next_job_reuses_it(env: Env, tagging) -> None:
    svc, backend = tagging
    # Lookahead is advisory: cancellation can empty the queue between service passes.
    env.conn.execute("UPDATE jobs SET status = 'cancelled' WHERE status = 'queued'")
    assert svc.step() > 0 and svc.status().state == "idle" and svc.status().models_loaded
    assert backend.device == "cpu" and backend.empty_cache.called
    manual.new_face(env.conn, env.cid, MINE, env.settings)
    assert svc.step() == 0
    assert backend.moves == ["cpu", "cuda", "cpu", "cuda", "cpu"]


def test_tagger_residency_can_be_disabled_before_the_next_job(env: Env, tagging) -> None:
    svc, backend = tagging
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": False}, env.config)
    assert svc.step() == 0
    assert backend.moves[2:] == ["cpu", "cuda", "cpu", "cuda", "cpu"]
    assert backend.device == "cpu" and backend.empty_cache.called


def test_switching_renderers_releases_tagger_memory_during_reload(env: Env, tagging) -> None:
    svc, backend = tagging
    set_overrides(env.conn, {"style.model": "realvis"}, env.config)
    assert svc.step() == 0
    assert [r.key for r in env.gpu.renderers] == ["animagine", "realvis"]
    assert backend.moves[2:] == ["cpu", "cuda"]


@pytest.mark.parametrize("transition", ["pause", "fm", "stop", "error"])
def test_tagger_offloads_and_clears_gpu_on_worker_exit(env: Env, tagging, monkeypatch, transition):
    svc, backend = tagging
    if transition == "pause":
        svc.pause()
        assert svc.step() > 0 and svc.status().state == "paused"
    elif transition == "fm":
        env.fm[0] = True
        assert svc.step() > 0 and svc.status().reason == "fm_running"
    elif transition == "stop":
        step = svc.step

        def stop_after_next_job():
            delay = step()
            svc.stop()
            return delay

        monkeypatch.setattr(svc, "step", stop_after_next_job)
        svc.run()
        assert svc.status().state == "stopped"
    else:

        def fail(*args, **kwargs):
            raise RuntimeError("render error")

        monkeypatch.setattr(env.gpu.renderers[0], "render", fail)
        assert svc.step() > 0 and svc.status().state == "error"
    assert backend.device == "cpu" and backend.empty_cache.called


def test_cli_run_offloads_the_tagger_when_fm_interrupts_a_batch(env: Env, tagging) -> None:
    from kitshot.core.job_records import JobFilter

    svc, backend = tagging
    worker = svc._worker_for(env.conn)
    checks = iter([False, True])
    worker.fm_check = lambda: next(checks)
    summary = worker.run(JobFilter())
    assert len(summary.done) == 1 and "FM27 is running" in summary.stopped
    assert backend.device == "cpu" and backend.empty_cache.called


@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
@pytest.mark.parametrize("sensitive", [False, True])
def test_tagger_oom_completes_the_job_with_strict_cpu_qc(
    env: Env, tmp_path, monkeypatch, oom_at, sensitive
):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at, backend.sensitive = oom_at, sensitive
    monkeypatch.setattr(env.gpu, "tagger", backend.load)
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    svc = env.service()
    assert svc.step() == 0 and not svc.status().paused
    assert backend.device == "cpu" and backend.empty_cache.called
    status, current, published = env.conn.execute(
        "SELECT jobs.status, images.is_current, images.published_path "
        "FROM jobs JOIN images USING (career_id, unique_id) WHERE images.unique_id = ?",
        (MINE_2,),
    ).fetchone()
    cpu_batches = [size for device, size in backend.batches if device == "cpu"]
    if sensitive:
        assert (status, current, published) == ("failed", 0, None)
        assert cpu_batches == [3, 3, 3]
    else:
        assert (status, current) == ("done", 1) and published
        assert cpu_batches == [3, 1]


@pytest.mark.parametrize("retry_fails", [False, True])
def test_detail_oom_offloads_resident_tagger_and_retries_once(
    env: Env, tmp_path, monkeypatch, retry_fails
):
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(env.gpu, "tagger", backend.load)
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    attempts = []
    releases = []
    monkeypatch.setattr(
        "kitshot.pipeline.worker.release_free_memory", lambda: releases.append(backend.device)
    )
    draw = FakeRenderer.detail

    def detail(renderer, image, prompt, seed, reference, *, size):
        attempts.append((seed, backend.device))
        if len(attempts) == 1:
            raise RuntimeError("CUDA out of memory")
        if len(attempts) == 2:
            assert releases == ["cpu"]
            backend.empty_cache.assert_called_once()
            if retry_fails:
                raise RuntimeError("CUDA out of memory again")
        return draw(renderer, image, prompt, seed, reference, size=size)

    monkeypatch.setattr(FakeRenderer, "detail", detail)
    svc = env.service()
    assert (svc.step() > 0) is retry_fails
    seed = attempts[0][0]
    assert attempts == [(seed, "cuda"), (seed, "cpu")]
    if retry_fails:
        assert svc.status().paused and "out of memory again" in (svc.status().last_error or "")
        assert not env.drawn() and env.queued()[0][0] == MINE_2
    else:
        assert not svc.status().paused and env.drawn() == [(MINE_2, "initial")]
        # Subsequent QC still runs on the GPU, then offloads before the next detail pass.
        assert svc.step() == 0
        assert len(attempts) == 3 and attempts[2][1] == "cpu"
        assert backend.batches == [("cuda", 3), ("cuda", 1)] * 2


@pytest.mark.parametrize("stage", ["render", "_reference"])
def test_redraw_retries_candidate_or_reference_oom_after_offloading_tagger(
    env: Env, tagging, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    import json

    svc, backend = tagging
    previous_image = current_pictures(env)[MINE]["id"]
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    target = env.gpu.renderers[0] if stage == "render" else svc._worker_for(env.conn)
    original = getattr(target, stage)
    attempts = []
    releases = []
    monkeypatch.setattr(
        "kitshot.pipeline.worker.release_free_memory", lambda: releases.append(backend.device)
    )

    def fail_once(*args, **kwargs):
        attempts.append((args, kwargs))
        if len(attempts) == 1:
            assert backend.device == "cuda"
            raise RuntimeError("CUDA out of memory")
        if len(attempts) == 2:
            assert backend.device == "cpu" and releases == ["cpu"]
            backend.empty_cache.assert_called_once()
        return original(*args, **kwargs)

    monkeypatch.setattr(target, stage, fail_once)
    assert svc.step() == 0 and not svc.status().paused
    # render's arguments include the prompt, seed, reference and size.
    assert attempts[0] == attempts[1]
    assert len(attempts) == (env.settings.groups.a.candidates + 1 if stage == "render" else 2)
    redrawn = current_pictures(env)[MINE]
    assert redrawn["reason"] == "redraw" and redrawn["published_path"]
    assert json.loads(redrawn["render"])["reference"]["image_id"] == previous_image
    assert backend.device == "cpu"  # later QC also released the tagger


def test_an_error_pauses_the_worker_and_keeps_the_job(env: Env) -> None:
    env.gpu.fail_first_render = RuntimeError("CUDA out of memory")
    svc = env.service()
    svc.step()
    status = svc.status()
    assert status.state == "error" and status.paused
    assert "CUDA out of memory" in (status.last_error or "")
    assert status.reason == "job_error" and status.values["name"] == "Mine Two"
    assert "CUDA out of memory" in status.values["error"]
    assert env.drawn() == [] and env.queued()[0][0] == MINE_2
    error = env.conn.execute("SELECT error FROM jobs WHERE unique_id = ?", (MINE_2,)).fetchone()[0]
    assert error.startswith("interrupted: RuntimeError")
    assert svc.step() > 0 and env.drawn() == []  # stays paused
    svc.resume()
    svc.step()
    assert env.drawn() == [(MINE_2, "initial")]


def _illegal_access() -> RuntimeError:
    return RuntimeError("CUDA error: an illegal memory access was encountered")


def test_a_gpu_fault_stops_drawing_and_keeps_the_job(env: Env) -> None:
    env.gpu.fail_first_render = _illegal_access()
    svc = env.service()
    assert svc.step() > 0
    status = svc.status()
    assert status.state == "gpu-fault" and status.gpu_fault and status.paused
    assert "start it again" in status.detail and "trying again" not in status.detail
    assert status.reason == "gpu_fault" and "illegal memory access" in status.values["error"]
    assert "illegal memory access" in (status.last_error or "")
    assert not status.models_loaded
    assert env.drawn() == [] and env.queued()[0][0] == MINE_2  # back in the queue
    # Nothing draws again in this process, whatever is pressed.
    assert not svc.resume() and not svc.generate_now()
    assert svc.step() > 0 and env.drawn() == []
    status = svc.status()
    assert status.state == "gpu-fault" and not status.generate_now
    assert len(env.gpu.renderers) == 1  # no new model was loaded onto the dead card


def test_a_gpu_fault_whose_cleanup_fails_too_leaves_no_closed_model(env: Env) -> None:
    """The crash of 2026-11-13: freeing the card failed as well, and the next job was given
    the closed model (AttributeError: 'NoneType' object has no attribute 'text_encoder')."""
    env.gpu.fail_first_render = _illegal_access()
    svc = env.service()

    def broken_close() -> None:
        raise _illegal_access()

    original = env.gpu.renderer

    def renderer(model):  # type: ignore[no-untyped-def]
        r = original(model)
        r.close = broken_close  # type: ignore[method-assign]
        return r

    svc._renderer_factory = renderer
    assert svc.step() > 0  # does not raise
    assert svc.status().state == "gpu-fault"
    assert svc._worker is not None and not svc._worker.models_loaded
    assert [
        line.level for line in svc.status().log if "could not free the GPU cleanly" in line.text
    ] == ["warning"]


def test_a_gpu_fault_outside_a_job_is_not_retried(env: Env) -> None:
    svc = env.service()
    calls = []

    def step() -> float:
        calls.append(1)
        svc._stop.set()
        raise _illegal_access()

    svc.step = step  # type: ignore[method-assign]
    svc._loop()
    assert calls == [1] and svc.status().state == "gpu-fault"


def test_worker_errors_reach_the_log_file_with_their_traceback(env: Env) -> None:
    import logging

    from kitshot.runtime.logging import log_to_file

    path = log_to_file(env.settings.paths.data_dir)
    assert log_to_file(env.settings.paths.data_dir) == path  # asked twice: one handler
    try:
        env.gpu.fail_first_render = _illegal_access()
        env.service().step()
        text = path.read_text(encoding="utf-8")
    finally:
        log = logging.getLogger("kitshot")
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()
    assert "Traceback" in text and "illegal memory access" in text and "GPU fault" in text
    assert text.count("Traceback") == 1


def test_a_job_cancelled_between_choosing_and_starting_is_skipped(env: Env) -> None:
    svc = env.service()
    original = svc._worker_for

    def cancel_first(conn: sqlite3.Connection):  # type: ignore[no-untyped-def]
        w = original(conn)
        runnable = w.runnable

        def runnable_then_cancel(f, *, limit=None):  # type: ignore[no-untyped-def]
            ready = runnable(f, limit=limit)
            conn.execute("UPDATE jobs SET status = 'cancelled' WHERE id = ?", (ready[0].id,))
            return ready

        w.runnable = runnable_then_cancel  # type: ignore[method-assign]
        return w

    svc._worker_for = cancel_first  # type: ignore[method-assign]
    assert svc.step() == 0.0
    assert svc.status().state != "error" and env.drawn() == []


def test_an_empty_queue_frees_the_gpu_after_a_while(env: Env) -> None:
    svc = env.service()
    run_until_idle(svc)
    assert svc.status().models_loaded
    env.clock.advance(IDLE_UNLOAD_SECONDS)
    svc.step()
    assert not svc.status().models_loaded


def test_no_career_yet(config_file: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    svc = WorkerService(
        settings.paths.db_path,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        defaults_path=config_file,
        kits=load_kits(),
        fm_check=lambda: True,
        generate_now=True,  # worker --generate-now started before the first sync
    )
    assert svc.step() > 0
    assert svc.status().detail == "no career yet: sync a save"
    assert not svc.generate_now() and not svc.status().generate_now
    conn = db.connect(settings.paths.db_path)
    try:
        run_sync(conn, snapshot(world()), settings, save_file="first.fm")
    finally:
        conn.close()
    assert svc.step() == FM_POLL_SECONDS and svc.status().reason == "fm_running"


def _wait_for(check, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_the_thread_draws_the_queue_and_stops(env: Env) -> None:
    svc = WorkerService(
        env.settings.paths.db_path,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        defaults_path=env.config,
        kits=load_kits(),
        fm_check=lambda: False,
    )
    svc.start()
    try:
        _wait_for(lambda: svc.status().state == "idle" and svc.status().done == 4)
    finally:
        svc.stop(timeout=10)
    assert svc.status().state == "stopped"
    with worker_lock(env.settings.paths.data_dir):  # released
        pass


def test_the_thread_waits_for_another_worker(env: Env) -> None:
    svc = env.service()
    with worker_lock(env.settings.paths.data_dir):
        svc.start()
        try:
            _wait_for(lambda: "another Kitshot worker" in svc.status().detail)
        finally:
            svc.stop(timeout=10)
    assert env.drawn() == []


class FakeSource:
    def __init__(self, snap: Snapshot) -> None:
        self.snap = snap

    def load(self, path: Path) -> Snapshot:
        return self.snap


def test_sync_now(env: Env) -> None:
    games = env.settings.paths.games_dir
    woken = []
    syncer = SyncService(
        env.settings.paths.db_path,
        lambda: FakeSource(snapshot(world())),
        defaults_path=env.config,
        on_done=lambda: woken.append(1),
    )
    syncer.run()
    assert syncer.status().error == f"No save found in {games}" and woken == [1]

    games.mkdir(parents=True)
    save = games / "career.fm"
    save.write_bytes(b"save")
    os.utime(save, (1_700_000_000, 1_700_000_000))
    assert syncer.start()
    syncer.join(10)
    status = syncer.status()
    assert not status.running and status.error is None
    assert status.message is not None and status.message.startswith("Synced career.fm")
    assert (env.settings.paths.snapshots_dir / "career.fm").is_file()  # read from a copy
    assert woken == [1, 1]
    assert status.notice is None  # a new save

    # FM27 has not saved since: Sync now says so rather than look as if it missed something.
    assert syncer.start()
    syncer.join(10)
    status = syncer.status()
    assert status.error is None and status.notice is not None
    assert status.notice.startswith("FM27 has not saved since career.fm was last synced")
    assert "save the game" in status.notice.lower()

    # A new save is news again.
    os.utime(save, (1_700_000_100, 1_700_000_100))
    assert syncer.start()
    syncer.join(10)
    assert syncer.status().notice is None


def test_an_error_outside_a_job_does_not_end_the_thread(env: Env) -> None:
    svc = WorkerService(
        env.settings.paths.db_path,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        defaults_path=env.config,
        kits=load_kits(),
        fm_check=lambda: False,
    )
    real_step = svc.step
    calls = []

    def flaky_step() -> float:
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_step()

    svc.step = flaky_step  # type: ignore[method-assign]
    svc.start()
    try:
        _wait_for(lambda: any("database is locked" in line.text for line in svc.status().log))
        svc.wake()  # skip the pause before the retry
        _wait_for(lambda: svc.status().state == "idle" and svc.status().done == 4)
    finally:
        svc.stop(timeout=10)


def test_an_idle_worker_says_what_it_holds_back(env: Env) -> None:
    """The user's report (2026-11-11): a group B job sat in the queue, the worker said
    "the queue is empty", and Generate now did nothing."""
    with transaction(env.conn):
        set_overrides(env.conn, {"schedule.auto_groups": ["a"]}, env.config)
    svc = env.service()
    run_until_idle(svc)
    status = svc.status()
    assert status.state == "idle"
    assert "1 job(s) in group B are not drawn automatically" in status.detail
    assert "Generate now" in status.detail
    assert (status.reason, status.values) == ("held", {"count": 1, "groups": "B"})
    svc.generate_now()
    svc.step()
    assert env.drawn()[-1] == (B_NEWGEN, "initial")
    run_until_idle(svc)
    assert svc.status().detail == "the queue is empty"
    assert svc.status().reason == "queue_empty"


# --- Phase 7b: in a worker process, the loop ends wherever the GPU must be let go of -----------


@dataclass
class RecordingLink:
    """Stands in for worker_process.ChildLink."""

    lines: list[LogLine] = field(default_factory=list)
    statuses: list[WorkerStatus] = field(default_factory=list)
    exits: list[Exit] = field(default_factory=list)

    def line(self, line: LogLine) -> None:
        self.lines.append(line)

    def status(self, read) -> None:  # type: ignore[no-untyped-def]
        self.statuses.append(read())

    def generate_now_finished(self, request_id: int) -> None:
        pass

    def exit(self, ex: Exit) -> None:
        self.exits.append(ex)


def test_in_a_worker_process_a_gpu_fault_ends_the_loop(env: Env) -> None:
    env.gpu.fail_first_render = _illegal_access()
    link = RecordingLink()
    svc = env.service(link=link, generate_now=True)
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "fault"
    assert svc.exit.job is not None and svc.exit.job.unique_id == MINE_2
    assert "illegal memory access" in (svc.exit.message or "")
    assert svc._stop.is_set()
    assert env.queued()[0][0] == MINE_2  # back in the queue for the next process
    status = svc.status()
    assert status.state == "gpu-fault" and "start it again" not in status.detail
    assert status.generate_now and not status.paused  # left for the next process
    assert [line.level for line in link.lines if "GPU fault: " in line.text] == ["error"]
    assert not any("drawing stopped" in line.text for line in link.lines)
    assert link.statuses[-1].state == "gpu-fault"


def test_in_a_worker_process_a_job_error_ends_the_loop(env: Env) -> None:
    env.gpu.fail_first_render = RuntimeError("CUDA out of memory")
    svc = env.service(link=RecordingLink())
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "error"
    assert svc.exit.job is not None and svc.exit.job.unique_id == MINE_2
    assert "CUDA out of memory" in (svc.exit.message or "")
    assert env.queued()[0][0] == MINE_2


@pytest.mark.parametrize("fatal", [False, True])
def test_tagger_offload_failure_while_retrying_a_worker_pass(
    env: Env, monkeypatch: pytest.MonkeyPatch, fatal: bool
) -> None:
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    link = RecordingLink()
    svc = env.service(link=link)
    assert svc.step() == 0

    def fail_offload(keep: bool) -> None:
        assert not keep
        raise _illegal_access() if fatal else RuntimeError("tagger offload failed")

    monkeypatch.setattr(env.gpu.taggers[0], "set_keep_on_gpu", fail_offload, raising=False)
    step = svc.step
    passes = 0

    def fail_first_pass() -> float:
        nonlocal passes
        passes += 1
        if passes == 1:
            raise sqlite3.OperationalError("database is locked")
        try:
            return step()
        finally:
            svc.stop()

    monkeypatch.setattr(svc, "step", fail_first_pass)
    svc.wake()  # skip the retry delay
    svc.run()

    retries = [status for status in link.statuses if status.reason == "retrying"]
    if fatal:
        assert svc.exit is not None and svc.exit.reason == "fault" and svc.exit.job is None
        assert "illegal memory access" in (svc.exit.message or "")
        assert not retries and passes == 1 and svc.status().done == 1
    else:
        assert svc.exit is None and passes == 2 and svc.status().done == 2
        assert retries and "database is locked" in retries[0].values["error"]
        assert any("tagger offload failed" in line.text for line in link.lines)
        assert len(env.gpu.taggers) == 2 and env.gpu.taggers[0].closed == 1


@pytest.mark.parametrize("interrupt", ["pause", "error", "fault"])
def test_last_job_is_counted_and_published_before_idle_tagger_offload(
    env: Env, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    svc = env.service(link=RecordingLink())
    # The first job clears the pending publication. The second is the last job in the queue.
    assert svc.step() == 0
    env.conn.execute(
        "UPDATE jobs SET status = 'cancelled' WHERE status = 'queued' AND unique_id != ?", (MINE,)
    )

    at_offload = []
    exit_codes = []

    def interrupt_offload(keep: bool) -> None:
        if not keep:
            path = env.conn.execute(
                "SELECT published_path FROM images WHERE unique_id = ? AND is_current", (MINE,)
            ).fetchone()[0]
            at_offload.append((svc._drawing, svc.status().done, path))
            if interrupt == "pause":
                svc.pause(exit_codes.append)
            elif interrupt == "fault":
                raise _illegal_access()
            else:
                raise RuntimeError("tagger offload failed")

    monkeypatch.setattr(env.gpu.taggers[0], "set_keep_on_gpu", interrupt_offload, raising=False)
    assert (svc.step() > 0) == (interrupt == "fault")
    job_status, published = env.conn.execute(
        "SELECT jobs.status, images.published_path FROM jobs JOIN images USING (career_id, unique_id)"
        " WHERE images.unique_id = ? AND images.is_current",
        (MINE,),
    ).fetchone()
    assert job_status == "done" and Path(published).is_file()
    assert at_offload == [(False, 2, published)]
    assert (svc.status().done, svc.status().failed) == (2, 0)
    if interrupt == "pause":
        assert not exit_codes and svc.status().paused
        assert svc.step() > 0 and svc.exit is not None and svc.exit.reason == "paused"
    elif interrupt == "fault":
        assert svc.exit is not None and svc.exit.reason == "fault" and svc.exit.job is None
    else:
        assert svc.exit is None and not svc.status().paused
        assert any("tagger offload failed" in line.text for line in svc.status().log)


def test_in_a_worker_process_pause_publishes_and_ends_the_loop(env: Env) -> None:
    svc = env.service(link=RecordingLink())
    assert svc.step() == 0.0 and svc.exit is None
    svc.pause()
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "paused"
    assert not svc.status().models_loaded
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot"
    assert len(list(pack.glob("*/*.png"))) == 1


def test_pause_after_selecting_a_job_prevents_it_from_starting(env: Env) -> None:
    svc = env.service(link=RecordingLink())

    def pause_during_fm_check() -> bool:
        svc.pause()
        return False

    svc._fm_check = pause_during_fm_check
    waiting = env.queued()
    assert svc.step() == 0.0
    assert svc.status().paused and svc.exit is None
    assert svc.step() > 0.0
    assert svc.exit is not None and svc.exit.reason == "paused"
    assert env.gpu.renderers == [] and env.drawn() == []
    assert env.queued() == waiting


def test_in_a_worker_process_freeing_the_gpu_ends_the_loop(env: Env) -> None:
    svc = env.service(link=RecordingLink())
    svc.step()
    env.fm[0] = True  # FM27 starts while the model is loaded
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "freed"
    # The next process has loaded nothing: it waits for FM27 and stays.
    fresh = env.service(link=RecordingLink())
    assert fresh.step() == FM_POLL_SECONDS
    assert fresh.exit is None and fresh.status().state == "waiting"


@pytest.mark.parametrize("reason", ["models_missing", "fm_running"])
def test_freeing_the_gpu_survives_a_transient_publication_error(
    env: Env, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    ready = True
    svc = env.service(link=RecordingLink(), models_ready=lambda _: ready)
    worker = svc._worker_for(env.conn)
    assert worker is not None

    def locked():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(worker, "publish", locked)
    # Commit a portrait, leaving its publication pending while the database is locked.
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        svc.step()
    assert svc.status().models_loaded

    ready = reason != "models_missing"
    env.fm[0] = reason == "fm_running"
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        svc.step()
    assert svc.exit is not None and svc.exit.reason == "freed"
    assert not svc.status().models_loaded

    fresh = env.service(link=RecordingLink(), models_ready=lambda _: ready)
    assert fresh.step() == FM_POLL_SECONDS and fresh.exit is None
    assert fresh.status().reason == reason
    published = env.conn.execute("SELECT published_path FROM images").fetchone()[0]
    assert Path(published).is_file()


def test_in_a_worker_process_an_empty_queue_ends_the_loop_after_a_while(env: Env) -> None:
    svc = env.service(link=RecordingLink())
    run_until_idle(svc)
    assert svc.exit is None
    env.clock.advance(IDLE_UNLOAD_SECONDS)
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "freed"
    fresh = env.service(link=RecordingLink())
    env.clock.advance(IDLE_UNLOAD_SECONDS)
    fresh.step()
    fresh.step()
    assert fresh.exit is None  # nothing loaded, nothing to free


def test_in_a_worker_process_pause_ends_the_loop_with_no_career_or_another_worker(
    env: Env, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    empty = WorkerService(
        settings.paths.db_path.with_name("empty.db"),
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        defaults_path=config_file,
        kits=load_kits(),
        link=RecordingLink(),
    )
    empty.step()
    assert empty.exit is None
    empty.pause()
    empty.step()
    assert empty.exit is not None and empty.exit.reason == "paused"

    svc = env.service(link=RecordingLink())
    svc.pause()
    with worker_lock(env.settings.paths.data_dir):  # another worker holds the GPU
        svc.run()  # returns at once instead of waiting for it
    assert svc.exit is not None and svc.exit.reason == "paused"


def test_in_a_worker_process_a_crash_of_the_loop_says_so(env: Env) -> None:
    svc = env.service(link=RecordingLink())

    def broken(conn: sqlite3.Connection) -> None:
        raise sqlite3.DatabaseError("file is not a database")

    svc._requeue_stale = broken  # type: ignore[method-assign]
    svc.run()
    assert svc.exit is not None and svc.exit.reason == "crashed"
    assert "file is not a database" in (svc.exit.message or "")


def test_in_a_worker_process_the_link_hears_each_line_and_change_once(env: Env) -> None:
    link = RecordingLink()
    svc = env.service(link=link)
    svc.step()
    assert any(line.text.endswith("Mine Two (1002), initial A") for line in link.lines)
    assert all(re.fullmatch(r"\d\d:\d\d:\d\d", line.time) for line in link.lines)
    assert link.statuses[-1].done == 1
    # Without a link nothing is sent and nothing ends.
    plain = env.service()
    plain.step()
    plain.pause()
    plain.step()
    assert plain.exit is None and not plain._stop.is_set()


# --- Phase 4: the save watcher, career packs and the exit test -------------------------------


class SwitchableSource:
    """What the "game" has written: the snapshot to return, or an error to raise."""

    def __init__(self, snap: Snapshot | Exception) -> None:
        self.snap = snap
        self.loads = 0

    def load(self, path: Path) -> Snapshot:
        self.loads += 1
        if isinstance(self.snap, Exception):
            raise self.snap
        return self.snap


@dataclass
class Watch:
    env: Env
    source: SwitchableSource
    syncer: SyncService
    poller: PollerService
    log: Lines

    def save(self, name: str = "career.fm", mtime: int = 1_800_000_000) -> Path:
        """The game writes a save."""
        games = self.env.settings.paths.games_dir
        games.mkdir(parents=True, exist_ok=True)
        path = games / name
        path.write_bytes(b"save " + str(mtime).encode())
        os.utime(path, (mtime, mtime))
        return path

    def poll_until_synced(self) -> None:
        """Look, wait out the settle time, look again."""
        assert self.poller.step() == 10.0, self.poller.status()
        assert self.poller.status().state == "settling"
        self.env.clock.advance(10)
        self.poller.step()

    def runs(self) -> list[sqlite3.Row]:
        return self.env.conn.execute("SELECT * FROM sync_runs ORDER BY id").fetchall()


@pytest.fixture
def watch(env: Env) -> Watch:
    log = Lines()
    source = SwitchableSource(snapshot(world()))
    syncer = SyncService(
        env.settings.paths.db_path, lambda: source, defaults_path=env.config, log=log
    )
    poller = PollerService(
        env.settings.paths.db_path,
        syncer,
        defaults_path=env.config,
        settle_seconds=10.0,
        clock=env.clock,
        conn=env.conn,
    )
    return Watch(env, source, syncer, poller, log)


def mapped(env: Env, key: str) -> set[int]:
    import re

    path = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / key / "config.xml"
    return (
        {int(x) for x in re.findall(r'from="(\d+)"', path.read_text())} if path.exists() else set()
    )


def test_the_watcher_syncs_a_new_save_once_and_only_once(watch: Watch) -> None:
    assert watch.poller.step() == 60.0  # no save yet
    assert (watch.poller.status().state, watch.poller.status().reason) == ("no save", "no_save")
    before = len(watch.runs())
    watch.save()
    watch.poll_until_synced()
    runs = watch.runs()
    assert len(runs) == before + 1
    assert (runs[-1]["trigger"], runs[-1]["save_mtime"], runs[-1]["error"]) == (
        "poller",
        1_800_000_000.0,
        None,
    )
    # A code and values the Log page words (Phase 17i), the English line kept for the report.
    from datetime import datetime

    saved = datetime.fromtimestamp(1_800_000_000).strftime("%Y-%m-%d %H:%M")
    status = watch.poller.status()
    assert (status.state, status.reason) == ("synced", "synced")
    assert status.values == {"name": "career.fm", "saved": saved}
    assert any(line.startswith("Synced career.fm") for line in watch.log)
    # Nothing new: later looks do not read it again, nor does a restarted watcher.
    watch.poller.step()
    status = watch.poller.status()
    assert (status.reason, status.values) == ("synced", {"name": "career.fm", "saved": saved})
    assert status.detail == f"newest save career.fm (saved {saved}) is synced"
    for _ in range(3):
        assert watch.poller.step() == 60.0
    fresh = PollerService(
        watch.env.settings.paths.db_path,
        watch.syncer,
        defaults_path=watch.env.config,
        clock=watch.env.clock,
        conn=watch.env.conn,
    )
    fresh.step()
    assert len(watch.runs()) == before + 1 and watch.source.loads == 1
    assert "is synced" in fresh.status().detail
    # The next save is read again.
    watch.save(mtime=1_800_000_600)
    watch.poll_until_synced()
    assert len(watch.runs()) == before + 2


def test_the_watcher_leaves_a_save_alone_while_it_is_being_written(watch: Watch) -> None:
    watch.save(mtime=1_800_000_000)
    assert watch.poller.step() == 10.0
    watch.env.clock.advance(10)
    watch.save(mtime=1_800_000_005)  # still being written
    assert watch.poller.step() == 10.0 and watch.source.loads == 0
    watch.env.clock.advance(10)
    watch.poller.step()
    assert watch.source.loads == 1


def test_facepack_install_edit_and_removal_publish_without_another_save(watch: Watch) -> None:
    from support.photos import config_xml

    env = watch.env
    set_overrides(env.conn, {"facepacks.ignore_at_my_club": False}, env.config)
    watch.save()
    watch.poll_until_synced()
    run_until_idle(env.service())
    key = load_career(env.conn).key
    pack = env.settings.paths.graphics_dir / "kitshot" / key
    external = env.settings.paths.graphics_dir / "new" / "portraits"
    external.mkdir(parents=True)
    mapping = external / "config.xml"
    pic = external / "face.png"
    pic.write_bytes(b"external")
    history, runs = env.drawn(), len(watch.runs())

    def check(covered: int, visible: int) -> None:
        watch.poller.step()
        xml = (pack / "config.xml").read_text()
        for alias in ("", "r-"):
            assert f"/person/{alias}{covered}/portrait" not in xml
            assert f"/person/{alias}{visible}/portrait" in xml
        assert not (pack / f"{covered}.png").exists() and (pack / f"{visible}.png").is_file()
        assert env.drawn() == history and len(watch.runs()) == runs and watch.source.loads == 1
        assert pic.read_bytes() == b"external"

    mapping.write_bytes(config_xml(MINE))
    check(MINE, MINE_2)
    mapping.write_bytes(config_xml(MINE_2, 999))
    check(MINE_2, MINE)
    mapping.unlink()
    watch.poller.step()
    assert mapped(env, key) >= {MINE, MINE_2}
    assert env.drawn() == history and len(watch.runs()) == runs and watch.source.loads == 1


@pytest.mark.parametrize("already_scanned", [True, False])
def test_failed_facepack_read_retries_without_a_save(
    watch: Watch, monkeypatch: pytest.MonkeyPatch, already_scanned: bool
) -> None:
    from support.photos import catalog, config_xml

    from kitshot.datasource.photos import CATALOG_DIR, CATALOG_FILE, CATALOG_HASH
    from kitshot.persistence import photo_index

    env = watch.env
    set_overrides(env.conn, {"facepacks.ignore_at_my_club": False}, env.config)
    native = env.settings.paths.fm_install_dir / CATALOG_DIR
    native.mkdir(parents=True)
    (native / CATALOG_HASH).write_text("1")
    (native / CATALOG_FILE).write_bytes(catalog(STAR))
    if already_scanned:
        watch.save()
        watch.poll_until_synced()
    mapping = env.settings.paths.graphics_dir / "pack" / "config.xml"
    mapping.parent.mkdir(parents=True)
    mapping.write_bytes(config_xml(MINE_2))
    read = Path.read_bytes

    def locked(path: Path) -> bytes:
        if path == mapping:
            raise PermissionError("pack is being installed")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", locked)
        watch.poller.step()
        assert photo_index.stored_state(env.conn)["facepack_incomplete"]
        assert env.queued() == []
    watch.poller.step()
    assert not photo_index.stored_state(env.conn).get("retry")
    assert MINE in {uid for uid, *_ in env.queued()}
    assert MINE_2 not in {uid for uid, *_ in env.queued()}
    assert STAR not in {uid for uid, *_ in env.queued()}
    assert photo_index.status(env.conn).coverage_known
    assert watch.source.loads == int(already_scanned)


def test_syncing_an_older_career_refreshes_the_active_careers_photo_protection(
    watch: Watch,
) -> None:
    from support.photos import config_xml

    env = watch.env
    set_overrides(env.conn, {"facepacks.ignore_at_my_club": False}, env.config)
    watch.save()
    watch.poll_until_synced()
    active = env.cid
    assert MINE in {uid for uid, *_ in env.queued()}
    mapping = env.settings.paths.graphics_dir / "new-pack" / "config.xml"
    mapping.parent.mkdir(parents=True)
    mapping.write_bytes(config_xml(MINE))
    watch.source.snap = snapshot([player(5001)], career="two", file_name="two.fm")
    older = watch.save("two.fm", mtime=1_700_000_000)
    assert watch.syncer.run(older) == "synced"
    assert env.cid == active and len(watch.runs()) == 3
    assert MINE not in {uid for uid, *_ in env.queued()}


def test_first_failed_pack_scan_withdraws_confirmed_native_portrait(
    watch: Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    from support.photos import catalog, config_xml

    from kitshot.datasource.photos import CATALOG_DIR, CATALOG_FILE, CATALOG_HASH
    from kitshot.persistence import photo_index

    env = watch.env
    set_overrides(env.conn, {"facepacks.ignore_at_my_club": False}, env.config)
    run_until_idle(env.service())
    key = load_career(env.conn).key
    assert MINE in mapped(env, key) and photo_index.status(env.conn) is None
    native = env.settings.paths.fm_install_dir / CATALOG_DIR
    native.mkdir(parents=True)
    (native / CATALOG_HASH).write_text("1")
    (native / CATALOG_FILE).write_bytes(catalog(MINE))
    external = env.settings.paths.graphics_dir / "external" / "config.xml"
    external.parent.mkdir()
    external.write_bytes(config_xml(MINE_2))
    read = Path.read_bytes

    def locked(path: Path) -> bytes:
        if path == external:
            raise PermissionError("locked mapping")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", locked)
        watch.poller.step()
        status = photo_index.status(env.conn)
        assert status.game_known and not status.facepack_complete
        pack = env.settings.paths.graphics_dir / "kitshot" / key
        xml = (pack / "config.xml").read_text()
        assert all(f"/person/{prefix}{MINE}/portrait" not in xml for prefix in ("", "r-"))
        assert not (pack / f"{MINE}.png").exists()
    watch.poller.step()
    assert photo_index.status(env.conn).coverage_known
    assert {MINE, MINE_2}.isdisjoint(mapped(env, key))
    assert watch.source.loads == 0


def test_an_unsupported_build_is_reported_once_and_the_queue_is_kept(watch: Watch) -> None:
    from kitshot.datasource.base import UnsupportedSaveError

    queued = watch.env.queued()
    watch.source.snap = UnsupportedSaveError(
        "FM27 build 27.2.0+999 cannot be read by fmsave 0.11.0", build="27.2.0+999"
    )
    watch.save()
    watch.poll_until_synced()
    run = watch.runs()[-1]
    assert (run["unsupported"], run["build"], run["save_mtime"]) == (1, "27.2.0+999", 1.8e9)
    status = watch.syncer.status()
    assert status.unsupported and "27.2.0+999" in (status.error or "")
    assert any("bump the pin" in line for line in watch.log.at("error"))
    poller = watch.poller.status()
    assert (poller.state, poller.reason, poller.values) == (
        "error",
        "unsupported",
        {"name": "career.fm"},
    )
    # Not tried again until the game writes a new save.
    watch.poller.step()
    assert watch.source.loads == 1
    poller = watch.poller.status()
    assert "its game build is not supported" in poller.detail
    assert (poller.reason, poller.values) == ("unsupported", {"name": "career.fm"})
    assert watch.env.queued() == queued  # existing jobs and pictures stay


def test_a_save_still_being_copied_is_tried_again(
    watch: Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.datasource import snapshots
    from kitshot.datasource.base import SaveBusyError

    real = snapshots.copy_snapshot
    calls: list[int] = []

    def busy_once(*args: object, **kw: object) -> Path:
        calls.append(1)
        if len(calls) == 1:
            raise SaveBusyError("career.fm kept changing while it was copied; is FM27 saving?")
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(snapshots, "copy_snapshot", busy_once)
    watch.save()
    watch.poll_until_synced()
    assert watch.runs()[-1]["save_mtime"] is None  # recorded, but not "dealt with"
    assert "trying again" in watch.poller.status().detail
    watch.poll_until_synced()
    assert watch.runs()[-1]["error"] is None and watch.source.loads == 1


def test_the_watcher_waits_for_a_sync_started_by_hand(watch: Watch) -> None:
    watch.save()
    watch.poller.step()
    watch.env.clock.advance(10)
    assert watch.syncer._claim("sync now")  # "Sync now" is running
    assert watch.poller.step() == 10.0
    assert watch.source.loads == 0 and "by hand" in watch.poller.status().detail


def test_a_newer_save_of_another_career_switches_the_pack(watch: Watch) -> None:
    env = watch.env
    svc = env.service()
    run_until_idle(svc)
    one = load_career(env.conn)
    assert one is not None and mapped(env, one.key) == {MINE, MINE_2, A_NEWGEN, B_NEWGEN}

    # The user starts or loads another career and saves it.
    other = [player(5001, name="Other Mine", age=24), player(5002, name="Other Two", age=31)]
    watch.source.snap = snapshot(other, career="two", file_name="two.fm")
    watch.save("two.fm")
    watch.poll_until_synced()
    two = load_career(env.conn)
    assert two is not None and two.key != one.key
    assert mapped(env, one.key) == set()  # FM27 no longer shows career one's pictures
    assert any("unmapped" in line for line in watch.log)

    run_until_idle(svc)
    assert any("Now working on career" in line.text for line in svc.status().log)
    assert mapped(env, two.key) == {5001, 5002} and mapped(env, one.key) == set()
    pack_one = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / one.key
    assert (pack_one / f"{MINE}.png").is_file()  # kept: switching back is a config change

    # Back to career one: its save is written again.
    watch.source.snap = snapshot(world())
    watch.save("career.fm", mtime=1_800_001_000)
    watch.poll_until_synced()
    assert load_career(env.conn).key == one.key  # type: ignore[union-attr]
    assert mapped(env, one.key) == {MINE, MINE_2, A_NEWGEN, B_NEWGEN}
    assert mapped(env, two.key) == set()


def test_exit_test_play_save_quit_and_the_pictures_are_there(watch: Watch) -> None:
    """Phase 4 exit test, without the game: FM27 runs, the user saves after youth intake
    and quits; with no manual step the new players are drawn (the intake first) and
    published before the next launch."""
    from datetime import date

    env = watch.env
    svc = env.service()
    run_until_idle(svc)  # the career so far is drawn
    cid = env.cid
    env.fm[0] = True  # the user is playing

    youth = [NEWGEN + 50 + i for i in range(3)]
    star = NEWGEN + 60  # a new newgen elsewhere who now qualifies for B
    later = [
        *world(),
        *(player(uid, name=f"Youth {uid}", ca=40, pa=120, age=15) for uid in youth),
        player(star, name="Rival Star", ca=120, pa=160, club_id=RIVAL),
    ]
    watch.source.snap = snapshot(later, game_date=date(2026, 3, 20))
    watch.save(mtime=1_800_000_000)
    watch.poll_until_synced()  # synced while the game runs
    assert any("My club: 3 new players." in line for line in watch.log)
    assert svc.step() == FM_POLL_SECONDS and svc.status().state == "waiting"
    drawn_before = len(env.drawn())

    env.fm[0] = False  # the user quits
    run_until_idle(svc)
    new = env.drawn()[drawn_before:]
    assert {uid for uid, _ in new[:3]} == set(youth)  # the intake first
    assert new[3] == (star, "initial")
    assert mapped(env, load_career(env.conn).key) >= {*youth, star}  # type: ignore[union-attr]
    assert env.cid == cid and env.queued() == []


def test_serve_publishes_once_at_start(env: Env) -> None:
    """Pictures drawn but not published (or forgotten by the 3:4 migration) are published by
    the first idle pass, without waiting for a new picture."""
    run_until_idle(env.service())
    key = load_career(env.conn).key  # type: ignore[union-attr]
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / key
    for png in pack.glob("*.png"):
        png.unlink()
    env.conn.execute("UPDATE images SET published_path = NULL")
    renders = env.gpu.renders
    again = env.service()
    assert again.step() > 0 and again.status().state == "idle"
    assert len(list(pack.glob("*.png"))) == 4 and env.gpu.renders == renders  # nothing drawn


# --- Phase 5: updates for tracked players -----------------------------------------------------


def test_exit_test_transfer_and_release_are_redrawn_with_no_manual_step(watch: Watch) -> None:
    """Phase 5 exit test, without the game. A group A player transferred to my club gets a
    new-kit picture from the same sheet, with the old picture as a reference; an academy
    newgen who is released stays tracked in group B and is re-drawn at B quality in the kit
    of the next club they join, and not while a free agent."""
    import json

    from factories import MY_CLUB, RIVAL_2
    from PIL import Image

    env = watch.env
    academy = NEWGEN + 70
    youngster = player(academy, name="Academy", ca=60, pa=130, age=18, home_grown=(MY_CLUB,))

    def save(players: list, mtime: int) -> None:
        watch.source.snap = snapshot(players)
        watch.save(mtime=mtime)
        watch.poll_until_synced()

    svc = env.service()
    save([*world(), youngster], 1_800_000_000)
    run_until_idle(svc)
    first = {uid: img for uid, img in current_pictures(env).items()}
    assert first[A_NEWGEN]["club_id"] == ABROAD and first[academy]["group_name"] == "a"

    # A_NEWGEN signs for my club; the academy player is released.
    moved = [p for p in world() if p.unique_id != A_NEWGEN]
    signed = player(A_NEWGEN, name="A Newgen", ca=160, pa=170, club_id=MY_CLUB)
    released = player(academy, name="Academy", ca=60, pa=130, age=18, club_id=None,
                      home_grown=(MY_CLUB,))  # fmt: skip
    save([*moved, signed, released], 1_800_000_100)
    run_until_idle(svc)
    now = current_pictures(env)
    kit = now[A_NEWGEN]
    assert (kit["reason"], kit["group_name"], kit["club_id"]) == ("kit", "a", MY_CLUB)
    assert kit["traits_version"] == first[A_NEWGEN]["traits_version"] == 1  # the same character
    reference = json.loads(kit["render"])["reference"]
    assert reference["used"] and reference["image_id"] == first[A_NEWGEN]["id"]
    row = env.conn.execute(
        "SELECT group_name, tracked FROM players WHERE unique_id = ?", (academy,)
    ).fetchone()
    assert tuple(row) == ("b", 1)  # dropped to B, still tracked
    assert now[academy]["id"] == first[academy]["id"]  # a free agent: no kit to draw yet

    # The academy player joins a club in my league.
    joined = player(academy, name="Academy", ca=60, pa=130, age=18, club_id=RIVAL_2,
                    home_grown=(MY_CLUB,))  # fmt: skip
    save([*moved, signed, joined], 1_800_000_200)
    run_until_idle(svc)
    redrawn = current_pictures(env)[academy]
    assert (redrawn["reason"], redrawn["group_name"], redrawn["club_id"]) == ("kit", "b", RIVAL_2)
    assert redrawn["traits_version"] == 1
    assert json.loads(redrawn["render"])["reference"] is None  # not at my club: no reference
    key = load_career(env.conn).key  # type: ignore[union-attr]
    with Image.open(
        env.settings.paths.fm_user_dir / "graphics" / "kitshot" / key / f"{academy}.png"
    ) as im:
        assert im.size == (576, 768)  # group B's size, 3:4
    assert academy in mapped(env, key) and env.queued() == []


def current_pictures(env: Env) -> dict[int, sqlite3.Row]:
    return {
        r["unique_id"]: r for r in env.conn.execute("SELECT * FROM images WHERE is_current = 1")
    }


def test_one_encoder_trip_serves_the_jobs_drawn_one_step_at_a_time(env: Env) -> None:
    svc = env.service()
    svc.step()
    (renderer,) = env.gpu.renderers
    assert [len(trip) for trip in renderer.trips] == [4]  # this job and the three queued
    manual.generate(env.conn, env.cid, [STAR], env.settings)  # asked for meanwhile
    run_until_idle(svc)
    assert len(env.drawn()) == 5
    assert len(renderer.trips) == 2  # only the new request needed another trip
    assert renderer.trips[1][0] == renderer.prompts[3]  # drawn next: manual requests come first


def test_missing_models_are_a_setup_state_not_an_error(env: Env) -> None:
    """Phase 10b: with the models not downloaded the worker waits and loads nothing; once the
    download has finished it draws."""
    present = [False]
    asked: list[str] = []
    svc = env.service(models_ready=lambda model: asked.append(model) or present[0])
    assert svc.step() == FM_POLL_SECONDS
    status = svc.status()
    assert status.state == "setup" and "not downloaded" in status.detail
    assert "4 job(s) wait" in status.detail
    assert (status.reason, status.values) == ("models_missing", {"count": 4})
    assert status.last_error is None and not status.paused
    assert env.gpu.renderers == [] and env.drawn() == []
    present[0] = True
    assert svc.step() == 0.0
    assert env.drawn() == [(MINE_2, "initial")]
    assert set(asked) == {"animagine"}  # the selected model's files (Phase 15e)


def test_the_models_check_follows_the_selected_model(env: Env) -> None:
    """Phase 15e: the files asked about are those of `style.model` as saved before the job."""
    asked: list[str] = []
    svc = env.service(models_ready=lambda model: asked.append(model) or model == "animagine")
    set_overrides(env.conn, {"style.model": "realvis"}, env.config)
    assert svc.step() == FM_POLL_SECONDS
    assert asked == ["realvis"] and svc.status().reason == "models_missing"
    assert env.gpu.renderers == [] and env.drawn() == []
    set_overrides(env.conn, {"style.model": "animagine"}, env.config)
    assert svc.step() == 0.0
    assert asked == ["realvis", "animagine"] and len(env.drawn()) == 1


def test_switching_to_a_model_not_downloaded_frees_the_one_loaded(env: Env) -> None:
    """With one model loaded and jobs waiting, choosing a model whose files are missing frees
    the GPU at once: the loaded model is not kept while the download is awaited."""
    svc = env.service(models_ready=lambda model: model == "animagine")
    assert svc.step() == 0.0
    assert svc.status().models_loaded
    set_overrides(env.conn, {"style.model": "realvis"}, env.config)
    assert svc.step() == FM_POLL_SECONDS
    status = svc.status()
    assert status.reason == "models_missing" and not status.models_loaded
    (renderer,) = env.gpu.renderers
    assert renderer.closed


def test_an_empty_queue_does_not_ask_for_the_models(env: Env) -> None:
    asked = []
    svc = env.service(models_ready=lambda model: asked.append(1) or True)
    run_until_idle(svc)
    n = len(asked)
    assert svc.step() > 0 and svc.status().state == "idle"
    assert len(asked) == n  # nothing to draw: nothing asked


# --- Phase 12c: the state as a reason code the pages word in their language ----------------


def test_each_state_says_why_as_a_code_with_its_values_and_since_when(env: Env) -> None:
    env.fm[0] = True
    svc = env.service()
    svc.step()
    first = svc.status()
    assert (first.state, first.reason, first.values) == ("waiting", "fm_running", {"count": 4})
    assert first.since is not None and first.since.endswith("+00:00")
    svc.step()
    assert svc.status().since == first.since  # the same wait goes on: the same start
    env.fm[0] = None
    svc.step()
    assert svc.status().reason == "fm_unknown"
    svc.pause()
    svc.step()
    assert (svc.status().state, svc.status().reason) == ("paused", "paused")


def test_a_job_is_drawing_with_its_name_kind_and_group_then_next_job(env: Env) -> None:
    link = RecordingLink()
    svc = env.service(link=link)
    svc.step()
    drawing = [s for s in link.statuses if s.reason == "drawing"]
    assert drawing and drawing[0].values == {"name": "Mine Two", "kind": "initial", "group": "A"}
    assert drawing[0].current is not None and drawing[0].since is not None
    assert svc.status().reason == "next_job"


def test_every_reason_the_worker_gives_is_known() -> None:
    """Each `reason="..."` the worker and its process proxy set is in WORKER_REASONS, which the
    message catalog's contract test words in both languages."""
    used: set[str] = set()
    for name in ("worker_service.py", "worker_process.py"):
        source = (ROOT / "src" / "kitshot" / "runtime" / name).read_text(encoding="utf-8")
        used |= set(re.findall(r'reason="([a-z_]+)"', source))
        used |= set(re.findall(r'_mark\(\s*"[a-z-]+",\s*[^,]+,\s*"([a-z_]+)"', source))
        used |= set(re.findall(r'"fm_running" if running else "([a-z_]+)"', source))
    assert used and used <= set(WORKER_REASONS), sorted(used - set(WORKER_REASONS))
    assert {"fm_running", "fm_unknown", "starting", "restarting", "gave_up"} <= used


# -- Skip current (Phase 17m, D8) --------------------------------------------------------------


class SkipWhileDrawing(FakeRenderer):
    """Calls `act` once, while its first picture is being drawn."""

    def __init__(self, act) -> None:  # type: ignore[no-untyped-def]
        super().__init__()
        self.act = act

    def render(self, *args, **kw):  # type: ignore[no-untyped-def]
        act, self.act = self.act, None
        if act is not None:
            act()
        return super().render(*args, **kw)


class Ended(BaseException):
    """What `os._exit` does to the test's thread: nothing after it runs."""


def queue_order(env: Env) -> list[int]:
    return [
        r[0]
        for r in env.conn.execute(
            "SELECT unique_id FROM jobs WHERE status = 'queued' ORDER BY skipped, tier, rank, id"
        )
    ]


def test_skip_in_a_thread_drops_the_picture_and_draws_it_after_the_rest(env: Env) -> None:
    asked: list[bool] = []
    env.gpu.renderer = lambda _model="animagine": SkipWhileDrawing(  # type: ignore[method-assign]
        lambda: asked.append(svc.skip(svc.status().current.id))  # type: ignore[union-attr]
    )
    svc = env.service()
    assert queue_order(env)[0] == MINE_2
    assert not svc.skip(12345)  # nothing is drawn yet
    assert svc.step() == 0.0 and asked == [True]
    assert env.drawn() == []  # the picture under way was dropped, not stored
    assert queue_order(env)[-1] == MINE_2
    assert "Skipped Mine Two: drawn again after the rest of the queue." in [
        line.text for line in svc.status().log
    ]
    run_until_idle(svc)
    assert [uid for uid, _ in env.drawn()][-1] == MINE_2


def test_skip_in_a_worker_process_says_why_and_ends_it_at_once(env: Env) -> None:
    link = RecordingLink()
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        raise Ended

    def skip() -> None:
        job = svc.status().current
        assert job is not None and not svc.skip(job.id + 1000, exit_now)  # another job
        svc.skip(job.id, exit_now)

    env.gpu.renderer = lambda _model="animagine": SkipWhileDrawing(skip)  # type: ignore[method-assign]
    svc = env.service(link=link)
    with pytest.raises(Ended):
        svc.step()
    assert codes == [5] and [(e.reason, e.job.unique_id) for e in link.exits] == [  # type: ignore[union-attr]
        ("skipped", MINE_2)
    ]
    assert svc.exit is not None and svc.exit.reason == "skipped"
    row = env.conn.execute(
        "SELECT status, skipped, traits_version FROM jobs WHERE unique_id = ?"
        " AND status IN ('queued', 'running')",
        (MINE_2,),
    ).fetchone()
    assert tuple(row) == ("queued", 1, 1)  # behind the rest, with its sheet
    assert env.drawn() == []
    assert "Skipped Mine Two" in link.lines[-1].text
