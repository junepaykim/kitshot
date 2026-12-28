"""FEAT-021 runtime acceptance using real claims, file finalization, and a CPU companion."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from io import BytesIO
from itertools import groupby
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import MY_CLUB, RIVAL, snapshot
from fakes import FakeRenderer, FakeTagger, figure
from support.paths import TESTS

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.planner import TIER_A, TIER_A_MY_CLUB, TIER_B, TIER_C, TIER_MANUAL
from kitshot.core.prompt import Prompt
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.datasource.kits import load_kits
from kitshot.i18n import Translator, catalog
from kitshot.persistence import db, jobs, publication
from kitshot.persistence.settings import load_settings
from kitshot.persistence.sheet_store import load_sheet
from kitshot.pipeline import draw_files, manual, settings_history
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import PRE_ENCODE_JOBS, Worker
from kitshot.platform import procs
from kitshot.runtime.companion_process import CompanionChild
from kitshot.runtime.companion_rpc import RemoteCompanion
from kitshot.runtime.policy import FM_POLL_SECONDS
from kitshot.runtime.report import ReportFacts, build
from kitshot.runtime.worker_service import WorkerService
from kitshot.runtime.worker_wire import status_from_json, status_to_json
from kitshot.setup.hardware import Hardware

QUEUE = JobFilter(manual_always=True)
PRIORITY = 10
WARM = 20
PLAYERS = tuple(range(100, 100 + PRE_ENCODE_JOBS + 4))
COACH, PRESS, REPORTER, ASSISTANT = STAFF_AND_MEDIA = (300, 301, 302, 303)
CUSTOM, EXCLUDED_B, B_PLAYER, C_STAFF, SKIP_C, SKIP_MANUAL, ARRIVAL = range(400, 407)


@dataclass(frozen=True)
class Person:
    uid: int
    rank: int
    tier: int = TIER_A
    group: str = "a"
    staff_job: str | None = None
    media_role: str | None = None
    my_club: bool = False
    skipped: int = 0
    queued: bool = True


@dataclass
class World:
    conn: sqlite3.Connection
    config: Path
    career: Career
    gate: Path
    settings: Settings

    def apply(self, changes: dict) -> Settings:
        saved = settings_history.save(self.conn, changes, defaults_path=self.config)
        assert saved.changed
        self.settings = saved.settings
        return self.settings

    def find(self, uid: int):
        return self.conn.execute(
            "SELECT * FROM images WHERE unique_id=? AND is_current=1", (uid,)
        ).fetchone()

    def drawn(self) -> list[int]:
        return [row[0] for row in self.conn.execute("SELECT unique_id FROM images ORDER BY id")]


@pytest.fixture
def world(config_file: Path, tmp_path: Path) -> Iterator[World]:
    settings = load_settings(defaults_path=config_file)
    settings.paths.fm_user_dir.mkdir(parents=True)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot(), settings, save_file="career.fm")
        career = jobs.load_career(conn)
        assert career is not None
        people = [
            Person(PRIORITY, 0, TIER_MANUAL, "c", my_club=True),
            Person(WARM, 0, TIER_A_MY_CLUB, staff_job="coach", my_club=True),
            *(Person(uid, i // 2) for i, uid in enumerate(PLAYERS)),
            Person(COACH, 100, staff_job="coach"),
            Person(PRESS, 100, media_role="press officer"),
            Person(REPORTER, 100, media_role="journalist"),
            Person(ASSISTANT, 100, media_role="personal assistant"),
            Person(CUSTOM, -10, staff_job="coach"),
            Person(EXCLUDED_B, -20, TIER_B, "b", staff_job="scout"),
            Person(B_PLAYER, -30, TIER_B, "b", my_club=True),
            Person(C_STAFF, -99, TIER_C, "c", staff_job="scout"),
            Person(SKIP_C, -2, TIER_C, "c", skipped=2),
            Person(SKIP_MANUAL, -50, TIER_MANUAL, "a", staff_job="director", skipped=10),
            Person(ARRIVAL, 0, TIER_MANUAL, my_club=True, queued=False),
        ]
        conn.executemany(
            "INSERT INTO players(career_id,unique_id,name,age,ca,pa,club_id,is_newgen,"
            " in_scope,at_my_club,in_my_league,in_continental,academy,group_name,tracked,"
            " is_staff,staff_job,media_role,female)"
            " VALUES (?,?,?,36,140,150,?,0,1,?,1,0,0,?,1,?,?,?,1)",
            [
                (
                    career.id,
                    p.uid,
                    f"Person {p.uid}",
                    MY_CLUB if p.my_club else RIVAL,
                    p.my_club,
                    p.group,
                    p.staff_job is not None,
                    p.staff_job,
                    p.media_role,
                )
                for p in people
            ],
        )
        conn.executemany(
            "INSERT INTO jobs(career_id,unique_id,kind,group_name,manual,tier,rank,status,"
            " target_club_id,target_band,skipped,reason,created_at,updated_at)"
            " VALUES (?,?,'initial',?,?,?,?,'queued',?,'W08',?,'fixture','then','then')",
            [
                (
                    career.id,
                    p.uid,
                    p.group,
                    p.tier == TIER_MANUAL,
                    p.tier,
                    p.rank,
                    MY_CLUB if p.my_club else RIVAL,
                    p.skipped,
                )
                for p in people
                if p.queued
            ],
        )
        upload = BytesIO()
        figure(48, 64).save(upload, "PNG")
        png = upload.getvalue()
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES (?,?,?,?)",
            (career.id, CUSTOM, hashlib.sha256(png).hexdigest(), png),
        )
        yield World(conn, config_file, career, tmp_path / "fail-master", settings)


@dataclass
class Trace:
    service: WorkerService | None = None
    renderers: list[FakeRenderer] = field(default_factory=list)
    events: list[tuple[str, str]] = field(default_factory=list)
    renders: list[tuple[int, str, Prompt, int]] = field(default_factory=list)
    on_load: dict[str, Callable[[], None]] = field(default_factory=dict)
    fail_once: bool = False

    def build(self, key: str) -> FakeRenderer:
        assert all(renderer.closed == 1 for renderer in self.renderers)
        if self.renderers:
            assert self.events[-1] == ("release", "")
        self.events.append(("load", key))
        gate = self.on_load.pop(key, None)
        if gate is not None:
            gate()
        renderer = FakeRenderer(key)
        self.renderers.append(renderer)
        close, render = renderer.close, renderer.render

        def finish():
            self.events.append(("close", key))
            close()

        def draw(prompt, seed, reference=None, **kwargs):
            assert self.service is not None
            current = self.service.status().current
            assert (
                current is not None
                and current.portrait_model(self.service._worker.settings.style) == key
            )
            self.renders.append((current.unique_id, key, prompt, seed))
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("injected interruption")
            return render(prompt, seed, reference, **kwargs)

        renderer.close = finish
        renderer.render = draw
        return renderer

    def attached(self, world, companion, monkeypatch, check=None) -> WorkerService:
        monkeypatch.setattr(
            "kitshot.pipeline.worker.release_free_memory",
            lambda: self.events.append(("release", "")),
        )
        service = WorkerService(
            world.settings.paths.db_path,
            renderer_factory=self.build,
            tagger_factory=FakeTagger,
            defaults_path=world.config,
            kits=load_kits(),
            fm_check=lambda: False,
            conn=world.conn,
            models_ready=check,
            companion=companion,
        )
        self.service = service
        return service


@contextmanager
def endpoint(
    world: World, remote: bool, *, hold_first: bool = False
) -> Iterator[RemoteCompanion | None]:
    if not remote:
        yield None
        return
    world.gate.with_name("release").touch()
    if hold_first:
        world.gate.touch()
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(world.gate.parent)],
        "companion",
        config=world.config,
    )
    with closing(CompanionChild(command, world.settings.paths.db_path)) as child:
        try:
            yield child.remote
        finally:
            world.gate.unlink(missing_ok=True)


def test_companion_preserves_the_admitted_model_and_realism_on_handoff(world):
    # These typed settings are intentionally newer than their flat values. The claim's snapshot
    # must reach the companion and return to the GPU with the resolved policy.
    settings = replace(
        world.settings,
        style=replace(world.settings.style, model="realvis", face_realism="standard"),
    )
    worker = Worker(
        world.conn,
        settings,
        load_kits(),
        world.career,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
    )
    with endpoint(world, True) as cpu:
        assert cpu is not None
        selected = cpu.runnable(world.career.id, QUEUE, 1)[0]
        preview = worker._preview(selected)
        assert preview.model_key == "realvis"
        assert preview.prompt.positive.startswith("Professional studio")
        claimed = cpu.try_claim(
            world.career, selected, draw_files.SheetInputs.for_job(selected, settings)
        )
        assert claimed is not None
        assert (claimed.admitted_model, claimed.admitted_face_realism) == ("realvis", "standard")
        worker.settings = world.settings
        worker.handoff(claimed, [], cpu, publish=False)
        cpu.drain()
        assert cpu.poll()["done"] == 1
        assert worker.resident_model == "realvis"
        row = world.find(selected.unique_id)
        assert (row["prompt"], row["negative_prompt"]) == (
            preview.prompt.positive,
            preview.prompt.negative,
        )
        record = json.loads(row["render"])
        assert record["face_realism"] == "standard" and "face_realism" not in record["effective"]
        assert record["capabilities"]["model"] == "realvis"


def ids(batch: list[Job]) -> list[int]:
    return [job.unique_id for job in batch]


def saved_draw_state(conn: sqlite3.Connection) -> tuple:
    return tuple(
        tuple(map(tuple, conn.execute(f"SELECT * FROM {table} ORDER BY rowid")))
        for table in ("jobs", "traits", "images", "worker_pack_due")
    )


def selection_at_limit(
    worker: Worker, remote: RemoteCompanion | None, monkeypatch: pytest.MonkeyPatch
) -> list[Job]:
    with monkeypatch.context() as m:
        decode = Mock(wraps=jobs.personality_from_json)
        m.setattr(jobs, "personality_from_json", decode)
        inline = worker.runnable(QUEUE, limit=PRE_ENCODE_JOBS)
        assert decode.call_count == len(inline) == PRE_ENCODE_JOBS
    if remote is not None:
        with monkeypatch.context() as m:
            decode = Mock(wraps=draw_files.job_from_wire)
            m.setattr(draw_files, "job_from_wire", decode)
            assert worker.runnable_companion(remote, QUEUE, PRE_ENCODE_JOBS) == inline
            assert decode.call_count == PRE_ENCODE_JOBS
    return inline


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
@pytest.mark.parametrize("mixed", [True, False], ids=["mixed", "inherit"])
def test_role_model_backlog_at_runtime_boundaries(world, monkeypatch, remote, mixed):
    if mixed:
        world.apply({"style.staff_model": "realvis", "style.journalist_model": "realvis"})
    available: set[str] = set()
    checks: list[str] = []
    trace = Trace()
    expected_roles = ("animagine", "realvis", "realvis") if mixed else ("animagine",) * 3
    expected_keys = list(dict.fromkeys(expected_roles))
    assert world.settings.style.role_models() == expected_roles

    def readiness(key):
        checks.append(key)
        return key in available

    hold = remote and mixed
    with endpoint(world, remote, hold_first=hold) as cpu:
        service = trace.attached(world, cpu, monkeypatch, readiness)
        before = saved_draw_state(world.conn)
        assert service.step() == FM_POLL_SECONDS
        assert service.status().reason == "models_missing"
        assert checks == expected_keys and not trace.renderers
        cold_trace = tuple(trace.events)
        if cpu is not None:
            cpu.drain()
        # Startup publication can settle existing pack intent while model files are missing.
        assert saved_draw_state(world.conn)[:3] == before[:3]
        before = saved_draw_state(world.conn)
        worker = service._worker
        assert worker is not None and worker.resident_model is None
        previews = {preview.job.unique_id: preview for preview in worker.preview(QUEUE)}
        assert len(previews) > PRE_ENCODE_JOBS and CUSTOM not in previews
        assert previews[WARM].model_key == expected_roles[1]
        assert previews[PRESS].model_key == expected_roles[1]
        assert previews[ASSISTANT].model_key == expected_roles[1]
        assert previews[REPORTER].model_key == expected_roles[2]
        allowed_prompts = defaultdict(set)
        for preview in previews.values():
            allowed_prompts[preview.model_key].add(preview.prompt)
        assert tuple(trace.events) == cold_trace and saved_draw_state(world.conn) == before
        cold = selection_at_limit(worker, cpu, monkeypatch)
        assert ids(cold) == [PRIORITY, WARM, *PLAYERS[: PRE_ENCODE_JOBS - 2]]

        if hold:

            def release_first_master():
                assert world.gate.is_file()
                assert world.drawn() == []
                assert trace.events[-3:] == [
                    ("close", "animagine"),
                    ("release", ""),
                    ("load", "realvis"),
                ]
                world.gate.unlink()

            trace.on_load["realvis"] = release_first_master

        available.update(expected_keys)
        assert service.step() == 0
        if cpu is not None and not hold:
            cpu.drain()
        assert service.step() == 0
        if cpu is not None:
            cpu.drain()
        assert world.drawn() == [PRIORITY, WARM]
        assert worker.resident_model == expected_roles[1]
        warm = selection_at_limit(worker, cpu, monkeypatch)
        expected_warm = (
            [*STAFF_AND_MEDIA, *PLAYERS[: PRE_ENCODE_JOBS - len(STAFF_AND_MEDIA)]]
            if mixed
            else list(PLAYERS[:PRE_ENCODE_JOBS])
        )
        assert ids(warm) == expected_warm
        club_b = JobFilter(frozenset({"b"}), my_club_only=True, manual_always=True)
        assert ids(worker.runnable(club_b)) == [B_PLAYER, SKIP_MANUAL]
        if cpu is not None:
            assert ids(worker.runnable_companion(cpu, club_b, PRE_ENCODE_JOBS)) == [
                B_PLAYER,
                SKIP_MANUAL,
            ]

            held = cpu.try_claim(
                world.career, warm[0], draw_files.SheetInputs.for_job(warm[0], world.settings)
            )
            assert held is not None
            # A recovery may expose a queued row before the CPU has released its old ticket.
            jobs.release(world.conn, held.id, "interrupted", revision=held.revision)
            excluded = worker.runnable_companion(cpu, QUEUE, PRE_ENCODE_JOBS)
            assert len(excluded) == PRE_ENCODE_JOBS and held.unique_id not in ids(excluded)
            assert excluded == jobs.queued_jobs(
                world.conn,
                world.career.id,
                QUEUE,
                limit=PRE_ENCODE_JOBS,
                role_models=expected_roles,
                resident_model=worker.resident_model,
                exclude_people=(held.unique_id,),
            )
            cpu.abort(held)
            assert ids(worker.runnable_companion(cpu, QUEUE, 1)) == [held.unique_id]

        cancelled = warm[0].unique_id
        method = "runnable_companion" if cpu is not None else "runnable"
        runnable = getattr(worker, method)

        def cancel_after_select(*args, **kwargs):
            batch = runnable(*args, **kwargs)
            assert batch[0].unique_id == cancelled
            world.conn.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (batch[0].id,))
            return batch

        with monkeypatch.context() as m:
            m.setattr(worker, method, cancel_after_select)
            render_count = len(trace.renders)
            assert service.step() == 0
            assert len(trace.renders) == render_count
        assert world.drawn() == [PRIORITY, WARM]

        assert manual.generate(
            world.conn, world.career.id, [ARRIVAL], world.settings, "a"
        ).queued == [ARRIVAL]
        previews.update((preview.job.unique_id, preview) for preview in worker.preview(QUEUE))
        remaining = [
            ARRIVAL,
            *(uid for uid in (*PLAYERS, *STAFF_AND_MEDIA) if uid != cancelled),
            *((EXCLUDED_B, B_PLAYER) if mixed else (B_PLAYER, EXCLUDED_B)),
            C_STAFF,
            SKIP_C,
            SKIP_MANUAL,
        ]
        for uid in remaining:
            assert service.step() == 0
            if cpu is not None:
                cpu.drain()
            assert world.drawn()[-1] == uid, (uid, world.drawn())
        order = [PRIORITY, WARM, *remaining]
        assert world.drawn() == order
        checks.clear()
        assert service.step() > 0 and service.status().state == "idle"
        assert not checks

        expected_loads = [key for key, _ in groupby(previews[uid].model_key for uid in order)]
        assert [key for event, key in trace.events if event == "load"] == expected_loads
        assert [uid for uid, _ in groupby(row[0] for row in trace.renders)] == order
        # A valid lookahead can include a job that is cancelled after it was encoded.
        for preview in previews.values():
            allowed_prompts[preview.model_key].add(preview.prompt)
        trips = [trip for renderer in trace.renderers for trip in renderer.trips]
        assert any(len(trip) > 1 for trip in trips)
        assert len(trips) < len(order)
        for renderer in trace.renderers:
            assert all(
                0 < len(trip) <= PRE_ENCODE_JOBS and set(trip) <= allowed_prompts[renderer.key]
                for trip in renderer.trips
            )
        for row in world.conn.execute("SELECT * FROM images ORDER BY id"):
            preview = previews[row["unique_id"]]
            render = json.loads(row["render"])
            model = IMAGE_MODELS[preview.model_key]
            assert render["capabilities"] == {
                "model": preview.model_key,
                "dialect": model.dialect,
                "photo": model.photo,
                "reference": model.reference,
                "negative": model.negative,
            }
            assert row["model"] == model.repo
            assert (row["prompt"], row["negative_prompt"]) == (
                preview.prompt.positive,
                preview.prompt.negative,
            )
            assert render["shot"].items() >= preview.shot.context().items()
            assert row["gender"] == "woman" and not render["mirrored"]
            assert render["reference"] is None
            assert json.loads(row["check_result"])["passed"] and row["is_current"]

        if mixed:
            previous = world.find(WARM)
            state = saved_draw_state(world.conn)
            pending = publication.pending(world.conn)
            world.apply({"style.staff_model": "same"})
            assert (
                saved_draw_state(world.conn) == state and publication.pending(world.conn) == pending
            )
            assert manual.new_picture(world.conn, world.career.id, WARM, world.settings).queued == [
                WARM
            ]
            blocked = saved_draw_state(world.conn)
            available.remove("realvis")
            checks.clear()
            assert worker.models_loaded
            assert service.step() == FM_POLL_SECONDS
            if cpu is not None:
                cpu.drain()
            assert checks == ["animagine", "realvis"]
            assert service.status().reason == "models_missing" and not worker.models_loaded
            assert saved_draw_state(world.conn) == blocked
            available.add("realvis")

            redraw = worker.preview(QUEUE, 1)[0]
            assert redraw.model_key == "animagine" and redraw.reference_scale is None
            assert service.step() == 0
            if cpu is not None:
                cpu.drain()
            current = world.find(WARM)
            render = json.loads(current["render"])
            assert current["traits_version"] == previous["traits_version"]
            assert (current["model"], render["capabilities"]["model"]) == (
                IMAGE_MODELS["animagine"].repo,
                "animagine",
            )
            assert (current["prompt"], current["negative_prompt"]) == (
                redraw.prompt.positive,
                redraw.prompt.negative,
            )
            assert (
                render["reference"]["why"]
                == f"the current picture was drawn by {previous['model']}"
            )

            assert manual.new_picture(world.conn, world.career.id, WARM, world.settings).queued == [
                WARM
            ]
            control = worker.preview(QUEUE, 1)[0]
            assert (control.model_key, control.reference_scale) == ("animagine", 0.1)
            assert service.step() == 0
            if cpu is not None:
                cpu.drain()
            unchanged_model = world.find(WARM)
            assert unchanged_model["traits_version"] == current["traits_version"]
            reference = json.loads(unchanged_model["render"])["reference"]
            assert reference["used"] and reference["version"] == current["version"]
        worker.unload()
        assert all(renderer.closed == 1 for renderer in trace.renderers)


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
def test_interrupted_role_draw_keeps_claim_sheet_version_and_seed(world, monkeypatch, remote):
    world.apply({"style.staff_model": "realvis"})
    world.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id<>?", (WARM,))
    trace = Trace(fail_once=True)
    with endpoint(world, remote) as cpu:
        service = trace.attached(world, cpu, monkeypatch)
        assert service.step() > 0 and service.status().paused
        assert service.status().reason == "job_error"
        assert world.drawn() == []
        worker = service._worker
        assert worker is not None and worker.resident_model is None
        interrupted = worker.runnable(QUEUE, limit=1)[0]
        assert interrupted.unique_id == WARM
        assert interrupted.traits_version is not None
        assert interrupted.reserved_portrait_version is not None
        assigned = load_sheet(world.conn, world.career.id, WARM, interrupted.traits_version)
        assert assigned is not None
        first_uid, first_key, first_prompt, first_seed = trace.renders[0]
        assert (first_uid, first_key) == (WARM, "realvis")

        assert service.resume()
        assert service.step() == 0
        if cpu is not None:
            cpu.drain()
        current = world.find(WARM)
        assert current["version"] == interrupted.reserved_portrait_version
        assert current["traits_version"] == interrupted.traits_version
        assert load_sheet(world.conn, world.career.id, WARM) == assigned
        assert trace.renders[1] == (WARM, first_key, first_prompt, first_seed)
        assert current["seed"] == first_seed or any(
            draw["seed"] == first_seed for draw in json.loads(current["check_result"])["candidates"]
        )
        assert current["model"] == IMAGE_MODELS[first_key].repo
        assert [renderer.key for renderer in trace.renderers] == ["realvis", "realvis"]
        worker.unload()


def test_zimage_execution_diagnostics_follow_selected_device(world, monkeypatch):
    world.apply({"style.staff_model": "zimage_turbo"})
    world.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id<>?", (WARM,))
    trace = Trace()
    service = trace.attached(world, None, monkeypatch)
    probe = Hardware(
        "Synthetic setup GPU",
        16 * 2**30,
        capability="8.9",
        device=0,
        native_bf16=True,
        free_bytes=9 * 2**30,
    )
    card = replace(probe, name="Synthetic drawing GPU", device=1, free_bytes=4 * 2**30)
    monkeypatch.setattr(service, "_sample_card", lambda: card)
    monkeypatch.setattr(service, "_drawing_card", lambda: card)
    assert service.step() == FM_POLL_SECONDS
    assert not trace.renderers and not world.drawn()
    status = status_from_json(status_to_json(service.status()))
    assert status.zimage == {
        "tier": 16,
        "device": 1,
        "mode": "waiting",
        "reason": "zimage_insufficient_free_memory",
        "eligible": True,
    }

    facts = ReportFacts(
        made_at="2026-12-26 12:00:00",
        version="synthetic",
        install="",
        system="Synthetic",
        python="3.12",
        card=probe,
        card_asked=True,
        settings=world.settings,
        models_ready=None,
        career=None,
        worker=status,
        poller=None,
        watching=False,
        last_sync=None,
        sync=None,
        homes=(str(world.gate.parent),),
    )
    text = build(facts)
    assert "Graphics probe: tier 16 GB; device 0; native BF16 yes; free at probe 9.00 GiB" in text
    assert "tier 16 GB; device 1; mode Waiting; eligible yes" in text
    assert Translator("en")("hardware.zimage.reason.zimage_insufficient_free_memory") in text

    card = replace(card, free_bytes=6 * 2**30)
    assert service.step() == 0
    status = status_from_json(status_to_json(service.status()))
    assert status.zimage is not None
    assert status.zimage["reason"] == "zimage_memory_pressure"
    # Only the typed observation goes into the new diagnostic line.
    status.values["prompt"] = "synthetic prompt marker"
    status.values["path"] = "/synthetic/private/model"
    text = build(replace(facts, worker=status))
    assert "tier 16 GB; device 1; mode Reduced; eligible yes" in text
    assert Translator("en")("hardware.zimage.reason.zimage_memory_pressure") in text
    assert "synthetic prompt marker" not in text
    assert "/synthetic/private/model" not in text
    for invalid in (
        "/synthetic/private/model",
        ["/synthetic/private/model"],
        {},
        {**status.zimage, "device": "/synthetic/private/model"},
        {**status.zimage, "tier": "/synthetic/private/model"},
        {**status.zimage, "device": True},
        {**status.zimage, "tier": 12.5},
        {**status.zimage, "reason": "/synthetic/private/model"},
        {**status.zimage, "mode": ["/synthetic/private/model"]},
        {**status.zimage, "eligible": "/synthetic/private/model"},
    ):
        malformed = replace(status, values={"zimage": invalid})
        report = build(replace(facts, worker=malformed))
        assert "Z-Image execution" not in report
        assert "/synthetic/private/model" not in report
    previous_status = replace(status, values={})
    old_probe = replace(probe, device=None, native_bf16=None, free_bytes=None)
    old_report = build(replace(facts, worker=previous_status, card=old_probe))
    assert "Z-Image execution" not in old_report
    assert "device unavailable; native BF16 unavailable; free at probe unavailable" in old_report
    assert world.settings.style.staff_model == "zimage_turbo"
    assert service._worker is not None
    service._worker.unload()


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_zimage_diagnostic_catalog(lang):
    for reason in (
        "no_gpu",
        "unsupported_card",
        "small_card",
        "amd_runtime",
        "amd_wrong_target",
        "vc_runtime",
        "experimental_amd",
        "cuda_capability",
        "native_bf16_required",
        "zimage_small_card",
        "zimage_opt_in_required",
        "zimage_recheck_memory",
        "zimage_normal",
        "zimage_memory_pressure",
        "zimage_reduced_tier",
        "zimage_insufficient_free_memory",
        "zimage_oom_retry",
    ):
        key = f"hardware.zimage.reason.{reason}"
        assert key in catalog(lang)
        assert Translator(lang)(key)
    for mode in ("normal", "reduced", "waiting"):
        assert f"hardware.zimage.mode.{mode}" in catalog(lang)
    for reason in ("zimage_recheck_memory", "zimage_insufficient_free_memory"):
        assert Translator(lang)(f"worker.reason.{reason}") == Translator(lang)(
            f"hardware.zimage.reason.{reason}"
        )
        assert f"worker.short.{reason}" in catalog(lang)


def test_zimage_role_switch_releases_previous_model_before_sampling(world, monkeypatch):
    world.conn.execute(
        "UPDATE jobs SET status='cancelled' WHERE unique_id NOT IN (?,?,?)", (WARM, COACH, REPORTER)
    )
    world.apply({"style.staff_model": "realvis", "style.journalist_model": "realvis"})
    trace = Trace()
    service = trace.attached(world, None, monkeypatch)
    card = Hardware(
        "Synthetic GPU",
        12 * 2**30,
        capability="8.9",
        device=1,
        native_bf16=True,
        free_bytes=8 * 2**30,
    )
    assert service.step() == 0
    assert service._worker.resident_model == "realvis"
    assert world.drawn() == [WARM]
    world.apply({"style.staff_model": "zimage_turbo"})
    # The scheduler normally prefers the loaded model within a priority tier.
    world.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id=?", (REPORTER,))

    def sample():
        assert trace.renderers[0].closed == 1
        assert service._worker.resident_model is None
        return card

    check = Mock(side_effect=sample)
    monkeypatch.setattr(service, "_sample_card", check)
    assert service.step() == 0
    assert service._worker.resident_model == "zimage_turbo"
    assert service.status().zimage["mode"] == "normal"
    check.assert_called_once()
    assert world.drawn() == [WARM, COACH]
    world.conn.execute("UPDATE jobs SET status='queued' WHERE unique_id=?", (REPORTER,))
    assert service.step() == 0
    assert service._worker.resident_model == "realvis"
    assert trace.renderers[1].closed == 1
    assert service.status().zimage is None
    assert world.drawn() == [WARM, COACH, REPORTER]
    check.assert_called_once()
    assert world.settings.style.staff_model == "zimage_turbo"
    service._worker.unload()
