"""`kitshot serve`'s background work: the worker loop (driven step by step) and "sync now"."""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from factories import ABROAD, MANUAL, MY_CLUB, NEWGEN, RIVAL, player, snapshot, staff_member
from fakes import FakeRenderer, FakeTagger
from support import game_db
from support.clock import Clock
from support.logs import Lines
from support.paths import ROOT
from support.portrait_io import portrait_io
from support.tagger import TaggerBackend
from support.worker import build_service

from kitshot.core.job_records import JobFilter
from kitshot.core.kit_values import estimated_kits
from kitshot.core.records import Personality, Snapshot
from kitshot.datasource import kits
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db
from kitshot.persistence.db import transaction
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Settings, load_settings, set_overrides
from kitshot.pipeline import manual
from kitshot.pipeline.publish import RELOAD_HINT
from kitshot.pipeline.reclassification import classify_and_plan
from kitshot.pipeline.sync import run_sync
from kitshot.platform import fm_paths
from kitshot.render.rocm_diagnostics import RocmSnapshot, applied, observe
from kitshot.runtime.companion_process import companion_client
from kitshot.runtime.companion_rpc import exception_fields
from kitshot.runtime.contracts import WORKER_REASONS, Exit, LogLine, WorkerStatus
from kitshot.runtime.locks import WorkerBusy, gpu_lock, worker_lock
from kitshot.runtime.policy import FM_POLL_SECONDS
from kitshot.runtime.poller import SaveWatcher
from kitshot.runtime.poller_service import PollerService
from kitshot.runtime.sync_service import SyncService
from kitshot.runtime.worker_child import ChildLink
from kitshot.runtime.worker_service import IDLE_UNLOAD_SECONDS, WorkerService
from kitshot.setup import hardware


@pytest.fixture(autouse=True)
def synthetic_xbox_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fm_paths, "_info_cache", {})
    monkeypatch.setattr(fm_paths, "system_info", lambda kind, disk: fm_paths.WindowsInfo())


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


def test_empty_worker_poll_issues_no_portrait_or_thumbnail_io(env, monkeypatch):
    svc = env.service()
    run_until_idle(svc)
    assert env.drawn() and not env.queued()
    with portrait_io(monkeypatch, env.settings.paths.data_dir) as operations:
        assert svc.step() > 0
    assert operations == []


@pytest.mark.parametrize("startup", ["lazy", "preloaded", "fixed"])
def test_worker_draws_with_changed_kit_sources_unless_fixed(
    env: Env, tmp_path: Path, startup: str
) -> None:
    paths = env.settings.paths
    inputs = None
    table = None
    if startup == "preloaded":
        inputs = kits.kit_inputs(paths.data_dir, paths.fm_install_dir)
    if startup != "lazy":
        table = load_kits(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=table,
        kit_inputs=inputs,
        conn=env.conn,
    )
    svc.step()
    if table is not None:
        assert svc._worker is not None and svc._worker.kits is table
    install = tmp_path / "new-install"
    home = game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF"))
    game_db.install(install, [game_db.Club(MY_CLUB, kits=(home,))])
    previous_install = env.settings.paths.fm_install_dir
    assert previous_install is not None
    env.config.write_text(
        env.config.read_text(encoding="utf-8").replace(
            previous_install.as_posix(), install.as_posix()
        ),
        encoding="utf-8",
    )
    svc.step()
    sources = env.conn.execute(
        "SELECT json_extract(render, '$.kit_source') FROM images WHERE unique_id IN (?, ?) ORDER BY id",
        (MINE, MINE_2),
    ).fetchall()
    first, second = [row[0] for row in sources]
    assert first != "game"
    assert second == (first if startup == "fixed" else "game")


def eager_kit_preview(env, table):
    from kitshot.pipeline.worker import Worker

    worker = Worker(
        env.conn,
        env.settings,
        table,
        load_career(env.conn),
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
    )
    return worker._preview(worker.runnable(JobFilter())[0])


def assert_kit_draw(env, preview, table):
    from kitshot.core.traits import picture_seed

    row = env.conn.execute(
        "SELECT unique_id, version, seed, prompt, negative_prompt, render FROM images ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["unique_id"] == preview.job.unique_id
    assert row["seed"] == picture_seed(preview.sheet.base_seed, row["version"], 0, 0)
    assert (row["prompt"], row["negative_prompt"]) == (
        preview.prompt.positive,
        preview.prompt.negative,
    )
    assert env.gpu.renderers[-1].prompts[-1] == preview.prompt
    meta = json.loads(row["render"])
    assert meta["kit_source"] == preview.kit_source
    assert meta["kit_signature"] == table.signature_for(preview.job.target_club_id, False)


def kit_job_states(env):
    return {
        row[0]: tuple(row[1:])
        for row in env.conn.execute(
            "SELECT id,status,revision,attempts,traits_version FROM jobs ORDER BY id"
        )
    }


def configured_club():
    return (
        f"\n[clubs.{MY_CLUB}]\n"
        'home = { shirt = ["purple"], shorts = "white" }\n'
        'goalkeeper = { shirt = ["orange"] }\n'
    )


@pytest.fixture
def forbid_kit_network(monkeypatch):
    import builtins
    import socket

    attempts = []

    def deny(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("unexpected network or hub access")

    original = builtins.__import__

    def guard(name, *args, **kwargs):
        if name.split(".")[0] == "huggingface_hub":
            deny(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    yield
    assert not attempts


@pytest.mark.parametrize("source", ["custom", "table", "game", "catalog", "bundled", "fallback"])
def test_lazy_kit_worker_matches_eager_seeded_draw_across_overlapping_sources(
    env, tmp_path, monkeypatch, source
):
    from kitshot.datasource import custom_kits
    from kitshot.runtime import worker_service

    paths = env.settings.paths
    tiers = ["custom", "table", "game", "catalog", "bundled", "fallback"]
    rank = tiers.index(source)
    if rank == 0:
        custom_kits.save_custom_kit(paths.data_dir, MY_CLUB, estimated_kits("pink", "yellow"))
    config = tmp_path / "kit-table.toml"
    config.write_text(
        kits.KITS_PATH.read_text(encoding="utf-8") + (configured_club() if rank <= 1 else ""),
        encoding="utf-8",
    )
    monkeypatch.setattr(kits, "KITS_PATH", config)
    if rank <= 2:
        game_db.install(
            paths.fm_install_dir,
            [game_db.Club(MY_CLUB, kits=(game_db.Entry(("FFFFFF", "214284", "E6C521"), style=3),))],
        )
    report = kits.catalog_path(paths.data_dir)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "summary": {"generated": "2035-01-01" if rank <= 3 else "2020-01-01"},
                "results": [
                    {
                        "club_id": MY_CLUB,
                        "kind": "home",
                        "status": "estimated",
                        "primary": {"name": "blue"},
                    }
                ]
                if rank < 5
                else [],
            }
        )
    )
    monkeypatch.setattr(
        kits,
        "_read_bundle",
        lambda: {
            "format": kits.BUNDLE_FORMAT,
            "source": {"made": "2025-01-01", "catalog_sha256": "fixture", "probe_version": 1},
            "clubs": {str(MY_CLUB): ["red"]} if rank < 5 else {},
        },
    )
    table = load_kits(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)
    preview = eager_kit_preview(env, table)
    assert preview.kit_source == source
    loader = Mock(wraps=worker_service.load_kits)
    monkeypatch.setattr(worker_service, "load_kits", loader)
    svc = build_service(
        paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        conn=env.conn,
    )
    assert not loader.called
    svc.step()
    loader.assert_called_once_with(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)
    assert_kit_draw(env, preview, table)


def test_failed_kit_reload_keeps_previous_table_until_repaired(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forbid_kit_network
) -> None:
    run_sync(
        env.conn,
        snapshot([player(uid) for uid in range(1100, 1106)]),
        env.settings,
        save_file="career.fm",
    )
    table = tmp_path / "kits.toml"
    original = kits.KITS_PATH.read_bytes()
    table.write_bytes(original)
    monkeypatch.setattr(kits, "KITS_PATH", table)
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        start_paused=True,
        conn=env.conn,
    )
    from kitshot.runtime import worker_service

    loader = Mock(wraps=worker_service.load_kits)
    monkeypatch.setattr(worker_service, "load_kits", loader)
    svc.step()
    worker = svc._worker
    assert worker is not None and loader.call_count == 0
    svc.resume()
    svc.step()
    previous = worker.kits
    expected = eager_kit_preview(env, previous)
    unchanged = kit_job_states(env)
    table.write_text("[clubs]", encoding="utf-8")
    svc.step()
    assert_kit_draw(env, expected, previous)
    after_failure = kit_job_states(env)
    assert {key for key in unchanged if unchanged[key] != after_failure[key]} == {expected.job.id}
    assert worker.kits is previous and loader.call_count == 2
    assert any(line.level == "warning" and "fallback" in line.text for line in svc.status().log)
    assert any("a [fallback] kit is required" in line.text for line in svc.status().log)
    prior = eager_kit_preview(env, previous)
    table.write_bytes(original + configured_club().encode())
    repaired = load_kits(
        data_dir=env.settings.paths.data_dir, install_dir=env.settings.paths.fm_install_dir
    )
    expected = eager_kit_preview(env, repaired)
    assert expected.kit_source == "table" and expected.prompt != prior.prompt
    svc.step()
    assert_kit_draw(env, expected, repaired)
    after_repair = kit_job_states(env)
    assert {key for key in after_failure if after_failure[key] != after_repair[key]} == {
        expected.job.id
    }
    assert worker.kits is not previous and loader.call_count == 3


def test_kit_edits_reset_and_report_refresh_rebuild_preencoded_prompts(env, monkeypatch):
    from kitshot.datasource import custom_kits
    from kitshot.pipeline.worker import Worker
    from kitshot.runtime import worker_service

    settings = env.settings
    run_sync(
        env.conn,
        snapshot([player(uid) for uid in range(1100, 1106)]),
        settings,
        save_file="career.fm",
    )
    data = settings.paths.data_dir
    config = settings.paths.fm_install_dir
    eager = lambda: load_kits(data_dir=data, install_dir=config)
    loader = Mock(wraps=worker_service.load_kits)
    monkeypatch.setattr(worker_service, "load_kits", loader)
    svc = build_service(
        settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        conn=env.conn,
    )
    report = kits.catalog_path(data)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "club_id": MY_CLUB,
                        "kind": "home",
                        "status": "estimated",
                        "primary": {"name": "blue"},
                    }
                ]
            }
        )
    )
    prior_preview = None
    for index, source in enumerate(("catalog", "custom", "catalog", "catalog", "catalog")):
        if index == 1:
            custom_kits.save_custom_kit(data, MY_CLUB, estimated_kits("purple", "yellow"))
        if index == 2:
            custom_kits.remove_custom_kit(data, MY_CLUB)
        if index == 3:
            report.write_text(report.read_text().replace('"blue"', '"orange"'))
        table = eager()
        reference = Worker(
            env.conn,
            settings,
            table,
            load_career(env.conn),
            renderer_factory=env.gpu.renderer,
            tagger_factory=env.gpu.tagger,
        )
        queued = reference.runnable(JobFilter())
        expected = reference._preview(queued[0])
        assert expected.kit_source == source and expected.prompt is not None
        if index in (1, 2, 3):
            # The previous job encoded this same player's prompt using the older kit.
            assert expected.prompt != prior_preview
        prior_preview = reference._preview(queued[1]).prompt
        svc.step()
        assert loader.call_count == min(index + 1, 4)
        renderer = env.gpu.renderers[0]
        assert renderer.prompts[-1] == expected.prompt
        if index == 0:
            assert prior_preview in renderer.trips[0]
        meta = json.loads(
            env.conn.execute(
                "SELECT render FROM images WHERE unique_id=? AND is_current=1",
                (queued[0].unique_id,),
            ).fetchone()[0]
        )
        assert meta["kit_source"] == source and meta["kit_signature"] == table.signature_for(
            MY_CLUB, False
        )


def test_initial_kit_failure_retains_all_claims_until_repaired(
    env, tmp_path, monkeypatch, forbid_kit_network
):
    table = tmp_path / "kits.toml"
    original = kits.KITS_PATH.read_bytes()
    table.write_text("[clubs]")
    monkeypatch.setattr(kits, "KITS_PATH", table)
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        conn=env.conn,
    )

    before = kit_job_states(env)
    assert before and svc.step() > 0
    assert svc.status().reason == "retrying" and "Could not load kits" in svc.status().detail
    assert kit_job_states(env) == before and not env.gpu.renderers
    assert "a [fallback] kit is required" in svc.status().detail
    table.write_bytes(original + configured_club().encode())
    repaired = load_kits(
        data_dir=env.settings.paths.data_dir, install_dir=env.settings.paths.fm_install_dir
    )
    expected = eager_kit_preview(env, repaired)
    assert expected.kit_source == "table"
    svc.step()
    assert_kit_draw(env, expected, repaired)
    assert len(env.drawn()) == 1
    after = kit_job_states(env)
    assert {key for key in before if before[key] != after[key]} == {expected.job.id}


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
    assert status.resident_model == env.settings.style.model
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


@pytest.mark.parametrize("second_model", ["animagine", "realvis"], ids=["reuse", "switch"])
def test_companion_logs_two_completions_after_the_second_header(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_model: str
) -> None:
    import logging
    import sys
    from typing import Any

    from PIL import Image
    from support.paths import TESTS
    from support.web import client_for

    from kitshot.platform import procs
    from kitshot.runtime.companion_process import CompanionChild

    hold_first_master = tmp_path / "fail-master"
    hold_first_master.touch()
    (tmp_path / "release").touch()  # allow publication as soon as the master is ready
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(tmp_path)],
        "companion",
        config=env.config,
    )
    with closing(CompanionChild(command, env.settings.paths.db_path)) as child:
        svc = env.service(companion=child.remote)
        try:
            assert svc.step() == 0
            # The first master stays in the encoder until the next player's draw starts.
            first = env.gpu.renderers[0]

            def release_during_render(renderer: FakeRenderer) -> None:
                render = renderer.render

                def render_second(*args: Any, **kwargs: Any) -> Image.Image:
                    hold_first_master.unlink(missing_ok=True)
                    return render(*args, **kwargs)

                monkeypatch.setattr(renderer, "render", render_second)

            assert svc._worker is not None
            if second_model == first.key:
                release_during_render(first)
            else:
                set_overrides(env.conn, {"style.model": second_model}, env.config)

                def build_after_close(key: str) -> FakeRenderer:
                    assert first.closed == 1 and hold_first_master.is_file()
                    assert env.drawn() == []
                    renderer = env.gpu.renderer(key)
                    release_during_render(renderer)
                    return renderer

                monkeypatch.setattr(svc._worker, "_renderer_factory", build_after_close)
            env.gpu.taggers[0].default = "two"
            svc._worker.clock = env.clock  # model a QC failure that takes 0.0 s
            assert svc.step() == 0
            before = svc.status()
            assert (before.done, before.failed) == (0, 0)
            headers = [line.text for line in before.log if line.text.endswith(", initial A")]
            assert headers == [f"Mine Two ({MINE_2}), initial A", f"Mine ({MINE}), initial A"]
        finally:
            hold_first_master.unlink(missing_ok=True)

        child.remote.drain()
        records: list[tuple[str, int, str]] = []

        class Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append((record.name, record.levelno, record.getMessage()))

        logger = logging.getLogger("kitshot")
        previous_level = logger.level
        handler = Capture()
        logger.addHandler(handler)
        try:
            logger.setLevel(logging.INFO)
            assert svc._collect_cpu()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
            handler.close()
        rows = env.conn.execute(
            "SELECT unique_id, model, prompt, negative_prompt, seed, render, is_current "
            "FROM images ORDER BY id"
        ).fetchall()
        first_renderer, second_renderer = env.gpu.renderers[0], env.gpu.renderers[-1]
        assert [row["unique_id"] for row in rows] == [MINE_2, MINE]
        assert first_renderer.key == "animagine" and second_renderer.key == second_model
        for row, renderer, current in zip(
            rows, (first_renderer, second_renderer), (True, False), strict=True
        ):
            evidence = json.loads(row["render"])
            assert (
                evidence["capabilities"]["model"] == renderer.key and row["model"] == renderer.model
            )
            assert row["is_current"] == current
            assert (row["prompt"], row["negative_prompt"]) in {
                (prompt.positive, prompt.negative) for prompt in renderer.prompts
            }
            assert row["seed"] in {seed for _, seed in renderer.calls}
        after = svc.status()
        assert (after.done, after.failed) == (1, 1)
        done, failed = after.log[len(before.log) : len(before.log) + 2]
        assert re.fullmatch(rf"Mine Two \({MINE_2}\): v1 .+ \(\d+\.\d s\)", done.text)
        (error,) = env.conn.execute(
            "SELECT error FROM jobs WHERE unique_id = ?", (MINE,)
        ).fetchone()
        assert failed.text == f"Mine ({MINE}): to review: {error} (0.0 s)"
        assert (done.level, failed.level) == ("info", "warning")
        assert [record for record in records if record[2] in (done.text, failed.text)] == [
            ("kitshot", logging.INFO, done.text),
            ("kitshot", logging.WARNING, failed.text),
        ]
        with client_for(env.config, env.settings.paths.db_path, svc, token_path=None) as client:
            response = client.get("/log/report")
        assert response.status_code == 200
        assert (
            f"{done.time} INFO    {done.text}\n{failed.time} WARNING {failed.text}\n"
            in response.text
        )


def test_inline_outcomes_stay_indented_under_each_header(env: Env) -> None:
    svc = env.service()
    assert svc.step() == 0
    first = svc.status().log
    *before_done, done, published = first
    headers = [line.text for line in before_done if re.match(r".+ \(\d+\), ", line.text)]
    assert headers == [f"Mine Two ({MINE_2}), initial A"]
    assert re.fullmatch(r"  v1 .+ \(\d+\.\d s\)", done.text)
    assert done.level == "info"
    assert published.text == "Published 1 picture(s)."

    env.gpu.taggers[0].default = "two"
    assert svc.step() == 0
    header, *attempts, failed = svc.status().log[len(first) :]
    assert header.text == f"Mine ({MINE}), initial A"
    assert attempts
    for number, attempt in enumerate(attempts, start=1):
        assert attempt.text.startswith(f"  attempt {number} failed the check: ")
        assert attempt.level == "warning"
    assert re.fullmatch(r"  to review: .+ \(\d+\.\d s\)", failed.text)
    assert failed.level == "warning"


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


@pytest.mark.parametrize("draw_waiting", [False, True], ids=["conversions-only", "models-missing"])
def test_cutout_admission_replaces_fm_wait_status(
    env: Env, tmp_path: Path, draw_waiting: bool
) -> None:
    import sys

    from support.paths import TESTS

    from kitshot.persistence import masks
    from kitshot.pipeline.masking import MaskProcessor
    from kitshot.platform import procs
    from kitshot.runtime.companion_process import CompanionChild

    assert env.service().step() == 0
    if not draw_waiting:
        env.conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
    data_dir = env.settings.paths.data_dir
    assert masks.enqueue_batch(env.conn, env.cid, masks.MODEL, data_dir) == 1
    (tmp_path / "fake-cutouts").touch()
    (tmp_path / "release").touch()
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(tmp_path)],
        "companion",
        config=env.config,
    )
    with closing(CompanionChild(command, env.settings.paths.db_path)) as child:
        svc = env.service(
            companion=child.remote,
            mask_processor=MaskProcessor(available=lambda _: True),
            models_ready=lambda _: False,
        )
        env.fm[0] = True
        assert svc.step() == FM_POLL_SECONDS
        assert svc.status().reason == "fm_running"

        env.fm[0] = False
        assert svc.step() == 0
        status = svc.status()
        assert (status.state, status.reason, status.values) == ("running", "cutout", {})
        child.remote.drain()
        assert masks.batch_status(env.conn, env.cid, masks.MODEL, data_dir).done == 1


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


def test_generate_now_expires_during_old_career_ticket_wait(env: Env) -> None:
    from kitshot.pipeline.publish import publish_lock

    link = RecordingLink()
    first = env.cid
    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu, link=link)
        assert svc.generate_now(first, request_id=17)
        with publish_lock(env.settings.paths.data_dir):
            assert svc.step() == 0
            run_sync(
                env.conn,
                snapshot(world(), career="two"),
                env.settings,
                save_file="two.fm",
                save_mtime=100,
            )
            assert svc.step() == FM_POLL_SECONDS
            assert svc.status().cpu_pending == 1 and not svc.status().generate_now
            assert link.finished == [17]

            run_sync(
                env.conn, snapshot(world()), env.settings, save_file="career.fm", save_mtime=200
            )
            env.fm[0] = True
            assert svc.step() == FM_POLL_SECONDS
            assert svc.status().reason == "fm_running" and svc.status().cpu_pending == 1


@pytest.mark.parametrize("generate_now", [False, True])
def test_requeued_player_waits_for_its_ticket_while_next_player_draws(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generate_now: bool
) -> None:
    from kitshot.pipeline.publish import publish_lock

    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(env.gpu, "tagger", backend.load)
    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu, generate_now=generate_now)
        with publish_lock(env.settings.paths.data_dir):
            assert svc.step() == 0
            cpu.call("fence")  # master committed, pack publication still holds the ticket
            manual.new_picture(env.conn, env.cid, MINE_2, env.settings)
            assert env.queued()[0][:2] == (MINE_2, "redraw")
            assert [job.unique_id for job in cpu.runnable(env.cid, JobFilter(), 1)] == [MINE]
            assert svc.step() == 0
            cpu.call("fence")
            assert env.drawn() == [(MINE_2, "initial"), (MINE, "initial")]
            assert backend.device == "cuda"

            env.conn.execute(
                "UPDATE jobs SET status='cancelled' WHERE status='queued' AND unique_id != ?",
                (MINE_2,),
            )
            assert cpu.runnable(env.cid, JobFilter(), 1) == []
            assert svc.step() == (IDLE_UNLOAD_SECONDS if generate_now else FM_POLL_SECONDS)
            assert backend.device == "cpu" and svc.status().models_loaded
            assert svc.status().generate_now == generate_now and svc.status().state != "idle"
            assert not svc._wake.is_set()

        assert svc._wake.wait(5)
        assert svc.step() == 0
        cpu.drain()
        assert env.drawn()[-1] == (MINE_2, "redraw")


def test_release_during_ticket_filtered_selection_wakes_the_redraw(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import ExitStack

    from kitshot.pipeline.draw_files import SheetInputs
    from kitshot.pipeline.publish import publish_lock

    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    with companion_client(env.settings.paths.db_path, env.config) as cpu, ExitStack() as pack:
        svc = env.service(companion=cpu, generate_now=True)
        pack.enter_context(publish_lock(env.settings.paths.data_dir))
        assert svc.step() == 0
        cpu.call("fence")
        peer = cpu.runnable(env.cid, JobFilter(), 1)[0]
        career = load_career(env.conn)
        assert career is not None
        # Keep a second ticket outstanding after the first player's pack finishes.
        assert cpu.try_claim(career, peer, SheetInputs.for_job(peer, env.settings))
        env.conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
        manual.new_picture(env.conn, env.cid, MINE_2, env.settings)
        runnable = cpu.runnable

        def finish_pack_after_selection(*args, **kwargs):
            ready = runnable(*args, **kwargs)
            assert not ready
            pack.close()
            cpu.ticket_released().result(timeout=5)
            return ready

        with monkeypatch.context() as patch:
            patch.setattr(cpu, "runnable", finish_pack_after_selection)
            delay = svc.step()
        assert delay == 0 or svc._wake.wait(1)
        assert svc.status().generate_now and svc.step() == 0
        cpu.drain()
        assert env.drawn()[-1] == (MINE_2, "redraw")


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


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
def test_missing_assigned_sheet_pauses_on_the_named_job(env: Env, remote: bool) -> None:
    env.conn.execute("UPDATE jobs SET traits_version=42 WHERE unique_id=?", (MINE_2,))
    job_id, revision = env.conn.execute(
        "SELECT id,revision FROM jobs WHERE unique_id=?", (MINE_2,)
    ).fetchone()
    with (
        companion_client(env.settings.paths.db_path, env.config) if remote else nullcontext()
    ) as cpu:
        svc = env.service(companion=cpu, link=RecordingLink())
        svc.step()
        status = svc.status()
        assert status.paused and not status.gpu_fault and status.reason == "job_error"
        assert status.values["name"] == "Mine Two"
        assert "assigned character sheet is missing" in status.values["error"]
        assert svc.exit is not None and svc.exit.reason == "error"
        assert "Mine Two" in svc.exit.message
        assert env.queued()[0][0] == MINE_2 and env.gpu.renders == 0
        row = env.conn.execute(
            "SELECT revision,traits_version,error FROM jobs WHERE unique_id=?", (MINE_2,)
        ).fetchone()
        assert tuple(row) == (
            revision + 1,
            42,
            f"job {job_id}'s assigned character sheet is missing",
        )


def test_database_contention_during_claim_retries_the_same_job(env: Env) -> None:
    svc = env.service()
    env.conn.execute("PRAGMA busy_timeout=1")
    with closing(db.connect(env.settings.paths.db_path)) as other, transaction(other):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            svc.step()
        assert not svc.status().paused and env.gpu.renders == 0
    assert svc.step() == 0
    assert env.drawn() == [(MINE_2, "initial")]


@pytest.mark.parametrize("disconnected", [False, True], ids=["busy", "broken-pipe"])
def test_transient_companion_claim_reply_remains_retryable(env: Env, monkeypatch, disconnected):
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY_SNAPSHOT
    error = BrokenPipeError("CPU companion disconnected") if disconnected else busy
    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu)
        send = cpu.requests.send

        def fail_claim(request):
            if request["method"] == "try_claim":
                cpu.requests.receive({**request, **exception_fields(error)})
            else:
                send(request)

        with monkeypatch.context() as link:
            link.setattr(cpu.requests, "send", fail_claim)
            with pytest.raises(type(error)) as failure:
                svc.step()
            if not disconnected:
                assert failure.value.sqlite_errorcode == sqlite3.SQLITE_BUSY_SNAPSHOT
            assert not svc.status().paused and env.gpu.renders == 0
        assert svc.step() == 0
        cpu.drain()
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


def test_fatal_draw_releases_the_unsupervised_companion_claim_without_cuda(env: Env) -> None:
    env.gpu.fail_first_render = _illegal_access()
    renderer = env.gpu.renderer()
    close = renderer.close = Mock(side_effect=_illegal_access())
    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu)
        svc._renderer_factory = lambda _: renderer
        assert svc.step() > 0
        assert svc.status().state == "gpu-fault" and svc.status().paused
        assert svc._worker is not None and not svc._worker.models_loaded
        close.assert_not_called()
        assert cpu.poll()["pending"] == 0 and env.queued()[0][0] == MINE_2


def test_a_gpu_fault_outside_a_job_is_not_retried(env: Env) -> None:
    svc = env.service()
    calls = []

    def step() -> float:
        calls.append(1)
        svc.stop()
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
    check = Mock()
    svc = build_service(
        settings.paths.db_path,
        config_file,
        renderer_factory=FakeRenderer,
        kits=load_kits(),
        fm_check=lambda: True,
        card_check=check,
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
    check.assert_not_called()


def _wait_for(check, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_the_thread_draws_the_queue_and_stops(env: Env) -> None:
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
    )
    svc.start()
    try:
        _wait_for(lambda: svc.status().state == "idle" and svc.status().done == 4)
    finally:
        svc.stop(timeout=10)
    assert svc.status().state == "stopped"
    with worker_lock(env.settings.paths.data_dir):  # released
        pass


def test_gpu_owner_blocks_a_new_batch_when_the_supervisor_lock_is_free(env: Env) -> None:
    loading, release = Event(), Event()
    data_dir = env.settings.paths.data_dir
    contender = env.service()._worker_for(env.conn)
    assert contender is not None

    def load_model(model):
        loading.set()
        assert release.wait(10)
        renderer = env.gpu.renderer(model)
        close = renderer.close

        def unload():
            with pytest.raises(WorkerBusy), gpu_lock(data_dir):
                pytest.fail("gpu.lock released before model unload")
            close()

        renderer.close = unload
        return renderer

    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        service = env.service(link=RecordingLink(), companion=cpu)
        service._renderer_factory = load_model
        service.start()
        try:
            assert loading.wait(5)
            with worker_lock(data_dir):
                pass  # the renderer only owns gpu.lock
            with pytest.raises(WorkerBusy):
                contender.run(JobFilter(), limit=1, publish=False)
            assert not contender.models_loaded
        finally:
            service.stop(timeout=0)
            release.set()
            service.stop(timeout=10)
        assert service.status().state == "stopped"
        assert env.gpu.renderers[0].closed == 1
        with gpu_lock(data_dir):
            pass


@pytest.mark.parametrize("with_link", [False, True], ids=["thread", "cli-worker"])
def test_locally_owned_companion_exit_ends_worker_and_releases_lock(
    env: Env, monkeypatch: pytest.MonkeyPatch, with_link: bool
) -> None:
    from kitshot.runtime import companion_process

    spawned = []
    constructor = companion_process.CompanionChild

    def start_child(*args, **kwargs):
        child = constructor(*args, **kwargs)
        spawned.append(child.process)
        return child

    monkeypatch.setattr(companion_process, "CompanionChild", start_child)
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
        fm_check=lambda: True,
        link=RecordingLink() if with_link else None,
    )
    svc.start()
    try:
        _wait_for(lambda: svc.status().reason == "fm_running")
        (child,) = spawned
        child.kill()
        _wait_for(lambda: svc.status().state == "stopped", timeout=5)
        assert svc.status().last_error == "CPU companion disconnected"
        if with_link:
            assert svc.exit and svc.exit.reason == "crashed"
        with worker_lock(env.settings.paths.data_dir):
            pass
    finally:
        svc.stop(timeout=5)


def test_thread_draws_a_private_file_database_inline(env: Env, tmp_path: Path) -> None:
    private_db = tmp_path / "private" / env.settings.paths.db_path.name
    with closing(db.connect(private_db)) as private:
        env.conn.backup(private)
        svc = build_service(
            private_db,
            env.config,
            renderer_factory=env.gpu.renderer,
            tagger_factory=env.gpu.tagger,
            kits=load_kits(),
        )
        svc.start()
        try:
            _wait_for(lambda: svc.status().state == "idle" and svc.status().done == 4)
            assert svc._companion is None
            assert private.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 4
            assert env.drawn() == []
        finally:
            svc.stop(timeout=10)


def test_thread_stopping_during_claim_collects_the_companions_shutdown_reply(env, monkeypatch):
    from concurrent.futures import Future
    from threading import Event

    from kitshot.runtime.companion_rpc import Requests

    request = Requests.request
    claim_committed = Event()
    withheld = Future()
    methods = []

    def hold_second_claim(channel, method, **args):
        methods.append(method)
        reply = request(channel, method, **args)
        if method == "try_claim" and methods.count(method) == 2:
            reply.add_done_callback(lambda _: claim_committed.set())
            return withheld
        return reply

    monkeypatch.setattr(Requests, "request", hold_second_claim)
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
    )
    svc.start()
    try:
        assert claim_committed.wait(10)
        svc.stop(timeout=3)
        assert svc.status().state == "stopped" and not svc.status().models_loaded
        assert svc.status().done == 1 and len(env.drawn()) == 1 and len(env.queued()) == 3
        assert "abort" in methods and methods[-1] == "shutdown" and "drain" not in methods
    finally:
        withheld.set_result(None)
        svc.stop(timeout=5)


def test_shutdown_logs_the_last_outcome_after_clearing_the_companion(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
    )
    step = svc.step

    def stop_after_handoff() -> float | None:
        delay = step()
        svc.stop()  # leave the outcome for the shutdown acknowledgement
        assert svc._companion is not None and svc.status().done == 0
        return delay

    monkeypatch.setattr(svc, "step", stop_after_handoff)
    svc.run()
    status = svc.status()
    assert svc._companion is None and status.done == 1 and status.last_error is None
    assert any(
        re.fullmatch(rf"Mine Two \({MINE_2}\): v1 .+ \(\d+\.\d s\)", line.text)
        and line.level == "info"
        for line in status.log
    )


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
    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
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
    """Stands in for worker_child.ChildLink."""

    lines: list[LogLine] = field(default_factory=list)
    statuses: list[WorkerStatus] = field(default_factory=list)
    exits: list[Exit] = field(default_factory=list)
    finished: list[int] = field(default_factory=list)

    def line(self, line: LogLine) -> None:
        self.lines.append(line)

    def status(self, read) -> None:  # type: ignore[no-untyped-def]
        self.statuses.append(read())

    def generate_now_finished(self, request_id: int) -> None:
        self.finished.append(request_id)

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
    assert svc.status().models_loaded and svc.status().cpu_pack_due

    ready = reason != "models_missing"
    env.fm[0] = reason == "fm_running"
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        svc.step()
    assert svc.exit is not None and svc.exit.reason == "freed"
    assert not svc.status().models_loaded

    fresh = env.service(link=RecordingLink(), models_ready=lambda _: ready)
    assert fresh.step() == FM_POLL_SECONDS and fresh.exit is None
    assert fresh.status().reason == reason
    assert not fresh.status().cpu_pack_due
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


def test_the_watcher_syncs_the_newest_cloud_save_and_names_an_xbox_one(
    watch: Watch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FEAT-023: Steam's cloud save is read like a local one; the Xbox app's is only named."""
    cloud = tmp_path / "fm-cloud"  # where the test defaults put FM27's cloud folder
    monkeypatch.setattr(
        "kitshot.pipeline.sync_operation.inspect_xbox_cloud",
        lambda *args, **kwargs: fm_paths.XboxCloudStatus(True, True, ("Career.fm",)),
    )
    assert watch.poller.step() == 60.0
    status = watch.poller.status()
    assert (status.state, status.reason, status.values) == (
        "no save",
        "cloud_save",
        {"name": "Career.fm"},
    )
    steam = cloud / "cloud" / "games"
    steam.mkdir(parents=True)
    (steam / "steam.fm").write_bytes(b"cloud save")
    os.utime(steam / "steam.fm", (1_800_000_000, 1_800_000_000))
    watch.poll_until_synced()
    assert watch.poller.status().values["name"] == "steam.fm"
    assert [Path(r["save_file"]).name for r in watch.runs()][-1:] == ["steam.fm"]


def test_unnamed_xbox_containers_and_sync_warning(
    watch: Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    from kitshot.runtime.logging import log_to_file

    paths = watch.env.settings.paths
    (paths.fm_cloud_dir / "epic_cloud" / "games").mkdir(parents=True)
    monkeypatch.setattr(
        "kitshot.pipeline.sync_operation.inspect_xbox_cloud",
        lambda *args, **kwargs: fm_paths.XboxCloudStatus(True, True, ()),
    )
    assert watch.poller.step() == 60.0
    status = watch.poller.status()
    assert status.reason == "cloud_save_unnamed"
    assert status.values == {}
    folders = ", ".join(map(str, paths.searched_save_dirs))
    assert status.detail.startswith(f"No save found in {folders}. Xbox cloud containers detected.")
    worker = watch.env.service()
    syncer = SyncService(
        paths.db_path, lambda: watch.source, defaults_path=watch.env.config, log=worker.log
    )
    logger = logging.getLogger("kitshot")
    old_handlers = set(logger.handlers)
    old_level, old_propagate = logger.level, logger.propagate
    path = log_to_file(paths.data_dir)
    before = len(watch.runs())
    try:
        assert syncer.run() == "failed"
        assert syncer.status().error == status.detail
        assert len(watch.runs()) == before
        assert any(
            line.level == "warning" and line.text == status.detail for line in worker.status().log
        )
        assert f"WARNING {status.detail}" in path.read_text(encoding="utf-8")
    finally:
        for handler in set(logger.handlers) - old_handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def test_the_watcher_syncs_a_new_save_once_and_only_once(watch: Watch) -> None:
    legacy = SaveWatcher().look(None, False, 0, 60)
    assert legacy.reason == "no_save" and legacy.values == {}
    (watch.env.settings.paths.fm_cloud_dir / "cloud" / "games").mkdir(parents=True)
    assert watch.poller.step() == 60.0  # no save yet
    assert (watch.poller.status().state, watch.poller.status().reason) == ("no save", "no_save")
    folders = ", ".join(map(str, watch.env.settings.paths.searched_save_dirs))
    assert watch.poller.status().values == {"folders": folders}
    assert watch.poller.status().detail == f"No save found in {folders}"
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
    assert any("Kitshot update" in line for line in watch.log.at("error"))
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


@pytest.mark.parametrize("control", ["pause", "quit"])
@pytest.mark.parametrize("entered", [False, True], ids=["waiting-for-sqlite", "admitted"])
def test_controls_free_gpu_during_first_idle_pack_retry(env: Env, monkeypatch, control, entered):
    from concurrent.futures import Future

    from kitshot.pipeline.publish import publish_lock

    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    path = env.settings.paths.db_path
    with companion_client(path, env.config) as cpu, closing(db.connect(path)) as sync:
        svc = env.service(companion=cpu, link=RecordingLink())
        assert svc.step() == 0 and svc.status().models_loaded
        cpu.drain()
        env.conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
        picture = Path(env.conn.execute("SELECT published_path FROM images").fetchone()[0])
        picture.unlink()
        env.conn.execute("UPDATE images SET published_path=NULL")

        waiting, withheld = Event(), Future()
        request = cpu.requests.request

        def observe(method, **args):
            reply = request(method, **args)
            if method == "retry_publish" and args["career_id"] is not None:
                if entered:
                    reply.add_done_callback(lambda _: waiting.set())
                    return withheld  # control crosses the successful admission reply
                waiting.set()
            return reply

        monkeypatch.setattr(cpu.requests, "request", observe)
        try:
            with publish_lock(env.settings.paths.data_dir) if entered else transaction(sync):
                svc.start()
                assert waiting.wait(5)
                probe = cpu.requests.request("poll")
                if not entered:
                    with pytest.raises(TimeoutError):
                        probe.result(0.15)  # the dispatcher is waiting for the sync writer
                if control == "pause":
                    svc.pause()
                else:
                    svc.stop_now(lambda _: pytest.fail("no draw is active"))
                _wait_for(lambda: svc.status().state == "stopped", timeout=3)
                assert not svc.status().models_loaded and svc.status().last_error is None
                assert probe.result(2)["pending"] == int(entered)
        finally:
            withheld.set_result(True)
            svc.stop(timeout=5)
        cpu.drain()
        assert picture.is_file() == entered
        if not entered:
            assert env.service(companion=cpu).step() > 0
            cpu.drain()
            assert picture.is_file()  # the next worker reconciles the interrupted startup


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


@pytest.mark.parametrize(
    ("problem", "name", "capability", "gb"),
    [
        (hardware.UNSUPPORTED_CARD, "GTX 1080", "6.1", 8),
        (hardware.SMALL_CARD, "GTX 1650", "7.5", 4),
    ],
)
def test_blocked_card_waits_without_loading_or_restarting(
    env: Env, problem, name, capability, gb
) -> None:
    card = hardware.Hardware(
        name, gb * 2**30, reason="Cannot draw on this card.", problem=problem, capability=capability
    )
    check = Mock(return_value=card)
    out = io.StringIO()
    svc = env.service(
        card_check=check, models_ready=lambda model: True, link=ChildLink(out), generate_now=True
    )
    queued = env.queued()
    assert queued and svc.status().generate_now
    for _ in range(3):
        assert svc.step() == FM_POLL_SECONDS
    check.assert_called_once_with()
    status = svc.status()
    assert (status.state, status.reason, status.detail) == ("setup", "card_blocked", card.reason)
    assert status.values == {"problem": problem, "card": name, "sm": card.sm, "gb": gb}
    assert not status.models_loaded and not status.gpu_fault and svc.exit is None
    assert not status.generate_now
    assert (
        not env.gpu.renderers and not env.gpu.taggers and not env.drawn() and env.queued() == queued
    )
    finished, message = map(json.loads, out.getvalue().splitlines())
    assert finished == {"type": "generate-now-finished", "request_id": 0}
    assert message["type"] == "status" and message["status"]["reason"] == "card_blocked"
    svc.pause()
    svc.step()
    assert svc.exit is not None and svc.exit.reason == "paused"


def test_empty_queue_does_not_check_the_card(env: Env) -> None:
    env.conn.execute("DELETE FROM jobs")
    check = Mock()
    svc = env.service(card_check=check)
    assert svc.step() > 0 and svc.status().reason == "queue_empty"
    check.assert_not_called()


@pytest.mark.parametrize("problem", [None, hardware.VC_RUNTIME])
def test_other_card_check_failures_allow_drawing(env: Env, problem: str | None) -> None:
    card = hardware.Hardware(reason="the card could not be read", problem=problem)
    assert not card.has_gpu
    svc = env.service(card_check=lambda: card)
    assert svc.step() == 0.0 and env.drawn() == [(MINE_2, "initial")]


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
def test_service_prefers_the_resident_role_beyond_the_old_window(env, remote):
    from kitshot.pipeline.worker import PRE_ENCODE_JOBS

    staff = [NEWGEN + 100 + i for i in range(3)]
    players = list(range(5000, 5000 + PRE_ENCODE_JOBS + 1))
    run_sync(
        env.conn,
        snapshot([player(uid) for uid in players], staff=[staff_member(uid) for uid in staff]),
        env.settings,
        save_file="career.fm",
    )
    env.conn.executemany(
        "UPDATE jobs SET rank=? WHERE unique_id=?",
        [(rank, uid) for rank, uid in enumerate([staff[0], *players, *staff[1:]])],
    )
    remote_context = (
        companion_client(env.settings.paths.db_path, env.config) if remote else nullcontext()
    )
    with remote_context as companion:
        service = env.service(companion=companion)
        assert service.step() == 0
        if companion is not None:
            companion.drain()
        assert env.drawn() == [(staff[0], "initial")]
        warm = env.gpu.renderers[0]
        assert warm.key == "animagine"
        set_overrides(
            env.conn, {"style.model": "realvis", "style.staff_model": "animagine"}, env.config
        )

        assert service.step() == 0
        if companion is not None:
            companion.drain()
        assert env.drawn() == [(staff[0], "initial"), (staff[1], "initial")]
        assert env.gpu.renderers == [warm]

        updated = load_settings(env.conn, env.config)
        manual.generate(env.conn, env.cid, [players[0]], updated, "a")
        assert service.step() == 0
        if companion is not None:
            companion.drain()
        assert env.drawn()[-1] == (players[0], "initial")
        assert [r.key for r in env.gpu.renderers] == ["animagine", "realvis"]
        assert warm.closed == 1


def test_missing_models_are_a_setup_state_not_an_error(env: Env) -> None:
    """Phase 10b: with the models not downloaded the worker waits and loads nothing; once the
    download has finished it draws."""
    present = [False]
    asked: list[str] = []
    check = Mock(return_value=hardware.Hardware("RTX 4080", 16 * 2**30))
    svc = env.service(
        models_ready=lambda model: asked.append(model) or present[0], card_check=check
    )
    assert svc.step() == FM_POLL_SECONDS
    status = svc.status()
    assert status.state == "setup" and "not downloaded" in status.detail
    assert "4 job(s) wait" in status.detail
    assert (status.reason, status.values) == ("models_missing", {"count": 4})
    assert status.last_error is None and not status.paused
    assert env.gpu.renderers == [] and env.drawn() == []
    check.assert_not_called()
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


@pytest.mark.parametrize("resolve", ["download", "revert"])
def test_unready_model_for_disabled_roles_blocks_all_claims(env, resolve):
    present = {"animagine"}
    checked = []
    svc = env.service(models_ready=lambda key: checked.append(key) or key in present)
    assert svc.step() == 0.0
    previous = env.gpu.renderers[-1]
    assert svc.status().models_loaded
    queued_before = [tuple(row) for row in env.conn.execute("SELECT * FROM jobs ORDER BY id")]
    checked.clear()
    set_overrides(
        env.conn,
        {
            "staff.enabled": False,
            "media.journalists": False,
            "media.press_officers": False,
            "style.staff_model": "realvis",
            "style.journalist_model": "realvis",
        },
        env.config,
    )

    assert svc.step() == FM_POLL_SECONDS
    assert checked == ["animagine", "realvis"]
    assert svc.status().reason == "models_missing" and not svc.status().models_loaded
    assert previous.closed == 1 and env.gpu.renderers == [previous]
    assert [
        tuple(row) for row in env.conn.execute("SELECT * FROM jobs ORDER BY id")
    ] == queued_before
    assert env.drawn() == [(MINE_2, "initial")]

    if resolve == "download":
        present.add("realvis")
    else:
        set_overrides(
            env.conn, {"style.staff_model": "same", "style.journalist_model": "same"}, env.config
        )
    checked.clear()
    assert svc.step() == 0.0
    assert checked == (["animagine", "realvis"] if resolve == "download" else ["animagine"])
    assert svc.status().models_loaded and svc.status().done == 2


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


@pytest.mark.parametrize("transition", ["pause", "fm", "career"])
def test_cpu_backpressure_and_drain_park_tagger_before_wait(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transition: str
) -> None:
    """Two admitted portraits fill the companion while the publisher holds the first ticket."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    from kitshot.pipeline.publish import publish_lock

    set_overrides(env.conn, {"render.tagger_keep_on_gpu": True}, env.config)
    assert env.settings.paths.fm_user_dir is not None
    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(env.gpu, "tagger", backend.load)
    locked, unlock = Event(), Event()

    def hold_publisher() -> None:
        with publish_lock(env.settings.paths.data_dir):
            locked.set()
            assert unlock.wait(20)

    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu)
        owner = get_ident()
        drain = cpu.drain
        waited = []

        def observe_drain():
            waited.append((get_ident(), backend.device, svc.status().current))
            unlock.set()
            drain()

        monkeypatch.setattr(cpu, "drain", observe_drain)
        with ThreadPoolExecutor(1) as pool:
            block = pool.submit(hold_publisher)
            try:
                assert locked.wait(5)
                assert svc.step() == 0
                assert svc.step() == 0
                draws = env.gpu.renders
                assert svc.step() == FM_POLL_SECONDS
                assert env.gpu.renders == draws and svc.status().current is None
                assert svc.status().cpu_pending == 2 and backend.device == "cpu"
                assert len(env.queued()) == 2

                if transition == "pause":
                    svc.pause()
                elif transition == "fm":
                    env.fm[0] = True
                else:
                    svc.generate_now()
                    run_sync(
                        env.conn,
                        snapshot(world(), career="two", file_name="two.fm"),
                        env.settings,
                        save_file="two.fm",
                        save_mtime=100,
                    )
                    env.fm[0] = True
                assert svc.step() > 0
            finally:
                unlock.set()
            block.result()
        status = svc.status()
        assert waited[0] == (owner, "cpu", None)
        assert (status.done, status.failed, status.cpu_pending) == (2, 0, 0)
        assert status.current is None and not status.models_loaded and not status.generate_now
        assert status.reason == ("paused" if transition == "pause" else "fm_running")
        rows = env.conn.execute("SELECT career_id, published_path FROM images").fetchall()
        assert len(rows) == 2 and all(career == 1 and Path(path).is_file() for career, path in rows)


@pytest.mark.parametrize("wake", ["capacity", "pause", "quit"])
def test_full_companion_waits_for_a_ticket_or_control_before_rechecking_fm(
    env: Env, monkeypatch: pytest.MonkeyPatch, wake: str
) -> None:
    from threading import Event

    from kitshot.pipeline.publish import publish_lock

    assert env.settings.paths.fm_user_dir is not None
    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    waiting, woke = Event(), Event()
    checks = []

    def fm_check() -> bool:
        checks.append(True)
        return env.fm[0] is True

    svc = build_service(
        env.settings.paths.db_path,
        env.config,
        renderer_factory=env.gpu.renderer,
        tagger_factory=env.gpu.tagger,
        kits=load_kits(),
        fm_check=fm_check,
    )
    wait = svc._wait

    def observe_wait(seconds: float | None) -> None:
        if seconds == FM_POLL_SECONDS:
            waiting.set()
            wait(seconds)
            woke.set()
        else:
            wait(seconds)

    monkeypatch.setattr(svc, "_wait", observe_wait)
    try:
        with publish_lock(env.settings.paths.data_dir):
            svc.start()
            assert waiting.wait(10)
            assert svc.status().cpu_pending == 2
            queued_id = env.conn.execute("SELECT id FROM jobs WHERE status='queued'").fetchone()[0]
            assert not svc.skip(queued_id)
            assert not woke.wait(0.15)
            assert len(checks) == 3  # two admissions, then the full companion
            env.fm[0] = True
            if wake == "pause":
                svc.pause()
            elif wake == "quit":
                svc.stop_now(lambda code: pytest.fail("no draw is active"))
            if wake != "capacity":
                assert woke.wait(2)  # controls take effect while publication is still blocked
        assert woke.wait(5)
        if wake != "quit":
            reason = "fm_running" if wake == "capacity" else "paused"
            _wait_for(lambda: svc.status().reason == reason)
        assert len(checks) == (4 if wake == "capacity" else 3)
    finally:
        svc.stop(timeout=10)
    assert len(env.drawn()) == len(env.queued()) == 2


@pytest.mark.parametrize("draws_waiting", [True, False], ids=["draws", "publish-only"])
@pytest.mark.parametrize("deadline", ["fm", "idle"])
def test_renderer_release_deadlines_while_pack_lock_holds_tickets(
    env: Env, draws_waiting: bool, deadline: str
) -> None:
    from kitshot.pipeline.publish import publish_lock

    assert env.settings.paths.fm_user_dir is not None
    env.settings.paths.fm_user_dir.mkdir(parents=True, exist_ok=True)
    if deadline == "idle":
        set_overrides(env.conn, {"schedule.generate_while_fm_running": True}, env.config)
    with companion_client(env.settings.paths.db_path, env.config) as cpu:
        svc = env.service(companion=cpu, link=RecordingLink())
        with publish_lock(env.settings.paths.data_dir):
            assert svc.step() == 0
            assert svc.step() == 0
            if not draws_waiting:
                env.conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
            delay = svc.step()
            assert svc.status().models_loaded and svc.status().cpu_pending == 2
            if deadline == "fm":
                assert delay == FM_POLL_SECONDS
                env.fm[0] = True
                env.clock.advance(delay)
            else:
                assert delay == IDLE_UNLOAD_SECONDS
                env.clock.advance(delay - 1)
                assert svc.step() == 1 and svc.status().models_loaded
                env.clock.advance(1)
            svc.step()
            assert svc.exit and svc.exit.reason == "freed"
            assert not svc.status().models_loaded and svc.status().cpu_pending == 2


def test_worker_sends_rocm_evidence_before_model_failure(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = RocmSnapshot(index=2, name="Radeon", flash="pending", efficient="pending")
    decision = RocmSnapshot(
        index=2,
        name="Radeon",
        flash="failed",
        efficient="timeout",
        flash_reason=r"C:\Users\Sam Lee\failed" + "\nprivate",
        eligible=(),
    )

    def fail(model: str) -> FakeRenderer:
        observe(pending)
        observe(decision)
        applied(renderer="SDXL", slicing=True, base_tiling=False, detail_tiling=True)
        observe(decision)  # tagger reuses the same decision
        applied(renderer="SDXL", slicing=True, base_tiling=False, detail_tiling=True)
        applied(renderer="SDXL", slicing=True, base_tiling=True, detail_tiling=True)
        raise RuntimeError("HIP error: illegal memory access")

    out = io.StringIO()
    monkeypatch.setattr(env.gpu, "renderer", fail)
    svc = env.service(link=ChildLink(out))
    svc.step()
    messages = [json.loads(line) for line in out.getvalue().splitlines()]
    observations = [
        m["status"]["rocm"] for m in messages if m["type"] == "status" and "rocm" in m["status"]
    ]
    assert observations[0]["flash"] == "pending"
    assert observations[1]["flash"] == "failed" and observations[1]["slicing"] is None
    assert observations[2]["base_tiling"] is False
    assert observations[-1]["base_tiling"] is True
    lines = [line.text for line in svc.status().log if line.text.startswith("ROCm ")]
    assert len(lines) == 3
    assert r"%USERPROFILE%\failed" in lines[0] and "private" not in lines[0]
    assert "configured base): off" in lines[1] and "configured base): on" in lines[2]
    assert svc.status().gpu_fault and svc.status().rocm_historical


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
@pytest.mark.parametrize("running", [True, None], ids=["fm", "unknown"])
@pytest.mark.parametrize("queue", ["empty", "held", "generate-now"])
def test_fm_releases_resident_models_on_first_eligible_idle_pass(env, remote, running, queue):
    from kitshot.runtime.worker_service import IDLE_POLL_SECONDS

    env.conn.execute(
        "UPDATE jobs SET status='cancelled' WHERE unique_id NOT IN (?, ?)",
        (MINE_2, B_NEWGEN if queue == "held" else MINE_2),
    )
    set_overrides(env.conn, {"schedule.auto_groups": ["a"]}, env.config)
    channel = companion_client(env.settings.paths.db_path, env.config) if remote else nullcontext()
    with channel as cpu:
        link = RecordingLink()
        svc = env.service(companion=cpu, link=link)
        if queue == "generate-now":
            assert svc.generate_now(env.cid, request_id=11)
        assert svc.step() == 0 and svc.status().models_loaded
        if cpu:
            cpu.drain()
        draws = env.drawn()
        assert draws == [(MINE_2, "initial")]
        fm = Mock(return_value=False)
        svc._fm_check = fm

        start = env.clock()

        def wait(delay):
            if svc.exit:
                return
            assert delay == IDLE_POLL_SECONDS and env.clock() == start
            # FM starts between idle passes. The exhausted explicit request below
            # must release even if FM is already running on its first empty pass.
            assert svc.status().reason == ("held" if queue == "held" else "queue_empty")
            env.clock.advance(delay)
            fm.return_value = running

        svc._wait = wait
        if queue == "generate-now":
            fm.return_value = running
        svc._loop()
        assert svc.exit == Exit("freed")
        assert env.clock() - start == (0 if queue == "generate-now" else IDLE_POLL_SECONDS)
        assert fm.call_count == (1 if queue == "generate-now" else 2)
        assert env.drawn() == draws and env.gpu.renderers[0].closed == 1
        assert not svc.status().models_loaded and not svc.status().generate_now
        assert link.finished == ([11] if queue == "generate-now" else [])
        assert [item[0] for item in env.queued()] == ([B_NEWGEN] if queue == "held" else [])

        fresh = env.service(companion=cpu, link=RecordingLink())
        fresh._fm_check = Mock(side_effect=AssertionError("cold idle FM check"))
        for _ in range(2):
            assert fresh.step() == IDLE_POLL_SECONDS
        assert fresh.exit is None and env.drawn() == draws


@pytest.mark.parametrize("remote", [False, True], ids=["inline", "companion"])
@pytest.mark.parametrize("allow", [False, True], ids=["fm-absent", "allowed"])
def test_empty_models_remain_until_idle_deadline(env, remote, allow):
    env.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id!=?", (MINE_2,))
    set_overrides(env.conn, {"schedule.generate_while_fm_running": allow}, env.config)
    channel = companion_client(env.settings.paths.db_path, env.config) if remote else nullcontext()
    with channel as cpu:
        svc = env.service(companion=cpu, link=RecordingLink())
        assert svc.step() == 0
        if cpu:
            cpu.drain()
        fm = Mock(return_value=allow)
        svc._fm_check = fm
        assert svc.step() > 0 and svc.status().models_loaded
        env.clock.advance(IDLE_UNLOAD_SECONDS - 1)
        assert svc.step() == 1 and svc.exit is None
        env.clock.advance(1)
        assert svc.step() > 0 and svc.exit == Exit("freed")
        assert env.gpu.renderers[0].closed == 1 and len(env.drawn()) == 1
        assert fm.call_count == (0 if allow else 3)


@pytest.mark.parametrize("timing", ["completion", "probe"])
def test_new_generate_now_keeps_idle_renderer_for_active_career(env, monkeypatch, timing):
    link = RecordingLink()
    svc = env.service(link=link)
    env.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id != ?", (MINE_2,))
    assert svc.generate_now(env.cid, request_id=1)
    assert svc.step() == 0

    def click():
        manual.generate(env.conn, env.cid, [STAR], env.settings)
        assert svc.generate_now(env.cid, request_id=2)
        return True

    if timing == "completion":

        def finished(request_id):
            link.finished.append(request_id)
            click()

        monkeypatch.setattr(link, "generate_now_finished", finished)
        svc._fm_check = Mock(side_effect=AssertionError("new override should skip FM probe"))
    else:
        svc._fm_check = click
    assert svc.step() == 0
    assert link.finished == [1] and svc.status().generate_now
    assert svc.status().models_loaded and svc.exit is None
    assert svc.step() == 0 and env.drawn()[-1][0] == STAR
    assert len(env.gpu.renderers) == 1


@pytest.mark.parametrize("new_career_authorized", [False, True])
def test_idle_completion_rechecks_request_against_current_career(
    env, monkeypatch, new_career_authorized
):
    link = RecordingLink()
    svc = env.service(link=link)
    old_id = env.cid
    env.conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id != ?", (MINE_2,))
    assert svc.generate_now(old_id, request_id=1)
    assert svc.step() == 0

    def switch_and_click(request_id):
        link.finished.append(request_id)
        if request_id != 1:
            return
        run_sync(
            env.conn,
            snapshot(world(), career="second", file_name="second.fm"),
            env.settings,
            save_file="second.fm",
            save_mtime=100,
        )
        assert env.cid != old_id
        assert svc.generate_now(env.cid if new_career_authorized else old_id, request_id=2)

    monkeypatch.setattr(link, "generate_now_finished", switch_and_click)
    env.fm[0] = True
    svc.step()
    if new_career_authorized:
        assert svc.exit is None and svc.status().models_loaded
        assert link.finished == [1] and svc.status().generate_now_career_id == env.cid
        assert svc.step() == 0
        assert (
            env.conn.execute("SELECT career_id FROM images ORDER BY id DESC LIMIT 1").fetchone()[0]
            == env.cid
        )
    else:
        assert svc.exit == Exit("freed") and not svc.status().models_loaded
        assert not svc.status().generate_now and link.finished == [1, 2]
        assert len(env.drawn()) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_runtime_start_reconciliation_transaction(env, monkeypatch, fail):
    from kitshot.core.records import HUMAN_MANAGER_JOB
    from kitshot.persistence import publication
    from kitshot.persistence import settings as persisted_settings
    from kitshot.pipeline import reclassification, sync_operation
    from kitshot.runtime.composition import Runtime

    env.conn.execute(
        "UPDATE players SET is_staff=1, staff_job=? WHERE unique_id=?",
        (HUMAN_MANAGER_JOB, MINE),
    )
    env.conn.execute("DELETE FROM jobs WHERE unique_id=?", (MINE,))
    publication.mark_pending(env.conn)
    set_overrides(env.conn, {"staff.include_human_manager": False}, env.config)
    calls = []
    refresh = sync_operation.refresh_photos
    manager = reclassification.reconcile_human_managers
    packs = reclassification.reconcile_facepacks
    baseline = []
    settings_reads = []
    load = persisted_settings.load_settings

    def read_current_settings(conn=None, defaults_path=None):
        settings = load(conn, defaults_path)
        if conn is not None and conn.in_transaction:
            settings_reads.append((conn, settings))
        return settings

    monkeypatch.setattr(persisted_settings, "load_settings", read_current_settings)

    def refresh_photos(conn, settings, *, read_settings):
        assert not conn.in_transaction and not settings.staff.include_human_manager
        calls.append("refresh")
        refresh(conn, settings, read_settings=read_settings)
        set_overrides(conn, {"staff.include_human_manager": True}, env.config)
        baseline.extend(conn.iterdump())

    def managers(conn, settings):
        assert conn.in_transaction and settings.staff.include_human_manager
        assert settings_reads[-1][0] is conn and settings_reads[-1][1] is settings
        calls.append(("manager", conn, settings))
        manager(conn, settings)

    def facepacks(conn, settings):
        assert conn.in_transaction and calls[-1][0] == "manager"
        assert calls[-1][1] is conn and calls[-1][2] is settings
        calls.append("packs")
        packs(conn, settings)
        if fail:
            raise RuntimeError("injected reconciliation failure")

    monkeypatch.setattr(sync_operation, "refresh_photos", refresh_photos)
    monkeypatch.setattr(reclassification, "reconcile_human_managers", managers)
    monkeypatch.setattr(reclassification, "reconcile_facepacks", facepacks)
    worker, syncer, retention = Mock(), Mock(), Mock()
    runtime = Runtime(
        app=Mock(),
        context=Mock(
            db_path=env.settings.paths.db_path, defaults_path=env.config, portrait_plugin=None
        ),
        worker=worker,
        syncer=syncer,
        poller=None,
        download=None,
        host="127.0.0.1",
        port=0,
        retention=retention,
    )

    def recovered():
        assert (
            env.conn.execute("SELECT status FROM jobs WHERE unique_id=?", (MINE,)).fetchone()[0]
            == "queued"
        )
        calls.append("recover")

    syncer.recover_if_pending.side_effect = recovered
    worker.start.side_effect = lambda: calls.append("worker")
    if fail:
        with pytest.raises(RuntimeError, match="injected reconciliation failure"):
            runtime.start()
        assert list(env.conn.iterdump()) == baseline
        syncer.recover_if_pending.assert_not_called()
        worker.start.assert_not_called()
    else:
        runtime.start()
        syncer.recover_if_pending.assert_called_once()
        worker.start.assert_called_once()
        assert MINE in [uid for uid, _, _ in env.queued()]
    assert calls[0] == "refresh" and calls[1][0] == "manager"
    assert calls[2:] == (["packs"] if fail else ["packs", "recover", "worker"])
    assert publication.pending(env.conn)
    with transaction(env.conn):
        assert env.conn.in_transaction
