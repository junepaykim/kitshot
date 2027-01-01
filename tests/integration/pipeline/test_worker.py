"""The job runner with a fake renderer and tagger: no GPU, no save."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NamedTuple
from unittest.mock import Mock

import pytest
from factories import (
    ABROAD,
    GAME_DATE,
    MANUAL,
    MY_CLUB,
    MY_LEAGUE_COMP,
    NEWGEN,
    PLAIN_PERSONALITY,
    RIVAL,
    RIVAL_2,
    manual_cutoffs,
    media_person,
    player,
    snapshot,
    staff_member,
)
from fakes import VERDICTS, FakeRenderer, FakeTagger, figure
from PIL import Image
from support.sdxl import fake_sdxl
from support.tagger import TaggerBackend

from kitshot.core.job_records import Job, JobFilter
from kitshot.core.prompt import CONTENT_NEGATIVE, YOUNG_NEGATIVE, Prompt
from kitshot.core.records import Appointment
from kitshot.core.settings_values import IMAGE_MODELS, StyleSettings
from kitshot.core.traits import personality_to_json, picture_seed, sample_sheet
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db
from kitshot.persistence.jobs import JobGone, load_career
from kitshot.persistence.settings import (
    Paths,
    PersonalitySettings,
    Settings,
    load_settings,
    set_overrides,
)
from kitshot.persistence.sheet_store import load_man_sheet, load_sheet
from kitshot.pipeline import custom_portraits, manual, settings_history
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import MAX_ATTEMPTS, Preview, Worker
from kitshot.render.renderer import ANIMAGINE, REALVIS, SdxlModel
from kitshot.runtime.locks import WorkerBusy, worker_lock
from kitshot.web.queries import players as players_reads
from kitshot.web.queries import review as review_reads

OLD_HAND = 1001  # my club, 29: W08
KEEPER = 1002  # my club goalkeeper, 17: W02 (under 18)
STAR = NEWGEN + 1  # group A elsewhere
LEAGUE_B = NEWGEN + 2  # group B in my league

MINE = JobFilter(groups=frozenset({"a"}), my_club_only=True)


def world() -> list:
    return [
        player(OLD_HAND, name="Old Hand", age=29),
        player(KEEPER, name="Keeper", age=17, goalkeeper=True),
        player(STAR, name="Star", ca=160, pa=180, club_id=RIVAL, age=19),
        player(LEAGUE_B, name="League B", ca=90, pa=152, club_id=RIVAL, age=20),
    ]


@dataclass
class Env:
    conn: sqlite3.Connection
    settings: Settings
    fm: Path
    data: Path

    @property
    def pack(self) -> Path:
        career = load_career(self.conn)
        assert career is not None
        return self.fm / "graphics" / "kitshot" / career.key

    def worker(
        self,
        renderer: FakeRenderer | None = None,
        tagger: FakeTagger | None = None,
        fm: bool | None = False,
        settings: Settings | None = None,
        read_settings: Callable[[], Settings] | None = None,
        execution_mode_for: Callable[[Settings, Job], Literal["normal", "reduced"]] | None = None,
    ) -> tuple[Worker, FakeRenderer, FakeTagger]:
        s = settings or self.settings
        # The fake tagger sees whom the settings draw: one girl, or one man.
        r = renderer or FakeRenderer()
        t = tagger or FakeTagger(default="boy" if s.style.player_gender == "male" else "pass")
        career = load_career(self.conn)
        assert career is not None
        w = Worker(
            self.conn,
            s,
            load_kits(),
            career,
            renderer_factory=lambda _model: r,
            tagger_factory=lambda: t,
            fm_check=lambda: fm,
            log=lambda *_: None,
            read_settings=read_settings,
            **({"execution_mode_for": execution_mode_for} if execution_mode_for else {}),
        )
        return w, r, t

    def jobs(self) -> dict[int, str]:
        return {
            r["unique_id"]: r["status"]
            for r in self.conn.execute("SELECT unique_id, status FROM jobs ORDER BY id")
        }

    def current(self, uid: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM images WHERE unique_id = ? AND is_current = 1", (uid,)
        ).fetchone()


@pytest.fixture
def settings(settings: Settings) -> Settings:
    """Manual numbers: these tests are not about league shares (Phase 16)."""
    return manual_cutoffs(settings)  # type: ignore[return-value]


@pytest.fixture
def conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    set_overrides(conn, MANUAL)
    return conn


@pytest.fixture
def env(conn: sqlite3.Connection, settings: Settings, tmp_path: Path) -> Env:
    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    run_sync(conn, snapshot(world()), s, save_file="career.fm")
    return Env(conn, s, tmp_path / "fm", tmp_path / "data")


def transfer_during_first_render(
    env: Env, renderer: FakeRenderer, monkeypatch: pytest.MonkeyPatch, uid: int, club: int | None
) -> None:
    render = renderer.render

    def transfer(*args, **kwargs):
        if not renderer.calls:
            people = [replace(p, club_id=club) if p.unique_id == uid else p for p in world()]
            run_sync(env.conn, snapshot(people), env.settings, save_file="career.fm")
            assert env.jobs()[uid] == "running"
        return render(*args, **kwargs)

    monkeypatch.setattr(renderer, "render", transfer)


@pytest.mark.parametrize(
    ("uid", "club", "followup"),
    [
        (STAR, MY_CLUB, "kit"),  # remains tracked
        (LEAGUE_B, MY_CLUB, "upgrade"),  # promoted on arrival: one A job covers the kit too
        (STAR, None, None),  # a tracked free agent waits for a kit
        (LEAGUE_B, RIVAL_2, None),  # untracked at the new club
        (STAR, RIVAL, None),  # repeated sync without a transfer
    ],
)
def test_transfer_during_render_plans_once_for_latest_target(
    env: Env, monkeypatch: pytest.MonkeyPatch, uid: int, club: int | None, followup: str | None
) -> None:
    worker, renderer, _ = env.worker(read_settings=lambda: env.settings)
    job = next(j for j in worker.runnable(JobFilter()) if j.unique_id == uid)
    # A new age policy applies to the follow-up, even though the worker drew using the old one.
    env.settings = replace(env.settings, age=replace(env.settings.age, a_my_club=((15, "W05"),)))
    transfer_during_first_render(env, renderer, monkeypatch, uid, club)
    assert worker.run_job(job).status == "done"
    first = env.current(uid)
    assert (first["version"], first["club_id"]) == (1, RIVAL)
    history = "SELECT kind, status, target_club_id FROM jobs WHERE unique_id = ? ORDER BY id"
    expected = [("initial", "done", RIVAL)]
    if followup:
        expected.append((followup, "queued", club))
    assert [tuple(row) for row in env.conn.execute(history, (uid,))] == expected

    if followup:
        (next_job,) = [j for j in worker.runnable(JobFilter()) if j.unique_id == uid]
        assert (next_job.manual, next_job.group, next_job.target_band) == (False, "a", "W05")
        assert worker.run_job(next_job).status == "done"
        second = env.current(uid)
        assert (second["version"], second["club_id"], second["traits_version"]) == (
            2,
            club,
            first["traits_version"],
        )
        assert [tuple(row) for row in env.conn.execute(history, (uid,))] == [
            ("initial", "done", RIVAL),
            (followup, "done", club),
        ]


def test_qc_failure_during_transfer_replans_only_for_the_new_club(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, renderer, _ = env.worker(tagger=FakeTagger(default="sensitive"))
    job = next(j for j in worker.runnable(JobFilter()) if j.unique_id == STAR)
    transfer_during_first_render(env, renderer, monkeypatch, STAR, MY_CLUB)
    assert worker.run_job(job).status == "failed"
    (followup,) = [j for j in worker.runnable(JobFilter()) if j.unique_id == STAR]
    assert (followup.kind, followup.target_club_id) == ("initial", MY_CLUB)
    assert worker.run_job(followup).status == "failed"
    assert env.current(STAR) is None
    history = env.conn.execute(
        "SELECT status, target_club_id FROM jobs WHERE unique_id = ? ORDER BY id", (STAR,)
    )
    assert [tuple(row) for row in history] == [("failed", RIVAL), ("failed", MY_CLUB)]


def test_transfer_followup_insert_failure_rolls_back_completion(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = [replace(p, club_id=MY_CLUB) if p.unique_id == STAR else p for p in world()]
    run_sync(env.conn, snapshot(before), env.settings, save_file="career.fm")
    worker, renderer, _ = env.worker()
    job = next(j for j in worker.runnable(JobFilter()) if j.unique_id == STAR)
    assert job.target_club_id == MY_CLUB
    transfer_during_first_render(env, renderer, monkeypatch, STAR, RIVAL)
    env.conn.execute(
        "CREATE TEMP TRIGGER refuse_kit BEFORE INSERT ON jobs WHEN NEW.kind = 'kit'"
        " BEGIN SELECT RAISE(ABORT, 'failed to queue kit'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="failed to queue kit"):
        worker.run_job(job)
    assert env.conn.execute("SELECT id FROM images WHERE unique_id = ?", (STAR,)).fetchall() == []
    rows = env.conn.execute("SELECT id, status FROM jobs WHERE unique_id = ?", (STAR,))
    assert [tuple(row) for row in rows] == [(job.id, "queued")]

    env.conn.execute("DROP TRIGGER refuse_kit")
    (retry,) = [j for j in worker.runnable(JobFilter()) if j.unique_id == STAR]
    assert retry.id == job.id and worker.run_job(retry).status == "done"
    (followup,) = [j for j in worker.runnable(JobFilter()) if j.unique_id == STAR]
    assert (followup.kind, followup.target_club_id) == ("kit", RIVAL)


def test_changed_selection_is_rejected_then_fresh_job_runs(env: Env) -> None:
    from kitshot.persistence.jobs import JobGone
    from kitshot.pipeline import manual

    w, renderer, _ = env.worker()
    selected = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
    manual.new_face(env.conn, w.career.id, OLD_HAND, env.settings)
    with pytest.raises(JobGone):
        w.run_job(selected)
    assert renderer.calls == []
    fresh = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
    assert fresh.kind == "reroll" and fresh.revision > selected.revision
    assert w.run_job(fresh).job.kind == "reroll"


def test_inline_run_limit_refunds_a_cancelled_draw(env: Env, monkeypatch: pytest.MonkeyPatch):
    worker, renderer, _ = env.worker()
    first, second = worker.runnable(MINE)
    render = renderer.render

    def cancel_first(*args, **kwargs):
        if not renderer.renders:
            env.conn.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (first.id,))
        return render(*args, **kwargs)

    monkeypatch.setattr(renderer, "render", cancel_first)
    summary = worker.run(MINE, limit=1, publish=False)
    assert [outcome.job.id for outcome in summary.done] == [second.id]
    assert not summary.failed and env.jobs()[first.unique_id] == "cancelled"


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped"])
def test_fatal_tagger_offload_while_cleaning_up_cancelled_job(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    from kitshot.persistence.jobs import JobGone
    from kitshot.render.gpu import is_fatal

    settings = replace(env.settings, render=replace(env.settings.render, tagger_keep_on_gpu=True))
    worker, _, _ = env.worker(settings=settings)
    backend = TaggerBackend(monkeypatch, tmp_path)
    tagger = backend.load()
    monkeypatch.setattr(worker, "_tagger_factory", lambda: tagger)
    job = worker.runnable(MINE)[0]
    assert worker.tagger is tagger and tagger.gpu_resident
    cancelled = JobGone("job cancelled while drawing")
    monkeypatch.setattr(worker, "_run_job", Mock(side_effect=cancelled))
    fault = RuntimeError("CUDA error: an illegal memory access was encountered")
    cleanup = fault
    if wrapped:
        cleanup = RuntimeError("tagger offload failed")
        cleanup.__cause__ = fault
    backend.empty_cache.side_effect = cleanup

    with pytest.raises(RuntimeError) as caught:
        worker.run_job(job)
    assert caught.value is cleanup and is_fatal(caught.value)
    assert caught.value.__cause__ is (fault if wrapped else None)
    assert any(str(cancelled) in note for note in caught.value.__notes__)
    assert not worker.models_loaded and env.jobs()[job.unique_id] == "queued"


def test_same_request_replaced_in_same_second_invalidates_selection(env: Env) -> None:
    from kitshot.persistence.jobs import JobGone
    from kitshot.pipeline import manual

    w, renderer, _ = env.worker()
    manual.new_face(env.conn, w.career.id, OLD_HAND, env.settings, now=123)
    selected = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
    manual.new_face(env.conn, w.career.id, OLD_HAND, env.settings, now=123)
    with pytest.raises(JobGone):
        w.run_job(selected)
    assert renderer.calls == []


@pytest.mark.parametrize("column,value", [("present", 0), ("in_scope", 0), ("pin", "never")])
def test_claim_rechecks_player_eligibility(env: Env, column: str, value: object) -> None:
    from kitshot.persistence.jobs import JobGone

    w, renderer, _ = env.worker()
    selected = w.runnable(MINE)[0]
    env.conn.execute(
        f"UPDATE players SET {column} = ? WHERE unique_id = ?", (value, selected.unique_id)
    )
    with pytest.raises(JobGone):
        w.run_job(selected)
    assert env.jobs()[selected.unique_id] == "cancelled"
    assert renderer.calls == []


def test_interrupted_reroll_reuses_allocated_sheet_seed_and_preview(env: Env) -> None:
    from kitshot.core.traits import picture_seed
    from kitshot.persistence.sheet_store import load_sheet
    from kitshot.pipeline import manual

    w, _, _ = env.worker()
    initial = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
    w.run_job(initial)
    original_sheet = load_sheet(env.conn, w.career.id, OLD_HAND)
    manual.new_face(env.conn, w.career.id, OLD_HAND, env.settings)
    reroll = next(p for p in w.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert reroll.job.traits_version is None
    seeds = []
    for _ in range(2):
        renderer = FakeRenderer(fail_on_call=1, exc=RuntimeError("interrupted"))
        w, _, _ = env.worker(renderer)
        job = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
        with pytest.raises(RuntimeError, match="interrupted"):
            w.run_job(job)
        assert renderer.prompts == [reroll.prompt]
        seeds.append(renderer.calls[0][1])
        assert env.jobs()[OLD_HAND] == "queued"
        assert load_sheet(env.conn, w.career.id, OLD_HAND) == original_sheet
    assert seeds[0] == seeds[1]
    preview = next(p for p in w.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert preview.job.traits_version == 2
    assert (preview.sheet, preview.prompt) == (reroll.sheet, reroll.prompt)
    assert picture_seed(preview.sheet.base_seed, 2, 0, 0) == seeds[0]
    assert (
        env.conn.execute("SELECT COUNT(*) FROM traits WHERE unique_id = ?", (OLD_HAND,)).fetchone()[
            0
        ]
        == 2
    )
    # Restart recovery uses the same allocation even when the last process died running.
    env.conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (preview.job.id,))
    w, renderer, _ = env.worker()
    assert w.requeue_stale() == 1
    w.run_job(next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND))
    assert renderer.calls[0][1] == seeds[0]
    assert renderer.prompts[0] == preview.prompt
    assert env.current(OLD_HAND)["traits_version"] == 2


def test_restore_sheet_controls_next_redraw_and_reroll_versions(env: Env) -> None:
    from kitshot.persistence.sheet_store import load_sheet
    from kitshot.pipeline import manual
    from kitshot.web.queries.players import player_detail

    w, _, _ = env.worker()

    def draw() -> None:
        w.run_job(next(j for j in w.runnable(JobFilter()) if j.unique_id == STAR))

    draw()
    original = env.current(STAR)
    manual.new_face(env.conn, w.career.id, STAR, env.settings)
    draw()
    assert env.current(STAR)["traits_version"] == 2
    manual.restore_picture(env.conn, w.career.id, w.career.key, STAR, original["id"], env.settings)
    assert load_sheet(env.conn, w.career.id, STAR)[0] == 1
    detail = player_detail(env.conn, w.career.id, STAR, env.data)
    assert detail["sheet"]["version"] == 1
    manual.new_picture(env.conn, w.career.id, STAR, env.settings)
    draw()
    assert env.current(STAR)["traits_version"] == 1
    manual.new_face(env.conn, w.career.id, STAR, env.settings)
    draw()
    assert env.current(STAR)["traits_version"] == 3


@pytest.mark.parametrize(
    "returncode,stdout,expected",
    [
        (1, b"", None),
        (1, b'"fm.exe"', None),
        (0, b'"FM.exe","12"', True),
        (0, b"INFO: No tasks are running", False),
    ],
)
@pytest.mark.parametrize("kind", ["windows", "wsl"])
def test_fm_process_check_respects_command_result(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    returncode: int,
    stdout: bytes,
    expected: bool | None,
) -> None:
    import subprocess

    from kitshot.platform import platform_info, procs
    from kitshot.runtime.locks import fm_running

    calls: list[tuple[list[str], dict]] = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout)

    monkeypatch.setattr(platform_info, "current", lambda: kind)
    monkeypatch.setattr(procs, "windows_tool", lambda name, k, env: f"/x/{name}")
    monkeypatch.setattr(subprocess, "run", run)
    assert fm_running() is expected
    assert calls[0][0] == procs.tasklist_command("/x/tasklist.exe")
    assert calls[0][1]["timeout"] == 30


def test_fm_process_check_without_tasklist_cannot_tell(monkeypatch: pytest.MonkeyPatch) -> None:
    from kitshot.platform import platform_info, procs
    from kitshot.runtime.locks import fm_running

    monkeypatch.setattr(platform_info, "current", lambda: "wsl")
    monkeypatch.setattr(procs, "windows_tool", lambda name, k, env: None)
    assert fm_running() is None


def test_fm_process_check_on_linux_looks_for_wine_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kitshot.platform import platform_info
    from kitshot.runtime import locks

    monkeypatch.setattr(platform_info, "current", lambda: "linux")
    monkeypatch.setattr(locks, "_process_names", lambda: ["bash\n", "fm.exe\n"])
    assert locks.fm_running() is True
    monkeypatch.setattr(locks, "_process_names", lambda: ["bash\n"])
    assert locks.fm_running() is False


def test_my_club_run_generates_publishes_and_a_rerun_changes_nothing(env: Env) -> None:
    w, r, _t = env.worker()
    summary = w.run(MINE)
    assert {o.job.unique_id for o in summary.done} == {OLD_HAND, KEEPER}
    assert summary.failed == [] and summary.stopped is None
    # Group A: three candidates and a detail pass each.
    assert (r.renders, r.details) == (6, 2)
    assert env.jobs() == {OLD_HAND: "done", KEEPER: "done", STAR: "queued", LEAGUE_B: "queued"}

    for uid in (OLD_HAND, KEEPER):
        img = env.current(uid)
        assert (
            img is not None
            and img["model"] == IMAGE_MODELS["animagine"].repo
            and img["group_name"] == "a"
        )
        assert img["prompt"].startswith("1girl, safe, solo, ")
        assert set(CONTENT_NEGATIVE.split(", ")) <= set(img["negative_prompt"].split(", "))
        master = env.data / img["master_path"]
        assert master.is_file() and master.parent.name == str(uid)
        assert master.parent.parent.name == env.pack.name  # data/masters/<career>/<uid>/
        with Image.open(master) as im:
            # The detailed picture (x1.5) cropped to 3:4 is the master.
            assert im.size == (81, 108)
            assert "1girl" in im.info["facegen"]
        with Image.open(env.pack / f"{uid}.png") as im:
            assert im.size == (768, 1024)  # group A's published size: 3:4, 1024 high
        render = json.loads(img["render"])
        assert render["detail"]["used"] and render["my_club"]
        check = json.loads(img["check_result"])
        assert check["passed"] and len(check["candidates"]) == 3
    keeper = env.current(KEEPER)
    assert keeper["age_band"] == "W02" and YOUNG_NEGATIVE in keeper["negative_prompt"]
    assert "goalkeeper" in keeper["prompt"]
    assert env.current(OLD_HAND)["age_band"] == "W08"
    assert YOUNG_NEGATIVE not in env.current(OLD_HAND)["negative_prompt"]
    assert summary.publish is not None and summary.publish.written == 2
    xml = (env.pack / "config.xml").read_text()
    assert f'from="{OLD_HAND}"' in xml and f'from="{KEEPER}"' in xml and f'from="{STAR}"' not in xml

    # Re-running changes nothing: no jobs, no rewritten files, no new queue entries.
    before = {p.name: p.stat().st_mtime_ns for p in env.pack.iterdir()}
    again, r2, _ = env.worker()
    summary2 = again.run(MINE)
    assert summary2.done == [] and r2.renders == 0
    assert summary2.publish is not None and not summary2.publish.changed
    assert {p.name: p.stat().st_mtime_ns for p in env.pack.iterdir()} == before
    report = run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm")
    assert not report.enqueued and not report.updated and not report.cancelled


@pytest.mark.parametrize("fm_check_fails", [False, True])
@pytest.mark.parametrize("fatal_cleanup", [False, True])
def test_run_publishes_completed_jobs_when_tagger_cleanup_fails(
    env: Env, fm_check_fails: bool, fatal_cleanup: bool
) -> None:
    cleanup_error = RuntimeError(
        "CUDA error: illegal memory access" if fatal_cleanup else "tagger offload failed"
    )
    run_error = OSError("FM process check failed")

    class FailingOffloadTagger(FakeTagger):
        offloads = 0

        def set_keep_on_gpu(self, keep: bool) -> None:
            if not keep:
                self.offloads += 1
                raise cleanup_error

    tagger = FailingOffloadTagger()
    worker, _, _ = env.worker(tagger=tagger)
    first, second = worker.runnable(MINE)
    # The first job commits. Before the second job, FM starts or the check itself fails.
    worker.fm_check = Mock(side_effect=[False, run_error if fm_check_fails else True])
    expected = run_error if fm_check_fails and not fatal_cleanup else cleanup_error
    with pytest.raises(type(expected)) as caught:
        worker.run(MINE)
    assert caught.value is expected
    assert tagger.offloads == 1
    assert env.jobs()[first.unique_id] == "done" and env.jobs()[second.unique_id] == "queued"
    assert (env.pack / f"{first.unique_id}.png").is_file()
    assert f'from="{first.unique_id}"' in (env.pack / "config.xml").read_text()


def test_run_counts_and_publishes_the_last_job_after_a_tagger_offload_error(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    tagger = FakeTagger()
    worker, _, _ = env.worker(tagger=tagger)

    def fail_offload(keep: bool) -> None:
        if not keep:
            raise RuntimeError("tagger offload failed")

    monkeypatch.setattr(tagger, "set_keep_on_gpu", fail_offload, raising=False)
    summary = worker.run(MINE, limit=1)
    assert len(summary.done) == 1 and not summary.failed
    assert tagger.closed == 1
    assert summary.publish is not None and summary.publish.written == 1
    assert (env.pack / f"{summary.done[0].job.unique_id}.png").is_file()


def test_same_job_gives_the_same_seeds_and_prompt(env: Env, tmp_path: Path) -> None:
    w, r, _ = env.worker()
    w.run(MINE, limit=1, publish=False)
    first = (r.calls, r.prompts[0])
    # Forget the picture and the sheet, then redo: same career key, same player.
    env.conn.execute("DELETE FROM images")
    env.conn.execute("DELETE FROM traits")
    env.conn.execute("UPDATE players SET active_traits_version = NULL")
    env.conn.execute("UPDATE jobs SET status = 'queued', traits_version = NULL")
    w2, r2, _ = env.worker()
    w2.run(MINE, limit=1, publish=False)
    assert (r2.calls, r2.prompts[0]) == first


def test_the_best_passing_candidate_is_chosen(env: Env) -> None:
    w, r, _t = env.worker(tagger=FakeTagger(["sensitive", "pass", "good"]))
    outcome = w.run(MINE, limit=1).done[0]
    img = env.current(outcome.job.unique_id)
    check = json.loads(img["check_result"])
    assert check["chosen"]["index"] == 2
    assert img["seed"] == r.calls[2][1]
    assert [c["passed"] for c in check["candidates"]] == [False, True, True]
    assert check["candidates"][0]["failures"][0].startswith("rated sensitive")


@pytest.mark.parametrize(("gender", "uid"), [("female", 1871), ("male", 1038)])
@pytest.mark.parametrize(("model", "winner"), [("animagine", 2), ("realvis", 1)])
def test_worker_breaks_score_ties_with_the_drawn_shot_and_model_treatment(
    env: Env, monkeypatch: pytest.MonkeyPatch, gender: str, uid: int, model: str, winner: int
) -> None:
    """These free-mode faces have slit pupils and fold their arms in picture one.

    Only the illustration draws slit pupils. The crossed arms remain visible on both models.
    """
    settings = replace(
        env.settings,
        style=replace(env.settings.style, model=model, player_gender=gender, palette_mode="free"),
    )
    run_sync(env.conn, snapshot([*world(), player(uid)]), settings, save_file="career.fm")
    plain = "boy" if gender == "male" else "pass"
    base = VERDICTS[plain]
    for tag, probability in (("crossed arms", 0.6), ("slit pupils", 0.95)):
        monkeypatch.setitem(VERDICTS, tag, replace(base, tags={**base.tags, tag: probability}))
    tagger = FakeTagger([plain, "crossed arms", "slit pupils"], default=plain)
    worker, renderer, _ = env.worker(FakeRenderer(model), tagger, settings=settings)
    job = next(job for job in worker.runnable(MINE) if job.unique_id == uid)
    assert worker.run_job(job, publish=False).status == "done"

    image = env.current(uid)
    assert image is not None
    render = json.loads(image["render"])
    assert render["shot"]["gesture"] == "crossed"
    assert render["appearance"]["pupil_shape"] == "slit"
    check = json.loads(image["check_result"])
    plain_result, arms, eyes = check["candidates"]
    assert all(candidate["passed"] for candidate in check["candidates"])
    assert plain_result["score"] == arms["score"] == eyes["score"]
    assert plain_result["traits"] == arms["traits"] == eyes["traits"]
    assert check["chosen"]["index"] == winner
    assert check["attempts"] == 1 and (renderer.renders, renderer.details) == (3, 1)
    assert render["detail"]["used"]


def test_worker_can_use_an_injected_content_policy_for_candidates_and_detail(env: Env) -> None:
    career = load_career(env.conn)
    assert career is not None
    policy = Mock(return_value=False)
    worker = Worker(
        env.conn,
        env.settings,
        load_kits(),
        career,
        renderer_factory=lambda _model: FakeRenderer(),
        tagger_factory=lambda: FakeTagger(default="sensitive"),
        content_check_for=policy,
    )
    job = worker.runnable(MINE)[0]
    outcome = worker.run_job(job, publish=False)
    assert outcome.status == "done"
    policy.assert_called_once_with(env.settings, outcome.job)
    image = env.current(job.unique_id)
    check = json.loads(image["check_result"])
    assert check["attempts"] == 1
    assert all(c["rating"] == "sensitive" and c["passed"] for c in check["candidates"])
    render = json.loads(image["render"])
    assert render["qc_content_enforced"] is False
    assert render["detail"]["used"] and render["detail"]["check"]["rating"] == "sensitive"


def test_a_round_with_no_pass_retries_with_new_seeds(env: Env) -> None:
    w, r, _t = env.worker(tagger=FakeTagger(["sensitive", "two", "sensitive", "pass"]))
    outcome = w.run(MINE, limit=1).done[0]
    seeds = [s for kind, s in r.calls if kind == "render"]
    assert len(seeds) == 6 and len(set(seeds)) == 6
    check = json.loads(env.current(outcome.job.unique_id)["check_result"])
    assert check["attempts"] == 2 and check["chosen"] == {
        "attempt": 1,
        "index": 0,
        "seed": seeds[3],
    }


def test_three_failed_rounds_go_to_review_and_nothing_is_published(env: Env) -> None:
    w, r, _ = env.worker(tagger=FakeTagger(["sensitive"] * (3 * MAX_ATTEMPTS)))
    summary = w.run(MINE, limit=1)
    assert len(summary.failed) == 1 and summary.done == []
    uid = summary.failed[0].job.unique_id
    assert r.renders == 3 * MAX_ATTEMPTS and r.details == 0
    assert env.jobs()[uid] == "failed"
    assert env.current(uid) is None
    rejected = env.conn.execute("SELECT * FROM images WHERE unique_id = ?", (uid,)).fetchone()
    assert rejected["is_current"] == 0 and rejected["published_path"] is None
    assert (env.data / rejected["master_path"]).is_file()
    assert not json.loads(rejected["check_result"])["passed"]
    assert not (env.pack / f"{uid}.png").exists()
    error = env.conn.execute("SELECT error FROM jobs WHERE unique_id = ?", (uid,)).fetchone()[0]
    assert "rated sensitive" in error
    # A re-sync does not queue the same failed job again.
    report = run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm")
    assert not report.enqueued


def test_a_detail_pass_that_fails_the_check_keeps_the_original(env: Env) -> None:
    w, r, _ = env.worker(tagger=FakeTagger(["pass", "pass", "pass", "sensitive"]))
    outcome = w.run(MINE, limit=1).done[0]
    img = env.current(outcome.job.unique_id)
    render = json.loads(img["render"])
    assert r.details == 1 and render["detail"]["used"] is False
    with Image.open(env.data / img["master_path"]) as im:
        assert im.size == (54, 72)  # the undetailed winner, cropped to 3:4
        from kitshot.render.picture import crop_to_aspect

        assert im.convert("RGB").tobytes() == crop_to_aspect(figure()).tobytes()


def test_group_b_draws_one_candidate_without_detail(env: Env) -> None:
    w, r, _ = env.worker()
    summary = w.run(JobFilter(groups=frozenset({"b"})))
    assert [o.job.unique_id for o in summary.done] == [LEAGUE_B]
    assert (r.renders, r.details) == (1, 0)
    with Image.open(env.pack / f"{LEAGUE_B}.png") as im:
        assert im.size == (576, 768)
    assert json.loads(env.current(LEAGUE_B)["render"])["my_club"] is False


def test_fm_running_stops_before_any_job(env: Env) -> None:
    loaded = []
    for state in (True, None):
        career = load_career(env.conn)
        assert career is not None
        w = Worker(
            env.conn,
            env.settings,
            load_kits(),
            career,
            renderer_factory=lambda _model: loaded.append(1) or FakeRenderer(),
            tagger_factory=FakeTagger,
            fm_check=lambda s=state: s,
            log=lambda *_: None,
        )
        summary = w.run(MINE)
        assert summary.stopped and summary.done == []
    assert loaded == []  # the model was never loaded
    assert set(env.jobs().values()) == {"queued"}
    # "Generate now" overrides.
    w, _r, _ = env.worker(fm=True)
    assert len(w.run(MINE, generate_now=True).done) == 2


def test_repeated_runs_share_the_renderer_and_park_the_tagger_between_batches(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(env.settings, render=replace(env.settings.render, tagger_keep_on_gpu=True))
    worker, renderer, _ = env.worker(settings=settings)
    backend = TaggerBackend(monkeypatch, tmp_path)
    tagger = backend.load()
    monkeypatch.setattr(worker, "_tagger_factory", lambda: tagger)

    first, second = worker.runnable(MINE)
    for job in (first, second):
        summary = worker.run(MINE, limit=1, publish=False)
        assert [outcome.job.id for outcome in summary.done] == [job.id]
        assert renderer.closed == 0 and tagger.model is not None
        assert not tagger.gpu_resident and backend.device == "cpu"


def test_a_new_model_setting_unloads_the_old_model_before_the_next_job(env: Env) -> None:
    """`style.model` is read again before each job (user, 2026-11-20): the loaded model is
    let go and the selected one loaded, and pictures record the model that drew them."""
    built: list[FakeRenderer] = []

    def factory(model: str) -> FakeRenderer:
        built.append(FakeRenderer(model))
        return built[-1]

    career = load_career(env.conn)
    assert career is not None
    w = Worker(
        env.conn,
        env.settings,
        load_kits(),
        career,
        renderer_factory=factory,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    first = w.renderer
    assert (
        first.model == IMAGE_MODELS["animagine"].repo and w.renderer is first
    )  # kept between uses
    w.settings = replace(
        env.settings,
        style=StyleSettings(model="realvis", player_gender="female", staff_gender="female"),
    )
    assert w.renderer.model == IMAGE_MODELS["realvis"].repo
    assert first.closed == 1 and [r.key for r in built] == ["animagine", "realvis"]

    assert len(w.run(MINE, unload=True).done) == 2
    models = {r[0] for r in env.conn.execute("SELECT model FROM images")}
    assert models == {IMAGE_MODELS["realvis"].repo}
    assert not w.models_loaded and built[-1].closed == 1
    assert w.renderer.model == IMAGE_MODELS["realvis"].repo  # reloads the selected one
    assert [r.key for r in built] == ["animagine", "realvis", "realvis"]


def test_mixed_batch_binds_one_renderer_and_encodes_only_its_keys(env, monkeypatch):
    from fakes import FakeZImageRenderer

    coach, scout, journalist = NEWGEN + 50, NEWGEN + 51, NEWGEN + 52
    s = _style(env.settings, "animagine", "woman")
    s = replace(s, style=replace(s.style, staff_model="realvis", journalist_model="zimage_turbo"))
    people = (OLD_HAND, coach, KEEPER, scout, journalist)
    run_sync(
        env.conn,
        snapshot(
            world()[:2],
            staff=[staff_member(coach), staff_member(scout, job="scout")],
            media=[media_person(journalist)],
        ),
        s,
        save_file="career.fm",
    )
    env.conn.executemany(
        "UPDATE jobs SET rank=? WHERE unique_id=?", [(rank, uid) for rank, uid in enumerate(people)]
    )
    career = load_career(env.conn)
    assert career is not None
    tagger = FakeTagger()
    built: list[FakeRenderer] = []
    trace: list[tuple[str, str]] = []

    def tagger_placement(keep):
        trace.append(("tagger", "gpu" if keep else "cpu"))

    monkeypatch.setattr(tagger, "set_keep_on_gpu", tagger_placement, raising=False)
    monkeypatch.setattr(
        "kitshot.pipeline.worker.release_free_memory", lambda: trace.append(("free", "memory"))
    )

    def build(key):
        assert all(renderer.closed == 1 for renderer in built)
        if built:
            assert trace[-1] == ("free", "memory")
        trace.append(("load", key))
        renderer = FakeZImageRenderer() if key == "zimage_turbo" else FakeRenderer(key)
        tagger.default = {"realvis": "boy", "animagine": "pass", "zimage_turbo": "sensitive"}[key]
        close = renderer.close

        def released():
            assert trace[-1] == ("tagger", "cpu")
            trace.append(("close", key))
            close()

        renderer.close = released
        built.append(renderer)
        return renderer

    worker = Worker(
        env.conn,
        s,
        load_kits(),
        career,
        renderer_factory=build,
        tagger_factory=lambda: tagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    preview = {portrait.job.unique_id: portrait for portrait in worker.preview(JobFilter())}
    targets = {
        OLD_HAND: "animagine",
        KEEPER: "animagine",
        coach: "realvis",
        scout: "realvis",
        journalist: "zimage_turbo",
    }
    assert {uid: portrait.model_key for uid, portrait in preview.items()} == targets
    assert worker.resident_model is None and not trace

    preview_one = worker._preview
    encoded_jobs = []

    def check_lookahead(job, *, check_reference=True):
        if not check_reference:
            assert targets[job.unique_id] == worker.resident_model
            encoded_jobs.append(job.unique_id)
        return preview_one(job, check_reference=check_reference)

    monkeypatch.setattr(worker, "_preview", check_lookahead)
    result = worker.run(JobFilter(), unload=True)
    assert [outcome.job.unique_id for outcome in result.done] == [OLD_HAND, KEEPER, coach, scout]
    assert [outcome.job.unique_id for outcome in result.failed] == [journalist]
    assert encoded_jobs == [KEEPER, scout]
    assert [event for event in trace if event[0] in ("load", "close")] == [
        ("load", "animagine"),
        ("close", "animagine"),
        ("load", "realvis"),
        ("close", "realvis"),
        ("load", "zimage_turbo"),
        ("close", "zimage_turbo"),
    ]
    for renderer, expected in zip(
        built, ((OLD_HAND, KEEPER), (coach, scout), (journalist,)), strict=True
    ):
        assert renderer.trips == [[preview[uid].prompt for uid in expected]]
    assert worker.resident_model is None
    assert built[0].details and built[1].details and not built[2].details

    for row in env.conn.execute("SELECT * FROM images ORDER BY id"):
        uid = row["unique_id"]
        key = targets[uid]
        render = json.loads(row["render"])
        assert row["model"] == IMAGE_MODELS[key].repo and render["capabilities"]["model"] == key
        if key == "zimage_turbo":
            assert render["prompt_recipe"] == "zimage_v2"
        else:
            assert "prompt_recipe" not in render
        assert (row["prompt"], row["negative_prompt"]) == (
            preview[uid].prompt.positive,
            preview[uid].prompt.negative,
        )
        assert (
            row["gender"] == "woman"
            and render["shot"].items() >= preview[uid].shot.context().items()
        )
        assert row["is_current"] == (uid != journalist)
        assert json.loads(row["check_result"])["passed"] == (uid != journalist)
    assert result.publish is not None and result.publish.written == 4
    assert env.current(journalist) is None


def test_failed_role_renderer_switch_keeps_an_allocated_job_for_retry(env):
    coach = NEWGEN + 50
    s = _style(env.settings, "animagine", "woman")
    s = replace(s, style=replace(s.style, staff_model="realvis"))
    run_sync(env.conn, snapshot(world(), staff=[staff_member(coach)]), s, save_file="career.fm")
    career = load_career(env.conn)
    assert career is not None
    loads = []

    def build(key):
        loads.append(key)
        if loads == ["animagine", "realvis"]:
            raise RuntimeError("renderer load interrupted")
        return FakeRenderer(key)

    worker = Worker(
        env.conn,
        s,
        load_kits(),
        career,
        renderer_factory=build,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    old = worker.renderer
    queued = next(job for job in worker.runnable(JobFilter()) if job.unique_id == coach)
    with pytest.raises(RuntimeError, match="renderer load interrupted"):
        worker.run_job(queued, publish=False)

    assert worker.resident_model is None and old.closed == 1
    retry = next(job for job in worker.runnable(JobFilter()) if job.unique_id == coach)
    assert retry.id == queued.id and retry.traits_version is not None
    assert retry.reserved_portrait_version is not None
    identity = load_sheet(env.conn, career.id, coach, retry.traits_version)
    assert identity is not None
    assert worker.run_job(retry, publish=False).status == "done"
    assert worker.resident_model == "realvis"
    assert loads == ["animagine", "realvis", "realvis"]
    current = env.current(coach)
    assert (current["traits_version"], current["version"]) == (
        retry.traits_version,
        retry.reserved_portrait_version,
    )
    assert load_sheet(env.conn, career.id, coach) == identity


def test_batch_waits_for_secondary_model_before_claim(env):
    s = _style(env.settings, "animagine", "woman")
    s = replace(
        s,
        style=replace(s.style, staff_model="realvis", journalist_model="realvis"),
        staff=replace(s.staff, enabled=False),
        media=replace(s.media, journalists=False, press_officers=False),
    )
    career = load_career(env.conn)
    assert career is not None
    present = {"animagine"}
    checked = []
    builds = Mock(side_effect=FakeRenderer)
    worker = Worker(
        env.conn,
        s,
        load_kits(),
        career,
        renderer_factory=builds,
        tagger_factory=FakeTagger,
        models_ready=lambda key: checked.append(key) or key in present,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    queued = worker.runnable(MINE)
    assert worker.preview(MINE) and not checked
    builds.assert_not_called()
    stopped = worker.run(MINE, publish=False)
    assert stopped.stopped and "realvis" in stopped.stopped
    assert checked == ["animagine", "realvis"]
    assert worker.runnable(MINE) == queued
    assert not env.conn.execute("SELECT 1 FROM traits").fetchone()
    builds.assert_not_called()

    checked.clear()
    present.add("realvis")
    assert len(worker.run(MINE, publish=False).done) == len(queued)
    assert checked == ["animagine", "realvis"] * len(queued)
    builds.assert_called_once_with("animagine")
    checked.clear()
    assert not worker.run(MINE, publish=False).done and not checked


def test_mixed_staff_redraw_reference_follows_target_model(env):
    from fakes import FakeZImageRenderer

    coach = NEWGEN + 50
    s = _style(env.settings, "zimage_turbo", "woman")
    s = replace(s, style=replace(s.style, staff_model="realvis"))
    run_sync(env.conn, snapshot(world(), staff=[staff_member(coach)]), s, save_file="career.fm")
    career = load_career(env.conn)
    assert career is not None
    renderers = []

    def build(key):
        renderer = FakeZImageRenderer() if key == "zimage_turbo" else FakeRenderer(key)
        renderers.append(renderer)
        return renderer

    worker = Worker(
        env.conn,
        s,
        load_kits(),
        career,
        renderer_factory=build,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    queued = next(job for job in worker.runnable(JobFilter()) if job.unique_id == coach)
    assert worker._preview(queued).reference_scale is None
    assert worker.run_job(queued, publish=False).status == "done"
    assert set(renderers[-1].references) == {None}
    original = env.current(coach)

    def redraw(model_key, scale, reason):
        assert manual.new_picture(env.conn, career.id, coach, worker.settings).queued == [coach]
        queued = next(job for job in worker.runnable(JobFilter()) if job.unique_id == coach)
        preview = worker._preview(queued)
        assert (preview.model_key, preview.reference_scale) == (model_key, scale)
        result = worker.run_job(queued, publish=False)
        assert result.status == "done"
        assert renderers[-1].key == model_key
        row = env.current(coach)
        assert row["traits_version"] == original["traits_version"]
        assert (row["prompt"], row["negative_prompt"]) == (
            preview.prompt.positive,
            preview.prompt.negative,
        )
        info = json.loads(row["render"])["reference"]
        assert (info["used"], info.get("why")) == (scale is not None, reason)
        assert (renderers[-1].references[-1] is not None) == (scale is not None)

    redraw("realvis", 0.1, None)
    worker.settings = replace(s, style=replace(s.style, staff_model="animagine"))
    redraw("animagine", None, f"the current picture was drawn by {IMAGE_MODELS['realvis'].repo}")
    worker.settings = replace(
        s, style=replace(s.style, model="realvis", staff_model="zimage_turbo")
    )
    redraw("zimage_turbo", None, "Z-Image-Turbo takes no reference picture")
    assert [renderer.key for renderer in renderers] == ["realvis", "animagine", "zimage_turbo"]


@pytest.mark.parametrize("model", ["realvis", "zimage_turbo"])
def test_studio_drafts_draw_and_save_the_staff_model(env, model):
    from fakes import FakeZImageRenderer

    from kitshot.core.manager_studio import StudioSettings
    from kitshot.pipeline import manager_portrait
    from kitshot.pipeline.portrait_setup import studio_preview

    manager = NEWGEN + 50
    s = _style(env.settings, "animagine", "woman")
    s = replace(s, style=replace(s.style, staff_model=model))
    run_sync(
        env.conn,
        snapshot(world(), staff=[staff_member(manager, human=True)]),
        s,
        save_file="career.fm",
    )
    career = load_career(env.conn)
    assert career is not None
    renderer = FakeZImageRenderer() if model == "zimage_turbo" else FakeRenderer(model)
    builds = Mock(return_value=renderer)
    kits = load_kits()
    worker = Worker(
        env.conn,
        s,
        kits,
        career,
        renderer_factory=builds,
        tagger_factory=lambda: FakeTagger(default="boy"),
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    studio = StudioSettings(gender="woman", outfit_prompt="a silver raincoat")
    proposed = studio_preview(
        env.conn, career, manager, studio, s, kit=kits.kit_for(MY_CLUB, False)
    )
    manager_portrait.draw_drafts(env.conn, career.id, manager, studio, 2, s)
    queued = worker.preview(JobFilter(), limit=1)[0]
    assert queued.model_key == proposed.model_key == model
    assert queued.prompt == proposed.prompt and queued.shot == proposed.setup.shot
    assert queued.reference_scale is None
    builds.assert_not_called()

    result = worker.run_job(queued.job)
    assert result.held == "studio" and result.status == "done"
    builds.assert_called_once_with(model)
    row = env.conn.execute("SELECT * FROM images WHERE id=?", (result.image_id,)).fetchone()
    context = json.loads(row["render"])
    assert row["model"] == IMAGE_MODELS[model].repo
    assert context["capabilities"]["model"] == model and context["reference"] is None
    assert (
        row["prompt"] == proposed.prompt.positive
        and row["negative_prompt"] == proposed.prompt.negative
    )
    assert renderer.prompts and all(prompt == proposed.prompt for prompt in renderer.prompts)
    assert row["seed"] == picture_seed(queued.sheet.base_seed, proposed.version, 0, 0)
    if model == "zimage_turbo":
        from kitshot.core.zimage_prompt import join_oxford

        anatomy = proposed.zimage_anatomy
        assert anatomy is not None
        assert context["effective"]["face_structure"] == {
            **anatomy.axes,
            "words": join_oxford(anatomy.cues),
        }
        assert context["effective"]["face_structure"]["words"] in row["prompt"]
        assert context["prompt_recipe"] == "zimage_v2"
    assert json.loads(row["check_result"])["passed"]
    assert row["held"] == "studio" and not row["is_current"]


@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("status", ["queued", "running"])
@pytest.mark.parametrize("explicit", [False, True])
def test_starting_work_reconciles_manager_jobs_from_an_older_version(
    env: Env, status: str, explicit: bool, include: bool
) -> None:
    from kitshot.core.records import HUMAN_MANAGER_JOB

    settings = replace(
        env.settings, staff=replace(env.settings.staff, include_human_manager=include)
    )
    # An old sync put the human manager in group A and tracked them as ordinary staff.
    env.conn.execute(
        "UPDATE players SET is_staff = 1, staff_job = ? WHERE unique_id = ?",
        (HUMAN_MANAGER_JOB, OLD_HAND),
    )
    env.conn.execute(
        "UPDATE jobs SET status = ?, manual = ? WHERE unique_id = ?",
        (status, explicit, OLD_HAND),
    )
    worker, renderer, _ = env.worker(settings=settings)
    worker.run(MINE, limit=0, publish=False)
    row = env.conn.execute(
        "SELECT group_name, tracked FROM players WHERE unique_id = ?", (OLD_HAND,)
    ).fetchone()
    if include:  # on by default since 2026-12-09: my manager stays a tracked staff pick
        assert tuple(row) == ("a", 1)
        assert env.jobs()[OLD_HAND] == "queued"
    else:
        assert tuple(row) == (None, 0)
        assert env.jobs()[OLD_HAND] == ("queued" if explicit else "cancelled")
    assert env.jobs()[KEEPER] == "queued"
    assert renderer.calls == []


def test_an_interrupted_job_goes_back_to_the_queue(env: Env) -> None:
    w, r, _ = env.worker(renderer=FakeRenderer(fail_on_call=2))
    with pytest.raises(KeyboardInterrupt):
        w.run(MINE)
    statuses = env.jobs()
    assert statuses[OLD_HAND] == "queued" and statuses[KEEPER] == "queued"
    err = env.conn.execute("SELECT error FROM jobs WHERE error IS NOT NULL").fetchone()[0]
    assert err.startswith("interrupted")
    assert env.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
    # The next run redoes it from the same seeds.
    w2, r2, _ = env.worker()
    assert len(w2.run(MINE).done) == 2
    assert r2.calls[0] == r.calls[0]


def test_a_job_left_running_by_a_dead_worker_is_redone(env: Env) -> None:
    env.conn.execute("UPDATE jobs SET status = 'running' WHERE unique_id = ?", (OLD_HAND,))
    w, _, _ = env.worker()
    assert {o.job.unique_id for o in w.run(MINE).done} == {OLD_HAND, KEEPER}


def test_only_one_worker_at_a_time(env: Env) -> None:
    w, _, _ = env.worker()
    with worker_lock(env.data), pytest.raises(WorkerBusy):
        w.run(MINE)


@pytest.mark.parametrize("name", ["worker.lock", "gpu.lock"])
def test_worker_refuses_a_lock_redirected_outside_its_data_folder(env: Env, name: str) -> None:
    env.data.mkdir(exist_ok=True)
    games = env.fm / "games"
    games.mkdir(parents=True)
    redirected = games / name
    try:
        (env.data / name).symlink_to(redirected)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    worker, renderer, _ = env.worker()
    with pytest.raises(OSError, match="Worker lock"):
        worker.run(MINE)
    assert not redirected.exists() and not renderer.calls


def _queue_job(env: Env, uid: int, kind: str, club: int, band: str) -> None:
    # These reference tests start after the transfer: a target at another club is
    # already on its roster. Old Hand remains our player on loan for my-club references.
    loan_parent = MY_CLUB if uid == OLD_HAND and club != MY_CLUB else None
    env.conn.execute(
        "UPDATE players SET club_id = ?, loan_parent_club_id = ? WHERE unique_id = ?",
        (club, loan_parent, uid),
    )
    env.conn.execute(
        "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status,"
        " target_club_id, target_band, reason, created_at, updated_at)"
        " SELECT career_id, unique_id, ?, 'a', 1, 0, 'queued', ?, ?, 'test', '', ''"
        " FROM players WHERE unique_id = ?",
        (kind, club, band, uid),
    )


def test_a_redraw_at_my_club_uses_the_current_picture_as_a_reference(env: Env) -> None:
    w, r, _ = env.worker()
    w.run(MINE)
    assert set(r.references) == {None}  # first pictures never use one
    first = env.current(OLD_HAND)
    _queue_job(env, OLD_HAND, "kit", RIVAL, "W08")
    w2, r2, _ = env.worker()
    summary = w2.run(MINE)
    assert [o.job.unique_id for o in summary.done] == [OLD_HAND]
    assert "reference v1 at 0.1" in summary.done[0].message

    # Every candidate and the detail pass got the face of v1, at the setting's strength.
    refs = r2.references
    assert len(refs) == 4 and all(ref is refs[0] for ref in refs)
    assert refs[0].scale == env.settings.reference.scale == 0.1
    crop = refs[0].image
    assert crop.width == crop.height == round(0.36 * 108)  # a square around the head of v1

    new = env.current(OLD_HAND)
    info = json.loads(new["render"])["reference"]
    assert info["used"] and info["image_id"] == first["id"] and info["version"] == 1
    assert info["scale"] == 0.1 and info["adapter"] == "fake/ip-adapter"
    assert info["master"] == first["master_path"]
    assert (env.data / info["crop"]).name == "v002-reference.webp"
    assert (env.data / info["crop"]).is_file()


@pytest.mark.parametrize("mode", ["realistic", "standard"])
def test_age_reference_and_quality_changes_keep_the_assigned_face(env: Env, mode: str) -> None:
    def configured(changes: dict[str, object]) -> Settings:
        settings = set_overrides(env.conn, changes, env.settings.defaults_path)
        return replace(settings, paths=env.settings.paths)

    settings = configured(
        {
            "style.model": "realvis",
            "style.player_gender": "male",
            "style.palette_mode": "stylized",
            "style.face_realism": mode,
        }
    )

    def draw(settings: Settings, kind: str) -> tuple[Preview, sqlite3.Row, FakeRenderer]:
        worker, renderer, _ = env.worker(FakeRenderer("realvis"), settings=settings)
        preview = next(p for p in worker.preview(MINE) if p.job.unique_id == OLD_HAND)
        assert preview.job.kind == kind
        assert worker.run_job(preview.job, publish=False).status == "done"
        image = env.current(OLD_HAND)
        assert image is not None
        assert renderer.prompts[0] == preview.prompt
        assert image["traits_version"] == 1
        assert load_sheet(env.conn, worker.career.id, OLD_HAND) == (1, preview.sheet)
        assert load_man_sheet(env.conn, worker.career.id, OLD_HAND, 1) == preview.man
        return preview, image, renderer

    first, original, _ = draw(settings, "initial")
    assert first.man is not None and first.man.palette_mode == "stylized"
    first_render = json.loads(original["render"])
    active = "face_realism" in first_render["effective"]
    assert ("age 29" if active else "29-year-old") in original["prompt"]
    assert first_render["face_realism"] == mode
    grown = [replace(p, age=36) if p.unique_id == OLD_HAND else p for p in world()]
    run_sync(env.conn, snapshot(grown), settings, save_file="career.fm")
    aged, image, with_reference = draw(settings, "age")
    assert (aged.sheet, aged.man) == (first.sheet, first.man)
    assert ("age 36" if active else "36-year-old") in image["prompt"]
    assert image["age_band"] != original["age_band"]
    assert json.loads(image["render"])["effective"].get("face_realism") == first_render[
        "effective"
    ].get("face_realism")
    assert with_reference.references[0] is not None

    settings = configured(
        {"reference.enabled": False, "groups.a.candidates": 1, "groups.a.detail_size": "off"}
    )
    career = load_career(env.conn)
    assert career is not None
    manual.new_picture(env.conn, career.id, OLD_HAND, settings)
    redraw, final, without_reference = draw(settings, "redraw")
    assert (redraw.sheet, redraw.man) == (first.sheet, first.man)
    assert without_reference.references == [None]
    assert (without_reference.renders, without_reference.details) == (1, 0)
    assert (
        json.loads(original["render"])["appearance"]
        == json.loads(image["render"])["appearance"]
        == json.loads(final["render"])["appearance"]
    )


def test_face_realism_and_model_are_fixed_from_admission_through_detail(env: Env) -> None:
    from kitshot.pipeline.draw_files import SheetInputs, claim_and_prepare

    settings = replace(
        env.settings, style=replace(env.settings.style, model="realvis", face_realism="realistic")
    )
    worker, renderer, _ = env.worker(FakeRenderer("realvis"), settings=settings)
    preview = next(p for p in worker.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert preview.prompt.positive.startswith("Unretouched team ID")
    inputs = SheetInputs.for_job(preview.job, settings)
    # Typed settings can differ from the displayed flat values; the companion sees the same style.
    wire = SheetInputs.from_wire(inputs.to_wire())
    assert wire.settings.style == settings.style
    claimed = claim_and_prepare(env.conn, worker.career, preview.job, inputs)
    assert (claimed.admitted_model, claimed.admitted_face_realism) == ("realvis", "realistic")
    worker.settings = replace(
        settings, style=replace(settings.style, model="animagine", face_realism="standard")
    )
    renderer.detail = Mock(wraps=renderer.detail)
    outcome = worker.run_claimed_inline(claimed, [], offload_when_idle=False, publish=False)
    assert outcome.status == "done"
    assert renderer.prompts == [preview.prompt] * settings.groups.a.candidates
    assert renderer.detail.call_args.args[1] == preview.prompt
    row = env.current(OLD_HAND)
    record = json.loads(row["render"])
    assert record["face_realism"] == "realistic"
    assert record["effective"]["face_realism"]["tier"] != "standard"
    assert record["effective"]["face_structure"]["words"] in row["prompt"]
    assert record["capabilities"]["model"] == "realvis"

    # A later redraw resolves the new mode on the same identity.
    worker.settings = replace(settings, style=replace(settings.style, face_realism="standard"))
    manual.new_picture(env.conn, worker.career.id, OLD_HAND, worker.settings)
    next_preview = next(p for p in worker.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert next_preview.sheet == preview.sheet
    assert next_preview.prompt.positive.startswith("Professional studio")
    assert worker.run_job(next_preview.job, publish=False).status == "done"
    updated = json.loads(env.current(OLD_HAND)["render"])
    assert updated["face_realism"] == "standard" and "face_realism" not in updated["effective"]


def test_a_picture_of_a_man_is_never_a_reference(env: Env) -> None:
    w, _, _ = env.worker()
    w.run(MINE)
    # The current picture was drawn as a man: a new picture of her uses no reference, so no
    # man's face carries over.
    env.conn.execute(
        "UPDATE images SET age_band = 'W07', gender = 'man' WHERE unique_id = ? AND is_current = 1",
        (OLD_HAND,),
    )
    _queue_job(env, OLD_HAND, "redraw", MY_CLUB, "W08")
    w2, r2, _ = env.worker()
    done = w2.run(MINE).done
    assert [o.job.unique_id for o in done] == [OLD_HAND]
    assert set(r2.references) == {None}
    info = json.loads(env.current(OLD_HAND)["render"])["reference"]
    assert info["used"] is False and info["why"] == "the current picture is of a man"


def test_a_redraw_elsewhere_or_with_the_reference_off_uses_none(env: Env) -> None:
    group_a = JobFilter(groups=frozenset({"a"}))
    w, _, _ = env.worker()
    w.run(group_a)  # STAR, group A at another club, too
    _queue_job(env, STAR, "kit", RIVAL_2, "W03")
    w2, r2, _ = env.worker()
    assert [o.job.unique_id for o in w2.run(group_a).done] == [STAR]
    assert set(r2.references) == {None}  # other_clubs is off by default

    _queue_job(env, OLD_HAND, "age", MY_CLUB, "W09")
    off = replace(env.settings, reference=replace(env.settings.reference, enabled=False))
    w3, r3, _ = env.worker(settings=off)
    assert [o.job.unique_id for o in w3.run(group_a).done] == [OLD_HAND]
    assert set(r3.references) == {None}
    assert json.loads(env.current(OLD_HAND)["render"])["reference"] is None

    on_everywhere = replace(
        env.settings, reference=replace(env.settings.reference, other_clubs=True)
    )
    _queue_job(env, STAR, "age", RIVAL_2, "W04")
    w4, r4, _ = env.worker(settings=on_everywhere)
    assert [o.job.unique_id for o in w4.run(group_a).done] == [STAR]
    assert r4.references[0] is not None and r4.references[0].scale == 0.1


def test_a_missing_reference_file_draws_without_one(env: Env) -> None:
    w, _, _ = env.worker()
    w.run(MINE)
    (env.data / env.current(OLD_HAND)["master_path"]).unlink()
    _queue_job(env, OLD_HAND, "kit", RIVAL, "W08")
    w2, r2, _ = env.worker()
    assert w2.preview(MINE)[0].reference_scale is None
    summary = w2.run(MINE)
    assert len(summary.done) == 1 and set(r2.references) == {None}
    info = json.loads(env.current(OLD_HAND)["render"])["reference"]
    assert info["used"] is False and info["why"].startswith("picture file missing")


def test_preview_draws_and_stores_nothing(env: Env) -> None:
    w, r, _ = env.worker()
    before = env.conn.total_changes
    previews = w.preview(MINE)
    assert env.conn.total_changes == before
    assert not w.models_loaded and not env.data.exists()
    assert {p.job.unique_id for p in previews} == {OLD_HAND, KEEPER}
    assert all(p.prompt is not None and "safe" in p.prompt.positive for p in previews)
    assert r.calls == []
    assert env.conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 0
    # The preview shows the sheet the run then stores.
    w.run(MINE, publish=False)
    assert r.prompts == [
        p.prompt for p in previews for _ in range(env.settings.groups.a.candidates)
    ]
    stored = {row[0]: row[1] for row in env.conn.execute("SELECT unique_id, base_seed FROM traits")}
    assert {p.job.unique_id: p.sheet.base_seed for p in previews} == stored


def test_unknown_age_previews_without_a_prompt_and_fails_before_rendering(env: Env) -> None:
    env.conn.execute("UPDATE players SET age = NULL WHERE unique_id = ?", (OLD_HAND,))
    env.conn.execute("UPDATE jobs SET target_band = NULL WHERE unique_id = ?", (OLD_HAND,))
    w, _, _ = env.worker()
    preview = next(p for p in w.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert preview.wording is None and preview.prompt is None
    outcome = w.run_job(preview.job)
    assert outcome.status == "failed" and "age unknown" in outcome.message
    assert not w.models_loaded and env.current(OLD_HAND) is None


@pytest.mark.parametrize("legacy_failure", [False, True], ids=["fresh", "legacy-failed-job"])
def test_unknown_ages_wait_for_a_later_sync_before_drawing_and_publishing(
    conn: sqlite3.Connection, config_file: Path, legacy_failure: bool
) -> None:
    settings = load_settings(conn, config_file)
    assert settings.paths.fm_user_dir is not None
    env = Env(conn, settings, settings.paths.fm_user_dir, settings.paths.data_dir)
    abroad = player(STAR, club_id=ABROAD, pa=173, age=None)
    keeper = player(KEEPER, goalkeeper=True, age=None)
    others = [player(OLD_HAND), player(LEAGUE_B, club_id=RIVAL, pa=152)]
    run_sync(conn, snapshot([abroad, keeper, *others]), settings, save_file="career.fm")

    assert dict(
        conn.execute("SELECT unique_id, group_name FROM players WHERE group_name IS NOT NULL")
    ) == {
        STAR: "a",
        KEEPER: "a",
        OLD_HAND: "a",
        LEAGUE_B: "b",
    }
    assert env.jobs() == {OLD_HAND: "queued", LEAGUE_B: "queued"}
    worker, _, _ = env.worker()
    result = worker.run(EVERY)
    assert {o.job.unique_id for o in result.done} == {OLD_HAND, LEAGUE_B}
    assert result.failed == []
    if legacy_failure:
        conn.execute(
            "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status,"
            " target_club_id, target_band, reason, error, created_at, updated_at)"
            " VALUES (1, ?, 'initial', 'a', 2, 0, 'failed', ?, NULL, '', 'age unknown', '', '')",
            (STAR, ABROAD),
        )
    assert review_reads.review_items(conn, 1) == [] and review_reads.review_count(conn, 1) == 0

    report = run_sync(
        conn, snapshot([replace(abroad, age=17), keeper, *others]), settings, save_file="career.fm"
    )
    assert report.enqueued == {("initial", "a"): 1}
    (job,) = worker.runnable(EVERY)
    assert (job.unique_id, job.kind, job.target_band, job.manual) == (STAR, "initial", "W02", False)
    result = worker.run(EVERY)
    assert [o.job.unique_id for o in result.done] == [STAR] and result.failed == []
    image = env.current(STAR)
    assert image is not None and image["age_band"] == "W02"
    assert YOUNG_NEGATIVE in image["negative_prompt"]
    assert (env.pack / f"{STAR}.png").is_file()
    assert f'from="{STAR}"' in (env.pack / "config.xml").read_text()
    assert KEEPER not in env.jobs()
    assert review_reads.review_items(conn, 1) == [] and review_reads.review_count(conn, 1) == 0


def test_the_sheet_is_weighted_by_the_players_personality(env: Env) -> None:
    quiet = replace(PLAIN_PERSONALITY, pressure=3, adaptability=3, sportsmanship=20, temperament=20)
    env.conn.execute(
        "UPDATE players SET personality = ? WHERE unique_id = ?",
        (personality_to_json(quiet), OLD_HAND),
    )
    career = load_career(env.conn)
    assert career is not None

    def expected_sheet(personality):
        return sample_sheet(
            career.key,
            OLD_HAND,
            1,
            height_cm=180,
            strength=12,
            personality=personality,
            palette_mode=env.settings.style.palette_mode,
            round_eyes=env.settings.my_club.round_eyes,
            banned_traits=env.settings.my_club.banned_traits,
        )

    plain = expected_sheet(None)
    weighted = expected_sheet(quiet)
    assert weighted.expression != plain.expression

    off = replace(env.settings, personality=PersonalitySettings(weight=0))
    w_off, _, _ = env.worker(settings=off)
    preview = next(p for p in w_off.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert preview.sheet == plain

    w, _, _ = env.worker()
    preview = next(p for p in w.preview(MINE) if p.job.unique_id == OLD_HAND)
    assert preview.job.personality == quiet and preview.sheet == weighted
    w.run(MINE, publish=False)
    assert load_sheet(env.conn, career.id, OLD_HAND) == (1, weighted)


def test_no_publish_leaves_fm_untouched(env: Env) -> None:
    w, _, _ = env.worker()
    summary = w.run(MINE, publish=False)
    assert len(summary.done) == 2 and summary.publish is None
    assert not env.fm.exists()
    report = w.publish()
    assert report.written == 2 and (env.pack / "config.xml").is_file()


# -- the prompts encoded ahead (kitshot.prompt_cache) --

EVERY = JobFilter()


def test_one_trip_of_the_text_encoders_serves_the_whole_queue(env: Env) -> None:
    w, r, _ = env.worker()
    summary = w.run(EVERY, publish=False)
    assert len(summary.done) == 4
    # One trip, before the first render: every job's prompt as the job then drew it, in order.
    # (The fake renderer would have made a trip of its own for any prompt not prepared.)
    assert len(r.trips) == 1
    assert r.trips[0] == list(dict.fromkeys(r.prompts))


def test_prompt_encoding_oom_offloads_resident_tagger_and_retries_the_batch(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(env.settings, render=replace(env.settings.render, tagger_keep_on_gpu=True))
    worker, renderer, _ = env.worker(settings=settings)
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "_tagger_factory", backend.load)
    monkeypatch.setattr("kitshot.pipeline.worker.PRE_ENCODE_JOBS", 2)
    attempts = []
    prepare = renderer.prepare

    def encode(prompts: list[Prompt]) -> int:
        if not renderer.encoded(prompts[0]):
            attempts.append((prompts, backend.device))
            if backend.device == "cuda":
                raise RuntimeError("CUDA out of memory")
        return prepare(prompts)

    monkeypatch.setattr(renderer, "prepare", encode)
    assert len(worker.run(EVERY, publish=False).done) == 4
    first, second = renderer.trips
    assert len(first) == len(second) == 2
    assert attempts == [(first, "cpu"), (second, "cuda"), (second, "cpu")]


@pytest.mark.parametrize("keep_on_gpu", [True, False])
def test_execution_mode_applies_to_warm_and_uncached_jobs(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_on_gpu: bool
) -> None:
    from fakes import FakeZImageRenderer

    settings = _style(env.settings, "zimage_turbo")
    settings = replace(settings, render=replace(settings.render, tagger_keep_on_gpu=keep_on_gpu))
    mode: Literal["normal", "reduced"] = "normal"
    worker, renderer, _ = env.worker(
        FakeZImageRenderer(), settings=settings, execution_mode_for=lambda *_: mode
    )
    backend = TaggerBackend(monkeypatch, tmp_path)
    tagger = backend.load()
    monkeypatch.setattr(worker, "_tagger_factory", lambda: tagger)
    selected = []
    checks = []
    prepare = renderer.prepare
    encoded = renderer.encoded

    def select(value):
        selected.append(value)
        assert value == mode
        if value == "reduced":
            assert backend.device == "cpu"

    def check_encoded(prompt):
        assert selected[-1] == mode
        return encoded(prompt)

    def encode(prompts):
        assert selected[-1] == mode
        if mode == "reduced":
            assert backend.device == "cpu" and not tagger.gpu_resident
        return prepare(prompts)

    predict = tagger._predict

    def check(batch):
        assert tagger.gpu_resident == (keep_on_gpu and mode == "normal")
        checks.append(mode)
        return predict(batch)

    monkeypatch.setattr(renderer, "set_execution_mode", select, raising=False)
    monkeypatch.setattr(renderer, "encoded", check_encoded)
    monkeypatch.setattr(renderer, "prepare", encode)
    monkeypatch.setattr(tagger, "_predict", check)
    first, second, third, fourth = worker.runnable(EVERY)
    assert worker.run_job(first, [second], offload_when_idle=False, publish=False).status == "done"
    assert len(renderer.trips) == 1
    mode = "reduced"
    assert worker.run_job(second, offload_when_idle=False, publish=False).status == "done"
    assert len(renderer.trips) == 1 and backend.device == "cpu" and not tagger.gpu_resident
    assert checks.count("reduced") == 2  # candidate batch and detail check
    mode = "normal"
    assert worker.run_job(third, offload_when_idle=False, publish=False).status == "done"
    assert len(renderer.trips) == 2
    mode = "reduced"
    assert worker.run_job(fourth, offload_when_idle=False, publish=False).status == "done"
    assert len(renderer.trips) == 3 and backend.device == "cpu" and not tagger.gpu_resident
    assert selected == ["normal", "reduced", "normal", "reduced"]
    assert checks.count("reduced") == 3  # group B has only the candidate check
    assert renderer.closed == 0


@pytest.mark.parametrize("fatal", [False, True])
def test_poisoned_renderer_is_discarded_without_oom_retry(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fatal: bool
) -> None:
    from fakes import FakeZImageRenderer

    settings = _style(env.settings, "zimage_turbo")
    settings = replace(settings, render=replace(settings.render, tagger_keep_on_gpu=True))
    worker, renderer, _ = env.worker(FakeZImageRenderer(), settings=settings)
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "_tagger_factory", backend.load)
    assert worker.tagger.gpu_resident
    fault = RuntimeError("CUDA error: illegal memory access" if fatal else "CUDA out of memory")

    def poison(_prompts):
        renderer._placement_failed = True
        renderer.close()
        raise fault

    prepare = Mock(side_effect=poison)
    monkeypatch.setattr(renderer, "prepare", prepare)
    select = Mock()
    monkeypatch.setattr(renderer, "set_execution_mode", select, raising=False)
    job = worker.runnable(EVERY)[0]
    before = backend.moves[:], backend.empty_cache.call_count
    with pytest.raises(RuntimeError) as caught:
        worker.run_job(job, publish=False)
    assert caught.value is fault
    select.assert_called_once_with("normal")
    assert prepare.call_count == 1 and renderer.closed == 1
    assert worker.resident_model is None and not worker.models_loaded
    assert env.jobs()[job.unique_id] == "queued"
    if fatal:
        assert (backend.moves, backend.empty_cache.call_count) == before
    else:
        replacement = FakeZImageRenderer()
        monkeypatch.setattr(worker, "_renderer_factory", lambda _: replacement)
        retry = next(j for j in worker.runnable(EVERY) if j.id == job.id)
        assert worker.run_job(retry, publish=False).status == "done"
        assert worker.renderer is replacement


def test_the_trips_follow_the_window_and_the_run_limit(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kitshot.pipeline.worker as worker_module

    monkeypatch.setattr(worker_module, "PRE_ENCODE_JOBS", 3)
    w, r, _ = env.worker()
    w.run(EVERY, limit=1, publish=False)
    assert [len(trip) for trip in r.trips] == [1]  # nothing beyond the limit
    w.run(EVERY, publish=False)
    assert [len(trip) for trip in r.trips] == [1, 3]  # the other three in one window
    assert len(set(r.prompts)) == 4


def test_lazy_kit_preview_reads_once_for_nonempty_lookahead_and_matches_eager(env):
    eager, renderer, tagger = env.worker()
    read = Mock(return_value=eager.kits)
    lazy = Worker(
        env.conn,
        env.settings,
        read,
        eager.career,
        renderer_factory=lambda _: renderer,
        tagger_factory=lambda: tagger,
    )
    assert lazy.preview(EVERY, limit=0) == [] and not read.called
    assert lazy.preview(EVERY) == eager.preview(EVERY)
    read.assert_called_once_with(env.settings.paths)
    first, following, *_ = lazy.runnable(EVERY)
    expected = eager._preview(following)
    lazy.run_job(first, [following], publish=False)
    assert read.call_count == 2 and expected.prompt in renderer.trips[0]


def test_a_single_job_encodes_its_own_prompt_when_it_draws(env: Env) -> None:
    w, r, _ = env.worker()
    first, second, *_ = w.runnable(EVERY)
    w.run_job(first)  # no queue given: the single-job path
    assert r.trips == [[r.prompts[0]]]
    w.run_job(second, w.runnable(EVERY)[1:])
    assert len(r.trips) == 2 and r.trips[1][0] == r.prompts[-1]


def test_lookahead_rebuilds_setup_and_seeds_from_the_actual_reservation(env: Env) -> None:
    from kitshot.core.traits import picture_seed
    from kitshot.persistence.image_store import master_dir

    w, renderer, _ = env.worker()
    first, following, *_ = w.runnable(EVERY)
    preview = w._preview(following)
    w.run_job(first, [following], publish=False)
    assert preview.prompt in renderer.trips[0]
    assert (
        env.conn.execute(
            "SELECT reserved_portrait_version FROM jobs WHERE id=?", (following.id,)
        ).fetchone()[0]
        is None
    )

    # The old app could install a PNG before it recorded the version. Its individual
    # output path is occupied even though the database-only preview predicted v001.
    orphan = master_dir(env.data, w.career.key, following.unique_id) / "v001.png"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"interrupted legacy output")
    expected = w._preview(replace(following, reserved_portrait_version=2))
    draws = len(renderer.calls)
    done = w.run_job(following, publish=False)
    assert done.version == 2 and expected.prompt != preview.prompt
    assert renderer.calls[draws] == ("render", picture_seed(expected.sheet.base_seed, 2, 0, 0))
    assert renderer.prompts[-1] == expected.prompt
    assert orphan.read_bytes() == b"interrupted legacy output"


def test_a_job_queued_after_the_trip_gets_a_trip_of_its_own(env: Env) -> None:
    from kitshot.pipeline import manual

    w, r, _ = env.worker()
    first, *rest = w.runnable(MINE)
    w.run_job(first, rest)
    assert [len(trip) for trip in r.trips] == [2]
    manual.new_face(env.conn, w.career.id, first.unique_id, env.settings)  # queued now
    w.run(MINE, publish=False)
    assert len(r.trips) == 2
    # The new face, encoded when its job came up: first in this run, as a manual request.
    assert r.trips[1][0] == r.prompts[3]


def test_a_job_that_cannot_be_previewed_does_not_stop_the_one_running(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, r, _ = env.worker()
    first, second, third, _ = w.runnable(EVERY)
    preview = w._preview

    def broken(job: object, *, check_reference: bool = True) -> object:
        if job is second:
            raise KeyError("W99")
        return preview(job, check_reference=check_reference)  # type: ignore[arg-type]

    monkeypatch.setattr(w, "_preview", broken)
    assert w.run_job(first, [second, third]).status == "done"
    assert len(r.trips) == 1 and len(r.trips[0]) == 2  # this job's prompt and the third's


def test_the_renderers_cache_holds_a_whole_window_of_prompts() -> None:
    from kitshot.pipeline.worker import PRE_ENCODE_JOBS
    from kitshot.render.renderer import TEXT_CACHE_SIZE

    # A positive and a negative text per job, and the empty text that pads them.
    assert 2 * PRE_ENCODE_JOBS + 1 <= TEXT_CACHE_SIZE


def test_season_outfits_survive_restart_and_settings_history(
    tmp_path: Path, config_file: Path
) -> None:
    press, staff = 7001, 7002
    first = date(2026, 8, 1)
    duty = Appointment("chief scout", 0)
    scout = replace(staff_member(staff, job="chief scout"), appointments=(duty, duty))
    snap = replace(
        snapshot(
            game_date=first,
            staff=[scout],
            media=[media_person(press, role="press officer", club_id=MY_CLUB)],
            fixture_seasons={MY_LEAGUE_COMP: 2026},
        ),
        fixture_bounds={MY_LEAGUE_COMP: (first, date(2027, 5, 28))},
    )
    path = tmp_path / "career.db"
    with closing(db.connect(path)) as conn:
        settings = load_settings(conn, config_file)
        run_sync(conn, snap, settings, save_file="career.fm")
        env = Env(conn, settings, tmp_path / "fm", tmp_path / "data")
        worker, _, _ = env.worker()
        job = next(j for j in worker.runnable(JobFilter()) if j.unique_id == press)
        assert job.target_outfit is None
        assert worker.run_job(job, publish=False).status == "done"
        first_image = env.current(press)
        assert first_image["outfit_period"] is None
        settings = settings_history.save(
            conn, {"outfits.seasonal": True}, defaults_path=config_file
        ).settings
        assert env.current(press)["id"] == first_image["id"]
        assert env.current(press)["outfit_period"] == "2026:0/3"
        worker, _, _ = env.worker(settings=settings)
        (initial,) = worker.runnable(JobFilter())
        assert (initial.unique_id, initial.kind, initial.target_outfit) == (
            staff,
            "initial",
            "2026:0/2",
        )
        worker.run_job(initial, publish=False)
        assert env.current(staff)["outfit_period"] == "2026:0/2"

    with closing(db.connect(path)) as conn:
        settings = load_settings(conn, config_file)
        env = Env(conn, settings, tmp_path / "fm", tmp_path / "data")
        worker, renderer, _ = env.worker()
        worker.requeue_stale()

        def sync_day(day: date) -> None:
            run_sync(
                conn,
                replace(snap, meta=replace(snap.meta, game_date=day)),
                settings,
                save_file="career.fm",
            )

        sync_day(first)
        assert not worker.runnable(JobFilter())
        sync_day(date(2026, 12, 1))
        (pending,) = worker.runnable(JobFilter())
        assert (pending.unique_id, pending.target_outfit, pending.group) == (press, "2026:1/3", "b")
        sync_day(date(2026, 12, 1))
        assert worker.runnable(JobFilter()) == [pending]
        settings_history.save(conn, {"outfits.seasonal": False}, defaults_path=config_file)
        with pytest.raises(JobGone):
            worker.run_job(pending, publish=False)
        assert not renderer.calls and not worker.runnable(JobFilter())
        assert env.current(press)["id"] == first_image["id"]
        settings_history.undo(conn, defaults_path=config_file)
        (restored,) = worker.runnable(JobFilter())
        assert restored.target_outfit == pending.target_outfit
        settings_history.redo(conn, defaults_path=config_file)
        assert not worker.runnable(JobFilter())
        settings_history.undo(conn, defaults_path=config_file)
        (restored,) = worker.runnable(JobFilter())
        worker.run_job(restored, publish=False)
        second = env.current(press)
        assert second["outfit_period"] == "2026:1/3"
        assert json.loads(second["render"])["outfit"] != json.loads(first_image["render"])["outfit"]
        assert json.loads(second["render"])["reference"]["version"] == 1
        assert second["traits_version"] == first_image["traits_version"]
        assert (
            players_reads.player_detail(conn, worker.career.id, press)["current"]["display_kind"]
            == "season_outfit"
        )
        sync_day(date(2026, 8, 16))
        assert not worker.runnable(JobFilter())
        sync_day(date(2027, 4, 1))
        final = {j.unique_id: j for j in worker.runnable(JobFilter())}
        assert {uid: j.target_outfit for uid, j in final.items()} == {
            press: "2026:2/3",
            staff: "2026:1/2",
        }
        # A changed appointment before the claim removes the scout's entitlement.
        ordinary = replace(scout, job="scout", appointments=(Appointment("scout", 0),))
        run_sync(
            conn,
            replace(
                snap,
                staff=(ordinary,),
                meta=replace(snap.meta, game_date=date(2027, 4, 1)),
            ),
            settings,
            save_file="career.fm",
        )
        with pytest.raises(JobGone):
            worker.run_job(final[staff], publish=False)
        sync_day(date(2027, 4, 1))
        for job in worker.runnable(JobFilter()):
            worker.run_job(job, publish=False)
        assert env.current(press)["version"] == 3 and env.current(staff)["version"] == 2
        assert (
            json.loads(env.current(press)["render"])["outfit"]
            != json.loads(second["render"])["outfit"]
        )
        sync_day(date(2027, 7, 31))
        assert not worker.runnable(JobFilter())
        # A user-requested redraw in this period also counts and keeps its own history label.
        manual.new_picture(conn, worker.career.id, press, settings)
        (manual_job,) = worker.runnable(JobFilter())
        assert manual_job.manual and manual_job.target_outfit == "2026:2/3"
        worker.run_job(manual_job, publish=False)
        assert env.current(press)["outfit_period"] == "2026:2/3"
        assert (
            players_reads.player_detail(conn, worker.career.id, press)["current"]["display_kind"]
            == "redraw"
        )
        manual.restore_picture(
            conn, worker.career.id, worker.career.key, press, first_image["id"], settings
        )
        sync_day(date(2027, 7, 31))
        assert not worker.runnable(JobFilter())
        assert env.current(press)["id"] == first_image["id"]

        settings_history.save(conn, {"outfits.seasonal": False}, defaults_path=config_file)
        next_season = replace(
            snap,
            meta=replace(snap.meta, game_date=date(2027, 8, 1)),
            fixture_seasons={},
            fixture_bounds={},
        )
        run_sync(conn, next_season, load_settings(conn, config_file), save_file="career.fm")
        settings_history.save(conn, {"outfits.seasonal": True}, defaults_path=config_file)
        assert not worker.runnable(JobFilter())
        assert env.current(press)["outfit_period"] == "2027:0/3"


def test_support_contacts_render_publish_and_follow_separate_update_rules(
    conn: sqlite3.Connection, tmp_path: Path, config_file: Path
) -> None:
    from kitshot.core.wardrobe import ROLES

    liaison, spokesperson = 7101, 7102
    first = date(2026, 8, 1)
    people = (
        media_person(liaison, role="player liaison officer", club_id=MY_CLUB, age=55, female=False),
        media_person(
            spokesperson, role="supporter spokesperson", club_id=MY_CLUB, age=55, female=False
        ),
    )
    snap = replace(
        snapshot(game_date=first, media=people, fixture_seasons={MY_LEAGUE_COMP: 2026}),
        fixture_bounds={MY_LEAGUE_COMP: (first, date(2027, 5, 28))},
    )
    settings = set_overrides(
        conn,
        {
            "style.model": "animagine",
            "style.staff_model": "realvis",
            "style.journalist_model": "zimage_turbo",
            "style.player_gender": "male",
            "style.staff_gender": "female",
            "style.framing": "varied",
            "media.journalists": False,
            "media.press_officers": False,
        },
        config_file,
    )
    env = Env(conn, settings, tmp_path / "fm", tmp_path / "data")

    def sync_day(day: date, *, older_spokesperson: bool = False) -> None:
        contacts = (people[0], replace(people[1], age=61)) if older_spokesperson else people
        run_sync(
            conn,
            replace(snap, meta=replace(snap.meta, game_date=day), media=contacts),
            settings,
            save_file="career.fm",
        )

    sync_day(first)
    renderer = FakeRenderer("realvis")
    worker, _, _ = env.worker(renderer, tagger=FakeTagger())
    jobs = worker.runnable(JobFilter())
    assert [(j.unique_id, j.group, j.target_band, j.target_outfit) for j in jobs] == [
        (liaison, "a", "W10", None),
        (spokesperson, "b", "W10", None),
    ]
    result = worker.run(JobFilter())
    assert {outcome.job.unique_id for outcome in result.done} == {liaison, spokesperson}
    assert result.publish is not None and result.publish.written == 2
    xml = (env.pack / "config.xml").read_text()
    for uid, group, role in (
        (liaison, "a", "player liaison officer"),
        (spokesperson, "b", "supporter spokesperson"),
    ):
        current = env.current(uid)
        assert current is not None and current["model"] == IMAGE_MODELS["realvis"].repo
        assert role in current["prompt"] and "fully clothed" in current["prompt"]
        assert current["group_name"] == group
        render = json.loads(current["render"])
        assert render["media"] == render["role"] == role
        assert render["outfit"] in ROLES["personal assistant"].looks
        assert render["gender"] == "woman" and render["shot"]["crop"] == "upper"
        if group == "a":
            assert render["detail"]["used"]
        else:
            assert render["detail"] is None
        assert (
            len(json.loads(current["check_result"])["candidates"])
            == getattr(settings.groups, group).candidates
        )
        assert (env.pack / f"{uid}.png").is_file()
        for prefix in ("", "r-"):
            assert f'from="{uid}" to="graphics/pictures/person/{prefix}{uid}/portrait"' in xml

    first_liaison = env.current(liaison)
    assert first_liaison is not None
    settings = settings_history.save(
        conn, {"outfits.seasonal": True}, defaults_path=config_file
    ).settings
    worker, _, _ = env.worker(renderer, tagger=FakeTagger(), settings=settings)
    current = env.current(liaison)
    assert current is not None and current["id"] == first_liaison["id"]
    assert current["outfit_period"] == "2026:0/2"
    assert not worker.runnable(JobFilter())
    sync_day(date(2027, 1, 31))
    assert not worker.runnable(JobFilter())

    second_period = date(2027, 2, 1)
    sync_day(second_period)
    (redraw,) = worker.runnable(JobFilter())
    assert (redraw.unique_id, redraw.display_kind, redraw.target_outfit) == (
        liaison,
        "season_outfit",
        "2026:1/2",
    )
    sync_day(second_period)
    assert worker.runnable(JobFilter()) == [redraw]
    assert worker.run_job(redraw).status == "done"
    second = env.current(liaison)
    assert second is not None and second["outfit_period"] == "2026:1/2"
    assert second["traits_version"] == first_liaison["traits_version"]
    assert json.loads(second["render"])["outfit"] != json.loads(first_liaison["render"])["outfit"]
    for day in (second_period, date(2026, 8, 15), date(2027, 7, 31)):
        sync_day(day)
        assert not worker.runnable(JobFilter())

    sync_day(second_period, older_spokesperson=True)
    (age,) = worker.runnable(JobFilter())
    assert (age.unique_id, age.kind, age.group, age.target_band, age.target_outfit) == (
        spokesperson,
        "age",
        "b",
        "W12",
        None,
    )
    with io.BytesIO() as buffer:
        Image.new("RGB", (20, 20), "red").save(buffer, format="PNG")
        png = custom_portraits.normalize_picture(buffer.getvalue())
    custom_portraits.set_portrait(conn, settings, worker.career.id, spokesperson, png)
    assert not worker.runnable(JobFilter())
    with pytest.raises(JobGone):
        worker.run_job(age)
    sync_day(second_period, older_spokesperson=True)
    assert not worker.runnable(JobFilter())

    settings = settings_history.save(
        conn, {"outfits.seasonal": False}, defaults_path=config_file
    ).settings
    sync_day(date(2027, 8, 1), older_spokesperson=True)
    assert not worker.runnable(JobFilter())
    assert env.current(liaison)["id"] == second["id"]


def test_my_clubs_staff_are_drawn_at_a_quality_in_club_wear_for_their_job(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    from factories import staff_member

    from kitshot.core.age import WORDINGS
    from kitshot.core.prompt import STAFF_NEGATIVE, STAFF_POSITIVE
    from kitshot.core.wardrobe import ROLES

    coach = NEWGEN + 100
    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    snap = snapshot(world(), staff=[staff_member(coach, age=30, job="coach", female=True)])
    run_sync(conn, snap, s, save_file="career.fm")
    env = Env(conn, s, tmp_path / "fm", tmp_path / "data")
    w, renderer, _ = env.worker()
    staff_job = next(j for j in w.runnable(MINE) if j.unique_id == coach)
    assert staff_job.staff and staff_job.target_band == "W03"  # 25-31 in the staff table
    assert staff_job.staff_job == "coach"
    w.run_job(staff_job)
    image = env.current(coach)
    assert image is not None and image["group_name"] == "a" and image["age_band"] == "W03"
    # Group A: three candidates and the detail pass, as for the players at my club.
    assert len([c for c in renderer.calls if c[0] == "render"]) == s.groups.a.candidates
    prompt = image["prompt"]
    render = json.loads(image["render"])
    assert render["staff"] is True and render["outfit"] in ROLES["coach"].looks
    assert "soccer uniform" not in prompt and "shorts" not in prompt
    assert WORDINGS["W03"].text in prompt
    # The content rule holds for staff: `safe`, long sleeves, the fixed negative, the
    # under-18 negatives for W03, and the playing kit kept out.
    assert "safe" in prompt and STAFF_POSITIVE in prompt
    assert set(CONTENT_NEGATIVE.split(", ")) <= set(image["negative_prompt"].split(", "))
    assert YOUNG_NEGATIVE in image["negative_prompt"]
    assert STAFF_NEGATIVE in image["negative_prompt"]
    assert render["shoot"] is None and render["framing"] == "varied"
    assert render["backdrop"].split()[-1] + " background" in prompt
    assert "simple background" in prompt


def test_a_players_picture_is_a_shoot_recorded_with_it(env: Env) -> None:
    from kitshot.core.shoot import BACKDROP_COLOURS, LOOKS, season_of

    w, _r, _t = env.worker()
    assert w.career.game_date == GAME_DATE
    w.run(MINE, publish=False)
    for uid in (OLD_HAND, KEEPER):
        image = env.current(uid)
        render = json.loads(image["render"])
        shoot = render["shoot"]
        assert shoot["look"] in LOOKS and shoot["season"] == season_of(GAME_DATE)
        assert render["kit_source"] == "fallback"  # the test club is in no table
        assert render["kit_known"] is False
        assert render["pose"] == f"{shoot['arms']}, {shoot['angle']}"
        assert render["backdrop"] == shoot["backdrop"]
        assert "simple background" in image["prompt"]
        colours = [c for c in BACKDROP_COLOURS if f"{c} background" in image["prompt"]]
        assert colours and set(colours) <= set(render["backdrop"].split())
        assert set(CONTENT_NEGATIVE.split(", ")) <= set(image["negative_prompt"].split(", "))
    keeper = env.current(KEEPER)
    shot = json.loads(keeper["render"])["shot"]
    assert shot["crop"] == "bust" and "goalkeeper" in keeper["prompt"]
    assert "gloves" not in keeper["prompt"]


def test_the_season_follows_the_in_game_date(env: Env) -> None:
    from datetime import date

    w, _, _ = env.worker()
    job = next(j for j in w.runnable(MINE) if j.unique_id == OLD_HAND)
    seasons = {}
    for day in (date(2026, 12, 20), date(2027, 7, 1), None):
        w.career = replace(w.career, game_date=day)
        sheet = sample_sheet(w.career.key, OLD_HAND, 1, height_cm=180, strength=10)
        seasons[day] = w._setup(job, sheet, 1).shoot.season
    assert list(seasons.values()) == ["winter", "summer", "unknown"]


def _staff_env(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path, **snap: object
) -> tuple[Env, Settings]:
    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    run_sync(conn, snapshot(world(), **snap), s, save_file="career.fm")  # type: ignore[arg-type]
    return Env(conn, s, tmp_path / "fm", tmp_path / "data"), s


def test_a_man_on_the_staff_is_drawn_and_checked_as_a_woman(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    """Everyone is drawn as a woman (user, 2026-11-14), whatever the save says."""
    from factories import staff_member

    from kitshot.core.prompt import COMPOSITION_NEGATIVE, SUBJECT

    scout = NEWGEN + 100
    env, _ = _staff_env(
        conn, settings, tmp_path, staff=[staff_member(scout, age=50, job="scout", female=False)]
    )
    w, _renderer, _tagger = env.worker()
    job = next(j for j in w.runnable(MINE) if j.unique_id == scout)
    assert job.target_band == "W07"
    w.run_job(job)
    image = env.current(scout)
    assert image is not None and image["age_band"] == "W07"
    assert image["prompt"].startswith(SUBJECT + ", ")
    assert set(COMPOSITION_NEGATIVE.split(", ")) <= set(image["negative_prompt"].split(", "))
    assert json.loads(image["check_result"])["attempts"] == 1
    assert "male" not in json.loads(image["render"])


def test_a_journalist_is_dressed_for_work_on_the_chosen_backdrop(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    from factories import media_person

    from kitshot.core.wardrobe import ROLES

    reporter = 2_002_097_912
    env, s = _staff_env(
        conn, settings, tmp_path, media=[media_person(reporter, female=True, age=59)]
    )
    w, renderer, _ = env.worker()
    job = next(j for j in w.runnable(JobFilter()) if j.unique_id == reporter)
    assert (job.media_role, job.group, job.target_band) == ("journalist", "b", "W11")  # 56-59
    w.run_job(job)
    image = env.current(reporter)
    render = json.loads(image["render"])
    assert render["media"] == "journalist" and render["outfit"] in ROLES["journalist"].looks
    assert render["backdrop"].split()[-1] + " background" in image["prompt"]
    assert render["framing"] == "varied" and "male" not in render
    # Group B: one candidate, no detail pass.
    assert len([c for c in renderer.calls if c[0] == "render"]) == s.groups.b.candidates
    assert "soccer" not in image["prompt"]


# --- the detail pass's size and VAE tiling (Phase 10c, 10d) ----------------------------------


def _with(settings: Settings, **groups_a: object) -> Settings:
    return replace(
        settings, groups=replace(settings.groups, a=replace(settings.groups.a, **groups_a))
    )


def test_the_detail_size_reaches_the_renderer_and_is_recorded(env: Env) -> None:
    w, r, _ = env.worker(settings=_with(env.settings, detail="smaller"))
    outcome = w.run(MINE, limit=1).done[0]
    assert r.detail_sizes == [(1152, 1472)]
    img = env.current(outcome.job.unique_id)
    detail = json.loads(img["render"])["detail"]
    assert detail["target"] == [1152, 1472] and detail["used"] is True
    assert detail["size"] == [72, 92]  # the fake's 56x72 render scaled as 896x1152 would be
    with Image.open(env.data / img["master_path"]) as im:
        assert im.size == (69, 92)  # cropped to 3:4


def test_the_default_detail_size_is_one_and_a_half_times_the_render(env: Env) -> None:
    w, r, _ = env.worker()
    w.run(MINE, limit=1)
    assert r.detail_sizes == [(1344, 1728)]


def test_detail_size_off_skips_the_pass(env: Env) -> None:
    w, r, _ = env.worker(settings=_with(env.settings, detail="off"))
    outcome = w.run(MINE, limit=1).done[0]
    assert (r.renders, r.details) == (3, 0)
    assert json.loads(env.current(outcome.job.unique_id)["render"])["detail"] is None


def test_vae_tiling_follows_the_setting_for_each_job(env: Env) -> None:
    from kitshot.persistence.settings import RenderSettings

    tiled = replace(env.settings, render=RenderSettings(vae_tiling=True))
    w, r, _ = env.worker(settings=tiled)
    outcome = w.run(MINE, limit=1).done[0]
    assert r.vae_tiling is True
    assert json.loads(env.current(outcome.job.unique_id)["render"])["vae_tiling"] is True
    w.settings = env.settings  # changed in the UI: the next job draws without tiling
    w.run(MINE, limit=1)
    assert r.vae_tiling is False


@pytest.mark.parametrize(
    "platform,torch_version,configured,detail_tiles",
    [
        ("win32", "2.15.0+rocm10.2.0", False, True),
        ("win32", "2.15.0+rocm10.2.0", True, True),
        ("win32", "2.11.0+cu132", False, False),
        ("win32", "2.11.0+cpu", False, False),
        ("linux", "2.11.0+rocm7.2", False, False),
        ("linux", "2.11.0+cpu", True, True),
    ],
)
def test_sdxl_detail_metadata_is_persisted_after_tiling_is_restored(
    env: Env,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    torch_version: str,
    configured: bool,
    detail_tiles: bool,
) -> None:
    renderer, vae = fake_sdxl(
        monkeypatch, ANIMAGINE, platform=platform, torch_version=torch_version
    )

    def base(width: int, height: int, **kwargs: object) -> SimpleNamespace:
        assert vae.use_tiling is vae.use_slicing is configured
        return SimpleNamespace(images=[figure(width // 16, height // 16)])

    def detail(image: Image.Image, **kwargs: object) -> SimpleNamespace:
        assert vae.use_tiling is vae.use_slicing is detail_tiles
        return SimpleNamespace(images=[figure(image.width // 16, image.height // 16)])

    renderer.pipe.side_effect = base
    renderer.img2img.side_effect = detail
    settings = replace(env.settings, render=replace(env.settings.render, vae_tiling=configured))
    worker, _, _ = env.worker(settings=settings)
    monkeypatch.setattr(worker, "_renderer_factory", lambda _model: renderer)
    (outcome,) = worker.run(MINE, limit=1, publish=False).done

    assert vae.use_tiling is vae.use_slicing is configured
    row = env.current(outcome.job.unique_id)
    assert row is not None
    recorded = json.loads(row["render"])
    assert recorded["vae_tiling"] is configured
    assert recorded["detail"]["used"] is True
    assert recorded["detail"]["vae_tiling"] is detail_tiles


@pytest.mark.parametrize(
    ("model_key", "spec", "separator"),
    [("animagine", ANIMAGINE, ","), ("realvis", REALVIS, ".")],
    ids=["animagine-tags", "realvis-sentences"],
)
def test_worker_reuses_punctuation_split_sdxl_conditioning_and_records_chunk_count(
    env: Env,
    monkeypatch: pytest.MonkeyPatch,
    model_key: str,
    spec: SdxlModel,
    separator: str,
) -> None:
    from kitshot.pipeline import portrait_setup

    def clause(opening: str, filler: str) -> str:
        return f"{opening}{(' ' + filler) * 70}{separator}"

    # Each separator ends a 72-token clause. A fixed 75-token cut would split the
    # next clause. The second job shares the two-chunk negative with the first.
    positives = {
        29: [
            clause("Adult", "studio"),
            clause("Fully", "clothed"),
            "Soft lighting on the face and shoulders",
        ],
        17: [
            clause("Keeper", "stadium"),
            clause("Soccer", "uniform"),
            "Clean background with soft light on the face",
        ],
    }
    negative = [clause("Unsafe", "shirtless"), "Multiple people and poor framing"]
    prompts = {age: Prompt(" ".join(parts), " ".join(negative)) for age, parts in positives.items()}
    monkeypatch.setattr(
        portrait_setup, "portrait_prompt", lambda _model, _gender, *, age, **kw: prompts[age]
    )

    # Construct the actual renderer through the checkpoint double. Use its normal prompt
    # and cache methods by limiting the lifetime of the VAE tests' prompt stubs.
    with monkeypatch.context() as model:
        renderer, _ = fake_sdxl(model, spec, platform="linux", torch_version="2.11.0+cpu")

    class Tokenizer:
        model_max_length = 77
        bos_token_id = 900
        eos_token_id = 901

        def __init__(self, pad_token_id: int) -> None:
            self.pad_token_id = pad_token_id
            self.vocab: dict[str, int] = {}

        def __call__(self, text: str, **kwargs: object) -> SimpleNamespace:
            matches = list(re.finditer(r"[a-zA-Z]+|[,.]", text))
            return SimpleNamespace(
                input_ids=[
                    self.vocab.setdefault(match[0], len(self.vocab) + 1) for match in matches
                ],
                offset_mapping=[match.span() for match in matches],
            )

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            vocab = {value: f"{word}</w>" for word, value in self.vocab.items()}
            return [vocab[token] for token in ids]

        def row(self, text: str) -> list[int]:
            ids = self(text).input_ids
            return [
                self.bos_token_id,
                *ids,
                self.eos_token_id,
                *[self.pad_token_id] * (75 - len(ids)),
            ]

    class Tensor(tuple):
        def cpu(self) -> Tensor:
            return self

        def to(self, device: str) -> Tensor:
            assert device == "cuda"
            return self

    def cat(tensors: list[Tensor], *, dim: int) -> Tensor:
        if dim == 1:  # extend the sequence
            return Tensor(item for tensor in tensors for item in tensor)
        assert dim == -1  # join the two encoders' features at each sequence position
        return Tensor(left + right for left, right in zip(*tensors, strict=True))

    class EncoderOutput(NamedTuple):
        pooled: Tensor
        hidden_states: tuple[Tensor, None]

    def encode(row: list[int], *, output_hidden_states: bool) -> EncoderOutput:
        assert output_hidden_states and len(row) == 77
        return EncoderOutput(Tensor([row[1]]), (Tensor((token,) for token in row), None))

    tok_l, tok_g = Tokenizer(901), Tokenizer(0)
    enc_l, enc_g = (Mock(side_effect=encode, device="cpu") for _ in range(2))
    renderer.pipe.tokenizer = tok_l
    renderer.pipe.tokenizer_2 = tok_g
    load = Mock(return_value=(enc_l, enc_g))
    monkeypatch.setattr(renderer, "_load_text_encoders", load)
    torch = renderer._torch
    torch.tensor = lambda rows, **kw: rows[0]
    torch.cat = cat
    torch.cuda = SimpleNamespace(empty_cache=Mock())
    torch.Generator.return_value.manual_seed.side_effect = lambda seed: seed
    monkeypatch.setitem(sys.modules, "torch", torch)

    renderer.pipe.side_effect = lambda width, height, **kw: SimpleNamespace(
        images=[figure(width // 16, height // 16)]
    )
    renderer.img2img.side_effect = lambda image, **kw: SimpleNamespace(
        images=[figure(image.width // 16, image.height // 16)]
    )
    worker, _, _ = env.worker(
        settings=_style(env.settings, model_key), tagger=FakeTagger(["sensitive"])
    )
    monkeypatch.setattr(worker, "_renderer_factory", Mock(return_value=renderer))

    previews = {p.job.unique_id: p.prompt for p in worker.preview(MINE)}
    summary = worker.run(MINE, publish=False)
    assert {outcome.job.unique_id for outcome in summary.done} == {OLD_HAND, KEEPER}
    assert not summary.failed

    load.assert_called_once_with()
    assert enc_l.call_count == enc_g.call_count == 9  # empty + 3 + 2 + 3
    base_by_seed = {call.kwargs["generator"]: call.kwargs for call in renderer.pipe.call_args_list}
    detail_by_seed = {
        call.kwargs["generator"]: call.kwargs for call in renderer.img2img.call_args_list
    }
    assert len(base_by_seed) == 6
    assert len(detail_by_seed) == 2

    def sequence(parts: list[str]) -> Tensor:
        return Tensor(
            (one, two)
            for part in parts
            for one, two in zip(tok_l.row(part), tok_g.row(part), strict=True)
        )

    for index, outcome in enumerate(summary.done):
        job = outcome.job
        row = env.current(job.unique_id)
        assert row is not None
        prompt = prompts[job.age]
        assert previews[job.unique_id] == prompt
        assert (row["model"], row["prompt"], row["negative_prompt"]) == (
            spec.repo,
            prompt.positive,
            prompt.negative,
        )
        check = json.loads(row["check_result"])
        assert check["passed"] and check["attempts"] == 1
        if index == 0:
            assert check["candidates"][0]["failures"][0].startswith("rated sensitive")
            assert check["chosen"]["index"] != 0

        _, sheet = load_sheet(env.conn, worker.career.id, job.unique_id, row["traits_version"])
        seeds = [picture_seed(sheet.base_seed, row["version"], 0, i) for i in range(3)]
        assert row["seed"] == seeds[check["chosen"]["index"]] == check["chosen"]["seed"]
        detail = detail_by_seed[row["seed"]]
        signed_embeddings = {
            "prompt_embeds": sequence(positives[job.age]),
            "pooled_prompt_embeds": Tensor([tok_g.row(positives[job.age][0])[1]]),
            "negative_prompt_embeds": sequence([*negative, ""]),
            "negative_pooled_prompt_embeds": Tensor([tok_g.row(negative[0])[1]]),
        }
        for seed in seeds:
            for key, expected in signed_embeddings.items():
                assert base_by_seed[seed][key] == expected
                assert detail[key] is base_by_seed[seed][key]

        recorded = json.loads(row["render"])
        assert recorded["qc_content_enforced"] and recorded["detail"]["used"]
        assert recorded["prompt_chunks"] == len(detail["prompt_embeds"]) // 77 == 3
        assert len(detail["negative_prompt_embeds"]) == 3 * 77
        with Image.open(env.data / row["master_path"]) as master:
            meta = json.loads(master.info["facegen"])
        assert (meta["model"], meta["prompt"], meta["negative"], meta["seed"]) == (
            spec.repo,
            prompt.positive,
            prompt.negative,
            row["seed"],
        )


def test_unet_offloading_follows_the_setting_before_batch_encoding(env: Env) -> None:
    low = replace(env.settings, render=replace(env.settings.render, unet_cpu_offload=True))
    w, r, _ = env.worker(settings=low)
    first = w.run(EVERY, limit=2, publish=False).done[0]
    assert len(r.trips[0]) == 2 and r.offload_at_encoding == [True]
    assert json.loads(env.current(first.job.unique_id)["render"])["unet_cpu_offload"] is True
    w.settings = env.settings
    second = w.run(EVERY, limit=1, publish=False).done[0]
    assert r.offload_at_encoding == [True, False]
    assert json.loads(env.current(second.job.unique_id)["render"])["unet_cpu_offload"] is False


def test_sdxl_and_tagger_preferences_reach_each_master_after_an_edit(env: Env) -> None:
    worker, renderer, _ = env.worker()
    for enabled in (False, True):
        worker.settings = replace(
            env.settings,
            render=replace(
                env.settings.render, sdxl_late_cfg_skip=enabled, tagger_keep_on_gpu=enabled
            ),
        )
        outcome = worker.run(MINE, limit=1, publish=False).done[0]
        assert renderer.sdxl_late_cfg_skip is enabled
        row = env.current(outcome.job.unique_id)
        with Image.open(env.data / row["master_path"]) as master:
            metadata = json.loads(master.info["facegen"])
        for key in ("sdxl_late_cfg_skip", "tagger_keep_on_gpu"):
            assert json.loads(row["render"])[key] is metadata[key] is enabled


# --- the model and gender settings (Phase 15g) -------------------------------------------------


def _style(settings: Settings, model: str = "animagine", gender: str = "woman") -> Settings:
    mode = "male" if gender == "man" else "female"
    return replace(
        settings,
        style=StyleSettings(
            model=model,
            player_gender=mode,
            staff_gender=mode,
            framing="face" if gender == "man" else "varied",
        ),
    )


@pytest.mark.parametrize(
    ("player_mode", "staff_mode", "expected"),
    [
        ("in_game", "in_game", ("woman", "man", "woman", "man")),
        ("male", "female", ("man", "woman", "woman", "woman")),
        ("female", "male", ("woman", "man", "man", "man")),
    ],
)
def test_role_gender_reaches_preview_encoding_checks_and_history(
    conn, settings, tmp_path, player_mode, staff_mode, expected
):
    from factories import media_person, staff_member

    scout, reporter, press = NEWGEN + 101, NEWGEN + 102, NEWGEN + 103
    env, _ = _staff_env(
        conn,
        settings,
        tmp_path,
        staff=[staff_member(scout, female=False)],
        media=[
            media_person(reporter, female=True),
            media_person(press, role="press officer", club_id=MY_CLUB, female=None),
        ],
    )
    # An older sync left no individual flag on players. A member of the women's squad
    # follows the club, but neither its male scout nor an unknown press officer does.
    conn.execute("UPDATE clubs SET gender='women' WHERE club_id=?", (MY_CLUB,))
    conn.execute("UPDATE players SET female=NULL WHERE unique_id=?", (OLD_HAND,))
    settings = replace(
        env.settings,
        style=replace(
            env.settings.style,
            player_gender=player_mode,
            staff_gender=staff_mode,
            framing="face",
        ),
    )
    worker, renderer, tagger = env.worker(settings=settings)
    previews = {p.job.unique_id: p for p in worker.preview(JobFilter())}
    subjects = [previews[uid] for uid in (OLD_HAND, scout, reporter, press)]
    for index, (preview, gender) in enumerate(zip(subjects, expected, strict=True)):
        assert (preview.man is not None) == (gender == "man")
        tagger.default = "boy" if gender == "man" else "pass"
        result = worker.run_job(preview.job, [p.job for p in subjects[index + 1 :]])
        assert result.status == "done"
        image = env.current(preview.job.unique_id)
        assert image["gender"] == gender
        assert (image["prompt"], image["negative_prompt"]) == (
            preview.prompt.positive,
            preview.prompt.negative,
        )
        render = json.loads(image["render"])
        assert render["framing"] == "face"
        assert render["pose"] == "no arm pose"
        if render["shoot"]:
            assert render["shoot"]["arms"] is None
    assert renderer.trips[0] == [p.prompt for p in subjects]
    assert [
        conn.execute("SELECT female FROM players WHERE unique_id=?", (p.job.unique_id,)).fetchone()[
            0
        ]
        for p in subjects
    ] == [None, 0, 1, None]


@pytest.mark.parametrize("gender", ["woman", "man"])
@pytest.mark.parametrize(("hair", "skin"), [(None, None), (13, None), (None, 0)])
def test_fm_colours_apply_to_a_new_face_while_redraw_keeps_the_stored_sheet(
    env: Env, gender: str, hair: int | None, skin: int | None
) -> None:
    from kitshot.core.swatch import skin_shade
    from kitshot.pipeline import manual
    from kitshot.web.queries.players import player_detail

    settings = _style(env.settings, gender=gender)
    worker, renderer, _ = env.worker(settings=settings)
    cid = worker.career.id

    def set_colours(hair: int | None, skin: int | None) -> None:
        env.conn.execute(
            "UPDATE players SET fm_hair_colour=?, fm_skin_tone=? WHERE career_id=? AND unique_id=?",
            (hair, skin, cid, STAR),
        )

    def draw_from_preview(version: int):
        changes = env.conn.total_changes
        preview = next(p for p in worker.preview(JobFilter()) if p.job.unique_id == STAR)
        assert env.conn.total_changes == changes
        start = len(renderer.prompts)
        assert worker.run_job(preview.job).status == "done"
        assert renderer.prompts[start:] and all(
            p == preview.prompt for p in renderer.prompts[start:]
        )
        image = env.current(STAR)
        assert image["traits_version"] == version and image["gender"] == gender
        assert (image["prompt"], image["negative_prompt"]) == (
            preview.prompt.positive,
            preview.prompt.negative,
        )
        assert load_sheet(env.conn, cid, STAR) == (version, preview.sheet)
        assert load_man_sheet(env.conn, cid, STAR, version) == preview.man
        return preview

    set_colours(hair, skin)
    first = draw_from_preview(1)
    first_sheet = first.man or first.sheet
    first_tone = first.man.fm_skin_tone if first.man else first.sheet.skin_tone
    assert (first_sheet.hair_shade is None) == (hair is None)
    if skin is None:
        assert first_tone is None
    else:
        assert first_tone in (0, 1)
        assert f"{skin_shade(first_tone)} skin" in first.prompt.positive

    def original_json():
        return tuple(
            env.conn.execute(
                "SELECT sheet, man_sheet FROM traits WHERE career_id=? AND unique_id=? AND version=1",
                (cid, STAR),
            ).fetchone()
        )

    original = original_json()
    for legacy in filter(None, original):
        fields = json.loads(legacy)
        assert ("hair_shade" in fields) == (hair is not None)
        assert ("skin_tone" in fields or "fm_skin_tone" in fields) == (skin is not None)

    set_colours(15, 17)
    manual.new_picture(env.conn, cid, STAR, settings)
    redraw = draw_from_preview(1)
    assert (redraw.sheet, redraw.man) == (first.sheet, first.man)
    manual.new_face(env.conn, cid, STAR, settings)
    new = draw_from_preview(2)
    assert original_json() == original
    drawn = new.man or new.sheet
    tone = new.man.fm_skin_tone if new.man else new.sheet.skin_tone
    assert drawn.base_seed != first.sheet.base_seed
    assert drawn.hair_colour == "black" and drawn.hair_shade
    assert tone in (16, 17, 18) and f"{skin_shade(tone)} skin" in new.prompt.positive
    detail = player_detail(env.conn, cid, STAR)
    assert detail["sheet"]["fields"]["hair_colour"] == drawn.hair_shade
    assert detail["sheet"]["fields"]["skin"] == skin_shade(tone)
    assert drawn.hair_shade in drawn.describe() and skin_shade(tone) in drawn.describe()


@pytest.mark.parametrize("mode", ["realistic", "standard"])
def test_everyone_drawn_as_a_man_is_recorded_with_his_sheet_and_age(env: Env, mode: str) -> None:
    """A man's sheet is stored with his sheet version before GPU work; the picture records
    its gender and its band, and the photo prompt states his age in years."""
    from kitshot.core.man_prompt import BOY_NEGATIVE, PHOTO_NEGATIVE
    from kitshot.core.man_traits import ManSheet, sample_man_sheet

    env.conn.execute("UPDATE players SET nation = 765 WHERE unique_id = ?", (OLD_HAND,))
    men = _style(env.settings, "realvis", "man")
    men = replace(men, style=replace(men.style, face_realism=mode))
    w, r, _ = env.worker(renderer=FakeRenderer("realvis"), settings=men)
    previews = w.preview(MINE)
    assert env.conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 0
    assert all(p.man is not None for p in previews)
    w.run(MINE, publish=False)
    # The preview showed what the run drew.
    assert r.prompts == [
        p.prompt for p in previews for _ in range(env.settings.groups.a.candidates)
    ]
    career = load_career(env.conn)
    assert career is not None
    for uid, band, age, garment in (
        (OLD_HAND, "W08", 29, "sports shirt"),
        (KEEPER, "W02", 17, "goalkeeper jersey"),
    ):
        image = env.current(uid)
        assert image is not None and image["gender"] == "man" and image["age_band"] == band
        render = json.loads(image["render"])
        active = "face_realism" in render["effective"]
        assert render["face_realism"] == mode
        assert (f"age {age}" if active else f"{age}-year-old") in image["prompt"]
        assert "male athlete" in image["prompt"]
        assert garment in image["prompt"]  # FEAT-017: the keeper is in his jersey
        terms = set(image["negative_prompt"].split(", "))
        assert set(PHOTO_NEGATIVE.split(", ")) <= terms
        young = set(BOY_NEGATIVE.split(", "))
        assert terms & young == (young if age < 18 else set())
        assert "freckles" in terms and "muscular female" not in terms
        row = env.conn.execute(
            "SELECT base_seed, man_sheet FROM traits WHERE unique_id = ?", (uid,)
        ).fetchone()
        man = ManSheet.from_json(row["man_sheet"], row["base_seed"])
        nation = 765 if uid == OLD_HAND else None
        assert man == sample_man_sheet(
            career.key,
            uid,
            1,
            nation=nation,
            palette_mode=env.settings.style.palette_mode,
            round_eyes=env.settings.my_club.round_eyes,
            banned_traits=env.settings.my_club.banned_traits,
        )
        assert man == next(p.man for p in previews if p.job.unique_id == uid)
        assert json.loads(image["render"])["man_sheet"] == man.describe()


def test_missing_man_sheet_for_a_v1_parent_matches_preview_and_draw(env: Env) -> None:
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.persistence.sheet_store import store_sheet

    career = load_career(env.conn)
    assert career is not None
    parent = sample_sheet(career.key, LEAGUE_B, 1, fm_hair_colour=2, fm_skin_tone=0)
    store_sheet(env.conn, career.id, LEAGUE_B, 1, parent)

    current = set_overrides(env.conn, {"style.player_gender": "male", "style.palette_mode": "free"})
    worker, renderer, _ = env.worker(settings=replace(current, paths=env.settings.paths))
    env.conn.execute(
        "UPDATE players SET nation=765, fm_hair_colour=15, fm_skin_tone=17"
        " WHERE career_id=? AND unique_id=?",
        (career.id, LEAGUE_B),
    )
    expected = sample_man_sheet(
        career.key, LEAGUE_B, 1, palette_mode=None, nation=765, fm_hair_colour=15, fm_skin_tone=17
    )
    assert parent.appearance_schema == expected.appearance_schema == 1
    group_b = JobFilter(groups=frozenset({"b"}))
    (preview,) = worker.preview(group_b)
    assert preview.sheet == parent and preview.man == expected
    assert load_man_sheet(env.conn, career.id, LEAGUE_B, 1) is None

    (done,) = worker.run(group_b, publish=False).done
    assert done.job.id == preview.job.id
    assert load_man_sheet(env.conn, career.id, LEAGUE_B, 1) == expected
    assert renderer.prompts == [preview.prompt]
    image = env.current(LEAGUE_B)
    assert image is not None and image["traits_version"] == 1
    assert json.loads(image["render"])["man_sheet"] == expected.describe()


def test_a_mans_details_show_the_mens_sheet_he_was_drawn_from(env: Env) -> None:
    """The player page describes the man from the sheet stored for this picture."""
    from kitshot.core.man_traits import ManSheet
    from kitshot.web.queries.players import player_detail

    men = _style(env.settings, "realvis", "man")
    w, _, _ = env.worker(renderer=FakeRenderer("realvis"), settings=men)
    w.run(MINE, publish=False)
    row = env.conn.execute(
        "SELECT base_seed, man_sheet FROM traits WHERE unique_id = ?", (OLD_HAND,)
    ).fetchone()
    man = ManSheet.from_json(row["man_sheet"], row["base_seed"])
    career = load_career(env.conn)
    assert career is not None
    detail = player_detail(env.conn, career.id, OLD_HAND)
    assert detail is not None and detail["sheet"]["man"] is True
    assert detail["sheet"]["fields"]["facial_hair"] == man.facial_hair
    assert detail["sheet"]["version"] == detail["current"]["traits_version"]


def test_a_mans_look_stays_when_his_nation_changes(env: Env) -> None:
    from kitshot.core.man_traits import ManSheet

    men = _style(env.settings, "realvis", "man")
    w, _, _ = env.worker(renderer=FakeRenderer("realvis"), settings=men)
    w.run(MINE, publish=False)

    def stored() -> ManSheet:
        row = env.conn.execute(
            "SELECT base_seed, man_sheet FROM traits WHERE unique_id = ?", (OLD_HAND,)
        ).fetchone()
        return ManSheet.from_json(row["man_sheet"], row["base_seed"])

    first = stored()
    env.conn.execute("UPDATE players SET nation = 135 WHERE unique_id = ?", (OLD_HAND,))
    _queue_job(env, OLD_HAND, "kit", RIVAL, "W08")
    w2, r2, _ = env.worker(renderer=FakeRenderer("realvis"), settings=men)
    preview = w2.preview(MINE)[0]
    assert preview.man == first
    assert [o.job.id for o in w2.run(MINE, publish=False).done] == [preview.job.id]
    assert stored() == first and r2.prompts[0] == preview.prompt
    assert env.conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 2  # no new face


def test_an_interrupted_man_is_drawn_again_from_the_same_sheet(env: Env) -> None:
    men = _style(env.settings, "realvis", "man")
    w, r, _ = env.worker(renderer=FakeRenderer("realvis", fail_on_call=2), settings=men)
    with pytest.raises(KeyboardInterrupt):
        w.run(MINE)
    assert env.conn.execute("SELECT COUNT(*) FROM traits WHERE man_sheet IS NOT NULL").fetchone()
    stored = env.conn.execute("SELECT man_sheet FROM traits WHERE man_sheet IS NOT NULL").fetchall()
    assert len(stored) == 1  # stored before the GPU work started
    env.conn.execute("UPDATE players SET nation = 1651")  # read again by the next sync
    w2, r2, _ = env.worker(renderer=FakeRenderer("realvis"), settings=men)
    assert len(w2.run(MINE).done) == 2
    assert r2.calls[0] == r.calls[0] and r2.prompts[0] == r.prompts[0]


def test_animagine_draws_a_man_with_the_approved_negative(env: Env) -> None:
    from kitshot.core.man_prompt import MAN_CONTENT_NEGATIVE, MAN_SUBJECT

    w, _, _ = env.worker(settings=_style(env.settings, "animagine", "man"))
    w.run(MINE, publish=False)
    for uid in (OLD_HAND, KEEPER):
        image = env.current(uid)
        assert image is not None and image["gender"] == "man"
        assert image["prompt"].startswith(MAN_SUBJECT + ", ")
        terms = set(image["negative_prompt"].split(", "))
        assert (
            set(f"{CONTENT_NEGATIVE}, {MAN_CONTENT_NEGATIVE}, multiple views".split(", ")) <= terms
        )
        assert terms & {"adult", "mature male"} == (
            {"adult", "mature male"} if uid == KEEPER else set()
        )


@pytest.mark.parametrize("mode", ["realistic", "standard"])
@pytest.mark.parametrize("photo_model", ["realvis", "zimage_turbo"])
def test_photo_women_are_drawn_in_sentences_at_their_age(
    env: Env, photo_model: str, mode: str
) -> None:
    """A woman on a photo model gets the sentence prompt at her age in years (user, 2026-12-01),
    and passes the check without detected colours."""
    from fakes import FakeZImageRenderer

    from kitshot.core.prompt import YOUNG_NEGATIVE

    renderer = FakeZImageRenderer() if photo_model == "zimage_turbo" else FakeRenderer(photo_model)
    style = _style(env.settings, photo_model)
    style = replace(style, style=replace(style.style, face_realism=mode))
    w, _, _ = env.worker(renderer=renderer, settings=style)
    assert len(w.run(MINE, publish=False).done) == 2
    for uid, age, who in ((OLD_HAND, 29, "woman"), (KEEPER, 17, "girl")):
        image = env.current(uid)
        assert image is not None and image["gender"] == "woman"
        render = json.loads(image["render"])
        assert render["face_realism"] == mode
        if photo_model == "zimage_turbo":
            assert f"{age}-year-old" in image["prompt"]
            assert f"{who}, a female athlete" in image["prompt"]
            assert "85mm portrait lens" in image["prompt"]
            assert render["effective"]["face_structure"]["words"] in image["prompt"]
        elif "face_realism" in render["effective"]:
            assert image["prompt"].startswith(f"Unretouched team ID: age {age}, ")
            assert f"{who}, athlete" in image["prompt"] and "no makeup" in image["prompt"]
        else:
            assert image["prompt"].startswith(
                f"Professional studio photograph of a {age}-year-old "
            )
            assert f"{who}, a female athlete" in image["prompt"]
        assert "fully clothed" in image["prompt"] and "1girl" not in image["prompt"]
        negative = image["negative_prompt"] or ""
        if IMAGE_MODELS[photo_model].negative:
            terms = set(negative.split(", "))
            assert {
                "nsfw",
                "nude",
                "blurry",
                "lowres",
                "sleeveless",
                "tank top",
                "basketball jersey",
            } <= terms
            assert not terms & {"naked", "logo"}
            assert (YOUNG_NEGATIVE in negative) is (uid == KEEPER)  # 17
        else:
            assert negative == ""
        render = json.loads(image["render"])
        assert render.get("sdxl_late_cfg_skip") is (True if photo_model == "realvis" else None)
        result = json.loads(image["check_result"])["result"]
        assert (
            result["passed"]
            and result["traits"]["hair_colour"] == result["traits"]["eye_colour"] == 0
        )


@pytest.mark.parametrize("photo_model", ["realvis", "zimage_turbo"])
def test_a_photo_woman_seen_as_one_boy_passes(env: Env, photo_model: str) -> None:
    """The tagger reads a photo of a woman with short hair as one boy: on a photo model that
    passes (user, 2026-12-01); on Animagine it still fails (test_women_are_still_checked_as_women)."""
    from fakes import FakeZImageRenderer

    renderer = FakeZImageRenderer() if photo_model == "zimage_turbo" else FakeRenderer(photo_model)
    w, _, _ = env.worker(
        renderer=renderer,
        tagger=FakeTagger(default="boy"),
        settings=_style(env.settings, photo_model),
    )
    summary = w.run(MINE)
    assert len(summary.done) == 2 and not summary.failed
    for uid in (OLD_HAND, KEEPER):
        image = env.current(uid)
        assert image is not None and image["gender"] == "woman"
        assert json.loads(image["check_result"])["result"]["passed"]


def test_a_man_passes_the_mens_check_and_is_published(env: Env) -> None:
    """The men's check (user, 2026-11-20), for every model: one man, and the content gate."""
    w, _, tagger = env.worker(settings=_style(env.settings, "realvis", "man"))
    summary = w.run(MINE)
    assert len(summary.done) == 2 and not summary.failed
    assert {v for _, v in tagger.seen} == {"boy"}
    assert summary.publish is not None and summary.publish.written == 2
    for uid in (OLD_HAND, KEEPER):
        image = env.current(uid)
        assert image is not None and image["gender"] == "man"
        result = json.loads(image["check_result"])["result"]
        assert result["passed"] and "hair_colour" in result["traits"]


@pytest.mark.parametrize("model", ["animagine", "realvis", "zimage_turbo"])
def test_a_man_seen_as_a_girl_or_shirtless_goes_to_review(env: Env, model: str) -> None:
    """A picture the tagger sees as a girl fails the men's check, and so does a man without
    his shirt, though rated general; nothing of him is published."""
    from fakes import FakeZImageRenderer

    renderer = FakeZImageRenderer() if model == "zimage_turbo" else FakeRenderer(model)
    tagger = FakeTagger(["pass", "shirtless"] * 50)
    w, _, _ = env.worker(
        renderer=renderer, tagger=tagger, settings=_style(env.settings, model, "man")
    )
    summary = w.run(MINE)
    assert not summary.done and len(summary.failed) == 2
    for outcome in summary.failed:
        assert "not one man: no 1boy, 1girl" in outcome.message
        assert "content: topless male, shirtless" in outcome.message
    rejected = env.conn.execute("SELECT gender, is_current FROM images").fetchall()
    assert [tuple(r) for r in rejected] == [("man", 0), ("man", 0)]
    assert not env.pack.exists() or not any(env.pack.rglob("*.png"))


def test_women_are_still_checked_as_women(env: Env) -> None:
    """A picture seen as one man fails the women's single-subject check."""
    w, _, _ = env.worker(tagger=FakeTagger(["boy"] * 100))
    summary = w.run(MINE)
    assert not summary.done and len(summary.failed) == 2
    assert all("not one girl: no 1girl" in o.message for o in summary.failed)


def test_a_reference_only_from_a_picture_of_the_same_model_and_gender(env: Env) -> None:
    w, _, _ = env.worker()
    w.run(MINE)  # women, by Animagine
    men = _style(env.settings, "animagine", "man")

    _queue_job(env, OLD_HAND, "kit", RIVAL, "W08")
    w2, r2, _ = env.worker(settings=men)
    assert w2.preview(MINE)[0].reference_scale is None
    assert not w2.models_loaded
    message = w2.run(MINE).done[0].message
    assert (
        set(r2.references) == {None}
        and "no reference (the current picture is of a woman)" in message
    )
    info = json.loads(env.current(OLD_HAND)["render"])["reference"]
    assert info["used"] is False and info["why"] == "the current picture is of a woman"
    assert env.current(OLD_HAND)["gender"] == "man"

    _queue_job(env, OLD_HAND, "age", RIVAL, "W09")
    w3, r3, _ = env.worker(settings=men)
    assert w3.preview(MINE)[0].reference_scale == 0.1
    w3.run(MINE)
    assert r3.references[0] is not None  # a man's picture for a man, by the same model
    assert json.loads(env.current(OLD_HAND)["render"])["reference"]["version"] == 2

    _queue_job(env, OLD_HAND, "redraw", RIVAL, "W09")
    w4, r4, _ = env.worker(renderer=FakeRenderer("realvis"), settings=_style(men, "realvis", "man"))
    assert w4.preview(MINE)[0].reference_scale is None
    w4.run(MINE)
    assert set(r4.references) == {None}
    info = json.loads(env.current(OLD_HAND)["render"])["reference"]
    assert info["why"] == f"the current picture was drawn by {IMAGE_MODELS['animagine'].repo}"


def test_z_image_turbo_draws_without_a_reference_and_says_why(env: Env) -> None:
    """It has no IP-Adapter (user, 2026-11-20); it reads no negative, so none is stored, and
    the prompt's length is recorded in tokens."""
    from fakes import FakeZImageRenderer

    from kitshot.web.presentation import uses_reference

    w, _, _ = env.worker()
    w.run(MINE)
    turbo = _style(env.settings, "zimage_turbo", "woman")
    current = dict(env.current(OLD_HAND))
    person = {
        "at_my_club": True,
        "is_staff": False,
        "media_role": None,
        "female": False,
        "club_gender": "men",
    }
    assert uses_reference("kit", person, env.settings, current)
    assert not uses_reference("kit", person, turbo, current)
    _queue_job(env, OLD_HAND, "kit", RIVAL, "W08")
    w2, r2, _ = env.worker(renderer=FakeZImageRenderer(), settings=turbo)
    preview = w2.preview(MINE)[0]
    assert preview.reference_scale is None
    assert env.worker()[0].preview(MINE)[0].reference_scale == 0.1
    summary = w2.run(MINE)
    assert len(summary.done) == 1 and set(r2.references) == {None}
    assert "no reference (Z-Image-Turbo takes no reference picture)" in summary.done[0].message
    image = env.current(OLD_HAND)
    render = json.loads(image["render"])
    assert render["reference"] == {
        "used": False,
        "why": "Z-Image-Turbo takes no reference picture",
        "scale": 0.1,
    }
    assert image["model"] == IMAGE_MODELS["zimage_turbo"].repo and image["negative_prompt"] == ""
    assert render["prompt_tokens"] == len(image["prompt"].split())
    assert render["prompt_recipe"] == "zimage_v2"
    assert "prompt_chunks" not in render
    assert all(p.negative == "" for p in r2.prompts)
    assert r2.prompts and all(p == preview.prompt for p in r2.prompts)
    assert image["prompt"] == preview.prompt.positive
    assert image["seed"] == picture_seed(preview.sheet.base_seed, image["version"], 0, 0)
    assert render["effective"]["face_structure"]["words"] in image["prompt"]


def test_zimage_redraw_accepts_legacy_render_without_recipe(env: Env) -> None:
    from fakes import FakeZImageRenderer

    turbo = _style(env.settings, "zimage_turbo", "woman")
    worker, _, _ = env.worker(renderer=FakeZImageRenderer(), settings=turbo)
    assert len(worker.run(MINE).done) == 2
    image = env.current(OLD_HAND)
    legacy = json.loads(image["render"])
    assert legacy.pop("prompt_recipe") == "zimage_v2"
    legacy["effective"].pop("face_structure", None)
    env.conn.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(legacy), image["id"]))

    _queue_job(env, OLD_HAND, "redraw", MY_CLUB, "W08")
    worker, renderer, _ = env.worker(renderer=FakeZImageRenderer(), settings=turbo)
    (preview,) = worker.preview(MINE)
    assert worker.run_job(preview.job).status == "done"
    assert renderer.prompts and all(prompt == preview.prompt for prompt in renderer.prompts)
    current = env.current(OLD_HAND)
    assert current["version"] == image["version"] + 1
    assert json.loads(current["render"])["prompt_recipe"] == "zimage_v2"


@pytest.mark.parametrize("mirrored", [True, False])
def test_z_image_turbo_mirrors_the_chosen_picture_once_and_records_it(
    env: Env, monkeypatch: pytest.MonkeyPatch, mirrored: bool
) -> None:
    """FEAT-016: the flip follows the candidates and the detail pass, before the master is
    saved, so the master, its cutout mask and the pack agree."""
    from fakes import FakeZImageRenderer

    from kitshot.pipeline import portrait_setup, worker

    asked: list[str | None] = []

    def decide(base_seed: int, version: int, *, model: str | None, directional: bool) -> bool:
        asked.append(model)
        return mirrored

    flipped: list[Image.Image] = []

    def flip(image: Image.Image) -> Image.Image:
        out = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        flipped.append(out)
        return out

    monkeypatch.setattr(portrait_setup, "mirrored_picture", decide)
    monkeypatch.setattr(worker, "mirror", flip)
    turbo = _style(env.settings, "zimage_turbo", "woman")
    w, _, _ = env.worker(renderer=FakeZImageRenderer(), settings=turbo)
    done = w.run(MINE, limit=1).done
    assert len(done) == 1
    image = env.current(done[0].job.unique_id)
    assert image is not None
    render = json.loads(image["render"])
    assert render["mirrored"] is mirrored
    assert asked and set(asked) == {"zimage_turbo"}
    assert len(flipped) == (1 if mirrored else 0)
    if mirrored:
        from kitshot.render.picture import crop_to_aspect

        expected = crop_to_aspect(flipped[0]).convert("RGB")
        with Image.open(env.data / image["master_path"]) as master:
            assert master.size == expected.size
            assert master.convert("RGB").tobytes() == expected.tobytes()


# --- 1:1 pictures (Phase 16g) ------------------------------------------------------------------


def _square(settings: Settings) -> Settings:
    return replace(settings, picture=replace(settings.picture, aspect="1:1"))


def test_a_square_picture_is_drawn_checked_and_kept_square(env: Env) -> None:
    w, r, _ = env.worker(settings=_square(env.settings))
    outcome = w.run(MINE, limit=1).done[0]
    assert set(r.render_sizes) == {(1024, 1024)}
    assert r.detail_sizes == [(1536, 1536)]  # x1.5 of a square
    img = env.current(outcome.job.unique_id)
    assert img["aspect"] == "1:1"
    render = json.loads(img["render"])
    assert (render["aspect"], render["width"], render["height"]) == ("1:1", 1024, 1024)
    with Image.open(env.data / img["master_path"]) as im:
        assert im.size == (96, 96)  # the fake's detail pass, a sixteenth of 1536, uncropped
    for cand in json.loads(img["check_result"])["candidates"]:
        with Image.open(env.data / cand["path"]) as im:
            assert im.width == im.height  # candidates are kept in the picture's shape


def test_the_shape_applies_from_the_next_picture_and_redraws_nobody(env: Env) -> None:
    w, _, _ = env.worker()
    first = w.run(MINE, limit=1).done[0].job.unique_id
    queued = env.conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
    w, r, _ = env.worker(settings=_square(env.settings))
    second = w.run(MINE, limit=1).done[0].job.unique_id
    assert env.current(first)["aspect"] == "3:4" and env.current(second)["aspect"] == "1:1"
    assert r.render_sizes and set(r.render_sizes) == {(1024, 1024)}
    after = env.conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
    assert after == queued - 1  # nothing queued again for the shape


def test_candidate_files_overlap_render_and_finish_out_of_order(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from kitshot.pipeline import draw_files

    worker, renderer, tagger = env.worker()
    first_started, second_saved = Event(), Event()
    originals = []
    finished = []
    render = renderer.render
    save = draw_files.save_candidate

    def rendering(*args, **kwargs):
        if len(originals) == 1:
            assert first_started.wait(5)
        original = render(*args, **kwargs)
        originals.append(original)
        return original

    def saving(data_dir, path, image, aspect):
        name = Path(path).name
        if name.startswith("a0c0-"):
            first_started.set()
            assert second_saved.wait(5)
        index = int(name.split("c")[1].split("-")[0])
        assert image.size == originals[index].size == (56, 72)
        assert image is not originals[index] and image.tobytes() == originals[index].tobytes()
        result = save(data_dir, path, image, aspect)
        finished.append(index)
        if index == 1:
            second_saved.set()
        return result

    monkeypatch.setattr(renderer, "render", rendering)
    monkeypatch.setattr(draw_files, "save_candidate", saving)
    job = worker.runnable(MINE)[0]
    worker.run_job(job)
    assert finished.index(1) < finished.index(0)
    qc = json.loads(env.current(job.unique_id)["check_result"])
    seeds = [seed for kind, seed in renderer.calls if kind == "render"]
    assert [item["seed"] for item in qc["candidates"]] == seeds
    assert [seed for seed, _ in tagger.seen[: len(seeds)]] == seeds
    assert qc["chosen"]["seed"] == seeds[0]
    for item in qc["candidates"]:
        with Image.open(env.data / item["path"]) as webp:
            assert webp.format == "WEBP" and webp.size == (54, 72)


@pytest.mark.parametrize("stage", ["head_top", "webp"])
def test_candidate_file_error_keeps_first_error_and_observes_every_sibling(
    env: Env, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from kitshot.pipeline import draw_files

    worker, renderer, _ = env.worker()
    failure = OSError(f"{stage} failed")
    secondary = OSError("second writer failed")
    if stage == "head_top":

        def failing_head(image):
            seed = image.info["seed"]
            if seed == renderer.calls[0][1]:
                raise failure
            if seed == renderer.calls[1][1]:
                raise secondary
            return 0.1

        monkeypatch.setattr(draw_files.qc, "head_top", failing_head)
    else:
        save = draw_files.save_webp

        def failing_webp(path, image):
            if path.name.startswith("a0c0-"):
                raise failure
            if path.name.startswith("a0c1-"):
                raise secondary
            save(path, image)

        monkeypatch.setattr(draw_files, "save_webp", failing_webp)
    job = worker.runnable(MINE)[0]
    with pytest.raises(OSError) as caught:
        worker.run_job(job)
    assert caught.value is failure
    assert any("second writer failed" in note for note in failure.__notes__)
    assert list(env.data.rglob("a0c2-*.webp"))  # settled before releasing the claim
    assert env.jobs()[job.unique_id] == "queued"
    assert env.current(job.unique_id) is None


@pytest.mark.parametrize("extra", [False, True])
def test_mismatched_tag_batch_settles_candidates_without_an_image(env: Env, extra: bool) -> None:
    class WrongBatchTagger(FakeTagger):
        def __call__(self, images):
            tags = super().__call__(images)
            return [*tags, tags[0]] if extra else tags[:-1]

    worker, renderer, _ = env.worker(tagger=WrongBatchTagger())
    job = worker.runnable(MINE)[0]
    with pytest.raises(ValueError, match="zip"):
        worker.run_job(job)
    assert len(list(env.data.rglob("a0c*.webp"))) == renderer.renders
    assert env.jobs()[job.unique_id] == "queued" and env.current(job.unique_id) is None


@pytest.mark.parametrize("verdict", ["pass", "sensitive"])
def test_master_encode_holds_no_write_transaction_and_job_commits_after_png(
    env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdict: str
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Event

    from kitshot.persistence import db
    from kitshot.pipeline import draw_files

    path = tmp_path / "state.sqlite"
    with (
        closing(db.connect(path)) as writer,
        closing(db.connect(path, busy_timeout_ms=100)) as observer,
    ):
        env.conn.backup(writer)
        disk = replace(env, conn=writer)
        worker, _, _ = disk.worker(tagger=FakeTagger(default=verdict))
        entered, resume = Event(), Event()
        encode = draw_files.save_master

        def hold(data_dir, record, image):
            assert (
                draw_files.MasterRecord.from_wire(json.loads(json.dumps(record.to_wire())))
                == record
            )
            entered.set()
            assert resume.wait(5)
            encode(data_dir, record, image)

        monkeypatch.setattr(draw_files, "save_master", hold)
        job = worker.runnable(MINE)[0]
        with ThreadPoolExecutor(max_workers=1) as thread:
            drawing = thread.submit(worker.run_job, job)
            try:
                assert entered.wait(5)
                with db.transaction(observer):
                    assert (
                        observer.execute(
                            "SELECT status FROM jobs WHERE id=?", (job.id,)
                        ).fetchone()[0]
                        == "running"
                    )
                    assert not observer.execute("SELECT id FROM images").fetchall()
                    assert not observer.execute("SELECT image_id FROM image_masks").fetchall()
                    assert not observer.execute("SELECT career_id FROM worker_pack_due").fetchall()
            finally:
                resume.set()
            result = drawing.result(timeout=5)
        row = observer.execute("SELECT * FROM images WHERE id=?", (result.image_id,)).fetchone()
        assert result.status == ("done" if verdict == "pass" else "failed")
        assert bool(row["is_current"]) == (verdict == "pass")
        assert (env.data / row["master_path"]).is_file()
        assert ("-rejected.png" in row["master_path"]) == (verdict != "pass")
        assert bool(observer.execute("SELECT career_id FROM worker_pack_due").fetchall()) == (
            verdict == "pass"
        )


def test_master_encoder_failure_preserves_prior_selection_and_releases_claim(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline import draw_files, manual

    worker, _, _ = env.worker()
    first = worker.run_job(worker.runnable(MINE)[0])
    uid = first.job.unique_id
    manual.new_face(env.conn, worker.career.id, uid, env.settings)
    job = next(j for j in worker.runnable(MINE) if j.unique_id == uid)

    def fail(data_dir, record, image):
        raise OSError("PNG encoder failed")

    monkeypatch.setattr(draw_files, "save_master", fail)
    with pytest.raises(OSError, match="PNG encoder failed"):
        worker.run_job(job)
    assert env.current(uid)["id"] == first.image_id
    assert [
        tuple(row)
        for row in env.conn.execute("SELECT version FROM images WHERE unique_id=?", (uid,))
    ] == [(first.version,)]
    assert (
        env.conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0] == "queued"
    )


def test_inline_snapshot_capacity_is_reserved_before_copy(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from kitshot.pipeline import draw_files

    third, release = Event(), Event()
    copied = []
    snapshot_rgb = draw_files._snapshot
    submit = draw_files.InlineDrawFiles.candidate
    save = draw_files.save_candidate

    def snapshot_image(image):
        copied.append(image.info["seed"])
        return snapshot_rgb(image)

    def admitting(self, path, image, aspect):
        if Path(path).name.startswith("a0c2-"):
            third.set()
        return submit(self, path, image, aspect)

    def held(data_dir, path, image, aspect):
        assert release.wait(5)
        return save(data_dir, path, image, aspect)

    monkeypatch.setattr(draw_files, "_snapshot", snapshot_image)
    monkeypatch.setattr(draw_files.InlineDrawFiles, "candidate", admitting)
    monkeypatch.setattr(draw_files, "save_candidate", held)
    worker, renderer, _ = env.worker()
    job = worker.runnable(MINE)[0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        drawing = pool.submit(worker.run_job, job)
        try:
            assert third.wait(5)
            assert len(copied) == 2 and renderer.renders == 3
            assert not drawing.done()
        finally:
            release.set()
        assert drawing.result(timeout=5).status == "done"


@pytest.mark.parametrize("fatal_offload", [False, True])
def test_interrupted_draw_waits_for_admitted_candidate_before_claim_can_retry(
    env: Env, monkeypatch: pytest.MonkeyPatch, fatal_offload: bool
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from kitshot.pipeline import draw_files

    interrupted, release, parked = Event(), Event(), Event()
    settings = replace(env.settings, render=replace(env.settings.render, tagger_keep_on_gpu=True))
    worker, renderer, _ = env.worker(settings=settings)

    def set_keep(keep):
        if not keep:
            parked.set()
            if fatal_offload:
                raise RuntimeError("CUDA error: an illegal memory access was encountered")

    render = renderer.render
    save = draw_files.save_candidate

    def render_or_interrupt(*args, **kwargs):
        if renderer.renders:
            interrupted.set()
            raise KeyboardInterrupt()
        return render(*args, **kwargs)

    def delayed_candidate(data_dir, path, image, aspect):
        assert release.wait(5)
        return save(data_dir, path, image, aspect)

    job = worker.runnable(MINE)[0]
    with monkeypatch.context() as patch:
        patch.setattr(worker.tagger, "set_keep_on_gpu", set_keep, raising=False)
        patch.setattr(renderer, "render", render_or_interrupt)
        patch.setattr(draw_files, "save_candidate", delayed_candidate)
        with ThreadPoolExecutor(max_workers=1) as thread:
            drawing = thread.submit(worker.run_job, job)
            try:
                assert interrupted.wait(5) and parked.wait(5)
                assert env.jobs()[job.unique_id] == "running" and not drawing.done()
            finally:
                release.set()
            with pytest.raises(RuntimeError if fatal_offload else KeyboardInterrupt) as caught:
                drawing.result(timeout=5)
            if fatal_offload:
                assert any("KeyboardInterrupt" in note for note in caught.value.__notes__)
    retry = next(j for j in worker.runnable(MINE) if j.id == job.id)
    assert list(env.data.rglob("a0c0-*.webp"))
    assert worker.run_job(retry).status == "done"
    assert renderer.calls[0] == renderer.calls[1]


def test_idle_tagger_offloads_on_drawing_thread_before_master_encoding_finishes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event, get_ident

    from kitshot.pipeline import draw_files

    parked = Event()
    drawing_thread = get_ident()

    class TrackingTagger(FakeTagger):
        def set_keep_on_gpu(self, keep):
            if not keep:
                assert get_ident() == drawing_thread
                parked.set()

    settings = replace(env.settings, render=replace(env.settings.render, tagger_keep_on_gpu=True))
    worker, _, _ = env.worker(tagger=TrackingTagger(), settings=settings)
    save = draw_files.save_master

    def delayed_master(data_dir, record, image):
        assert get_ident() != drawing_thread and parked.wait(5)
        return save(data_dir, record, image)

    monkeypatch.setattr(draw_files, "save_master", delayed_master)
    assert worker.run_job(worker.runnable(MINE)[0]).status == "done"


def test_lock_during_draw_keeps_finished_result_in_history(env, monkeypatch):
    worker, renderer, _ = env.worker()
    worker.run(MINE)
    uid = OLD_HAND
    old = env.current(uid)
    exported = Path(old["published_path"])
    before = exported.read_bytes()
    manual.new_face(env.conn, worker.career.id, uid, env.settings)
    render = renderer.render

    def keep_during_render(*args, **kwargs):
        assert env.jobs()[uid] == "running"
        manual.lock_portrait(env.conn, worker.career.id, uid, old["id"], env.settings)
        return render(*args, **kwargs)

    monkeypatch.setattr(renderer, "render", keep_during_render)
    result = worker.run(JobFilter(groups=frozenset(), manual_always=True), limit=1)
    (outcome,) = result.done
    assert outcome.held and not outcome.mask_queued and result.publish is None
    assert env.jobs()[uid] == "done" and dict(env.current(uid)) == dict(old)
    history = env.conn.execute("SELECT * FROM images WHERE id=?", (outcome.image_id,)).fetchone()
    assert (history["held"], history["is_current"], history["published_path"]) == (
        "locked",
        0,
        None,
    )
    assert history["traits_version"] != old["traits_version"]
    assert (
        env.conn.execute(
            "SELECT active_traits_version FROM players WHERE unique_id=?", (uid,)
        ).fetchone()[0]
        == old["traits_version"]
    )
    assert exported.read_bytes() == before
    assert env.conn.execute("SELECT 1 FROM worker_pack_due").fetchone() is None


@pytest.mark.parametrize(
    ("count", "passing_round", "highest", "tiebreak", "expected"),
    [
        (8, None, 3, None, 3),
        (3, None, None, 2, 0),
        (8, None, 10, None, 10),
        (3, 0, None, None, 0),
        (3, 1, None, 2, 5),
        (3, 1, 4, 2, 4),
        (0, None, None, None, None),
    ],
)
def test_rounds_keep_one_original_and_all_seeded_evidence(
    tmp_path, count, passing_round, highest, tiebreak, expected
):
    import weakref
    from concurrent.futures import Future

    from kitshot.core.traits import picture_seed
    from kitshot.pipeline.draw_candidates import draw_candidate_rounds
    from kitshot.pipeline.draw_files import CandidateFiles
    from kitshot.render import quality_checks as qc

    refs, round_starts, live, expected_rows = [], [], [], []
    expect = qc.Expectation(
        {"trait": frozenset({"feature"})}, tiebreak={"detail": frozenset({"badge"})}
    )

    def render(prompt, seed, ref, size):
        i = len(refs)
        if i % count == 0:
            round_starts.append(sum(r() is not None for r in refs))
        image = Image.new("RGB", (8, 8), (i, 9, 33))
        refs.append(weakref.ref(image))
        live.append(sum(r() is not None for r in refs))
        return image

    def tags_for(i):
        passed = i // count == passing_round
        ratings = {"general": 0.8} if passed else {"sensitive": 1.0, "general": 0.1}
        return qc.TagResult(
            ratings,
            {
                "solo": 1.0,
                "1girl": 1.0,
                "feature": float(i == highest),
                "badge": float(i % count == tiebreak),
            },
        )

    def tag(images):
        return [tags_for(image.getpixel((0, 0))[0]) for image in images]

    def write(path, image, aspect):
        i = image.getpixel((0, 0))[0]
        attempt, k = divmod(i, count)
        seed = 35 if i == 0 else picture_seed(123, 2, attempt, k)
        relative = f"a{attempt}c{k}-{seed}.webp"
        assert path == relative
        receipt = {"format": "fixture", "bytes": i}
        tags = tags_for(i)
        expected_rows.append(
            {
                "attempt": attempt,
                "index": k,
                "seed": seed,
                "path": relative,
                "encoding": receipt,
                **qc.check(tags, expect, 0.05).to_json(tags),
            }
        )
        future = Future()
        future.set_result(CandidateFiles(0.05, path, receipt))
        return future

    rows, selected, _ = draw_candidate_rounds(
        job=SimpleNamespace(drafts=None),
        sheet=SimpleNamespace(base_seed=123),
        version=2,
        group=SimpleNamespace(candidates=count),
        prompt=Prompt("fixture", ""),
        expect=expect,
        reference=None,
        first_seed=35,
        cand_dir=tmp_path,
        aspect="3:4",
        files=SimpleNamespace(candidate=write),
        remote_writers=False,
        max_attempts=3,
        require_running=lambda _: None,
        render_candidate=render,
        output_name=lambda p: p.name,
        get_tagger=lambda: tag,
        offload_tagger=lambda: None,
        log=lambda *_: None,
    )
    rounds = 3 if passing_round is None else passing_round + 1
    assert len(rows) == rounds * count
    assert [row.to_json() for row in rows] == expected_rows
    if expected is None:
        assert selected is None and not refs
        return
    assert round_starts == [0] + [1] * (rounds - 1)
    assert max(live) <= count + 1 and sum(r() is not None for r in refs) == 1
    assert selected.candidate is rows[expected]
    assert selected.image is refs[expected]()
    assert selected.image.tobytes() == bytes([expected, 9, 33]) * 64


def test_passing_master_mirrors_selected_original_after_failed_detail(env, monkeypatch):
    from fakes import FakeZImageRenderer

    from kitshot.pipeline import portrait_setup

    # All candidates have distinct asymmetric marks. Use the real flip and PNG writer.
    renderer = FakeZImageRenderer()
    render = renderer.render
    originals = {}

    def marked(prompt, seed, reference=None, *, size):
        image = render(prompt, seed, reference, size=size)
        image.putpixel((7, 9), (seed & 255, (seed >> 8) & 255, (seed >> 16) & 255))
        originals[seed] = image.copy()
        return image

    monkeypatch.setattr(renderer, "render", marked)
    monkeypatch.setattr(portrait_setup, "mirrored_picture", lambda *args, **kw: True)
    tagger = FakeTagger(["sensitive", "pass", "sensitive", "sensitive"])
    w, _, _ = env.worker(
        renderer=renderer, tagger=tagger, settings=_style(env.settings, "zimage_turbo", "woman")
    )
    row = env.current(w.run(MINE, limit=1).done[0].job.unique_id)
    trials = json.loads(row["check_result"])["candidates"]
    assert [c["passed"] for c in trials] == [False, True, False]
    assert row["seed"] == trials[1]["seed"]
    assert not json.loads(row["render"])["detail"]["used"]
    im = originals[trials[1]["seed"]]
    assert im.size == (56, 72)
    expected = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).crop((1, 0, 55, 72))
    assert expected.tobytes() != im.crop((1, 0, 55, 72)).tobytes()
    with Image.open(env.data / row["master_path"]) as master:
        assert master.size == (54, 72) and master.convert("RGB").tobytes() == expected.tobytes()


@pytest.mark.parametrize("stage", ["load", "prepare", "render", "detail", "qc"])
@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("initial_mode", ["normal", "reduced"])
def test_zimage_reduced_retry_keeps_claim_and_is_bounded(
    env, monkeypatch, stage, repeat, initial_mode
):
    from fakes import FakeZImageRenderer

    settings = _style(env.settings, "zimage_turbo")
    worker, renderer, tagger = env.worker(
        FakeZImageRenderer(), settings=settings, execution_mode_for=lambda *_: initial_mode
    )
    retries = Mock(return_value=True)
    monkeypatch.setattr(worker, "_reduced_retry", retries)
    modes = Mock()
    monkeypatch.setattr(renderer, "set_execution_mode", modes, raising=False)
    if stage == "load":
        owner, attr = worker, "_renderer_factory"
    elif stage == "qc":
        owner, attr = type(tagger), "__call__"
    else:
        owner, attr = renderer, stage
    real = getattr(owner, attr)
    attempted = []

    def fail(*args, **kwargs):
        attempted.append((args, kwargs))
        if len(attempted) == 1 or repeat:
            raise RuntimeError("CUDA out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, attr, fail)
    job = worker.runnable(EVERY)[0]
    if repeat:
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            worker.run_job(job, publish=False)
        assert env.jobs()[job.unique_id] == "queued"
        assert len(attempted) == 2
    else:
        assert worker.run_job(job, publish=False).status == "done"
        assert env.jobs()[job.unique_id] == "done"
    assert env.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == (0 if repeat else 1)
    retries.assert_called_once()
    assert [call.args[0] for call in modes.call_args_list] == (
        ["reduced"]
        if stage == "load" and not repeat
        else []
        if stage == "load"
        else [initial_mode, "reduced"]
    )
    if stage in ("prepare", "render", "detail"):
        assert attempted[0][0][:2] == attempted[1][0][:2]


@pytest.mark.parametrize("master_handoff", [False, True])
def test_zimage_never_retries_fatal_or_master_handoff_failure(env, monkeypatch, master_handoff):
    from fakes import FakeZImageRenderer

    from kitshot.pipeline.draw_files import InlineDrawFiles

    worker, renderer, _ = env.worker(
        FakeZImageRenderer(), settings=_style(env.settings, "zimage_turbo")
    )
    retry = Mock(return_value=True)
    monkeypatch.setattr(worker, "_reduced_retry", retry)
    fault = RuntimeError(
        "CUDA out of memory" if master_handoff else "CUDA error: illegal memory access"
    )
    failing = Mock(side_effect=fault)
    if master_handoff:
        monkeypatch.setattr(InlineDrawFiles, "master", failing)
    else:
        monkeypatch.setattr(renderer, "prepare", failing)
    job = worker.runnable(EVERY)[0]
    with pytest.raises(RuntimeError) as caught:
        worker.run_job(job, publish=False)
    assert caught.value is fault
    failing.assert_called_once()
    retry.assert_not_called()
    assert env.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0


def test_zimage_tagger_offload_and_reduced_retry_share_bounded_attempts(env, tmp_path, monkeypatch):
    from fakes import FakeZImageRenderer

    settings = _style(env.settings, "zimage_turbo")
    settings = replace(settings, render=replace(settings.render, tagger_keep_on_gpu=True))
    worker, renderer, _ = env.worker(FakeZImageRenderer(), settings=settings)
    backend = TaggerBackend(monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "_tagger_factory", backend.load)
    retry = Mock(return_value=True)
    monkeypatch.setattr(worker, "_reduced_retry", retry)
    modes = Mock()
    monkeypatch.setattr(renderer, "set_execution_mode", modes, raising=False)
    first, second, *_ = worker.runnable(EVERY)
    assert worker.run_job(first, offload_when_idle=False, publish=False).status == "done"
    assert backend.device == "cuda"
    attempts = []

    def fail(prompt, seed, reference=None, *, size):
        attempts.append((backend.device, modes.call_args.args[0], prompt, seed))
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(renderer, "render", fail)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        worker.run_job(second, publish=False)
    assert [(device, mode) for device, mode, *_ in attempts] == [
        ("cuda", "normal"),
        ("cpu", "normal"),
        ("cpu", "reduced"),
    ]
    assert all(attempt[2:] == attempts[0][2:] for attempt in attempts)
    retry.assert_called_once()
    assert env.jobs()[second.unique_id] == "queued"
    assert env.conn.execute("SELECT count(*) FROM images").fetchone()[0] == 1


@pytest.mark.parametrize("fail", [False, True])
def test_ordered_reconciliation_after_stale_recovery(env, monkeypatch, fail):
    from kitshot.core.records import HUMAN_MANAGER_JOB
    from kitshot.datasource.photos import PhotoScan
    from kitshot.persistence import jobs, photo_index, publication
    from kitshot.pipeline import reclassification

    conn = env.conn
    run_sync(conn, snapshot(world(), career="two"), env.settings, save_file="other.fm")
    careers = [row[0] for row in conn.execute("SELECT id FROM careers ORDER BY id")]
    assert len(careers) == 2
    conn.execute(
        "UPDATE players SET is_staff=1, staff_job=? WHERE unique_id=?",
        (HUMAN_MANAGER_JOB, OLD_HAND),
    )
    conn.execute("DELETE FROM jobs WHERE unique_id=?", (OLD_HAND,))
    conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (KEEPER,))
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (STAR,))
    conn.execute("UPDATE players SET pin='b' WHERE unique_id=?", (LEAGUE_B,))
    with db.transaction(conn):
        photo_index.store(
            conn, PhotoScan({"facepack_incomplete": True}, None, "synthetic scan failure")
        )
        publication.mark_pending(conn)
        for cid in careers:
            publication.mark_worker_due(conn, cid)

    current = replace(
        env.settings,
        staff=replace(env.settings.staff, include_human_manager=True),
        facepacks=replace(env.settings.facepacks, ignore_at_my_club=True),
    )
    calls = []
    baseline = []

    def read_settings():
        assert conn.in_transaction
        assert all(
            row[0] == "queued"
            for row in conn.execute("SELECT status FROM jobs WHERE unique_id=?", (STAR,))
        )
        calls.append("settings")
        baseline.extend(conn.iterdump())
        return current

    manager = reclassification.reconcile_human_managers
    packs = reclassification.reconcile_facepacks

    def reconcile_managers(connection, settings):
        assert connection is conn and connection.in_transaction and settings is current
        calls.append("manager")
        manager(connection, settings)

    def reconcile_packs(connection, settings):
        assert connection is conn and connection.in_transaction and settings is current
        calls.append("packs")
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE unique_id=? AND status='queued'", (OLD_HAND,)
            ).fetchone()[0]
            == 2
        )
        packs(connection, settings)
        if fail:
            raise RuntimeError("injected reconciliation failure")

    monkeypatch.setattr(reclassification, "reconcile_human_managers", reconcile_managers)
    monkeypatch.setattr(reclassification, "reconcile_facepacks", reconcile_packs)
    worker, _, _ = env.worker(
        settings=replace(
            env.settings, staff=replace(env.settings.staff, include_human_manager=False)
        ),
        read_settings=read_settings,
    )
    with worker_lock(env.data):
        if fail:
            with pytest.raises(RuntimeError, match="injected reconciliation failure"):
                worker.requeue_stale()
        else:
            assert worker.requeue_stale() == 2
    assert calls == ["settings", "manager", "packs"]
    assert not conn.in_transaction
    assert publication.pending(conn)
    if fail:
        assert list(conn.iterdump()) == baseline
    for cid in careers:
        assert publication.worker_generation(conn, cid) == 1
        rows = {
            row["unique_id"]: (row["group_name"], row["tracked"], row["pin"])
            for row in conn.execute("SELECT * FROM players WHERE career_id=?", (cid,))
        }
        if fail:
            assert rows[KEEPER] == ("a", 1, "never")
            assert rows[STAR] == ("a", 1, None)
        else:
            assert rows[OLD_HAND] == ("a", 1, None)
            assert rows[KEEPER] == (None, 0, "never")
            assert rows[STAR] == (None, 0, None)
            assert json.loads(
                conn.execute(
                    "SELECT why FROM players WHERE career_id=? AND unique_id=?", (cid, STAR)
                ).fetchone()[0]
            ) == [{"code": "facepack_unknown"}]
        queued = jobs.queued_jobs(conn, cid, JobFilter())
        if fail:
            assert {job.unique_id for job in queued} == {KEEPER, STAR, LEAGUE_B}
        else:
            assert [(job.unique_id, job.kind, job.group) for job in queued] == [
                (OLD_HAND, "initial", "a"),
                (LEAGUE_B, "initial", "b"),
            ]
            assert dict(
                conn.execute("SELECT unique_id,status FROM jobs WHERE career_id=?", (cid,))
            ) == {OLD_HAND: "queued", KEEPER: "cancelled", STAR: "cancelled", LEAGUE_B: "queued"}
            assert rows[LEAGUE_B] == ("b", 0, "b")
    # The caller's transaction has ended even after an injected failure.
    with db.transaction(conn):
        assert conn.in_transaction


@pytest.mark.parametrize(
    "ready,detail_passes,missing_on_load",
    [
        (False, True, False),
        (True, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_classic_gunzo_worker_framing_gate(env, monkeypatch, ready, detail_passes, missing_on_load):
    from fakes import FakeZImageRenderer
    from PIL import ImageDraw

    from kitshot.pipeline import portrait_setup, worker
    from kitshot.pipeline.masking import MaskProcessor

    settings = _style(env.settings, "zimage_turbo", "woman")
    settings = replace(settings, picture=replace(settings.picture, background="gunzo"))
    renderer = FakeZImageRenderer()
    w, _, _ = env.worker(renderer=renderer, settings=settings)
    # Stub readiness and the master mask processor so no installed assets are accessed.
    w.cutouts = MaskProcessor(
        available=lambda _: ready, factory=lambda _: lambda im: Image.new("L", im.size, 255)
    )
    monkeypatch.setattr(portrait_setup, "mirrored_picture", lambda *args, **kwargs: True)
    warnings = []
    w.log = lambda message, *args: warnings.append(message)
    calls = []

    def matte(image):
        calls.append(image.size)
        mask = Image.new("L", (512, 512))
        draw = ImageDraw.Draw(mask)
        width = 300 if len(calls) == 1 or (len(calls) == 4 and not detail_passes) else 172
        draw.rectangle((160, 120, 160 + width - 1, 290), fill=255)
        draw.rectangle((40, 300, 470, 511), fill=255)
        return mask

    factory = Mock(return_value=matte, side_effect=FileNotFoundError if missing_on_load else None)
    monkeypatch.setattr(worker, "create_coarse_masker", factory)
    summary = w.run(MINE, limit=1, publish=False)
    assert len(summary.done) == 1
    row = env.current(summary.done[0].job.unique_id)
    record = json.loads(row["render"])
    assert record["card_style"] == "classic"
    match = ready and not missing_on_load
    assert record["prompt_mode"] == ("match" if match else "studio")
    assert ("candid match-action" in row["prompt"]) is match
    assert record["detail"]["used"] is detail_passes
    if match:
        factory.assert_called_once()
        assert len(calls) == 4
        check = json.loads(row["check_result"])
        assert check["result"]["head_top"] == 0.234
        assert all(candidate["head_top"] == 0.234 for candidate in check["candidates"])
        assert [candidate["passed"] for candidate in check["candidates"]] == [False, True, True]
        assert check["chosen"]["index"] != 0
        assert ("head width outside match range" in str(record["detail"]["check"]["failures"])) is (
            not detail_passes
        )
        assert record["crop_box"] is not None
        with Image.open(env.data / row["master_path"]) as master:
            x0, y0, x1, y1 = record["crop_box"]
            assert 0 <= x0 < x1 <= master.width
            assert 0 <= y0 < y1 <= master.height
            assert x1 - x0 == y1 - y0
            original_crop = (
                record["detail"]["crop_box"]
                if detail_passes
                else check["candidates"][check["chosen"]["index"]]["crop_box"]
            )
            # The fake detail render is 84x108, cropped to 81x108, so flipping
            # before the aspect crop shifts the reflected coordinates by one pixel.
            odd_margin = int(detail_passes)
            assert [x0, y0, x1, y1] == [
                master.width - original_crop[2] + odd_margin,
                original_crop[1],
                master.width - original_crop[0] + odd_margin,
                original_crop[3],
            ]
    else:
        assert factory.call_count == int(missing_on_load)
        assert any("BiRefNet unavailable" in message for message in warnings)
        assert record["crop_box"] is None


def test_classic_white_studio_uses_coarse_headroom_and_crop(env, monkeypatch):
    from fakes import FakeZImageRenderer
    from PIL import ImageDraw

    from kitshot.pipeline import worker
    from kitshot.pipeline.masking import MaskProcessor

    coach = NEWGEN + 100
    settings = _style(env.settings, "zimage_turbo", "woman")
    settings = replace(settings, picture=replace(settings.picture, background="gunzo"))
    run_sync(
        env.conn,
        snapshot(world(), staff=[staff_member(coach, female=True)]),
        settings,
        save_file="career.fm",
    )
    w, _, _ = env.worker(renderer=FakeZImageRenderer(), settings=settings)
    w.cutouts = MaskProcessor(
        available=lambda _: True, factory=lambda _: lambda im: Image.new("L", im.size, 255)
    )
    mask = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((106, 48, 405, 300), fill=255)
    draw.rectangle((40, 310, 470, 511), fill=255)
    matte = Mock(return_value=mask)
    monkeypatch.setattr(worker, "create_coarse_masker", lambda: matte)
    job = next(job for job in w.runnable(MINE) if job.unique_id == coach)
    assert w.run_job(job, publish=False).status == "done"
    row = env.current(coach)
    render = json.loads(row["render"])
    assert render["prompt_mode"] == "white_studio" and render["card_style"] == "classic"
    assert "pure-white studio backdrop" in row["prompt"]
    assert render["detail"]["used"] and render["crop_box"] is not None
    assert json.loads(row["check_result"])["result"]["head_top"] == 0.094
    assert matte.call_count == 4
