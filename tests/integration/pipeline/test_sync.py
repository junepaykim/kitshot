from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from factories import (
    ABROAD,
    CONTINENTAL,
    CONTINENTAL_COMP,
    CREATED_FROM,
    DEFAULT_CLUBS,
    MANUAL,
    MY_CLUB,
    MY_LEAGUE_COMP,
    NEWGEN,
    PLAIN_PERSONALITY,
    RIVAL,
    RIVAL_2,
    WOMENS,
    club,
    manual_cutoffs,
    media_person,
    player,
    snapshot,
    staff_member,
)
from support.portrait_io import portrait_io

from kitshot.core.domain import ACTIVE_JOB_STATUSES
from kitshot.core.planner import TIER_B, TIER_C
from kitshot.core.records import (
    Appointment,
    Gender,
    MatchConference,
    OutletRecord,
    PlayerRecord,
    Snapshot,
)
from kitshot.core.traits import personality_from_json
from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import db
from kitshot.persistence.db import connect
from kitshot.persistence.settings import Settings, load_settings, set_override, set_overrides
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.reclassification import ChangeReport, reclassify, reclassify_with_report
from kitshot.pipeline.sync import Career, SyncReport, record_failed_sync, run_sync, sync_of_save
from kitshot.pipeline.sync_ingest import IngestPlan, IngestStats
from kitshot.pipeline.sync_operation import describe_sync, sync_numbers
from kitshot.web.queries import review as review_reads


@pytest.fixture
def settings(settings: Settings) -> Settings:
    """Manual numbers: these tests are about the sync and the queue, not league shares
    (those are `test_league_shares.py`'s)."""
    return manual_cutoffs(settings)  # type: ignore[return-value]


@pytest.fixture
def conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    set_overrides(conn, MANUAL)
    return conn


# A small world: pre-existing players have low IDs, newgens start at NEWGEN.
MINE_OLD = 1001  # pre-existing, at my club
MINE_NEW = NEWGEN + 1  # newgen at my club
STAR_ELSEWHERE = 1002  # pre-existing star abroad: picked only if known to have no photo
RIVAL_NEWGEN = NEWGEN + 2  # my league, PA 152 -> B
RIVAL_C = NEWGEN + 3  # my league, CA 120 -> C
ABROAD_A = NEWGEN + 4  # abroad, CA 160 -> A
ABROAD_LOW = NEWGEN + 5  # abroad, nothing
WOMAN = NEWGEN + 6  # women's club, PA 190 -> ignored
CONT_NEWGEN = NEWGEN + 7  # continental club, CA 131 -> B when the competition is listed


def world() -> list[PlayerRecord]:
    return [
        player(MINE_OLD, ca=120, pa=125, age=29, join=date(2023, 7, 1)),
        player(MINE_NEW, ca=60, pa=110, age=16, join=date(2026, 2, 1)),
        player(STAR_ELSEWHERE, ca=190, pa=195, club_id=ABROAD),
        player(RIVAL_NEWGEN, ca=90, pa=152, club_id=RIVAL),
        player(RIVAL_C, ca=120, pa=125, club_id=RIVAL),
        player(ABROAD_A, ca=160, pa=170, club_id=ABROAD),
        player(ABROAD_LOW, ca=60, pa=90, club_id=ABROAD),
        player(WOMAN, ca=100, pa=190, club_id=WOMENS),
        player(CONT_NEWGEN, ca=131, pa=135, club_id=CONTINENTAL),
    ]


def sync(conn: sqlite3.Connection, snap: Snapshot, settings: Settings, **kw: object) -> SyncReport:
    return run_sync(conn, snap, settings, save_file=snap.meta.file_name, **kw)  # type: ignore[arg-type]


def groups(conn: sqlite3.Connection) -> dict[int, str | None]:
    return {
        r["unique_id"]: r["group_name"]
        for r in conn.execute("SELECT unique_id, group_name FROM players WHERE group_name NOTNULL")
    }


def queued(conn: sqlite3.Connection) -> dict[int, tuple[str, str]]:
    rows = conn.execute("SELECT unique_id, kind, group_name FROM jobs WHERE status = 'queued'")
    return {r["unique_id"]: (r["kind"], r["group_name"]) for r in rows}


def player_row(conn: sqlite3.Connection, uid: int) -> sqlite3.Row:
    return conn.execute("SELECT * FROM players WHERE unique_id = ?", (uid,)).fetchone()


def add_image(
    conn: sqlite3.Connection, uid: int, group: str, club_id: int | None, band: str
) -> None:
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, club_id, age_band,"
        " model, prompt, negative_prompt, seed, is_current, created_at)"
        " VALUES (1, ?, 1, 'initial', ?, ?, ?, 'm', 'p', 'n', 1, 1, 'now')",
        (uid, group, club_id, band),
    )
    conn.execute("UPDATE jobs SET status = 'done' WHERE unique_id = ?", (uid,))


# --- first sync --------------------------------------------------------------------------------


def test_academy_membership_survives_managed_club_changes(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    uid = NEWGEN + 80
    origin = player(uid, club_id=RIVAL, home_grown=(MY_CLUB,))
    sync(conn, snapshot([origin]), settings)
    assert player_row(conn, uid)["academy"] == 1
    # Even if home-grown facts disappear, established academy tracking is permanent.
    moved = replace(origin, home_grown_club_ids=())
    sync(conn, replace(snapshot([moved]), managed_club_id=ABROAD), settings)
    row = player_row(conn, uid)
    assert (row["academy"], row["tracked"], row["group_name"]) == (1, 1, "b")
    reclassify(conn, 1, settings)
    assert player_row(conn, uid)["tracked"] == 1


def test_manual_jobs_refresh_current_targets_and_cancel_when_absent(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.core.age import age_wording
    from kitshot.pipeline import manual

    uid = 1001
    sync(conn, snapshot([player(uid, age=19)]), settings)
    manual.generate(conn, 1, [uid], settings, "c", now=123)
    before = conn.execute("SELECT * FROM jobs WHERE status = 'queued'").fetchone()
    changed = player(uid, age=34, club_id=RIVAL)
    sync(conn, snapshot([changed]), settings)
    after = conn.execute("SELECT * FROM jobs WHERE status = 'queued'").fetchone()
    for field in ("id", "kind", "group_name", "manual", "tier", "rank", "reason"):
        assert before[field] == after[field]
    assert after["target_club_id"] == RIVAL
    assert after["target_band"] == age_wording(34, "c", False, settings.age)
    # Existing, low-ability pre-existing player stays hand-picked after transfer.
    assert after["manual"] == 1
    sync(conn, snapshot([]), settings)
    assert (
        conn.execute("SELECT status FROM jobs WHERE id = ?", (after["id"],)).fetchone()[0]
        == "cancelled"
    )


def test_sync_cancels_automatic_and_manual_jobs_when_ages_disappear(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    people = [player(MINE_OLD), player(MINE_NEW)]
    sync(conn, snapshot(people), settings)
    assert manual.new_face(conn, 1, MINE_NEW, settings).queued == [MINE_NEW]
    assert queued(conn) == {MINE_OLD: ("initial", "a"), MINE_NEW: ("reroll", "a")}

    report = sync(conn, snapshot(replace(p, age=None) for p in people), settings)
    assert report.cancelled == 2 and not queued(conn)
    assert groups(conn) == {MINE_OLD: "a", MINE_NEW: "a"}
    jobs = conn.execute("SELECT unique_id, manual, status, error FROM jobs ORDER BY unique_id")
    assert [tuple(r) for r in jobs] == [
        (MINE_OLD, 0, "cancelled", "age unknown"),
        (MINE_NEW, 1, "cancelled", "age unknown"),
    ]
    assert review_reads.review_items(conn, 1) == [] and review_reads.review_count(conn, 1) == 0


def test_scope_replans_stored_rosters_and_keeps_manual_requests_and_images(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    settings = set_override(conn, "no_photo.enabled", True)  # off by default
    loan, youth, alumnus = NEWGEN + 100, NEWGEN + 101, NEWGEN + 102
    coach, manager = 1080, 1081
    people = snapshot(
        [
            *world(),
            player(loan, club_id=ABROAD, loan_parent=MY_CLUB),
            player(youth, team_slot=2),
            player(alumnus, club_id=RIVAL, home_grown=(MY_CLUB,)),
        ],
        staff=[staff_member(coach), staff_member(manager, club_id=RIVAL, job="manager")],
        media=media_world(),
    )
    sync(conn, people, settings, photos=photo_scan(set()))
    all_selected = set(groups(conn))
    assert {ABROAD_A, STAR_ELSEWHERE, HOME_REPORTER, alumnus, manager} <= all_selected
    add_image(conn, STAR_ELSEWHERE, "a", ABROAD, "W03")
    manual.new_picture(conn, 1, STAR_ELSEWHERE, settings)
    image = conn.execute("SELECT * FROM images WHERE unique_id = ?", (STAR_ELSEWHERE,)).fetchone()
    league = settings_history.save(conn, {"cutoffs.scope": "my_league"})
    club_ids = {MINE_OLD, MINE_NEW, loan, youth, coach, MY_PRESS}
    assert set(groups(conn)) == club_ids | {RIVAL_NEWGEN, RIVAL_C, alumnus, manager}
    assert set(queued(conn)) == set(groups(conn)) | {STAR_ELSEWHERE}
    assert league.report and league.report.cancelled > 0

    club = settings_history.save(conn, {"cutoffs.scope": "my_club"})
    assert set(queued(conn)) == club_ids | {STAR_ELSEWHERE}
    assert set(groups(conn)) == club_ids
    assert player_row(conn, alumnus)["tracked"] == 0
    assert queued(conn)[STAR_ELSEWHERE] == ("redraw", "a")
    assert player_row(conn, STAR_ELSEWHERE)["pin"] is None
    assert (
        conn.execute("SELECT * FROM images WHERE unique_id = ?", (STAR_ELSEWHERE,)).fetchone()
        == image
    )
    assert club.entries[0].keys == ["cutoffs.scope"]
    assert settings_history.undo(conn).settings.cutoffs.scope == "my_league"
    assert manager in queued(conn) and ABROAD_A not in queued(conn)
    assert settings_history.undo(conn).settings.cutoffs.scope == "all"
    assert set(groups(conn)) == all_selected
    settings_history.redo(conn)
    club = settings_history.redo(conn)

    assert manual.set_pin(conn, 1, [ABROAD_A], "c", club.settings).queued == [ABROAD_A]
    assert manual.generate(conn, 1, [ABROAD_LOW], club.settings, "b").queued == [ABROAD_LOW]
    sync(conn, people, club.settings)
    assert set(groups(conn)) == club_ids | {ABROAD_A, ABROAD_LOW}
    assert set(queued(conn)) == set(groups(conn)) | {STAR_ELSEWHERE}
    assert queued(conn)[ABROAD_A] == ("initial", "c")
    assert queued(conn)[ABROAD_LOW] == ("initial", "b")
    manual.set_pin(conn, 1, [ABROAD_A], None, club.settings)
    assert ABROAD_A not in queued(conn)


def test_scope_applies_to_a_named_inactive_career_queue(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    for name, mtime in (("one", 1000), ("two", 2000)):
        sync(
            conn, snapshot(world(), career=name, file_name=f"{name}.fm"), settings, save_mtime=mtime
        )
    assert conn.execute("SELECT COUNT(*) FROM careers").fetchone()[0] == 2
    job = "SELECT COUNT(*) FROM jobs WHERE unique_id = ? AND status = 'queued'"
    assert conn.execute(job, (ABROAD_A,)).fetchone()[0] == 2
    settings_history.save(conn, {"cutoffs.scope": "my_league"})
    assert conn.execute(job, (ABROAD_A,)).fetchone()[0] == 0
    assert conn.execute(job, (RIVAL_NEWGEN,)).fetchone()[0] == 2
    settings_history.undo(conn)
    assert conn.execute(job, (ABROAD_A,)).fetchone()[0] == 2


@pytest.mark.parametrize("interruption", ["restart", "release", "skip"])
def test_an_interrupted_out_of_scope_automatic_job_stays_out_of_the_queue(
    conn: sqlite3.Connection, settings: Settings, interruption: str
) -> None:
    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs

    sync(conn, snapshot(world()), settings)
    job = next(j for j in jobs.queued_jobs(conn, 1, JobFilter()) if j.unique_id == ABROAD_A)
    jobs.claim(conn, 1, job)
    settings_history.save(conn, {"cutoffs.scope": "my_club"})
    status = "SELECT status FROM jobs WHERE id = ?"
    assert conn.execute(status, (job.id,)).fetchone()[0] == "running"
    if interruption == "restart":
        assert jobs.requeue_stale(conn) == 0
    elif interruption == "release":
        jobs.release(conn, job.id, "interrupted")
    else:
        assert jobs.skip(conn, job.id)
    assert conn.execute(status, (job.id,)).fetchone()[0] == "cancelled"
    settings_history.undo(conn)
    assert ABROAD_A in queued(conn)


@pytest.mark.parametrize("interruption", ["release", "skip", "restart"])
@pytest.mark.parametrize("manual_job", [False, True], ids=["automatic", "manual"])
def test_interrupted_job_observes_a_portrait_lock(
    conn: sqlite3.Connection, settings: Settings, interruption: str, manual_job: bool
) -> None:
    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs, portrait_locks

    sync(conn, snapshot([player(MINE_OLD)]), settings)
    add_image(conn, MINE_OLD, "c", MY_CLUB, "W08")
    reclassify(conn, 1, settings)
    if manual_job:
        manual.new_face(conn, 1, MINE_OLD, settings)
    (selected,) = jobs.queued_jobs(conn, 1, JobFilter())
    job = jobs.claim(conn, 1, selected)
    assert job.manual == manual_job
    image_id = conn.execute("SELECT id FROM images WHERE unique_id = ?", (MINE_OLD,)).fetchone()[0]
    with db.transaction(conn):
        portrait_locks.set_lock(conn, 1, MINE_OLD, image_id)

    expected_status = "queued" if manual_job else "cancelled"
    if interruption == "release":
        jobs.release(conn, job.id, "interrupted", revision=job.revision)
    elif interruption == "skip":
        assert jobs.skip(conn, job.id, revision=job.revision) == expected_status
    else:
        assert jobs.requeue_stale(conn) == int(manual_job)
    row = conn.execute("SELECT status, error FROM jobs WHERE id = ?", (job.id,)).fetchone()
    assert row["status"] == expected_status
    if manual_job:
        assert row["error"] == ("interrupted" if interruption == "release" else None)
    else:
        assert row["error"] == "portrait locked"


def test_manual_job_is_cancelled_on_transfer_out_of_mens_football(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.pipeline import manual

    sync(conn, snapshot([player(1001)]), settings)
    manual.new_face(conn, 1, 1001, settings)
    sync(conn, snapshot([player(1001, club_id=WOMENS)]), settings)
    assert not queued(conn)


def test_first_sync_classifies_and_queues(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world()), settings)

    assert report.career.is_new
    assert report.career.newgen_min_id == CREATED_FROM
    assert report.career.newgen_id_source == "detected"
    assert groups(conn) == {
        MINE_OLD: "a",
        MINE_NEW: "a",
        RIVAL_NEWGEN: "b",
        RIVAL_C: "c",
        ABROAD_A: "a",
    }
    assert queued(conn) == {
        MINE_OLD: ("initial", "a"),
        MINE_NEW: ("initial", "a"),
        RIVAL_NEWGEN: ("initial", "b"),
        RIVAL_C: ("initial", "c"),
        ABROAD_A: ("initial", "a"),
    }
    c = report.counts
    assert (c["a"], c["a_my_club"], c["b"], c["c"], c["tracked"]) == (3, 2, 1, 1, 3)
    assert report.my_league_clubs == 3


def test_active_job_statuses_match_the_jobs_one_active_query() -> None:
    assert ACTIVE_JOB_STATUSES == ("queued", "running")


def test_queue_order_follows_the_spec(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world()), settings)
    # My club newest first, then the rest of A, then B, then C.
    assert [e.unique_id for e in report.queue] == [
        MINE_NEW,
        MINE_OLD,
        ABROAD_A,
        RIVAL_NEWGEN,
        RIVAL_C,
    ]


def test_second_identical_sync_changes_nothing(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    jobs_before = conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()
    report = sync(conn, snapshot(world()), settings)
    assert not report.career.is_new
    assert not report.enqueued and report.updated == 0 and report.cancelled == 0
    assert [tuple(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id")] == [
        tuple(r) for r in jobs_before
    ]
    assert conn.execute("SELECT COUNT(*) FROM careers").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM sync_runs").fetchone()[0] == 2


def test_repeat_sync_reduces_write_lock_time_and_wal_growth(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline import sync as sync_module

    clubs = {**DEFAULT_CLUBS, **{i: club(i) for i in range(1000, 3500)}}
    snap = snapshot(
        (
            player(
                NEWGEN + i if i % 5 == 0 else 10000 + i,
                club_id=1000 + i % 2500 if i % 100 else MY_CLUB,
                ca=70 + i % 85,
                pa=100 + i % 80,
                personality=PLAIN_PERSONALITY,
            )
            for i in range(5000)
        ),
        clubs=clubs,
    )
    path = tmp_path / "state.db"
    wal = tmp_path / "state.db-wal"
    writes: list[tuple[int, int, int]] = []
    prepare = sync_module.prepare_ingest

    def measured_prepare(
        conn: sqlite3.Connection,
        career: Career,
        snap: Snapshot,
        current: Settings,
        **kwargs: bool,
    ) -> IngestPlan:
        plan = prepare(conn, career, snap, current, **kwargs)
        stats = plan.stats
        writes.append((stats.players_upserted, stats.clubs_upserted, stats.players_marked_absent))
        return plan

    wal_bytes: list[int] = []
    monkeypatch.setattr(sync_module, "prepare_ingest", measured_prepare)
    with closing(connect(path)) as conn, closing(connect(path)):
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()  # Exclude schema setup.
        for _ in range(3):  # Initial ingest followed by two identical saves.
            sync(conn, snap, settings, checkpoint=False)
            wal_bytes.append(wal.stat().st_size)
            db.checkpoint_wal(conn)
            assert wal.stat().st_size == 0

    assert writes == [(len(snap.players), len(snap.clubs), 0), (0, 0, 0), (0, 0, 0)]
    initial_bytes, *repeat_bytes = wal_bytes
    assert 0 < max(repeat_bytes) < initial_bytes / 10, wal_bytes


def test_dry_run_stores_nothing(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world()), settings, dry_run=True, with_table=True)
    assert report.dry_run
    assert sum(report.enqueued.values()) == 5
    assert len(report.queue) == 5
    assert any(row["unique_id"] == MINE_OLD and row["group"] == "A" for row in report.table)
    for table in ("careers", "players", "clubs", "jobs", "sync_runs"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


@pytest.mark.parametrize("commits", [1, 2])
def test_repeat_sync_revalidates_roster_and_queue_after_a_concurrent_write(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, commits: int
) -> None:
    from kitshot.pipeline import reclassification

    snap = snapshot(world())
    path = tmp_path / "state.db"
    with closing(connect(path)) as conn, closing(connect(path, busy_timeout_ms=0)) as editor:
        sync(conn, snap, settings)
        preview = reclassification.sync_candidates
        attempts = 0

        def concurrent_edit(*args):
            nonlocal attempts
            result = preview(*args)
            attempts += 1
            if attempts <= commits:
                # Commit after the diff and queue preview on the sync connection.
                with db.transaction(editor):
                    editor.execute(
                        "UPDATE players SET ca = ?, pin = 'never' WHERE unique_id = ?",
                        (attempts, MINE_NEW),
                    )
                    editor.execute("DELETE FROM jobs WHERE unique_id = ?", (MINE_OLD,))
            return result

        monkeypatch.setattr(reclassification, "sync_candidates", concurrent_edit)
        report = sync(conn, snap, settings)
        assert attempts == 2
        assert report.cancelled == 1 and sum(report.enqueued.values()) == 1
        assert player_row(conn, MINE_NEW)["ca"] == 60
        assert player_row(conn, MINE_NEW)["pin"] == "never"
        assert MINE_NEW not in queued(conn) and MINE_OLD in queued(conn)
        assert conn.execute("SELECT COUNT(*) FROM sync_runs").fetchone()[0] == 2


def test_sync_reads_classification_settings_while_holding_the_write_lock(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with closing(connect(path)) as conn, closing(connect(path, busy_timeout_ms=0)) as editor:
        before_parse = load_settings(conn)
        set_overrides(editor, {**MANUAL, "cutoffs.manual.c_ca": 126})

        def read_settings() -> Settings:
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                editor.execute("BEGIN IMMEDIATE")
            return load_settings(conn)

        report = sync(conn, snapshot(world()), before_parse, read_settings=read_settings)
        assert report.counts["c"] == 0
        assert RIVAL_C not in queued(conn)


def test_repeat_replans_unchanged_people_when_another_player_moves_the_league_cut(
    conn: sqlite3.Connection,
) -> None:
    settings = set_override(conn, "cutoffs.mode", "auto")
    players = [player(NEWGEN + i, ca=50 + i, pa=70 + i, club_id=RIVAL) for i in range(1, 10)]
    sync(conn, snapshot(players), settings)
    runner_up = players[-2].unique_id
    assert queued(conn)[runner_up] == ("initial", "b")

    players[-1] = replace(players[-1], ca=40, pa=50)
    sync(conn, snapshot(players), settings)
    assert queued(conn)[runner_up] == ("initial", "a")
    assert player_row(conn, runner_up)["last_seen_sync"] == 1


def test_repeat_reconciles_missing_jobs_in_full_roster_order(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    snap = snapshot(world())
    sync(conn, snap, settings)
    uids = (ABROAD_A, RIVAL_NEWGEN)  # group A precedes B, while the B player has a lower UID
    conn.execute("DELETE FROM jobs WHERE unique_id IN (?, ?)", uids)
    report = sync(conn, snap, settings)
    assert sum(report.enqueued.values()) == 2
    rows = conn.execute("SELECT unique_id FROM jobs WHERE unique_id IN (?, ?) ORDER BY id", uids)
    assert tuple(r[0] for r in rows) == uids


def test_repeat_replans_on_photo_coverage_change_without_replacing_ids(
    conn: sqlite3.Connection,
) -> None:
    settings = set_override(conn, "no_photo.enabled", True)
    snap = snapshot([player(STAR_ELSEWHERE, club_id=ABROAD, ca=190)])
    complete = {"configs": []}
    sync(conn, snap, settings, photos=PhotoScan(complete, PhotoIndex(frozenset(), frozenset())))
    assert STAR_ELSEWHERE in queued(conn)

    partial = {**complete, "facepack_incomplete": True}
    sync(conn, snap, settings, photos=PhotoScan(partial, None, "scan failed", complete))
    assert STAR_ELSEWHERE not in queued(conn)
    sync(conn, snap, settings, photos=PhotoScan(complete, None, base_state=partial))
    assert STAR_ELSEWHERE in queued(conn)
    assert player_row(conn, STAR_ELSEWHERE)["last_seen_sync"] == 1


def test_player_table_has_the_phase_0_columns(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world()), settings, with_table=True)
    row = next(r for r in report.table if r["unique_id"] == RIVAL_NEWGEN)
    assert row["club"] == f"Club {RIVAL}"
    assert row["club_gender"] == "men"
    assert row["in_my_league"] is True
    assert row["in_continental"] is False
    assert row["is_newgen"] is True
    assert row["group"] == "B"
    assert "in my league" in row["reasons"]
    expected = {"unique_id", "name", "age", "height_cm", "ca", "pa", "club", "club_gender"}
    assert expected <= set(row)


def test_personality_is_stored_and_kept_up_to_date(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    people = [
        replace(p, personality=PLAIN_PERSONALITY) if p.unique_id == MINE_OLD else p for p in world()
    ]
    sync(conn, snapshot(people), settings)
    assert personality_from_json(player_row(conn, MINE_OLD)["personality"]) == PLAIN_PERSONALITY
    assert player_row(conn, MINE_NEW)["personality"] is None
    calmer = replace(PLAIN_PERSONALITY, temperament=20)
    people = [replace(p, personality=calmer) if p.unique_id == MINE_OLD else p for p in world()]
    sync(conn, snapshot(people), settings)
    assert personality_from_json(player_row(conn, MINE_OLD)["personality"]) == calmer


def test_each_persons_nation_is_stored_and_kept_when_not_read(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """Phase 15f: the nation's database ID picks a man's look; a sync that cannot read the
    nation table keeps what an earlier one read."""
    from factories import media_person, staff_member

    people = [replace(p, nation=765) if p.unique_id == MINE_OLD else p for p in world()]
    staff = [replace(staff_member(COACH), nation=1651)]
    media = [replace(media_person(HOME_REPORTER), nation=769)]
    sync(conn, snapshot(people, staff=staff, media=media), settings)
    assert [player_row(conn, u)["nation"] for u in (MINE_OLD, MINE_NEW, COACH, HOME_REPORTER)] == [
        765, None, 1651, 769,
    ]  # fmt: skip
    staff = [staff_member(COACH)]
    media = [media_person(HOME_REPORTER)]
    sync(conn, snapshot(world(), staff=staff, media=media), settings)
    assert [player_row(conn, u)["nation"] for u in (MINE_OLD, COACH, HOME_REPORTER)] == [
        765, 1651, 769,
    ]  # fmt: skip


@pytest.mark.parametrize(
    "missing",
    [
        "fm_appearance_players",
        "youth_coaches",
        "recovered_player_ids",
        "support_contacts",
        "agents",
    ],
)
def test_unchanged_save_missing_new_facts_is_synced_once(
    conn: sqlite3.Connection, settings: Settings, missing: str
) -> None:
    snap = snapshot(world())
    record_failed_sync(conn, "career.fm", "initial read failed", save_mtime=100)
    run_sync(conn, snap, settings, save_file="career.fm", save_mtime=100)
    conn.execute("UPDATE sync_runs SET counts = json_remove(counts, ?)", (f"$.{missing}",))
    assert sync_of_save(conn, "career.fm", 100) is None
    report = run_sync(conn, snap, settings, save_file="career.fm", save_mtime=100)
    assert report.counts[missing] == 0
    assert sync_of_save(conn, "career.fm", 100) is not None


@pytest.fixture
def legacy_2721_save(conn: sqlite3.Connection, settings: Settings) -> Snapshot:
    snap = snapshot(world())
    snap = replace(snap, meta=replace(snap.meta, build="27.2.1+2536568", known_build=False))
    unread_league = replace(snap, competitions_read=False, league_tables=(), fixture_counts={})
    legacy = sync(conn, unread_league, settings, save_mtime=100)
    assert legacy.counts["fm_appearance_players"] == legacy.counts["youth_coaches"] == 0
    conn.execute("UPDATE sync_runs SET counts = json_remove(counts, '$.save_reader_revision')")
    return snap


@pytest.mark.parametrize("staff_read", [True, False])
def test_2721_unchanged_save_is_synced_once_after_reader_upgrade(
    conn: sqlite3.Connection, settings: Settings, legacy_2721_save: Snapshot, staff_read: bool
) -> None:
    name = legacy_2721_save.meta.file_name
    assert sync_of_save(conn, name, 100) is None
    snap = replace(legacy_2721_save, staff_read=staff_read)
    sync(conn, snap, settings, save_mtime=100, dry_run=True)
    assert sync_of_save(conn, name, 100) is None
    report = sync(conn, snap, settings, save_mtime=100)
    assert report.counts["fm_appearance_players"] == report.counts["youth_coaches"] == 0
    assert ("recovered_staff_ids" in report.counts) == staff_read
    done = sync_of_save(conn, name, 100)
    assert done is not None and done["error"] is None
    assert done["id"] == conn.execute("SELECT MAX(id) FROM sync_runs").fetchone()[0]


@pytest.mark.parametrize("build", ["27.2.0+2531741", "27.2.1+2536569"])
def test_2721_reader_upgrade_does_not_replay_other_builds(
    conn: sqlite3.Connection, settings: Settings, build: str
) -> None:
    snap = snapshot(world())
    sync(conn, replace(snap, meta=replace(snap.meta, build=build)), settings, save_mtime=100)
    conn.execute("UPDATE sync_runs SET counts = json_remove(counts, '$.save_reader_revision')")
    assert sync_of_save(conn, snap.meta.file_name, 100) is not None


def test_2721_reader_upgrade_preserves_failed_sync_handling(
    conn: sqlite3.Connection, legacy_2721_save: Snapshot
) -> None:
    name = legacy_2721_save.meta.file_name
    build = legacy_2721_save.meta.build
    record_failed_sync(conn, name, "save still being written", build)
    assert sync_of_save(conn, name, 100) is None

    record_failed_sync(conn, name, "could not read save", build, save_mtime=100)
    done = sync_of_save(conn, name, 100)
    assert done is not None and done["error"] == "could not read save"


def test_2721_replay_restores_rival_manager_origins_like_a_fresh_import(
    conn: sqlite3.Connection, settings: Settings, legacy_2721_save: Snapshot
) -> None:
    low = replace(staff_member(4252, club_id=RIVAL, job="manager"), team_slot=0)
    high = replace(staff_member(NEWGEN + 151, club_id=RIVAL_2, job="head coach"), team_slot=0)
    snap = replace(legacy_2721_save, staff=(low, high))

    def origins(connection: sqlite3.Connection) -> list[tuple[int, int | None]]:
        return [
            (row["is_newgen"], row["first_club_id"])
            for manager in snap.staff
            if (row := player_row(connection, manager.unique_id)) is not None
        ]

    with closing(connect(":memory:")) as fresh:
        initial = sync(fresh, snap, settings, save_mtime=100)
        assert origins(fresh) == [(0, None), (1, None)]
        expected_jobs = queued(fresh)

    sync(conn, snap, settings, save_mtime=100, dry_run=True)
    assert origins(conn) == []
    assert sync_of_save(conn, snap.meta.file_name, 100) is None

    # An explicit retry after a read error can still use the prior successful import.
    record_failed_sync(conn, snap.meta.file_name, "could not read save", save_mtime=100)
    for mtime in (100.0005, 100):
        report = sync(conn, snap, settings, save_mtime=mtime)
        assert origins(conn) == [(0, None), (1, None)]
        assert report.counts["newgens"] == initial.counts["newgens"]
        assert queued(conn) == expected_jobs


@pytest.mark.parametrize("changed", ["build", "file", "mtime", "career", "current", "failed"])
def test_2721_rival_managers_need_matching_legacy_success(
    conn: sqlite3.Connection, settings: Settings, legacy_2721_save: Snapshot, changed: str
) -> None:
    snap = legacy_2721_save
    mtime = 100.0
    if changed == "build":
        snap = replace(snap, meta=replace(snap.meta, build="27.2.1+2536569"))
    elif changed == "file":
        snap = replace(snap, meta=replace(snap.meta, file_name="renamed.fm"))
    elif changed == "mtime":
        mtime = 101.0
    elif changed == "career":
        snap = snapshot(world(), career="other", file_name="other.fm")
        sync(conn, snap, settings, save_mtime=100)
        snap = replace(snap, meta=legacy_2721_save.meta)
    elif changed == "current":
        sync(conn, replace(snap, staff_read=False), settings, save_mtime=100)
    elif changed == "failed":
        conn.execute("UPDATE sync_runs SET save_mtime = 99")
        record_failed_sync(conn, snap.meta.file_name, "could not read save", save_mtime=100)

    rival = replace(staff_member(4252, club_id=RIVAL, job="manager"), team_slot=0)
    report = sync(conn, replace(snap, staff=(rival,)), settings, save_mtime=mtime)
    assert not report.career.is_new
    row = player_row(conn, rival.unique_id)
    assert (row["is_newgen"], row["first_club_id"]) == (1, RIVAL)


def test_2721_replay_leaves_known_newgens_own_staff_and_players_under_normal_rules(
    conn: sqlite3.Connection, settings: Settings, legacy_2721_save: Snapshot
) -> None:
    snap = legacy_2721_save
    known = staff_member(4253)
    unread_league = replace(
        snap, staff=(known,), competitions_read=False, league_tables=(), fixture_counts={}
    )
    sync(conn, unread_league, settings, save_mtime=101)
    assert player_row(conn, known.unique_id)["is_newgen"] == 1
    conn.execute(
        "UPDATE sync_runs SET counts = json_remove(counts, '$.save_reader_revision')"
        " WHERE save_mtime = 101"
    )

    opposing_manager = replace(known, club_id=RIVAL, job="manager", team_slot=0)
    own_manager = replace(staff_member(4254, job="manager"), team_slot=0)
    rival_youth_manager = replace(staff_member(4255, club_id=RIVAL_2, job="manager"), team_slot=1)
    intake = player(4256, age=15)
    snap = replace(
        snap,
        players=(*snap.players, intake),
        staff=(opposing_manager, own_manager, rival_youth_manager),
    )
    report = sync(conn, snap, settings, save_mtime=101)
    assert report.new_at_my_club == report.new_staff == 1
    assert player_row(conn, known.unique_id)["first_club_id"] == MY_CLUB
    for person in (known, own_manager, rival_youth_manager, intake):
        assert player_row(conn, person.unique_id)["is_newgen"] == 1
    assert player_row(conn, intake.unique_id)["academy"] == 1


def test_sync_refreshes_fm_colours_without_transferring_them_to_a_reused_id(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    def read_with(**facts: object) -> tuple[int | None, int | None]:
        people = [replace(p, **facts) if p.unique_id == MINE_OLD else p for p in world()]
        sync(conn, snapshot(people), settings)
        row = player_row(conn, MINE_OLD)
        return row["fm_skin_tone"], row["fm_hair_colour"]

    assert read_with(fm_skin_tone=0, fm_hair_colour=13) == (0, 13)
    assert read_with(fm_hair_colour=18) == (0, 18)
    assert read_with(fm_skin_tone=19) == (19, 18)
    assert read_with() == (19, 18)
    assert read_with(birth_date=date(2010, 9, 21)) == (None, None)


# --- careers -------------------------------------------------------------------------------------


def test_renamed_save_is_the_same_career(conn: sqlite3.Connection, settings: Settings) -> None:
    first = sync(conn, snapshot(world(), file_name="a.fm"), settings)
    second = sync(conn, snapshot(world(), file_name="renamed.fm"), settings)
    assert second.career.key == first.career.key
    assert not second.career.is_new


def test_another_career_gets_its_own_state(conn: sqlite3.Connection, settings: Settings) -> None:
    first = sync(conn, snapshot(world(), career="one"), settings)
    other = sync(conn, snapshot(world(), career="two"), settings)
    assert other.career.is_new and other.career.key != first.career.key
    assert other.enqueued == first.enqueued  # same players, separate queue
    n = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
    assert n == 10


def test_fallback_boundary_when_no_gap(conn: sqlite3.Connection, settings: Settings) -> None:
    snap = snapshot([player(MINE_OLD)])
    snap = replace(snap, players=tuple(p for p in snap.players if p.unique_id < CREATED_FROM))
    report = sync(conn, snap, settings)
    assert report.career.newgen_id_source == "fallback"
    assert report.career.newgen_min_id == settings.newgen.fallback_min_unique_id
    assert any("no clear gap" in w for w in report.warnings)


# --- newgens, academy and tracking ----------------------------------------------------------------


def test_player_appearing_mid_career_is_a_newgen(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    youth = player(4242, ca=50, pa=100, age=15)  # a low, reused ID at my club
    sync(conn, snapshot([*world(), youth]), settings)
    row = player_row(conn, 4242)
    assert row["is_newgen"] == 1
    assert row["first_club_id"] == MY_CLUB
    assert row["academy"] == 1
    assert row["group_name"] == "a" and row["tracked"] == 1


def _legacy_reader_sync(
    conn: sqlite3.Connection, settings: Settings, *extra: PlayerRecord
) -> SyncReport:
    report = sync(conn, snapshot([*world(), *extra]), settings)
    conn.execute(
        "UPDATE sync_runs SET counts = json_remove(counts, '$.recovered_player_ids',"
        " '$.recovered_staff_ids') WHERE career_id = ?",
        (report.career.id,),
    )
    return report


def test_reader_upgrade_recovers_existing_people_without_creating_newgens(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    first = _legacy_reader_sync(conn, settings)
    # Neither another career nor a dry run consumes this career's upgrade.
    sync(conn, snapshot(career="other"), settings)
    star = replace(player(4242, ca=190, pa=195, club_id=ABROAD), recovered_database_id=True)
    mine = replace(player(4243), recovered_database_id=True)
    coach = replace(staff_member(4244), recovered_database_id=True)
    recovered = snapshot([*world(), star, mine], staff=[coach])
    # The preceding person can change in a later save. Keep the classification.
    later = snapshot(
        [*world(), replace(star, recovered_database_id=False), player(4243)],
        staff=[staff_member(4244)],
    )
    sync(conn, recovered, settings, dry_run=True)
    for snap in (recovered, later):
        report = sync(conn, snap, settings)
        assert report.career.id == first.career.id
        assert report.new_at_my_club == report.new_staff == 0
        assert not any(report.club_changes.values())
        for uid in (4242, 4243, 4244):
            row = player_row(conn, uid)
            assert (row["is_newgen"], row["academy"], row["first_club_id"]) == (0, 0, None)
        assert 4242 not in groups(conn) and 4242 not in queued(conn)
        assert groups(conn)[4243] == "a"  # still at my club


@pytest.mark.parametrize("legacy", [True, False])
def test_recovered_header_after_upgrade_does_not_hide_a_youth_intake(
    conn: sqlite3.Connection, settings: Settings, legacy: bool
) -> None:
    if legacy:
        _legacy_reader_sync(conn, settings)
    sync(conn, snapshot(world()), settings)  # Zero recovered IDs still completes the upgrade.
    youth = replace(player(4250, age=15), recovered_database_id=True)
    report = sync(conn, snapshot([*world(), youth]), settings)
    row = player_row(conn, 4250)
    assert (row["is_newgen"], row["academy"], row["first_club_id"]) == (1, 1, MY_CLUB)
    assert report.new_at_my_club == 1


def test_reader_upgrade_waits_for_staff_without_repeating_player_recovery(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    _legacy_reader_sync(conn, settings)
    sync(conn, snapshot(world(), staff_read=False), settings)
    youth = replace(player(4250, age=15), recovered_database_id=True)
    coach = replace(staff_member(4251), recovered_database_id=True)
    report = sync(conn, snapshot([*world(), youth], staff=[coach]), settings)
    assert player_row(conn, 4250)["is_newgen"] == 1
    assert player_row(conn, 4251)["is_newgen"] == 0
    assert report.new_staff == 0


def test_recovered_header_preserves_an_established_newgen(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    youth = player(4242, age=15)
    _legacy_reader_sync(conn, settings, youth)
    sync(conn, snapshot([*world(), replace(youth, recovered_database_id=True)]), settings)
    row = player_row(conn, 4242)
    assert (row["is_newgen"], row["academy"], row["first_club_id"]) == (1, 1, MY_CLUB)


def test_first_sync_uses_home_grown_data_for_the_academy(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    grown = player(NEWGEN + 50, ca=50, pa=60, club_id=ABROAD, home_grown=(MY_CLUB,))
    signed = player(NEWGEN + 51, ca=50, pa=60, club_id=MY_CLUB)
    sync(conn, snapshot([grown, signed]), settings)
    assert player_row(conn, NEWGEN + 50)["academy"] == 1
    assert player_row(conn, NEWGEN + 50)["group_name"] == "b"
    # Seen at my club in the first sync, but that alone does not make them academy.
    assert player_row(conn, NEWGEN + 51)["academy"] == 0
    assert player_row(conn, NEWGEN + 51)["first_club_id"] is None


def test_academy_newgen_who_leaves_drops_to_b_and_is_redrawn_in_the_new_kit(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    youth = player(NEWGEN + 60, ca=50, pa=100, age=17)
    sync(conn, snapshot([*world(), youth]), settings)
    add_image(conn, NEWGEN + 60, "a", MY_CLUB, band="W02")

    sold = replace(youth, club_id=ABROAD)
    report = sync(conn, snapshot([*world(), sold]), settings)
    row = player_row(conn, NEWGEN + 60)
    assert (row["group_name"], row["tracked"], row["academy"]) == ("b", 1, 1)
    assert queued(conn)[NEWGEN + 60] == ("kit", "b")
    assert report.enqueued == {("kit", "b"): 1}


def test_untracked_player_changing_club_keeps_the_picture(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    add_image(conn, RIVAL_NEWGEN, "b", RIVAL, band="W04")
    moved = [replace(p, club_id=ABROAD) if p.unique_id == RIVAL_NEWGEN else p for p in world()]
    sync(conn, snapshot(moved), settings)
    assert RIVAL_NEWGEN not in queued(conn)
    # Abroad, PA 152 meets no rule, so the player drops out; the picture stays.
    assert player_row(conn, RIVAL_NEWGEN)["group_name"] is None
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1


def test_tracked_player_is_redrawn_on_age_band_change(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    add_image(conn, MINE_OLD, "a", MY_CLUB, band="W08")  # group A at my club, 29: W08
    older = [replace(p, age=34) if p.unique_id == MINE_OLD else p for p in world()]
    sync(conn, snapshot(older), settings)
    assert queued(conn)[MINE_OLD] == ("age", "a")


def test_pre_existing_player_who_leaves_my_club_keeps_the_picture(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    add_image(conn, MINE_OLD, "a", MY_CLUB, band="W08")
    sold = [replace(p, club_id=RIVAL) if p.unique_id == MINE_OLD else p for p in world()]
    sync(conn, snapshot(sold), settings)
    assert player_row(conn, MINE_OLD)["group_name"] is None
    assert MINE_OLD not in queued(conn)


def test_loaned_out_player_counts_as_at_my_club(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """Players I loaned out are Standard (user, 2026-11-21), tracked while I hold the contract,
    and reach Detailed by the cuts; the tier is a setting."""
    loanee = player(1500, club_id=ABROAD, loan_parent=MY_CLUB)
    star = player(1501, ca=160, club_id=ABROAD, loan_parent=MY_CLUB)
    sync(conn, snapshot([loanee, star]), settings)
    row = player_row(conn, 1500)
    assert (row["at_my_club"], row["group_name"], row["tracked"]) == (1, "b", 1)
    assert "loaned out by my club" in json.loads(row["reasons"])
    assert player_row(conn, 1501)["group_name"] == "a"
    s = set_override(conn, "cutoffs.my_club.loans", "a")
    reclassify(conn, 1, s)
    assert player_row(conn, 1500)["group_name"] == "a"


def test_loaned_out_setting_off(conn: sqlite3.Connection) -> None:
    set_override(conn, "eligibility.loaned_out_at_my_club", False)
    s = load_settings(conn)
    sync(conn, snapshot([player(1500, club_id=ABROAD, loan_parent=MY_CLUB)]), s)
    assert player_row(conn, 1500)["group_name"] is None


# --- free agents and men's football -------------------------------------------------------------


def test_free_agents_count_only_if_seen_at_a_mens_club(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    star = player(NEWGEN + 70, ca=170, club_id=ABROAD)
    unknown = player(NEWGEN + 71, ca=170, club_id=None)
    sync(conn, snapshot([star, unknown]), settings)
    assert player_row(conn, NEWGEN + 71)["in_scope"] == 0

    released = replace(star, club_id=None)
    sync(conn, snapshot([released, unknown]), settings)
    row = player_row(conn, NEWGEN + 70)
    assert (row["in_scope"], row["group_name"]) == (1, "a")
    assert player_row(conn, NEWGEN + 71)["group_name"] is None


def test_tracked_free_agent_waits_for_a_club(conn: sqlite3.Connection, settings: Settings) -> None:
    sync(conn, snapshot(world()), settings)
    add_image(conn, ABROAD_A, "a", ABROAD, band="W03")
    free = [replace(p, club_id=None) if p.unique_id == ABROAD_A else p for p in world()]
    sync(conn, snapshot(free), settings)
    assert ABROAD_A not in queued(conn)
    signed = [replace(p, club_id=RIVAL) if p.unique_id == ABROAD_A else p for p in world()]
    sync(conn, snapshot(signed), settings)
    assert queued(conn)[ABROAD_A] == ("kit", "a")


def test_womens_managed_club_gives_a_warning(conn: sqlite3.Connection, settings: Settings) -> None:
    clubs = DEFAULT_CLUBS | {MY_CLUB: club(MY_CLUB, Gender.WOMEN)}
    report = sync(conn, snapshot(world(), clubs=clubs), settings)
    assert any("not in the chosen football (men)" in w for w in report.warnings)
    assert MINE_OLD not in groups(conn)


def test_all_genders_when_football_is_all(conn: sqlite3.Connection) -> None:
    set_override(conn, "eligibility.football", "all")
    sync(conn, snapshot(world()), load_settings(conn))
    assert groups(conn)[WOMAN] == "a"  # PA 190 > 170


def test_only_womens_football_when_football_is_women(conn: sqlite3.Connection) -> None:
    set_override(conn, "eligibility.football", "women")
    clubs = DEFAULT_CLUBS | {MY_CLUB: club(MY_CLUB, Gender.WOMEN)}
    report = sync(conn, snapshot(world(), clubs=clubs), load_settings(conn))
    assert not any("chosen football" in w for w in report.warnings)
    in_scope = dict(conn.execute("SELECT unique_id, in_scope FROM players"))
    assert in_scope[WOMAN] == 1 and in_scope[MINE_OLD] == 1
    assert sum(in_scope.values()) < len(in_scope)  # the men's clubs' players are out


# --- continental competitions ---------------------------------------------------------------


def test_continental_competition_ids_from_settings(conn: sqlite3.Connection) -> None:
    """Listed IDs override the search, and count only where my club plays (Phase 16): its
    clubs' candidates are B by their share (30%: the one candidate here)."""
    europe = {CONTINENTAL_COMP: {CONTINENTAL: 6, MY_CLUB: 6}}
    sync(conn, snapshot(world()), load_settings(conn))  # my club does not play in it
    set_override(conn, "eligibility.continental_competition_ids", [CONTINENTAL_COMP])
    sync(conn, snapshot(world()), load_settings(conn))
    assert CONT_NEWGEN not in groups(conn)
    report = sync(conn, snapshot(world(), fixture_counts=europe), load_settings(conn))
    assert groups(conn)[CONT_NEWGEN] == "b"
    assert report.continental_clubs == 2
    assert "in a continental competition, CA 131 (top 30%: 131+)" in str(
        player_row(conn, CONT_NEWGEN)["reasons"]
    )


# --- threshold changes and departures ---------------------------------------------------------


def test_threshold_change_reclassifies_without_a_new_save(conn: sqlite3.Connection) -> None:
    report = sync(conn, snapshot(world()), load_settings(conn))
    cid = report.career.id

    # Raise the C bar: the queued C job is cancelled.
    s = set_override(conn, "cutoffs.manual.c_ca", 126)
    result = reclassify(conn, cid, s)
    assert [a.unique_id for a in result.plan.cancel] == [RIVAL_C]
    assert RIVAL_C not in queued(conn)

    # Lower the A bar: the queued B job becomes an A job.
    s = set_override(conn, "cutoffs.everywhere.a_pa", 150)
    result = reclassify(conn, cid, s)
    assert [a.unique_id for a in result.plan.update] == [RIVAL_NEWGEN]
    assert queued(conn)[RIVAL_NEWGEN] == ("initial", "a")


def test_reclassify_dry_run_previews_without_storing(conn: sqlite3.Connection) -> None:
    report = sync(conn, snapshot(world()), load_settings(conn))
    s = set_override(conn, "cutoffs.manual.c_ca", 126)
    preview = reclassify(conn, report.career.id, s, dry_run=True)
    assert [a.unique_id for a in preview.plan.cancel] == [RIVAL_C]
    assert RIVAL_C in queued(conn)


def test_threshold_change_never_deletes_pictures(conn: sqlite3.Connection) -> None:
    report = sync(conn, snapshot(world()), load_settings(conn))
    add_image(conn, RIVAL_C, "c", RIVAL, band="W04")
    s = set_override(conn, "cutoffs.manual.c_ca", 126)
    reclassify(conn, report.career.id, s)
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1


def test_promotion_to_a_after_a_picture_queues_an_upgrade(conn: sqlite3.Connection) -> None:
    report = sync(conn, snapshot(world()), load_settings(conn))
    add_image(conn, RIVAL_NEWGEN, "b", RIVAL, band="W04")
    s = set_override(conn, "cutoffs.everywhere.a_pa", 150)
    reclassify(conn, report.career.id, s)
    assert queued(conn)[RIVAL_NEWGEN] == ("upgrade", "a")


def test_player_gone_from_the_save_is_kept_but_unqueued(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    without = [p for p in world() if p.unique_id != ABROAD_A]
    sync(conn, snapshot(without), settings)
    row = player_row(conn, ABROAD_A)
    assert row["present"] == 0 and row["group_name"] is None
    assert ABROAD_A not in queued(conn)


def test_pin_never_cancels_and_pin_brings_a_player_in(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    report = sync(conn, snapshot(world()), settings)
    conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = ?", (MINE_OLD,))
    conn.execute("UPDATE players SET pin = 'b' WHERE unique_id = ?", (STAR_ELSEWHERE,))
    reclassify(conn, report.career.id, settings)
    assert MINE_OLD not in queued(conn)
    assert queued(conn)[STAR_ELSEWHERE] == ("initial", "b")
    # The pin survives the next sync.
    sync(conn, snapshot(world()), settings)
    assert player_row(conn, STAR_ELSEWHERE)["pin"] == "b"
    assert queued(conn)[STAR_ELSEWHERE] == ("initial", "b")


def test_manual_actions_refuse_an_unknown_age_but_allow_never_draw(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    people = [player(MINE_OLD, age=None), player(STAR_ELSEWHERE, club_id=ABROAD)]
    sync(conn, snapshot(people), settings)
    why = "age is unknown in the save"

    result = manual.generate(conn, 1, [MINE_OLD, STAR_ELSEWHERE], settings)
    assert result.skipped == [(MINE_OLD, why)]
    assert result.queued == [STAR_ELSEWHERE]
    assert manual.apply(conn, 1, MINE_OLD, settings).skipped == [(MINE_OLD, why)]
    assert manual.set_pin(conn, 1, [MINE_OLD], "a", settings).skipped == [(MINE_OLD, why)]
    for action in (manual.new_face, manual.new_picture, manual.retry):
        with pytest.raises(manual.ManualError, match=why) as refused:
            action(conn, 1, MINE_OLD, settings)
        assert refused.value.code == "age_unknown"
    for bulk_action in (manual.new_faces, manual.new_pictures, manual.retry_many):
        assert bulk_action(conn, 1, [MINE_OLD], settings).skipped == [(MINE_OLD, why)]
    assert player_row(conn, MINE_OLD)["pin"] is None
    assert manual.set_pin(conn, 1, [MINE_OLD], "never", settings).pinned == [MINE_OLD]
    assert player_row(conn, MINE_OLD)["pin"] == "never"
    assert not conn.execute("SELECT 1 FROM jobs WHERE unique_id = ?", (MINE_OLD,)).fetchone()


def test_failed_job_is_not_requeued(conn: sqlite3.Connection, settings: Settings) -> None:
    sync(conn, snapshot(world()), settings)
    conn.execute("UPDATE jobs SET status = 'failed' WHERE unique_id = ?", (ABROAD_A,))
    report = sync(conn, snapshot(world()), settings)
    assert not report.enqueued
    assert ABROAD_A not in queued(conn)


def test_club_since_is_kept_while_the_player_stays(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    youth = player(4243, join=None)
    sync(conn, snapshot([*world(), youth], game_date=date(2026, 6, 1)), settings)
    assert player_row(conn, 4243)["club_since"] == "2026-06-01"
    sync(conn, snapshot([*world(), youth], game_date=date(2026, 9, 1)), settings)
    assert player_row(conn, 4243)["club_since"] == "2026-06-01"


def test_arrival_date_after_the_in_game_date_is_clamped(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    signing = player(4244, join=date(2026, 9, 25))  # the save says September; it is March
    report = sync(conn, snapshot([*world(), signing]), settings)
    assert player_row(conn, 4244)["club_since"] == "2026-03-01"
    # Clamped to the in-game date, it is still the newest arrival (MINE_NEW joined 1 Feb).
    assert [e.unique_id for e in report.queue][:3] == [4244, MINE_NEW, MINE_OLD]


def test_record_failed_sync(conn: sqlite3.Connection) -> None:
    record_failed_sync(conn, "x.fm", "unsupported build", build="99.0.0")
    row = conn.execute("SELECT * FROM sync_runs").fetchone()
    assert (row["save_file"], row["error"], row["career_id"]) == ("x.fm", "unsupported build", None)
    assert (row["save_mtime"], row["unsupported"]) == (None, 0)
    # Without a save time the failure is not "dealt with": the watcher tries again.
    assert sync_of_save(conn, "x.fm", 100.0) is None

    record_failed_sync(
        conn,
        "x.fm",
        "FM27 build 27.9",
        "27.9",
        save_mtime=100.0,
        unsupported=True,
        trigger="poller",
    )
    done = sync_of_save(conn, "x.fm", 100.0)
    assert done is not None and done["unsupported"] == 1 and done["error"] == "FM27 build 27.9"
    assert sync_of_save(conn, "x.fm", 100.5) is None  # a newer version of the save
    assert sync_of_save(conn, "y.fm", 100.0) is None


def test_sync_records_the_save_time_and_who_started_it(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings, save_mtime=1_000.5, trigger="poller")
    run = conn.execute("SELECT save_mtime, trigger, error FROM sync_runs").fetchone()
    assert tuple(run) == (1_000.5, "poller", None)
    assert sync_of_save(conn, "career.fm", 1_000.5) is not None
    # An older copy of the same career does not make its newest save look older.
    sync(conn, snapshot(world()), settings, save_mtime=500.0)
    assert conn.execute("SELECT last_save_mtime FROM careers").fetchone()[0] == 1_000.5


def test_the_active_career_is_the_one_with_the_newest_save(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.persistence.db import active_career_id
    from kitshot.persistence.jobs import load_career

    one = sync(conn, snapshot(world(), career="one"), settings, save_mtime=2_000.0).career
    # Career two is synced later, from an older save (say `kitshot sync --save`).
    two = sync(
        conn, snapshot(world(), career="two", file_name="two.fm"), settings, save_mtime=1_000.0
    )
    assert two.career.id != one.id
    assert active_career_id(conn) == one.id
    assert load_career(conn).key == one.key  # type: ignore[union-attr]
    # Then career two is saved again: now it is the newest.
    sync(conn, snapshot(world(), career="two", file_name="two.fm"), settings, save_mtime=3_000.0)
    assert active_career_id(conn) == two.career.id


def test_youth_intake_goes_to_the_front_of_the_queue(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """Spec section 6: new players at my club are drawn first at the first save after
    youth intake day, ahead of every job already waiting, groups B and C included."""
    signing = 1003  # pre-existing, abroad at first, signed on intake day
    before = [*world(), player(signing, ca=100, pa=110, age=27, club_id=ABROAD)]
    first = sync(conn, snapshot(before), settings)
    assert first.new_at_my_club == 0  # on a first sync everyone is new; nothing to report

    intake_day = date(2026, 3, 15)
    youth = [NEWGEN + 100 + i for i in range(3)]  # no join date, like created players
    after = [
        *world(),
        player(signing, ca=100, pa=110, age=27, join=intake_day),
        *(player(uid, ca=45, pa=120, age=15) for uid in youth),
    ]
    report = sync(conn, snapshot(after, game_date=intake_day), settings)

    assert report.new_at_my_club == 4
    assert report.club_changes["signings"] == 1
    assert report.club_changes["new_players"] == 3
    rows = conn.execute(
        "SELECT unique_id, tier FROM jobs WHERE status = 'queued' ORDER BY tier, rank, id"
    ).fetchall()
    order = [r["unique_id"] for r in rows]
    assert set(order[:4]) == {*youth, signing}
    assert order[4:6] == [MINE_NEW, MINE_OLD]  # waiting since the first sync
    assert {r["tier"] for r in rows[6:]} >= {TIER_B, TIER_C}  # B and C come after


@pytest.mark.parametrize("include_loaned_out", [True, False])
def test_club_changes_follow_contracts_and_loans(
    conn: sqlite3.Connection, settings: Settings, include_loaned_out: bool
) -> None:
    settings = replace(
        settings,
        eligibility=replace(settings.eligibility, loaned_out_at_my_club=include_loaned_out),
    )
    date_before, date_after = date(2026, 3, 1), date(2026, 3, 15)
    contracted_away = player(5103, club_id=RIVAL, loan_parent=MY_CLUB)
    incoming_loan = player(5107, loan_parent=ABROAD)
    before = [
        *world(),
        player(5101, club_id=RIVAL),
        player(5102, club_id=ABROAD),
        contracted_away,
        player(5104),
        player(5105, club_id=RIVAL, loan_parent=MY_CLUB),
        player(5106),
        incoming_loan,
        player(5108, loan_parent=RIVAL_2),
        player(5109),
        player(5110, club_id=ABROAD),
        player(5111),
        player(5112, team_slot=1),
    ]
    first = sync(conn, snapshot(before, game_date=date_before), settings)
    assert not any(first.club_changes.values())

    after = [
        *world(),
        player(5101),  # permanent signing
        player(5102, loan_parent=ABROAD),
        replace(contracted_away, club_id=MY_CLUB, loan_parent_club_id=None),
        player(5104, club_id=None),  # released
        player(5105, club_id=RIVAL),  # sold while on loan
        player(5106, club_id=RIVAL, loan_parent=MY_CLUB),  # outgoing loan
        replace(incoming_loan, club_id=ABROAD, loan_parent_club_id=None),  # loan ends
        player(5108),  # bought after borrowing
        # 5109 disappeared entirely; sale or release is not established.
        player(5110, age=16, birth_date=date(2010, 1, 1), join=date_after),  # reused ID
        player(5111, loan_parent=RIVAL),  # sold with a loan back
        player(5112),  # promoted from the youth team
        player(5113, age=16, team_slot=1, join=date_after),  # newly seen with a join date
        player(5114, loan_parent=ABROAD),  # a new player explicitly on loan here
    ]
    report = sync(conn, snapshot(after, game_date=date_after), settings)
    expected = {
        "signings": 2,
        "loan_arrivals": 3,
        "loan_returns": 1,
        "departures": 3,
        "new_players": 2,
    }
    assert report.club_changes == expected
    assert {key: sync_numbers(report)[key] for key in expected} == expected
    assert (
        "My club: 2 signings, 3 loan arrivals, 1 loan return, 3 departures, 2 new players."
        in describe_sync(report)
    )
    saved = conn.execute("SELECT counts FROM sync_runs ORDER BY id DESC LIMIT 1").fetchone()
    assert json.loads(saved["counts"])["club_changes"] == expected

    repeated = sync(conn, snapshot(after, game_date=date_after), settings)
    assert not any(repeated.club_changes.values())


def test_club_changes_require_the_same_managed_club_and_forward_date(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    early, late = date(2026, 3, 1), date(2026, 3, 15)
    outside = player(5101, club_id=RIVAL)
    transferred = replace(outside, club_id=MY_CLUB)
    sync(conn, snapshot([*world(), outside], game_date=early), settings)
    sync(conn, snapshot([*world(), transferred], game_date=late), settings)

    restore = sync(conn, snapshot([*world(), outside], game_date=early), settings)
    assert not any(restore.club_changes.values())
    switch_club = sync(
        conn, snapshot([*world(), transferred], managed=RIVAL, game_date=late), settings
    )
    assert switch_club.career.id == restore.career.id
    assert not any(switch_club.club_changes.values())


@pytest.mark.parametrize("managed", [None, 999])
def test_no_managed_club(conn: sqlite3.Connection, settings: Settings, managed: int | None) -> None:
    report = sync(conn, snapshot(world(), managed=managed), settings)
    assert report.managed_club is None
    assert any("no managed club" in w for w in report.warnings)
    assert groups(conn) == {ABROAD_A: "a"}


def test_reclassify_with_report_says_what_moved(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.persistence.db import transaction
    from kitshot.persistence.settings import set_overrides

    report = sync(conn, snapshot(world()), settings)
    with transaction(conn):
        applied = set_overrides(conn, {"cutoffs.manual.c_ca": 126, "cutoffs.everywhere.a_ca": 150})
        r = reclassify_with_report(conn, report.career.id, applied)
    # RIVAL_C (CA 120) drops out of C; nobody new reaches A at 150 in this world.
    assert r.before["c"] == 1 and r.after["c"] == 0
    assert r.before["a"] == r.after["a"]
    assert r.cancelled == 1 and not r.enqueue and r.changed_total == 1
    assert [(c.unique_id, c.before, c.after) for c in r.changes] == [(RIVAL_C, "c", None)]
    assert not r.empty
    assert r.summary() == "C 1 → 0; queue: 1 cancelled"
    assert ChangeReport.from_json(r.to_json()) == r
    # It was applied, so doing it again moves nobody.
    with transaction(conn):
        again = reclassify_with_report(conn, report.career.id, applied)
    assert again.empty and again.summary() == "no player moved; the queue is unchanged"


def test_reclassify_with_report_lists_newly_queued_players(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.persistence.db import transaction
    from kitshot.persistence.settings import set_overrides

    report = sync(conn, snapshot(world()), settings)
    with transaction(conn):
        applied = set_overrides(conn, {"cutoffs.everywhere.b_ca": 59})
        r = reclassify_with_report(conn, report.career.id, applied)
    # ABROAD_LOW (CA 60) and CONT_NEWGEN (CA 131) now reach B anywhere; RIVAL_C's queued C
    # job becomes a B job.
    assert r.enqueue == {("initial", "b"): 2} and r.updated == 1
    assert {ABROAD_LOW, CONT_NEWGEN, RIVAL_C} <= {c.unique_id for c in r.changes}
    assert r.before["b"] + 3 == r.after["b"] and r.before["c"] - 1 == r.after["c"]


def test_my_clubs_players_with_a_facepack_picture_are_left_to_it_unless_ignored(
    conn: sqlite3.Connection,
) -> None:
    from kitshot.persistence import publication

    settings = set_overrides(conn, {"facepacks.ignore_at_my_club": False})
    scan = photo_scan(set(), {MINE_OLD})
    report = sync(conn, snapshot(photo_world()), settings, photos=scan)
    publication.finish(conn)
    mine = player_row(conn, MINE_OLD)
    assert (mine["group_name"], mine["tracked"]) == (None, 0)
    assert json.loads(mine["why"]) == [{"code": "facepack"}]
    assert MINE_OLD not in queued(conn) and queued(conn)[MINE_NEW] == ("initial", "a")

    settings_history.save(conn, {"facepacks.ignore_at_my_club": True})
    assert queued(conn)[MINE_OLD] == ("initial", "a")
    assert publication.pending(conn)  # the pack is published again, as after a sync
    publication.finish(conn)
    settings_history.undo(conn)
    assert MINE_OLD not in queued(conn) and publication.pending(conn)

    # A pin draws them anyway; a sync that no longer finds the facepack picks them again.
    assert manual.generate(conn, report.career.id, [MINE_OLD], settings, "b").queued == [MINE_OLD]
    manual.set_pin(conn, report.career.id, [MINE_OLD], None, settings)
    sync(conn, snapshot(photo_world()), settings, photos=photo_scan(set(), set(), version="v2"))
    assert groups(conn)[MINE_OLD] == "a"


# --- my club's staff (user, 2026-11-12) ----------------------------------------------------------

COACH = NEWGEN + 100  # a created coach: the newgen rules must not apply to staff
ME = NEWGEN + 101  # the save's human manager


def staff_world() -> list:
    from factories import staff_member

    # Both women in the save: drawn as women, aged by the staff table (gender.py).
    return [
        staff_member(COACH, age=45, job="assistant manager", ca=180, female=True),
        staff_member(ME, age=49, job="manager", ca=None, human=True, female=True),
    ]


def jobs_of(conn: sqlite3.Connection) -> dict[int, tuple[str, str, str | None]]:
    rows = conn.execute(
        "SELECT unique_id, kind, group_name, target_band FROM jobs WHERE status = 'queued'"
    )
    return {r["unique_id"]: (r["kind"], r["group_name"], r["target_band"]) for r in rows}


def test_my_clubs_staff_are_group_a_tracked_and_aged_by_the_staff_table(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world(), staff=staff_world()), settings)
    coach, me = player_row(conn, COACH), player_row(conn, ME)
    assert (coach["is_staff"], coach["staff_job"], coach["group_name"]) == (
        1,
        "assistant manager",
        "a",
    )
    assert coach["tracked"] and coach["at_my_club"] and coach["present"]
    assert coach["reasons"] == '["on my club\'s staff"]'  # not "newgen, CA 180 > 155"
    assert (me["staff_job"], me["ca"], me["height_cm"]) == ("manager (you)", 0, None)
    # My manager is drawn by default (user, 2026-12-09).
    assert me["group_name"] == "a" and me["tracked"]
    assert jobs_of(conn)[COACH] == ("initial", "a", "W06")
    assert jobs_of(conn)[ME] == ("initial", "a", "W07")


def test_my_manager_can_be_left_out_automatically_or_picked_by_hand(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    career = sync(conn, snapshot(world(), staff=staff_world()), settings).career
    assert jobs_of(conn)[ME] == ("initial", "a", "W07")

    settings_history.save(conn, {"staff.enabled": False})
    assert ME not in jobs_of(conn)
    settings_history.undo(conn)
    assert ME in jobs_of(conn)

    settings_history.save(conn, {"staff.include_human_manager": False})
    me = player_row(conn, ME)
    assert me["group_name"] is None and not me["tracked"]
    assert json.loads(me["why"]) == [{"code": "human_manager_off"}]
    assert ME not in jobs_of(conn) and COACH in jobs_of(conn)
    settings_history.undo(conn)
    assert player_row(conn, ME)["tracked"]
    settings_history.save(conn, {"staff.include_human_manager": False})

    off = replace(settings, staff=replace(settings.staff, include_human_manager=False))
    assert manual.generate(conn, career.id, [ME], off, "b").queued == [ME]
    sync(conn, snapshot(world(), staff=staff_world()), off)
    assert jobs_of(conn)[ME] == ("initial", "b", "W07")


def test_a_staff_age_band_change_is_redrawn(conn: sqlite3.Connection, settings: Settings) -> None:
    from factories import staff_member

    sync(conn, snapshot(world(), staff=[staff_member(COACH, age=55, female=True)]), settings)
    conn.execute("DELETE FROM jobs")
    add_image(conn, COACH, "a", MY_CLUB, "W08")
    sync(conn, snapshot(world(), staff=[staff_member(COACH, age=55, female=True)]), settings)
    assert COACH not in jobs_of(conn)
    sync(conn, snapshot(world(), staff=[staff_member(COACH, age=56, female=True)]), settings)
    assert jobs_of(conn)[COACH] == ("age", "a", "W09")


def test_a_player_coach_is_stored_once_as_a_player(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import staff_member

    sync(conn, snapshot(world(), staff=[staff_member(MINE_OLD, job="coach")]), settings)
    row = player_row(conn, MINE_OLD)
    assert (row["is_staff"], row["staff_job"], row["ca"]) == (0, None, 120)
    assert (
        conn.execute("SELECT COUNT(*) FROM players WHERE unique_id = ?", (MINE_OLD,)).fetchone()[0]
        == 1
    )


def test_staff_who_leave_keep_their_picture_and_are_no_longer_drawn(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world(), staff=staff_world()), settings)
    sync(conn, snapshot(world(), staff=staff_world()[1:]), settings)  # the coach left
    coach = player_row(conn, COACH)
    assert not coach["present"] and coach["group_name"] is None and not coach["tracked"]
    assert coach["reasons"] == '["no longer on my club\'s staff"]'
    assert COACH not in jobs_of(conn)
    assert player_row(conn, ME)["present"] and ME in jobs_of(conn)  # still my manager


def test_staff_stay_as_they_were_when_the_staff_reader_failed(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world(), staff=staff_world()), settings)
    sync(conn, snapshot(world(), staff=(), staff_read=False), settings)
    assert player_row(conn, COACH)["present"] and player_row(conn, COACH)["group_name"] == "a"
    assert COACH in jobs_of(conn)


def test_sync_stores_outfit_facts_without_scheduling_a_picture(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import media_person

    staff = replace(staff_member(COACH, job="coach"), team_slot=1)
    snap = snapshot(
        staff=[staff], media=[media_person(7001, role="press officer", club_id=MY_CLUB)]
    )
    sync(conn, snap, settings)
    add_image(conn, COACH, "a", MY_CLUB, jobs_of(conn)[COACH][2])
    settings = set_override(conn, "outfits.seasonal", True)
    promoted = replace(staff, appointments=(Appointment("coach", 1), Appointment("head physio", 0)))
    sync(conn, replace(snap, staff=(promoted,)), settings)

    def facts(uid):
        row = player_row(conn, uid)
        return row["outfit_cadence"], row["staff_team_slot"], row["group_name"]

    assert facts(COACH) == (3, 1, "a")
    assert facts(7001) == (3, None, "b")
    assert player_row(conn, COACH)["staff_job"] == "coach"
    assert COACH not in jobs_of(conn)
    sync(conn, replace(snap, staff_read=False, staff=(), media_read=False, media=()), settings)
    assert facts(COACH) == (3, 1, "a")
    assert facts(7001) == (3, None, "b")
    sync(conn, snap, settings)
    assert facts(COACH) == (0, 1, "a")


def test_youth_coach_quality_survives_partial_reads_and_respects_current_roles_and_pins(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    coach = staff_member(COACH)
    first_team = Appointment("coach", 0, 0)
    youth = Appointment("coach", 2, 12)
    unread = Appointment("coach", 2)

    def sync_roles(*appointments: Appointment) -> None:
        person = replace(coach, team_slot=appointments[0].team_slot, appointments=appointments)
        sync(conn, snapshot(staff=[person]), settings)

    sync_roles(unread)
    assert queued(conn)[COACH] == ("initial", "a")
    sync_roles(youth)
    assert queued(conn)[COACH] == ("initial", "b")
    assert not settings.outfits.seasonal
    sync_roles(youth)
    assert (
        conn.execute("SELECT count(*) FROM jobs WHERE unique_id = ?", (COACH,)).fetchone()[0] == 1
    )
    add_image(conn, COACH, "b", MY_CLUB, jobs_of(conn)[COACH][2])
    sync_roles(unread)
    assert groups(conn)[COACH] == "b" and COACH not in queued(conn)

    sync_roles(youth, first_team)
    assert queued(conn)[COACH] == ("upgrade", "a")
    sync_roles(unread)
    assert groups(conn)[COACH] == "a"
    sync_roles(youth)
    assert COACH not in queued(conn)
    assert tuple(
        conn.execute(
            "SELECT group_name, is_current FROM images WHERE unique_id = ?", (COACH,)
        ).fetchone()
    ) == ("b", 1)

    manual.set_pin(conn, 1, [COACH], "c", settings)
    sync_roles(youth)
    assert groups(conn)[COACH] == "c"
    manual.set_pin(conn, 1, [COACH], "never", settings)
    sync_roles(first_team)
    assert COACH not in groups(conn) and COACH not in queued(conn)


def test_assigning_first_team_coach_to_u23_keeps_detailed_portrait_and_apply_defaults_to_b(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    coach = replace(staff_member(COACH), appointments=(Appointment("coach", 0, 0),))
    career = sync(conn, snapshot(staff=[coach]), settings).career
    add_image(conn, COACH, "a", MY_CLUB, jobs_of(conn)[COACH][2])
    junior = replace(coach, appointments=(Appointment("coach", 1, 9),))
    report = sync(conn, snapshot(staff=[junior]), settings)
    assert report.counts["youth_coaches"] == 1 and groups(conn)[COACH] == "b"
    assert COACH not in queued(conn)
    assert tuple(
        conn.execute(
            "SELECT group_name, is_current FROM images WHERE unique_id = ?", (COACH,)
        ).fetchone()
    ) == ("a", 1)
    manual.apply_players(conn, career.id, [COACH], settings)
    assert player_row(conn, COACH)["pin"] == "b"
    assert not player_row(conn, COACH)["tracked"]


def test_manager_outfits_follow_youth_team_and_stop_after_switching_clubs(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    manager = replace(
        staff_member(COACH, job="manager"), appointments=(Appointment("manager", 1, 9),)
    )
    junior = replace(staff_member(COACH + 1), appointments=(Appointment("coach", 1, 10),))
    scout = replace(
        manager,
        unique_id=COACH + 2,
        appointments=(*manager.appointments, Appointment("chief scout", 0, 0)),
    )
    first = date(2026, 8, 1)
    snap = replace(
        snapshot(
            game_date=first, staff=[manager, junior, scout], fixture_seasons={MY_LEAGUE_COMP: 2026}
        ),
        fixture_bounds={MY_LEAGUE_COMP: (first, date(2027, 5, 28))},
    )
    sync(conn, snap, settings)
    for person, group in ((manager, "a"), (junior, "b"), (scout, "a")):
        assert groups(conn)[person.unique_id] == group
        add_image(conn, person.unique_id, group, MY_CLUB, jobs_of(conn)[person.unique_id][2])
    assert player_row(conn, COACH)["outfit_cadence"] == 2
    assert player_row(conn, COACH + 1)["outfit_cadence"] == 0
    settings = settings_history.save(conn, {"outfits.seasonal": True}).settings
    assert COACH not in queued(conn)
    second = replace(snap, meta=replace(snap.meta, game_date=date(2027, 2, 1)))
    missing_staff = replace(second, staff=(), staff_read=False)
    # First sync across the half-season boundary cannot verify this manager's team.
    sync(conn, missing_staff, settings)
    assert groups(conn)[COACH] == "a" and COACH not in queued(conn)
    assert groups(conn)[junior.unique_id] == "b"
    assert queued(conn)[scout.unique_id] == ("redraw", "a")
    sync(conn, second, settings)
    assert queued(conn)[COACH] == ("redraw", "a") and COACH + 1 not in queued(conn)
    target = conn.execute(
        "SELECT target_outfit FROM jobs WHERE unique_id = ? AND status='queued'", (COACH,)
    ).fetchone()
    assert target[0] == "2026:1/2"
    # A later failure withdraws an already queued look, and a valid read restores it.
    sync(conn, missing_staff, settings)
    assert groups(conn)[COACH] == "a" and COACH not in queued(conn)
    assert (
        conn.execute(
            "SELECT outfit_period FROM images WHERE unique_id = ? AND is_current = 1", (COACH,)
        ).fetchone()[0]
        == "2026:0/2"
    )
    sync(conn, second, settings)
    assert queued(conn)[COACH] == ("redraw", "a")
    unread_manager = replace(manager, appointments=(Appointment("manager", 1),))
    sync(conn, replace(second, staff=(unread_manager, junior)), settings)
    assert groups(conn)[COACH] == "a" and COACH not in queued(conn)
    sync(conn, replace(second, managed_club_id=RIVAL, staff=(), staff_read=False), settings)
    assert COACH not in groups(conn) and junior.unique_id not in groups(conn)
    assert conn.execute("SELECT COUNT(*) FROM images WHERE is_current = 1").fetchone()[0] == 3


def test_sync_keeps_league_dates_until_it_finds_another_season(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    first, last = date(2026, 8, 1), date(2027, 5, 12)
    snap = replace(
        snapshot(fixture_seasons={MY_LEAGUE_COMP: 2026, CONTINENTAL_COMP: 2025}),
        fixture_bounds={MY_LEAGUE_COMP: (first, last), CONTINENTAL_COMP: (first, first)},
    )

    def stored(s: Snapshot) -> tuple:
        career = sync(conn, s, settings).career
        return tuple(
            conn.execute(
                "SELECT season_year, season_first, season_last FROM careers WHERE id = ?",
                (career.id,),
            ).fetchone()
        )

    expected = (2026, first.isoformat(), last.isoformat())
    assert stored(replace(snap, fixture_bounds={})) == (None, None, None)
    assert stored(snap) == expected
    assert stored(snapshot(competitions_read=False)) == expected
    assert stored(replace(snap, league_tables=(), fixture_counts={})) == expected
    assert stored(replace(snap, fixture_bounds={})) == expected
    assert stored(replace(snap, fixture_seasons={})) == expected
    new_season = replace(
        snap,
        fixture_seasons={MY_LEAGUE_COMP: 2027},
        fixture_bounds={MY_LEAGUE_COMP: (date(2027, 7, 29), date(2028, 5, 8))},
    )
    assert stored(new_season) == (2027, "2027-07-29", "2028-05-08")


RIVAL_MANAGER = NEWGEN + 102  # the first-team manager of a club in my league


def league_state(conn: sqlite3.Connection) -> tuple:
    """My league as stored: its clubs, its players and managers, and the scopes measured."""
    from kitshot.persistence import league_stats

    clubs = {r[0] for r in conn.execute("SELECT club_id FROM clubs WHERE in_my_league = 1")}
    people = {
        r[0]
        for r in conn.execute("SELECT unique_id FROM players WHERE in_my_league = 1 AND present")
    }
    career = conn.execute("SELECT id FROM careers").fetchone()[0]
    scopes = {k: v.competitions for k, v in league_stats.load(conn, career).items()}
    return clubs, people, scopes


def test_unread_competitions_keep_my_league_and_its_managers(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import staff_member

    manager = staff_member(RIVAL_MANAGER, job="manager", club_id=RIVAL)
    sync(conn, snapshot(world(), staff=[*staff_world(), manager]), settings)
    before = league_state(conn)
    assert before[0] == {MY_CLUB, RIVAL, RIVAL_2} and RIVAL_MANAGER in before[1]
    assert before[2] == {"league": (MY_LEAGUE_COMP,)}
    before_groups = groups(conn)

    # The save's competitions could not be read: the manager is not read either.
    sync(conn, snapshot(world(), staff=staff_world(), competitions_read=False), settings)
    assert league_state(conn) == before and groups(conn) == before_groups
    assert player_row(conn, RIVAL_MANAGER)["present"]
    assert player_row(conn, RIVAL_NEWGEN)["in_my_league"]

    # Someone who joins a club of the kept league counts as in it.
    moved = [replace(p, club_id=RIVAL) if p.unique_id == ABROAD_LOW else p for p in world()]
    sync(conn, snapshot(moved, staff=staff_world(), competitions_read=False), settings)
    assert player_row(conn, ABROAD_LOW)["in_my_league"]

    # Read again: the manager who is no longer read is gone, as before.
    sync(conn, snapshot(world(), staff=staff_world()), settings)
    assert not player_row(conn, RIVAL_MANAGER)["present"]


def test_unread_competitions_keep_no_league_after_a_move_to_another_club(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import staff_member

    manager = staff_member(RIVAL_MANAGER, job="manager", club_id=RIVAL)
    sync(conn, snapshot(world(), staff=[*staff_world(), manager]), settings)
    # A new job abroad, in a save whose competitions could not be read: the stored league is
    # not this club's, so nothing is in my league (turned off, not guessed).
    sync(conn, snapshot(world(), managed=ABROAD, competitions_read=False), settings)
    assert league_state(conn) == (set(), set(), {})
    assert not player_row(conn, RIVAL_MANAGER)["present"]


def test_staff_pictures_can_be_turned_off(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world(), staff=staff_world()), settings)
    s = set_override(conn, "staff.enabled", False)
    reclassify(conn, report.career.id, s)
    coach = player_row(conn, COACH)
    assert coach["group_name"] is None and not coach["tracked"]
    assert "staff pictures are off" in coach["reasons"]
    assert COACH not in jobs_of(conn) and ME not in jobs_of(conn)
    # The players are unchanged; a pin still hand-picks a member of staff.
    assert groups(conn)[MINE_OLD] == "a"
    conn.execute("UPDATE players SET pin = 'b' WHERE unique_id = ?", (COACH,))
    reclassify(conn, report.career.id, s)
    assert player_row(conn, COACH)["group_name"] == "b"
    assert jobs_of(conn)[COACH] == ("initial", "b", "W06")  # still the staff table


def test_new_staff_are_not_counted_as_arrivals(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(world()), settings)
    report = sync(conn, snapshot(world(), staff=staff_world()), settings)
    assert report.new_at_my_club == 0
    assert report.new_staff == 2  # counted on their own line
    assert report.counts["a"] == 2 + 2 + 1  # my two players, the coach, me, ABROAD_A
    again = sync(conn, snapshot(world(), staff=staff_world()), settings)
    assert again.new_staff == 0


# --- pre-existing players without a photo (user, 2026-11-12) ---------------------------------

WITH_PHOTO = 1003  # pre-existing, my league, CA 150: FM27 ships a photo
WITH_FACEPACK = 1004  # the same, with a facepack picture
NO_PHOTO_B = 1005  # the same, with neither: B like a newgen in my league


def photo_scan(
    game: set[int] | None,
    facepack: set[int] | None = None,
    *,
    version: str = "v1",
    warnings: tuple[str, ...] = (),
) -> PhotoScan:
    return PhotoScan(
        state={"catalog": version, "configs": [], "folders": {}},
        index=PhotoIndex(
            None if game is None else frozenset(game), frozenset(facepack or ()), warnings
        ),
    )


def photo_world() -> list[PlayerRecord]:
    return world() + [
        player(uid, ca=150, pa=150, club_id=RIVAL)
        for uid in (WITH_PHOTO, WITH_FACEPACK, NO_PHOTO_B)
    ]


def test_pre_existing_players_without_a_photo_are_picked_like_newgens(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    settings = set_override(conn, "no_photo.enabled", True)  # off by default
    scan = photo_scan({WITH_PHOTO}, {WITH_FACEPACK})
    report = sync(conn, snapshot(photo_world()), settings, photos=scan)
    g = groups(conn)
    assert (g[STAR_ELSEWHERE], g[NO_PHOTO_B]) == ("a", "b")
    assert WITH_PHOTO not in g and WITH_FACEPACK not in g
    assert g[MINE_OLD] == "a"  # my club, as before
    assert queued(conn)[STAR_ELSEWHERE] == ("initial", "a")
    assert queued(conn)[NO_PHOTO_B] == ("initial", "b")
    star = player_row(conn, STAR_ELSEWHERE)
    assert json.loads(star["reasons"]) == ["no photo, CA 190 (155+)"]
    assert star["tracked"] == 1
    assert json.loads(player_row(conn, NO_PHOTO_B)["reasons"]) == [
        "no photo, in my league, CA 150 (131+)",
        "no photo, CA 150 (140+)",
    ]
    c = report.counts
    # Without a photo: MINE_OLD (at my club), STAR_ELSEWHERE and NO_PHOTO_B.
    assert (c["with_photo"], c["without_photo"], c["without_photo_picked"]) == (2, 3, 2)


def test_without_a_photo_list_no_pre_existing_player_is_picked(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    scan = photo_scan(None, warnings=("FM27's photo list (x) could not be read",))
    report = sync(conn, snapshot(photo_world()), settings, photos=scan)
    g = groups(conn)
    assert STAR_ELSEWHERE not in g and NO_PHOTO_B not in g
    assert any("could not be read" in w for w in report.warnings)
    assert report.counts["without_photo"] == 0


def test_before_any_photo_scan_no_pre_existing_player_is_picked(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(photo_world()), settings)
    assert STAR_ELSEWHERE not in groups(conn) and NO_PHOTO_B not in groups(conn)


def test_the_no_photo_setting_reclassifies_without_a_new_save(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    settings = set_override(conn, "no_photo.enabled", True)  # off by default
    report = sync(conn, snapshot(photo_world()), settings, photos=photo_scan(set()))
    assert STAR_ELSEWHERE in queued(conn)
    off = set_override(conn, "no_photo.enabled", False)
    reclassify(conn, report.career.id, off)
    assert STAR_ELSEWHERE not in groups(conn) and STAR_ELSEWHERE not in queued(conn)
    assert groups(conn)[RIVAL_NEWGEN] == "b"  # newgens are unaffected
    on = set_override(conn, "no_photo.enabled", True)
    reclassify(conn, report.career.id, on)
    assert queued(conn)[STAR_ELSEWHERE] == ("initial", "a")


def test_a_player_who_gains_a_photo_keeps_the_drawn_picture(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(conn, snapshot(photo_world()), settings, photos=photo_scan(set()))
    add_image(conn, STAR_ELSEWHERE, "a", ABROAD, "W03")
    conn.execute("UPDATE jobs SET status = 'cancelled' WHERE unique_id = ?", (NO_PHOTO_B,))
    later = photo_scan(set(), {STAR_ELSEWHERE, NO_PHOTO_B}, version="v2")
    sync(conn, snapshot(photo_world()), settings, photos=later)
    assert STAR_ELSEWHERE not in groups(conn) and NO_PHOTO_B not in groups(conn)
    assert NO_PHOTO_B not in queued(conn)
    current = conn.execute(
        "SELECT COUNT(*) FROM images WHERE unique_id = ? AND is_current = 1", (STAR_ELSEWHERE,)
    ).fetchone()[0]
    assert current == 1


def test_an_unchanged_photo_scan_keeps_the_stored_ids(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    settings = set_override(conn, "no_photo.enabled", True)  # off by default
    sync(conn, snapshot(photo_world()), settings, photos=photo_scan(set()))
    unchanged = PhotoScan(state={"catalog": "v1", "configs": [], "folders": {}}, index=None)
    sync(conn, snapshot(photo_world()), settings, photos=unchanged)
    assert groups(conn)[STAR_ELSEWHERE] == "a"


def test_failed_external_scan_defers_players_and_coaches_until_retry(
    conn: sqlite3.Connection,
) -> None:
    from factories import staff_member

    settings = set_overrides(conn, {"facepacks.ignore_at_my_club": False})
    roster = snapshot(photo_world(), staff=[staff_member(COACH, job="coach")])
    failure = PhotoScan({"retry": True, "facepack_incomplete": True}, None, "read failed")
    sync(conn, roster, settings, photos=failure)
    for uid in (MINE_OLD, COACH, MINE_NEW):
        assert uid not in queued(conn)
        assert json.loads(player_row(conn, uid)["why"]) == [{"code": "facepack_unknown"}]

    sync(conn, roster, settings, photos=photo_scan({MINE_OLD}, {COACH}))
    assert json.loads(player_row(conn, MINE_OLD)["why"]) == [{"code": "game_photo"}]
    assert json.loads(player_row(conn, COACH)["why"]) == [{"code": "facepack"}]
    assert queued(conn)[MINE_NEW] == ("initial", "a")
    # v0.2.0 persisted a shared retry flag. Previous positives survive and a
    # previously blank person no longer has confirmed external coverage.
    legacy_failure = PhotoScan(
        {"retry": True}, None, "Could not scan external facepacks; will retry: read failed"
    )
    sync(conn, roster, settings, photos=legacy_failure)
    for uid, reason in (
        (MINE_OLD, "game_photo"),
        (COACH, "facepack"),
        (MINE_NEW, "facepack_unknown"),
    ):
        assert uid not in queued(conn)
        assert json.loads(player_row(conn, uid)["why"]) == [{"code": reason}]
    sync(conn, roster, settings, photos=photo_scan(None, {COACH}, version="v2"))
    assert json.loads(player_row(conn, MINE_OLD)["why"]) == [{"code": "game_photo"}]
    assert queued(conn)[MINE_NEW] == ("initial", "a")


def test_a_dry_run_stores_no_photo_scan(conn: sqlite3.Connection, settings: Settings) -> None:
    settings = set_override(conn, "no_photo.enabled", True)  # off by default
    report = sync(conn, snapshot(photo_world()), settings, photos=photo_scan(set()), dry_run=True)
    assert report.enqueued[("initial", "a")] == 4  # my two, ABROAD_A and STAR_ELSEWHERE
    for table in ("photos", "photo_scan"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


# --- my club's youth teams (user, 2026-11-13) -------------------------------------------------

YOUTH_OLD = 1050  # pre-existing, at my club, in a youth team


def test_my_youth_teams_are_group_b_until_the_first_team(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    kid = player(YOUTH_OLD, ca=50, pa=120, age=17, team_slot=2)
    report = sync(conn, snapshot([*world(), kid]), settings)
    row = player_row(conn, YOUTH_OLD)
    assert (row["youth_team"], row["group_name"], row["tracked"]) == (1, "b", 1)
    assert queued(conn)[YOUTH_OLD] == ("initial", "b")
    assert report.counts["youth_team"] == 1
    # The first team is still group A, and a youth player elsewhere is no one's youth.
    assert groups(conn)[MINE_OLD] == "a" and player_row(conn, MINE_OLD)["youth_team"] == 0
    add_image(conn, YOUTH_OLD, "b", MY_CLUB, "W02")
    # Moved to the first team: group A, re-drawn at A quality.
    sync(conn, snapshot([*world(), replace(kid, team_slot=0)]), settings)
    assert groups(conn)[YOUTH_OLD] == "a"
    assert queued(conn)[YOUTH_OLD] == ("upgrade", "a")


def test_a_youth_player_with_group_a_ability_is_a(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    sync(
        conn, snapshot([*world(), player(YOUTH_OLD, ca=60, pa=175, age=17, team_slot=1)]), settings
    )
    assert groups(conn)[YOUTH_OLD] == "a"


def test_the_youth_teams_can_join_the_first_teams_group(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    report = sync(
        conn, snapshot([*world(), player(YOUTH_OLD, ca=50, age=17, team_slot=2)]), settings
    )
    s = set_override(conn, "cutoffs.my_club.youth", "a")
    reclassify(conn, report.career.id, s)
    assert groups(conn)[YOUTH_OLD] == "a"
    assert queued(conn)[YOUTH_OLD] == ("initial", "a")


# --- journalists and press officers (user, 2026-11-13) ----------------------------------------

HOME_REPORTER = 2_002_097_912  # from my club's country (nation 1)
AWAY_REPORTER = 2_002_097_913  # from abroad
MY_PRESS = 2_002_076_347  # my club's press officer


def media_world() -> list:
    from factories import media_person

    return [
        media_person(HOME_REPORTER, nation=1, female=False, age=55),
        media_person(AWAY_REPORTER, nation=2, female=True, age=40),
        media_person(MY_PRESS, role="press officer", club_id=MY_CLUB, female=True, age=29),
    ]


def test_journalists_and_press_officers_are_stored_and_drawn_once_at_b(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    report = sync(conn, snapshot(world(), media=media_world()), settings)
    home, away, press = (player_row(conn, u) for u in (HOME_REPORTER, AWAY_REPORTER, MY_PRESS))
    assert (home["media_role"], home["local_media"], home["is_newgen"], home["ca"]) == (
        "journalist", 1, 0, 0,
    )  # fmt: skip
    assert (home["group_name"], home["tracked"], home["female"]) == ("b", 0, 0)
    assert (away["local_media"], away["group_name"]) == (0, None)
    assert (press["at_my_club"], press["local_media"], press["group_name"]) == (1, 1, "b")
    jobs = jobs_of(conn)
    # The media table spreads W04-W12 over 30-60 by default (user, 2026-11-22, Phase 17l).
    assert jobs[HOME_REPORTER] == ("initial", "b", "W10")  # a man of 55, drawn as a woman
    assert jobs[MY_PRESS] == ("initial", "b", "W04")  # a woman of 29: band 4 at the least
    assert AWAY_REPORTER not in jobs
    assert report.counts["journalists"] == 2 and report.counts["local_journalists"] == 1
    assert report.counts["press_officers"] == 1 and report.counts["media_picked"] == 2
    # Not counted among the players in men's football.
    assert report.counts["in_scope"] == sync_count_players(conn)


def sync_count_players(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM players WHERE present = 1 AND in_scope = 1 AND media_role IS NULL"
    ).fetchone()[0]


def test_regular_journalists_recomputed_only_with_readable_media_and_outlets(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    base = snapshot(world(), media=media_world())
    club = OutletRecord(31, (), (MY_CLUB,), (AWAY_REPORTER,), True)
    league = OutletRecord(32, (MY_LEAGUE_COMP,), (), (HOME_REPORTER,), True)
    snap = replace(base, outlets=(club, league), outlets_read=True)

    def regulars() -> list[tuple]:
        return list(
            map(
                tuple,
                conn.execute(
                    "SELECT unique_id, outfit_cadence, group_name, tracked FROM players"
                    " WHERE regular_journalist ORDER BY unique_id"
                ),
            )
        )

    both = [(HOME_REPORTER, 3, "a", 1), (AWAY_REPORTER, 3, "a", 1)]
    sync(conn, snap, settings)
    assert regulars() == both
    assert player_row(conn, AWAY_REPORTER)["club_id"] is None
    sync(conn, replace(snap, outlets_read=False, outlets=()), settings)
    assert regulars() == both
    sync(conn, replace(snap, media_read=False, media=(), outlets=()), settings)
    assert regulars() == both
    # The same league still applies after changing clubs.
    sync(conn, replace(snap, managed_club_id=RIVAL), settings)
    assert regulars() == both[:1]
    # Unknown league leaves only the club reporter. A changed employer follows on the next read.
    sync(conn, replace(snap, league_tables=(), fixture_counts={}), settings)
    assert regulars() == both[1:]
    sync(conn, replace(snap, outlets=(replace(club, reporters=(HOME_REPORTER,)),)), settings)
    assert regulars() == both[:1]
    assert player_row(conn, AWAY_REPORTER)["outfit_cadence"] == 0
    # An unread outlet can leave a formerly regular reporter absent. A later read clears the flag.
    sync(conn, replace(base, media=()), settings)
    assert player_row(conn, HOME_REPORTER)["regular_journalist"] == 1
    sync(conn, replace(base, media=(), outlets_read=True), settings)
    assert regulars() == []


def test_conference_pick_recomputed_on_branch_and_reader_failure(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    club = OutletRecord(31, (), (MY_CLUB,), (HOME_REPORTER,), True)
    press = tuple(
        MatchConference(date(2026, 2, day), 0, frozenset({AWAY_REPORTER})) for day in range(1, 6)
    )
    base = replace(snapshot(world(), media=media_world()), outlets=(club,), outlets_read=True)
    later = replace(base, match_conferences=press)

    def status(uid: int) -> tuple:
        row = player_row(conn, uid)
        return tuple(row[k] for k in ("regular_journalist", "conference_regular", "outfit_cadence"))

    sync(conn, later, settings)
    assert status(HOME_REPORTER) == (1, 0, 3) and status(AWAY_REPORTER) == (1, 1, 3)
    assert jobs_of(conn)[AWAY_REPORTER][1] == "a"
    for branch in (
        replace(
            base, meta=replace(base.meta, game_date=date(2026, 2, 4)), match_conferences=press[:4]
        ),
        base,  # Same game date, different set of completed conferences.
        replace(later, competitions_read=False, outlets=()),
        replace(later, outlets_read=False, outlets=()),
        replace(later, media_read=False, media=(), outlets_read=False, outlets=()),
    ):
        sync(conn, branch, settings)
        assert status(HOME_REPORTER) == (1, 0, 3) and status(AWAY_REPORTER) == (0, 0, 0)
        assert not player_row(conn, AWAY_REPORTER)["at_my_club"]
        assert AWAY_REPORTER not in jobs_of(conn)
        sync(conn, later, settings)
        assert status(AWAY_REPORTER) == (1, 1, 3)

    settings = set_override(conn, "facepacks.ignore_at_my_club", False)
    sync(conn, later, settings, photos=photo_scan({AWAY_REPORTER}))
    assert status(AWAY_REPORTER) == (1, 1, 3)
    assert AWAY_REPORTER not in jobs_of(conn)


def test_journalist_coverage_upgrade_replans_unchanged_save(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    drawn, pinned, manual_uid = 7100, 7101, 7102
    photo, custom, never = 7103, 7104, 7105
    base = snapshot(
        media=[
            *media_world()[:2],
            *(media_person(uid) for uid in (drawn, pinned, manual_uid)),
            *(media_person(uid, nation=2) for uid in (photo, custom, never)),
        ]
    )
    report = sync(conn, base, settings, save_mtime=100)
    assert set(queued(conn)) == {HOME_REPORTER, drawn, pinned, manual_uid}
    add_image(conn, drawn, "b", None, "W09")
    conn.execute("UPDATE images SET published_path = 'synthetic.png' WHERE unique_id = ?", (drawn,))
    conn.execute("UPDATE players SET pin = 'b' WHERE unique_id = ?", (pinned,))
    conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = ?", (never,))
    conn.execute("UPDATE jobs SET manual = 1 WHERE unique_id = ?", (manual_uid,))
    conn.execute(
        "INSERT INTO custom_portraits (career_id, unique_id, digest, png) VALUES (?, ?, '', X'')",
        (report.career.id, custom),
    )
    conn.execute(
        "UPDATE sync_runs SET counts = json_remove(counts, '$.journalist_coverage_revision')"
    )
    assert sync_of_save(conn, base.meta.file_name, 100) is None

    upgraded = replace(
        base,
        outlets_read=True,
        outlets=(
            OutletRecord(1, (), (), (HOME_REPORTER, drawn, pinned, manual_uid), False, (1,)),
            OutletRecord(2, (), (), (AWAY_REPORTER, photo, custom, never), True, (1, 2)),
        ),
    )
    sync(conn, upgraded, settings, save_mtime=100, photos=photo_scan({photo}))
    assert sync_of_save(conn, base.meta.file_name, 100) is not None
    assert (
        conn.execute(
            "SELECT json_extract(counts, '$.journalist_coverage_revision')"
            " FROM sync_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        == 1
    )
    assert set(queued(conn)) == {AWAY_REPORTER, pinned, manual_uid}
    assert (
        player_row(conn, AWAY_REPORTER)["group_name"],
        player_row(conn, AWAY_REPORTER)["tracked"],
    ) == ("b", 0)
    assert json.loads(player_row(conn, AWAY_REPORTER)["why"]) == [{"code": "journalist"}]
    assert player_row(conn, HOME_REPORTER)["group_name"] is None
    assert (
        conn.execute("SELECT status FROM jobs WHERE unique_id = ?", (HOME_REPORTER,)).fetchone()[0]
        == "cancelled"
    )
    assert tuple(
        conn.execute(
            "SELECT is_current, published_path FROM images WHERE unique_id = ?", (drawn,)
        ).fetchone()
    ) == (1, "synthetic.png")
    for uid in (photo, custom, never):
        assert player_row(conn, uid)["local_media"] == 1
    for key, value in (("cutoffs.scope", "my_league"), ("media.journalists", False)):
        changed = set_override(conn, key, value)
        reclassify(conn, report.career.id, changed)
        assert AWAY_REPORTER not in queued(conn)
        reclassify(
            conn,
            report.career.id,
            set_override(conn, key, "all" if key == "cutoffs.scope" else True),
        )
        assert AWAY_REPORTER in queued(conn)


def test_journalist_coverage_includes_full_pyramid_and_cross_border_league(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from kitshot.core.records import CompetitionRules, DivisionList, LeagueTableRecord

    lower, lowest, cup, foreign_comp = range(8100, 8104)
    pyramid_reporter, league_club_reporter, cup_reporter, foreign_reporter = range(7300, 7304)
    clubs = {**DEFAULT_CLUBS, RIVAL: club(RIVAL, nation=2), 8110: club(8110)}
    base = snapshot(
        clubs=clubs,
        tables=(
            LeagueTableRecord(MY_LEAGUE_COMP, (MY_CLUB, RIVAL)),
            LeagueTableRecord(lower, (RIVAL_2,)),
            LeagueTableRecord(lowest, (8110,)),
        ),
        competition_rules=CompetitionRules(
            division_lists=(DivisionList(1, False, (MY_LEAGUE_COMP, lower, lowest)),)
        ),
        fixture_counts={cup: {MY_CLUB: 4}, foreign_comp: {ABROAD: 4}},
        media=[
            media_person(uid, nation=2)
            for uid in (pyramid_reporter, league_club_reporter, cup_reporter, foreign_reporter)
        ],
    )
    snap = replace(
        base,
        outlets_read=True,
        outlets=(
            OutletRecord(1, (lowest,), (), (pyramid_reporter,), True),
            OutletRecord(2, (), (RIVAL,), (league_club_reporter,), True),
            OutletRecord(3, (cup,), (), (cup_reporter,), True),
            OutletRecord(4, (foreign_comp,), (), (foreign_reporter,), True, scope=6),
        ),
    )
    sync(conn, snap, settings)
    assert set(queued(conn)) == {pyramid_reporter, league_club_reporter, cup_reporter}
    assert all(group == "b" for _, group in queued(conn).values())


@pytest.mark.parametrize("partial", ["outlets", "competitions"])
def test_journalist_coverage_partial_read_settles_upgrade_and_preserves_evidence(
    conn: sqlite3.Connection, settings: Settings, partial: str
) -> None:
    league, domestic, worldwide, cup, regular, fresh_home, fresh_foreign, second_league = range(
        7200, 7208
    )
    base = snapshot(
        media=[
            *media_world()[:2],
            *(
                media_person(uid, nation=2)
                for uid in (league, domestic, worldwide, cup, regular, second_league)
            ),
        ],
        fixture_counts={MY_LEAGUE_COMP: {MY_CLUB: 20, RIVAL: 20}, 9001: {MY_CLUB: 3}},
    )
    # The league's multiple reporters prevent static Group A promotion.
    covered = replace(
        base,
        outlets_read=True,
        outlets=(
            OutletRecord(1, (), (), (AWAY_REPORTER,), True, (1,)),
            OutletRecord(2, (MY_LEAGUE_COMP,), (), (league, second_league), True),
            OutletRecord(3, (), (WOMENS,), (domestic,), True),
            OutletRecord(4, (), (), (worldwide,), True, scope=6),
            OutletRecord(5, (9001,), (), (cup,), True),
            OutletRecord(6, (), (MY_CLUB,), (regular,), True),
        ),
    )
    sync(conn, covered, settings, save_mtime=100)
    assert set(queued(conn)) == {
        AWAY_REPORTER,
        league,
        second_league,
        domestic,
        worldwide,
        cup,
        regular,
    }
    assert player_row(conn, regular)["regular_journalist"] == 1
    conn.execute(
        "UPDATE sync_runs SET counts = json_remove(counts, '$.journalist_coverage_revision')"
    )
    assert sync_of_save(conn, base.meta.file_name, 100) is None

    extra = (media_person(fresh_home), media_person(fresh_foreign, nation=2))
    if partial == "outlets":
        unread = replace(covered, outlets=(), outlets_read=False, media=covered.media + extra)
        expected = {
            AWAY_REPORTER,
            league,
            second_league,
            domestic,
            worldwide,
            cup,
            regular,
            fresh_home,
        }
    else:
        unread = replace(
            covered,
            competitions_read=False,
            league_tables=(),
            fixture_counts={},
            media=tuple(m for m in covered.media if m.unique_id != regular) + extra,
            outlets=covered.outlets[:-1] + (OutletRecord(7, (), (), (fresh_foreign,), True, (1,)),),
        )
        expected = {AWAY_REPORTER, league, second_league, domestic, worldwide, fresh_foreign}
    sync(conn, unread, settings, save_mtime=100)
    assert set(queued(conn)) == expected
    assert player_row(conn, regular)["regular_journalist"] == 1
    assert sync_of_save(conn, base.meta.file_name, 100) is not None
    assert (
        conn.execute(
            "SELECT json_extract(counts, '$.journalist_coverage_revision')"
            " FROM sync_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        == 0
    )
    if partial == "outlets":
        # A recycled UID is a newly seen person and uses personal-nationality fallback.
        reused = replace(
            unread,
            media=tuple(
                replace(m, birth_date=date(1975, 1, 1)) if m.unique_id == HOME_REPORTER else m
                for m in unread.media
            ),
        )
        sync(conn, reused, settings)
        assert player_row(conn, HOME_REPORTER)["local_media"] == 1
        moved = replace(reused, managed_club_id=ABROAD)
        sync(conn, moved, settings)
        assert player_row(conn, HOME_REPORTER)["local_media"] == 0
        assert player_row(conn, fresh_home)["local_media"] == 0
        assert player_row(conn, fresh_foreign)["local_media"] == 1


def test_a_journalist_from_abroad_can_be_hand_picked(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    report = sync(conn, snapshot(world(), media=media_world()), settings)
    conn.execute("UPDATE players SET pin = 'b' WHERE unique_id = ?", (AWAY_REPORTER,))
    reclassify(conn, report.career.id, settings)
    assert jobs_of(conn)[AWAY_REPORTER] == ("initial", "b", "W07")  # a woman of 40: 40-43


def test_media_switches_and_reader_failures(conn: sqlite3.Connection, settings: Settings) -> None:
    report = sync(conn, snapshot(world(), media=media_world()), settings)
    s = set_override(conn, "media.journalists", False)
    reclassify(conn, report.career.id, s)
    assert HOME_REPORTER not in jobs_of(conn) and MY_PRESS in jobs_of(conn)
    s = set_override(conn, "media.journalists", True)
    reclassify(conn, report.career.id, s)
    # A sync whose media reader failed leaves them as they were.
    sync(conn, snapshot(world(), media=(), media_read=False), s)
    assert player_row(conn, HOME_REPORTER)["present"] == 1
    assert HOME_REPORTER in jobs_of(conn)
    # Gone from a save that was read: no longer drawn, as for anyone.
    sync(conn, snapshot(world(), media=media_world()[1:]), s)
    assert player_row(conn, HOME_REPORTER)["present"] == 0
    assert HOME_REPORTER not in jobs_of(conn)


def test_unread_staff_keep_precedence_over_media_until_a_complete_read(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import media_person

    overlap = media_person(COACH)
    sync(conn, snapshot(world(), staff=staff_world(), media=[overlap]), settings)
    coach_job = jobs_of(conn)[COACH]
    assert coach_job[:2] == ("initial", "a")

    media = [overlap, media_person(HOME_REPORTER)]
    report = sync(conn, snapshot(world(), staff_read=False, media=media), settings)
    coach = player_row(conn, COACH)
    assert (coach["is_staff"], coach["staff_job"], coach["media_role"]) == (
        1,
        "assistant manager",
        None,
    )
    assert (coach["group_name"], coach["tracked"], coach["present"]) == ("a", 1, 1)
    assert jobs_of(conn)[COACH] == coach_job
    assert queued(conn)[HOME_REPORTER] == ("initial", "b")
    assert report.counts["journalists"] == 1

    report = sync(conn, snapshot(world(), media=media), settings)
    coach = player_row(conn, COACH)
    assert (coach["is_staff"], coach["media_role"], coach["tracked"]) == (0, "journalist", 0)
    assert queued(conn)[COACH] == ("initial", "b")
    assert report.counts["journalists"] == 2


def test_assistant_tracks_media_age_bands_and_keeps_player_and_staff_identity(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import media_person

    uid = 7001
    assistant = media_person(uid, role="personal assistant", club_id=MY_CLUB, age=55)
    save = snapshot(world(), staff=staff_world(), media=[assistant])
    sync(conn, save, settings)
    assert jobs_of(conn)[uid] == ("initial", "a", "W10")
    conn.execute("DELETE FROM jobs WHERE unique_id = ?", (uid,))
    add_image(conn, uid, "a", RIVAL, "W10")
    sync(conn, save, settings)
    assert uid not in jobs_of(conn)  # Existing office portrait, even from another club.
    sync(conn, replace(save, media=(replace(assistant, age=61),)), settings)
    assert jobs_of(conn)[uid] == ("age", "a", "W12")

    for other in (MINE_OLD, COACH):
        sync(conn, replace(save, media=(replace(assistant, unique_id=other),)), settings)
        row = player_row(conn, other)
        assert row["media_role"] is None and row["is_staff"] == (other == COACH)


def test_club_support_contact_protection_and_apply_follow_staff_policy(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    liaison, spokesperson = 7101, 7102
    save = snapshot(
        media=[
            media_person(liaison, role="player liaison officer", club_id=MY_CLUB, age=55),
            media_person(spokesperson, role="supporter spokesperson", club_id=MY_CLUB, age=55),
        ],
    )
    settings = set_overrides(
        conn,
        {
            "facepacks.ignore_at_my_club": False,
            "media.journalists": False,
            "media.press_officers": False,
            "staff.include_human_manager": False,
        },
    )
    report = sync(conn, save, settings, photos=photo_scan({liaison}, {spokesperson}))
    for uid, reason in ((liaison, "game_photo"), (spokesperson, "facepack")):
        assert uid not in jobs_of(conn)
        assert json.loads(player_row(conn, uid)["why"]) == [{"code": reason}]

    settings = set_override(conn, "facepacks.ignore_at_my_club", True)
    reclassify(conn, report.career.id, settings)
    assert jobs_of(conn) == {
        liaison: ("initial", "a", "W10"),
        spokesperson: ("initial", "b", "W10"),
    }
    for uid, group in ((liaison, "a"), (spokesperson, "b")):
        row = player_row(conn, uid)
        assert (row["group_name"], row["tracked"], row["at_my_club"], row["local_media"]) == (
            group,
            1,
            1,
            1,
        )

    settings = set_override(conn, "staff.enabled", False)
    reclassify(conn, report.career.id, settings)
    assert jobs_of(conn) == {}
    settings = set_override(conn, "facepacks.ignore_at_my_club", False)
    assert manual.apply_players(
        conn, report.career.id, [liaison, spokesperson], settings
    ).queued == [liaison, spokesperson]
    assert {uid: player_row(conn, uid)["pin"] for uid in (liaison, spokesperson)} == {
        liaison: "a",
        spokesperson: "b",
    }
    manual.set_pin(conn, report.career.id, [liaison], "never", settings)
    assert liaison not in jobs_of(conn)


def test_incomplete_support_contacts_preserve_same_club_and_retire_old_club(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    liaison = media_person(7101, role="player liaison officer", club_id=MY_CLUB)
    spokesperson = media_person(7102, role="supporter spokesperson", club_id=MY_CLUB)
    journalist = media_person(7103)
    save = snapshot(media=[liaison, spokesperson, journalist])
    sync(conn, save, settings)

    incomplete = replace(save, media=(), support_contacts_read=False)
    report = sync(conn, incomplete, settings, save_mtime=100)
    assert report.counts["support_contacts"] == 2
    assert sync_of_save(conn, save.meta.file_name, 100) is not None
    assert (
        player_row(conn, spokesperson.unique_id)["present"],
        player_row(conn, journalist.unique_id)["present"],
    ) == (1, 0)
    assert spokesperson.unique_id in jobs_of(conn)

    switched = replace(incomplete, managed_club_id=RIVAL, media=(), media_read=False)
    sync(conn, switched, settings)
    for contact in (liaison, spokesperson):
        assert not player_row(conn, contact.unique_id)["present"]
        assert contact.unique_id not in jobs_of(conn)


def test_a_regular_journalist_pinned_to_a_is_tracked(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """Journalists seen around my club often go to group A and are tracked (2026-11-14)."""
    report = sync(conn, snapshot(world(), media=media_world()), settings)
    conn.execute("UPDATE players SET pin = 'a' WHERE unique_id = ?", (HOME_REPORTER,))
    reclassify(conn, report.career.id, settings)
    row = player_row(conn, HOME_REPORTER)
    assert (row["group_name"], row["tracked"]) == ("a", 1)
    assert jobs_of(conn)[HOME_REPORTER] == ("initial", "a", "W10")  # 55: 52-55
    # Drawn, then older: re-drawn for the new band though a journalist has no club.
    conn.execute("DELETE FROM jobs")
    add_image(conn, HOME_REPORTER, "a", None, "W10")
    conn.execute("UPDATE players SET age = 61 WHERE unique_id = ?", (HOME_REPORTER,))
    reclassify(conn, report.career.id, settings)
    assert jobs_of(conn)[HOME_REPORTER] == ("age", "a", "W12")  # 60 and over


# --- everyone drawn as a woman (user, 2026-11-14) ---------------------------------------------


def test_men_on_the_staff_take_the_staff_table(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import staff_member

    people = [staff_member(COACH + i, age=50, job="coach", female=False) for i in range(10)]
    sync(conn, snapshot(world(), staff=people), settings)
    jobs = jobs_of(conn)
    for s in people:
        assert player_row(conn, s.unique_id)["female"] == 0
        assert jobs[s.unique_id] == ("initial", "a", "W07")


def test_stored_gender_stays_when_the_people_reader_failed(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    from factories import staff_member

    sync(conn, snapshot(world(), staff=[staff_member(COACH, female=True)]), settings)
    sync(conn, snapshot(world(), staff=[staff_member(COACH)], media_read=False), settings)
    assert player_row(conn, COACH)["female"] == 1


def _legacy_ingest(
    conn: sqlite3.Connection, snap: Snapshot, settings: Settings, career: Career, sync_id: int
) -> IngestStats:
    """Materialize every person and club, as the sync before BUG-005 did.

    Each incoming record compares against the previous sync, including duplicate UIDs.
    SQL conflict resolution then gives the last player/staff record precedence.
    """
    from kitshot.core.records import (
        CLUB_CHANGE_NUMBERS,
        HUMAN_MANAGER_JOB,
        MediaRecord,
        StaffRecord,
    )
    from kitshot.core.traits import personality_to_json
    from kitshot.pipeline import sync_ingest as ingest

    cid, my_club, game_date = career.id, snap.managed_club_id, snap.meta.game_date
    old_people = {
        row["unique_id"]: ingest._PlayerRow(*row)
        for row in conn.execute(
            f"SELECT {', '.join(ingest._PlayerRow._fields)} FROM players WHERE career_id = ?",
            (cid,),
        )
    }
    leagues = None
    if not snap.competitions_read:
        old_clubs = {
            row["club_id"]: ingest._ClubRow(*row)
            for row in conn.execute(
                f"SELECT {', '.join(ingest._ClubRow._fields)} FROM clubs WHERE career_id = ?",
                (cid,),
            )
        }
        leagues = ingest._leagues_kept(conn, cid, my_club, old_clubs)
    leagues = leagues or ingest._leagues_read(snap, settings.eligibility)

    compare_roster = (
        bool(old_people)
        and my_club == career.previous_managed_club_id
        and (
            not game_date or not career.previous_game_date or game_date >= career.previous_game_date
        )
    )
    club_changes = dict.fromkeys(CLUB_CHANGE_NUMBERS, 0)
    arrivals = staff_arrivals = 0
    my_nation = snap.clubs[my_club].nation_id if my_club in snap.clubs else None
    players = {p.unique_id for p in snap.players}
    taken = players | {s.unique_id for s in snap.staff}
    rows = []
    for person in (*snap.players, *snap.staff, *snap.media):
        uid = person.unique_id
        old = old_people.get(uid)
        staff = isinstance(person, StaffRecord)
        media = isinstance(person, MediaRecord)
        if staff and uid in players:
            continue
        if media:
            if uid in taken or (not snap.staff_read and old and old.is_staff):
                continue
            taken.add(uid)
        club_id = person.club_id
        club = snap.clubs.get(club_id) if club_id is not None else None
        newgen, in_scope = ingest._identity(
            career, uid, old, not old_people, settings.eligibility, club
        )
        first_club = old.first_club_id if old else (club_id if old_people and not media else None)
        dob = ingest._iso(person.birth_date)
        at_my_club = my_club is not None and club_id == my_club
        joined = getattr(person, "club_join_date", None)
        row = {
            "career_id": cid,
            "unique_id": uid,
            "name": person.name,
            "birth_date": dob,
            "age": person.age,
            "height_cm": None,
            "ca": getattr(person, "ca", None) or 0,
            "pa": getattr(person, "pa", None),
            "is_goalkeeper": False,
            "strength": None,
            "club_id": club_id,
            "loan_parent_club_id": None,
            "home_grown_club_ids": "[]",
            "club_since": ingest._club_since(old, club_id, joined, game_date),
            "is_newgen": newgen,
            "in_scope": in_scope,
            "at_my_club": at_my_club,
            "in_my_league": club_id in leagues.league_clubs,
            "in_continental": club_id in leagues.continental_clubs,
            "first_club_id": first_club,
            "academy": False,
            "present": True,
            "first_seen_sync": sync_id,
            "last_seen_sync": sync_id,
            "personality": personality_to_json(getattr(person, "personality", None)),
            "is_staff": staff,
            "staff_job": None,
            "youth_team": False,
            "media_role": None,
            "local_media": False,
            "female": person.female,
            "nation": ingest._nation(person.nation, old),
            "fm_skin_tone": None,
            "fm_hair_colour": None,
        }
        if isinstance(person, PlayerRecord):
            same_person = old and (
                old.birth_date == dob if old.birth_date and dob else old.name == person.name
            )
            at_my_club |= (
                my_club is not None
                and settings.eligibility.loaned_out_at_my_club
                and person.loan_parent_club_id == my_club
            )
            if (
                at_my_club
                and old_people
                and not (old and old.present and old.at_my_club and not old.is_staff)
            ):
                arrivals += 1
            if compare_roster and my_club is not None:
                previous = (
                    old
                    if same_person and old.present and not old.is_staff and not old.media_role
                    else None
                )
                ingest._count_club_changes(club_changes, my_club, person, previous)
            female = old.female if old and old.female is not None else person.female
            gender_club = club
            if not gender_club or gender_club.gender == Gender.UNKNOWN:
                gender_club = snap.clubs.get(person.loan_parent_club_id)
            if gender_club and gender_club.gender != Gender.UNKNOWN:
                female = gender_club.gender == Gender.WOMEN
            elif female is None and old and old.club_id in snap.clubs:
                previous_gender = snap.clubs[old.club_id].gender
                if previous_gender != Gender.UNKNOWN:
                    female = previous_gender == Gender.WOMEN
            row.update(
                height_cm=person.height_cm,
                is_goalkeeper=person.is_goalkeeper,
                strength=person.strength,
                loan_parent_club_id=person.loan_parent_club_id,
                home_grown_club_ids=json.dumps(person.home_grown_club_ids),
                at_my_club=at_my_club,
                academy=bool(old and old.academy)
                or (
                    newgen
                    and my_club is not None
                    and (first_club == my_club or my_club in person.home_grown_club_ids)
                ),
                youth_team=club_id is not None
                and club_id == my_club
                and person.team_slot not in (None, 0),
                female=female,
                fm_skin_tone=person.fm_skin_tone
                if person.fm_skin_tone is not None
                else (old.fm_skin_tone if same_person else None),
                fm_hair_colour=person.fm_hair_colour
                if person.fm_hair_colour is not None
                else (old.fm_hair_colour if same_person else None),
            )
        elif isinstance(person, StaffRecord):
            row["staff_job"] = HUMAN_MANAGER_JOB if person.is_human_manager else person.job
            if person.female is None and not snap.media_read and old:
                row["female"] = old.female
            if at_my_club and old_people and not (old and old.present and old.at_my_club):
                staff_arrivals += 1
        else:
            local = (
                my_nation is not None and person.nation_id == my_nation
                if person.role == "journalist"
                else at_my_club
            )
            row.update(
                is_newgen=0,
                in_scope=1,
                in_my_league=0,
                in_continental=0,
                media_role=person.role,
                local_media=local,
            )
        rows.append(row)

    if rows:
        columns = rows[0].keys()
        assignments = ", ".join(
            f"{c} = excluded.{c}"
            for c in columns
            if c not in {"career_id", "unique_id", "first_seen_sync"}
        )
        conn.executemany(
            f"INSERT INTO players ({', '.join(columns)}) VALUES ({', '.join(':' + c for c in columns)})"
            f" ON CONFLICT (career_id, unique_id) DO UPDATE SET {assignments}",
            rows,
        )
    conn.execute(
        "UPDATE players SET present = 0 WHERE career_id = ? AND last_seen_sync != ?"
        + ("" if snap.staff_read else " AND is_staff = 0")
        + ("" if snap.media_read else " AND media_role IS NULL")
        + (" AND NOT (is_staff = 1 AND at_my_club = 0)" if leagues.kept else ""),
        (cid, sync_id),
    )
    conn.executemany(
        "INSERT INTO clubs (career_id, club_id, name, gender, nation_id, in_my_league, continental,"
        " reputation, league_id, league_offset) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (career_id, club_id) DO UPDATE SET name = excluded.name, gender = excluded.gender,"
        " nation_id = excluded.nation_id, in_my_league = excluded.in_my_league, continental = excluded.continental,"
        " reputation = excluded.reputation, league_id = excluded.league_id, league_offset = excluded.league_offset",
        (
            (
                cid,
                c.club_id,
                c.name,
                c.gender.value,
                c.nation_id,
                c.club_id in leagues.league_clubs,
                c.club_id in leagues.continental_clubs,
                c.reputation,
                *leagues.ladder_clubs.get(c.club_id, (None, None)),
            )
            for c in snap.clubs.values()
        ),
    )
    return IngestStats(
        not old_people,
        len(leagues.league_clubs),
        len(leagues.continental_clubs),
        arrivals,
        staff_arrivals,
        leagues.scopes,
        club_changes,
    )


def _full_upsert_sync(
    conn: sqlite3.Connection,
    snap: Snapshot,
    settings: Settings,
    *,
    photos: PhotoScan | None = None,
    read_settings: Callable[[], Settings] | None = None,
) -> SyncReport:
    """Run the legacy full-upsert/full-classify transaction on a separate reference DB."""
    from kitshot.persistence import jobs, league_stats, photo_index
    from kitshot.pipeline import reclassification
    from kitshot.pipeline import sync as sync_module

    with db.transaction(conn):
        scanned_paths = settings.paths
        if read_settings is not None:
            settings = read_settings()
        career, warnings = sync_module.resolve_career(conn, snap, settings)
        if photos is not None and settings.paths == scanned_paths:
            sync_module.apply_photo_scan(conn, photos, settings, syncing_career=career.id)
        save_file, build, game_date = snap.meta.file_name, snap.meta.build, snap.meta.game_date
        sync_id = conn.execute(
            "INSERT INTO sync_runs (career_id, started_at, save_file, build, game_date)"
            " VALUES (?, ?, ?, ?, ?)",
            (career.id, jobs.now(), save_file, build, game_date.isoformat() if game_date else None),
        ).lastrowid
        assert sync_id is not None
        stats = _legacy_ingest(conn, snap, settings, career, sync_id)
        league_stats.store(
            conn,
            career.id,
            league_stats.collect(
                conn,
                career.id,
                stats.scopes,
                ignore_at_my_club=settings.facepacks.ignore_at_my_club,
            ),
            game_date,
        )
        result = reclassification.classify_and_plan(conn, career.id, settings)
        counts = sync_module._counts(conn, career.id, snap)
        conn.execute(
            "UPDATE sync_runs SET finished_at = ?, counts = ? WHERE id = ?",
            (
                jobs.now(),
                json.dumps(
                    {
                        **counts,
                        "club_changes": stats.club_changes,
                        "agent_exposure_revision": 1,
                        "journalist_coverage_revision": int(
                            snap.media_read and snap.outlets_read and snap.competitions_read
                        ),
                    }
                ),
                sync_id,
            ),
        )
        # These fixtures all have a managed men's club in a known league.
        managed = snap.clubs[snap.managed_club_id]
        assert settings.eligibility.counts(managed.gender) and stats.my_league_clubs
        if status := photo_index.status(conn):
            warnings.extend(status.warnings)
        return SyncReport(
            dry_run=False,
            career=career,
            save_file=save_file,
            build=build,
            game_date=game_date,
            managed_club=managed.name,
            managed_club_gender=managed.gender.value,
            my_league_clubs=stats.my_league_clubs,
            continental_clubs=stats.continental_clubs,
            counts=counts,
            enqueued=Counter((a.job.kind, a.job.group.value) for a in result.plan.enqueue),
            updated=len(result.plan.update),
            cancelled=len(result.plan.cancel),
            queue=sync_module.queue_preview(conn, career.id, 20),
            warnings=[*warnings, *snap.meta.warnings],
            new_at_my_club=stats.arrivals_at_my_club,
            new_staff=stats.staff_arrivals,
            leagues=league_stats.found_leagues(conn, career.id),
            club_changes=stats.club_changes,
        )


def _compare_ingested_state(actual: sqlite3.Connection, reference: sqlite3.Connection) -> None:
    for table, order in (
        ("careers", "id"),
        ("players", "unique_id"),
        ("clubs", "club_id"),
        ("league_stats", "scope"),
        ("jobs", "id"),
        ("sync_runs", "id"),
    ):
        columns = [row[1] for row in actual.execute(f"PRAGMA table_info({table})")]
        if table == "careers":
            columns.remove("updated_at")
            columns.remove("last_save_mtime")
        elif table == "players":
            columns.remove("last_seen_sync")
        sql = f"SELECT {', '.join(columns)} FROM {table} ORDER BY {order}"
        assert actual.execute(sql).fetchall() == reference.execute(sql).fetchall(), table


def test_diff_writes_match_full_upserts_across_incomplete_and_changed_saves(
    conn: sqlite3.Connection, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from factories import media_person

    from kitshot.core.records import CompetitionRules, DivisionList, LeagueTableRecord
    from kitshot.persistence import jobs

    monkeypatch.setattr(jobs, "now", lambda: "2026-03-01T12:00:00+00:00")
    settings = replace(
        settings,
        eligibility=replace(
            settings.eligibility, continental_competition_ids=frozenset({CONTINENTAL_COMP})
        ),
    )
    conn.executescript("""
        CREATE TEMP TABLE writes (kind TEXT, uid INTEGER);
        CREATE TEMP TRIGGER player_write BEFORE INSERT ON players BEGIN
            INSERT INTO writes VALUES ('person', NEW.unique_id); END;
        CREATE TEMP TRIGGER absent_write AFTER UPDATE OF present ON players WHEN NEW.present = 0 BEGIN
            INSERT INTO writes VALUES ('absent', NEW.unique_id); END;
        CREATE TEMP TRIGGER club_write BEFORE INSERT ON clubs BEGIN
            INSERT INTO writes VALUES ('club', NEW.club_id); END;
    """)
    veteran = player(MINE_OLD, age=29)
    star = player(STAR_ELSEWHERE, club_id=ABROAD, ca=190, pa=195)
    prospects = [player(NEWGEN + 1000 + i, ca=90 + i, pa=110 + i, club_id=RIVAL) for i in range(9)]
    failed_uid = NEWGEN + 10
    # Each pin and worker job belongs to a different person.
    picks = [
        player(ABROAD_LOW, club_id=ABROAD),
        player(RIVAL_C, club_id=RIVAL),
        player(CONT_NEWGEN, club_id=CONTINENTAL),
        player(ABROAD_A, club_id=ABROAD, ca=165),
        player(failed_uid, club_id=ABROAD, ca=180),
    ]
    returning = player(MINE_NEW)
    mover = player(RIVAL_NEWGEN, club_id=ABROAD)
    coach = staff_member(COACH)
    manager = staff_member(RIVAL_MANAGER, club_id=RIVAL, job="manager")
    reporter = media_person(HOME_REPORTER)
    lower = MY_LEAGUE_COMP + 10
    first = snapshot(
        [veteran, star, *prospects, *picks, returning, mover],
        staff=[coach, manager],
        media=[reporter],
        competition_rules=CompetitionRules(
            division_lists=(DivisionList(1, False, (MY_LEAGUE_COMP, lower)),)
        ),
        tables=(
            LeagueTableRecord(MY_LEAGUE_COMP, (MY_CLUB, RIVAL)),
            LeagueTableRecord(lower, (RIVAL_2,)),
        ),
    )
    missing = replace(
        first,
        players=tuple(p for p in first.players if p.unique_id != MINE_NEW),
        staff=(),
        media=(),
        staff_read=False,
        media_read=False,
    )
    leagues_kept = replace(
        missing,
        staff_read=True,
        competitions_read=False,
        league_tables=(),
        fixture_counts={},
        competition_rules=None,
    )
    loan = replace(
        mover,
        club_id=MY_CLUB,
        loan_parent_club_id=ABROAD,
        team_slot=1,
        ca=145,
        pa=160,
        personality=PLAIN_PERSONALITY,
        fm_skin_tone=12,
        fm_hair_colour=3,
    )
    changed = replace(
        first,
        meta=replace(first.meta, game_date=date(2031, 3, 1)),
        # The last copy of the star restores his previous facts.
        players=tuple(replace(p, age=34) if p == veteran else p for p in first.players[:-1])
        + (loan, replace(star, ca=1), star),
        staff=(replace(coach, job="head coach"), manager),
        media=(replace(reporter, name="Renamed Reporter"),),
        clubs={
            **first.clubs,
            RIVAL_2: replace(first.clubs[RIVAL_2], name="Promoted", reputation=2100),
        },
        league_tables=(LeagueTableRecord(MY_LEAGUE_COMP, (MY_CLUB, RIVAL, RIVAL_2)),),
        fixture_counts={CONTINENTAL_COMP: {MY_CLUB: 6, CONTINENTAL: 6}},
    )
    all_people = {p.unique_id for p in (*first.players, *first.staff, *first.media)}
    with closing(connect(":memory:")) as reference:

        def check(
            snap: Snapshot,
            people: set[int],
            absent: set[int],
            clubs: set[int],
            *,
            photos: PhotoScan | None = None,
            read_latest: bool = False,
        ) -> SyncReport:
            conn.execute("DELETE FROM writes")
            before = dict(conn.execute("SELECT unique_id, last_seen_sync FROM players"))
            result = sync(
                conn,
                snap,
                settings,
                photos=photos,
                read_settings=(lambda: load_settings(conn)) if read_latest else None,
            )
            expected = _full_upsert_sync(
                reference,
                snap,
                settings,
                photos=photos,
                read_settings=(lambda: load_settings(reference)) if read_latest else None,
            )
            assert result == expected
            _compare_ingested_state(conn, reference)
            writes = [tuple(r) for r in conn.execute("SELECT kind, uid FROM writes")]
            wanted = [
                (kind, uid)
                for kind, ids in (("person", people), ("absent", absent), ("club", clubs))
                for uid in ids
            ]
            assert sorted(writes) == sorted(wanted)
            sync_id = conn.execute("SELECT MAX(id) FROM sync_runs").fetchone()[0]
            for uid, last_seen in conn.execute("SELECT unique_id, last_seen_sync FROM players"):
                assert last_seen == (sync_id if uid in people else before[uid])
            return result

        check(first, all_people, set(), set(first.clubs))
        for state in (conn, reference):
            for uid, pin in [
                (mover.unique_id, "a"),
                (ABROAD_LOW, "b"),
                (RIVAL_C, "c"),
                (CONT_NEWGEN, "never"),
            ]:
                manual.set_pin(state, 1, [uid], pin, settings, now=123)
            for uid in (MINE_OLD, mover.unique_id):
                group, image_club, band = state.execute(
                    "SELECT group_name, target_club_id, target_band FROM jobs WHERE unique_id = ?"
                    " AND status = 'queued'",
                    (uid,),
                ).fetchone()
                add_image(state, uid, group, image_club, band)
            assert (
                state.execute(
                    "UPDATE jobs SET status = 'running' WHERE unique_id = ? AND status = 'queued'",
                    (ABROAD_A,),
                ).rowcount
                == 1
            )
            failed_id = state.execute(
                "SELECT id FROM jobs WHERE unique_id = ? AND status = 'queued'", (failed_uid,)
            ).fetchone()[0]
            assert jobs.send_to_review(state, failed_id, "QC failed")
        check(first, set(), set(), set())
        check(missing, set(), {MINE_NEW}, set())
        check(replace(leagues_kept, staff_read=False), set(), set(), set())
        # The club staff reader recovered, while competitions and media are still unread.
        check(leagues_kept, set(), {COACH}, set())
        assert player_row(conn, COACH)["present"] == 0
        assert (
            player_row(conn, RIVAL_MANAGER)["present"]
            == player_row(conn, HOME_REPORTER)["present"]
            == 1
        )
        check(leagues_kept, set(), set(), set())
        report = check(
            changed,
            {MINE_NEW, MINE_OLD, RIVAL_NEWGEN, COACH, HOME_REPORTER, CONT_NEWGEN},
            set(),
            {MY_CLUB, CONTINENTAL, RIVAL_2},
        )
        assert report.club_changes["loan_arrivals"] == 1 and report.club_changes["new_players"] == 1
        club_state = conn.execute(
            "SELECT name, reputation, in_my_league, league_id, league_offset FROM clubs WHERE club_id = ?",
            (RIVAL_2,),
        ).fetchone()
        assert tuple(club_state) == ("Promoted", 2100, 1, MY_LEAGUE_COMP, 0)
        assert report.continental_clubs == 2
        assert player_row(conn, MINE_NEW)["present"] == 1
        assert player_row(conn, MINE_OLD)["club_since"] == "2026-03-01"
        assert player_row(conn, RIVAL_NEWGEN)["club_since"] == "2031-03-01"
        assert queued(conn)[MINE_OLD] == ("age", "a")
        assert queued(conn)[RIVAL_NEWGEN] == ("kit", "a")
        assert set(
            map(tuple, conn.execute("SELECT unique_id, pin FROM players WHERE pin IS NOT NULL"))
        ) == {(RIVAL_NEWGEN, "a"), (ABROAD_LOW, "b"), (RIVAL_C, "c"), (CONT_NEWGEN, "never")}
        assert set(
            map(
                tuple,
                conn.execute(
                    "SELECT unique_id, status, manual FROM jobs WHERE unique_id IN (?, ?, ?)"
                    " AND status != 'cancelled'",
                    (ABROAD_LOW, ABROAD_A, failed_uid),
                ),
            )
        ) == {(ABROAD_LOW, "queued", 1), (ABROAD_A, "running", 0), (failed_uid, "failed", 0)}
        check(changed, set(), set(), set())

        # Settings saved since parsing and fresh photo coverage affect untouched people.
        assert STAR_ELSEWHERE not in queued(conn)
        for state in (conn, reference):
            set_overrides(
                state,
                {
                    **MANUAL,
                    "eligibility.continental_competition_ids": [CONTINENTAL_COMP],
                    "cutoffs.mode": "auto",
                    "no_photo.enabled": True,
                },
            )
        check(changed, set(), set(), set(), photos=photo_scan(set()), read_latest=True)
        assert queued(conn)[STAR_ELSEWHERE] == ("initial", "a")
        settings = load_settings(conn)
        check(changed, set(), set(), set(), photos=photo_scan({STAR_ELSEWHERE}, version="v2"))
        assert STAR_ELSEWHERE not in queued(conn)

        # A measured cutoff moves for the runner-up although his saved facts are unchanged.
        runner_up = prospects[-2].unique_id
        assert queued(conn)[runner_up] == ("initial", "c")
        reduced = replace(
            changed,
            players=tuple(
                replace(p, ca=1, pa=1) if p == prospects[-1] else p for p in changed.players
            ),
        )
        check(reduced, {prospects[-1].unique_id}, set(), set())
        assert queued(conn)[runner_up] == ("initial", "b")

        new_club = replace(reduced, managed_club_id=RIVAL)
        report = check(
            new_club,
            {
                MINE_OLD,
                MINE_NEW,
                RIVAL_NEWGEN,
                COACH,
                RIVAL_MANAGER,
                CONT_NEWGEN,
                RIVAL_C,
                *(p.unique_id for p in prospects),
            },
            set(),
            {MY_CLUB, CONTINENTAL},
        )
        assert report.career.previous_managed_club_id == MY_CLUB
        assert not any(report.club_changes.values())


def test_duplicate_snapshot_uid_uses_the_final_row_even_when_it_restores_original_facts(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    original = player(MINE_NEW)
    edited = replace(original, ca=170, name="Last player")
    coach = staff_member(COACH)
    promoted = replace(coach, job="head coach")
    sync(conn, snapshot([original], staff=[coach]), settings)
    sync(conn, snapshot([edited, original], staff=[promoted, coach]), settings)
    for uid in (MINE_NEW, COACH):
        assert player_row(conn, uid)["last_seen_sync"] == 1
    sync(conn, snapshot([original, edited], staff=[coach, promoted]), settings)
    assert player_row(conn, MINE_NEW)["name"] == edited.name
    assert player_row(conn, COACH)["staff_job"] == promoted.job


@pytest.mark.parametrize("worker_during", ["ingest", "shortlist"])
def test_worker_progress_keeps_off_lock_ingest_and_replans_only_changed_people(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, worker_during: str
) -> None:
    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs, publication
    from kitshot.persistence.sheet_store import select_sheet
    from kitshot.pipeline import reclassification
    from kitshot.pipeline import sync as sync_module

    monkeypatch.setattr(jobs, "now", lambda: "2026-03-01T12:00:00+00:00")
    snap = snapshot(world())
    path = tmp_path / "state.db"

    def worker_progress(worker: sqlite3.Connection) -> None:
        career = jobs.load_career(worker)
        assert career is not None
        ready = {job.unique_id: job for job in jobs.queued_jobs(worker, career.id, JobFilter())}
        if MINE_NEW in ready:
            job = jobs.claim(worker, career.id, ready[MINE_NEW])
            version, _ = jobs.allocate_sheet(
                worker, career, job, settings.body, settings.personality.weight
            )
            with db.transaction(worker):
                # A picture completed for an earlier kit now needs a redraw.
                add_image(worker, MINE_NEW, job.group, RIVAL, job.target_band)
                select_sheet(worker, career.id, MINE_NEW, version)
        if RIVAL_C in ready:
            jobs.claim(worker, career.id, ready[RIVAL_C])
        if RIVAL_NEWGEN in ready:
            assert jobs.send_to_review(worker, ready[RIVAL_NEWGEN].id, "quality check failed")
        with db.transaction(worker):
            publication.mark_worker_due(worker, career.id)  # A commit on EVERY preparation attempt.

    with (
        closing(connect(path)) as conn,
        closing(connect(path, busy_timeout_ms=0)) as worker,
        closing(connect(":memory:")) as reference,
    ):
        assert sync(conn, snap, settings) == _full_upsert_sync(reference, snap, settings)
        worker_progress(reference)
        expected = _full_upsert_sync(reference, snap, settings)
        prepare = sync_module.prepare_ingest
        candidates = reclassification.sync_candidates
        classify = reclassification.classify_and_plan
        attempts = 0
        replanned = []

        def prepare_with_worker(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            with db.transaction(worker):  # Would fail if prepare_ingest held BEGIN IMMEDIATE.
                pass
            if worker_during == "ingest":
                worker_progress(worker)
            return prepare(*args, **kwargs)

        def candidates_with_worker(*args):
            result = candidates(*args)
            if worker_during == "shortlist":
                worker_progress(worker)
            return result

        def classify_changed(*args, only=None, **kwargs):
            assert only is not None  # No full-roster fallback inside the write transaction.
            replanned.append(set(only))
            return classify(*args, only=only, **kwargs)

        monkeypatch.setattr(sync_module, "prepare_ingest", prepare_with_worker)
        monkeypatch.setattr(reclassification, "sync_candidates", candidates_with_worker)
        monkeypatch.setattr(reclassification, "classify_and_plan", classify_changed)
        actual = sync(conn, snap, settings)
        assert attempts == 1
        assert replanned == [{MINE_NEW, RIVAL_NEWGEN, RIVAL_C}]
        assert actual == expected
        assert actual.enqueued == {("kit", "a"): 1}
        assert player_row(conn, MINE_NEW)["active_traits_version"] == 1
        _compare_ingested_state(conn, reference)


@pytest.mark.parametrize("change", ["publication", "image_target", "raw_player"])
def test_concurrent_commit_must_have_evidence_of_worker_progress_to_keep_preparation(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from kitshot.persistence import publication
    from kitshot.pipeline import reclassification

    snap = snapshot(world())
    path = tmp_path / "state.db"
    with closing(connect(path)) as conn, closing(connect(path, busy_timeout_ms=0)) as editor:
        first = sync(conn, snap, settings)
        band = conn.execute(
            "SELECT target_band FROM jobs WHERE unique_id = ?", (MINE_NEW,)
        ).fetchone()[0]
        add_image(conn, MINE_NEW, "a", MY_CLUB, band)
        preview = reclassification.sync_candidates
        attempts = 0

        def concurrent_progress(*args):
            nonlocal attempts
            prepared = preview(*args)
            attempts += 1
            if attempts == 1:
                with db.transaction(editor):
                    if change == "publication":
                        # No change to per-person planning inputs.
                        publication.mark_pending(editor)
                    elif change == "image_target":
                        # No change in aggregate counts, only an image planner input.
                        editor.execute(
                            "UPDATE images SET club_id = ? WHERE unique_id = ?", (RIVAL, MINE_NEW)
                        )
                    else:
                        # No worker evidence. The saved facts must be checked again.
                        editor.execute("UPDATE players SET ca=1 WHERE unique_id = ?", (MINE_NEW,))
            return prepared

        monkeypatch.setattr(reclassification, "sync_candidates", concurrent_progress)
        report = sync(conn, snap, settings)
        assert attempts == (2 if change == "raw_player" else 1)
        assert player_row(conn, MINE_NEW)["ca"] == 60
        assert report.enqueued == ({("kit", "a"): 1} if change == "image_target" else {})
        assert report.counts == first.counts


def test_human_manager_lock_survives_sync_and_unlock_replans(conn, settings, tmp_path):
    from kitshot.pipeline import manager_portrait

    current = replace(
        settings,
        paths=replace(settings.paths, data_dir=tmp_path),
        staff=replace(settings.staff, include_human_manager=True),
    )
    staff = staff_world()
    career = sync(conn, snapshot(world(), staff=staff), current).career
    add_image(conn, ME, "a", MY_CLUB, "W07")
    (tmp_path / "chosen.png").touch()
    image = conn.execute(
        """UPDATE images SET check_result='{"passed":true}', master_path='chosen.png'
           WHERE unique_id=? RETURNING id""",
        (ME,),
    ).fetchone()[0]
    manager_portrait.keep(conn, career.id, ME, image, current)
    older = [replace(s, age=60) if s.unique_id == ME else s for s in staff]
    sync(conn, snapshot(world(), staff=older), current)
    assert ME not in jobs_of(conn)
    assert conn.execute("SELECT image_id FROM portrait_locks").fetchone()[0] == image
    manager_portrait.unlock(conn, career.id, ME, current)
    assert jobs_of(conn)[ME][:2] == ("age", "a")
    manager_portrait.keep(conn, career.id, ME, image, current)
    assert tuple(
        conn.execute(
            "SELECT status, error FROM jobs WHERE unique_id=? ORDER BY id DESC LIMIT 1", (ME,)
        ).fetchone()
    ) == ("cancelled", "portrait locked")


def test_unchanged_ingest_skips_retention_classification_and_image_io(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    settings = replace(settings, paths=replace(settings.paths, data_dir=data_dir))
    snap = snapshot(world())
    sync(conn, snap, settings)
    add_image(conn, MINE_OLD, "a", MY_CLUB, "W08")
    conn.execute(
        "UPDATE images SET retention_owner=(SELECT id FROM portrait_retention_owners"
        " WHERE career_id=1 AND unique_id=? AND current_identity=1), apply_seq=1,"
        " master_path='masters/career/person/v001.png', applied_at='0'",
        (MINE_OLD,),
    )
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        with portrait_io(monkeypatch, data_dir) as operations:
            sync(conn, snap, settings)
    finally:
        conn.set_trace_callback(None)
    assert not operations
    assert not any("FROM images WHERE retention_owner" in query for query in statements)
    assert not any("portrait_cleanup" in query for query in statements)
