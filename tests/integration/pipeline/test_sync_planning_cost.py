"""Post-parse planning parity, off-lock conflict handling and deterministic work budgets."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from factories import MY_CLUB, MY_LEAGUE_COMP, NEWGEN, RIVAL, player, snapshot, staff_member
from support.sync_planning import (
    WriteCountingConnection,
    assert_equivalent,
    compare_run,
    database_state,
    paired_databases,
    workload,
)

from kitshot.datasource.photos import PhotoScan
from kitshot.persistence import db, photo_index, publication
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import reclassification, sync


def add_portraits(conn):
    conn.execute("""INSERT INTO images(career_id,unique_id,version,reason,group_name,model,
                        prompt,negative_prompt,seed,is_current,created_at)
                    VALUES(1,8001,1,'initial','a','fake','','',71,1,'then')""")
    conn.execute("INSERT INTO portrait_locks VALUES (1,8001,last_insert_rowid(),'then')")
    conn.execute("""INSERT INTO custom_portraits(career_id,unique_id,digest,updated_at,png)
                    VALUES (1,1001,'custom','then',X'01')""")
    conn.execute("DELETE FROM jobs WHERE unique_id IN (?, ?)", (NEWGEN + 1, NEWGEN + 2))


def test_count_top_level_writes_with_repeated_bindings_and_trigger_fanout(tmp_path):
    import sqlite3

    with closing(db.connect(tmp_path / "count.db")) as conn:
        conn.executescript("""
            CREATE TABLE batch(value INTEGER);
            CREATE TABLE effects(value INTEGER);
            CREATE TABLE unique_rows(value INTEGER UNIQUE);
            CREATE TRIGGER first_effect AFTER INSERT ON batch BEGIN
                INSERT INTO effects VALUES(NEW.value);
            END;
            CREATE TRIGGER second_effect AFTER INSERT ON batch BEGIN
                INSERT INTO effects VALUES(NEW.value);
            END;
        """)
        writes = Counter()
        measured = WriteCountingConnection(conn, writes)
        sql = "INSERT INTO batch VALUES(?)"
        measured.execute(sql, (1,)).execute(sql, (1,))
        measured.executemany(sql, ((1,) for _ in range(3)))
        cur = measured.cursor()
        cur.executemany(sql, [(1,), (2,)])
        cur.executemany(sql, [])
        # Multi-row and zero-row writes are both one top-level statement.
        cur.execute("UPDATE batch SET value=3 WHERE value=1")
        cur.execute("DELETE FROM batch WHERE value=-1")
        with pytest.raises(sqlite3.IntegrityError):
            cur.executemany("INSERT INTO unique_rows VALUES(?)", [(1,), (1,), (2,)])
        assert writes == {"batch": 9, "unique_rows": 1}
        assert conn.execute("SELECT COUNT(*) FROM effects").fetchone()[0] == 14
        assert conn.execute("SELECT COUNT(*) FROM batch WHERE value=3").fetchone()[0] == 6


@pytest.mark.parametrize("case", ["first", "unchanged", "sparse", "full"])
def test_full_roster_reference_and_work_bounds(tmp_path, config_file, case):
    with paired_databases(
        tmp_path,
        config_file,
        populated=case != "first",
        decorate=add_portraits if case in {"sparse", "full"} else None,
    ) as (actual, reference, settings):
        snap = workload(case)
        expected = compare_run(reference, snap, settings, reference=True, with_table=True)
        result = compare_run(actual, snap, settings, with_table=True)
        assert_equivalent(expected, result)
        count = len(snap.players) + len(snap.staff)
        if case == "first":
            assert len(result.actions.enqueue) >= 2
            assert result.work.classified["plan"] == count
            assert 0 < result.work.write_statements["players"] <= 2 * count
        elif case == "unchanged":
            assert result.actions.empty
            assert all(
                result.work.write_statements[table] == 0 for table in ("players", "clubs", "jobs")
            )
            assert result.work.classified["plan"] == 0
            # The original candidate projection returned 51 columns for each roster row.
            assert result.work.roster_rows["prepare"] <= count
            assert 0 < result.work.roster_cells["prepare"] <= 37 * count
            assert result.work.classified["candidates"] <= count
            assert result.work.roster_rows["candidates"] <= count
            assert 0 < result.work.roster_cells["candidates"] <= 32 * count
            assert expected.work.roster_cells["plan"] > 0
            assert expected.work.classified["plan"] == count
        elif case == "sparse":
            assert 0 < result.work.write_statements["players"] < count // 3
            assert result.report.new_at_my_club > 0
            assert (
                actual.execute("SELECT present FROM players WHERE unique_id=8002").fetchone()[0]
                == 1
            )
        else:
            assert result.report.career.previous_managed_club_id != snap.managed_club_id
            assert result.work.classified["plan"] >= count


def test_league_cut_change_requeues_unchanged_player(tmp_path, config_file):
    with paired_databases(tmp_path, config_file, populated=False) as (actual, reference, _):
        settings = set_overrides(actual, {"cutoffs.mode": "auto"}, config_file)
        players = [player(NEWGEN + i, ca=50 + i, pa=70 + i, club_id=RIVAL) for i in range(1, 10)]
        sync.run_sync(actual, snapshot(players), settings, save_file="career.fm")
        runner = players[-2].unique_id
        assert (
            actual.execute(
                "SELECT group_name FROM players WHERE unique_id=?", (runner,)
            ).fetchone()[0]
            == "b"
        )
        actual.backup(reference)
        players[-1] = replace(players[-1], ca=40, pa=50)
        snap = snapshot(players)
        expected = compare_run(reference, snap, settings, reference=True)
        assert_equivalent(expected, compare_run(actual, snap, settings))
        row = actual.execute(
            "SELECT group_name, last_seen_sync FROM players WHERE unique_id=?", (runner,)
        ).fetchone()
        assert tuple(row) == ("a", 1)


def test_seasonal_period_stamps_and_orders_redraws(tmp_path, config_file):
    with paired_databases(tmp_path, config_file, populated=False) as (actual, reference, _):
        settings = set_overrides(actual, {"outfits.seasonal": True}, config_file)
        first = date(2026, 8, 1)
        staff = [staff_member(uid, job="chief scout") for uid in (8001, 8002)]
        snap = replace(
            snapshot(game_date=first, staff=staff, fixture_seasons={MY_LEAGUE_COMP: 2026}),
            fixture_bounds={MY_LEAGUE_COMP: (first, date(2027, 5, 28))},
        )
        sync.run_sync(actual, snap, settings, save_file="career.fm")
        actual.execute(
            """INSERT INTO images(career_id,unique_id,version,reason,group_name,
            club_id,age_band,model,prompt,negative_prompt,seed,is_current,created_at,outfit_period)
            SELECT career_id,unique_id,1,'initial',group_name,?,target_band,'m','','',1,1,'then',
            CASE WHEN unique_id=8001 THEN '2026:0/2' END FROM jobs WHERE unique_id IN (8001,8002)""",
            (MY_CLUB,),
        )
        actual.execute("UPDATE jobs SET status='done' WHERE unique_id IN (8001,8002)")
        actual.backup(reference)
        second = replace(snap, meta=replace(snap.meta, game_date=date(2027, 2, 1)))
        expected = compare_run(reference, second, settings, reference=True)
        result = compare_run(actual, second, settings)
        assert_equivalent(expected, result)
        assert [(action.unique_id, action.job.kind) for action in result.actions.enqueue] == [
            (8001, "redraw")
        ]
        assert (
            actual.execute("SELECT outfit_period FROM images WHERE unique_id=8002").fetchone()[0]
            == "2026:1/2"
        )


def test_incomplete_photo_refresh_preserves_known_mappings(tmp_path, config_file):
    with paired_databases(tmp_path, config_file, populated=True) as (actual, reference, settings):
        snap = workload("unchanged")
        complete = {"configs": []}
        partial = {**complete, "facepack_incomplete": True}
        photos = PhotoScan(partial, None, "incomplete synthetic scan", complete)
        before = database_state(actual)["photos"]
        with patch.object(photo_index, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 6, 1, tzinfo=UTC)
            for scan in (photos, PhotoScan(complete, None, base_state=partial)):
                expected = compare_run(reference, snap, settings, reference=True, photos=scan)
                result = compare_run(actual, snap, settings, photos=scan)
                assert_equivalent(expected, result)
                assert result.tables["photos"] == before and len(before) == 2
                assert photo_index.status(actual).facepack_complete == (scan is not photos)


@pytest.mark.parametrize("defect", ["drop", "reorder"])
def test_oracle_rejects_dropped_and_reordered_actions(tmp_path, config_file, monkeypatch, defect):
    # Inject the defect into the executed candidate plan, including its SQLite writes.
    with paired_databases(tmp_path, config_file, populated=True, decorate=add_portraits) as (
        actual,
        reference,
        settings,
    ):
        snap = workload("unchanged")
        expected = compare_run(reference, snap, settings, reference=True)
        assert [action.unique_id for action in expected.actions.enqueue] == [NEWGEN + 2, NEWGEN + 1]
        plan = reclassification.plan

        def faulty(states):
            result = plan(states)
            assert len(result.enqueue) >= 2
            return replace(
                result, enqueue=result.enqueue[1:] if defect == "drop" else result.enqueue[::-1]
            )

        apply = reclassification.classify_and_plan

        def apply_faulty(*args, **kwargs):
            with patch.object(reclassification, "plan", faulty):
                return apply(*args, **kwargs)

        monkeypatch.setattr(reclassification, "classify_and_plan", apply_faulty)
        corrupted = compare_run(actual, snap, settings)
        with pytest.raises(AssertionError, match="ordered job actions"):
            assert_equivalent(expected, corrupted)
        assert corrupted.tables["jobs"] != expected.tables["jobs"]


def edit_while_preparing(conn, mode, attempt):
    with db.transaction(conn):
        if mode == "worker":
            conn.execute("UPDATE jobs SET status='done',updated_at='finished' WHERE unique_id=1001")
            conn.execute("""INSERT INTO images(career_id, unique_id, version, reason, group_name,
                        model, prompt, negative_prompt, seed, is_current, created_at)
                        VALUES (1,1001,1,'initial','a','test','','',51,1,'finished')""")
            publication.mark_worker_due(conn, 1)
        elif mode == "settings":
            conn.execute("""INSERT OR REPLACE INTO settings(key,value,updated_at)
                            VALUES ('staff.enabled','false','edited')""")
        else:
            conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (1000 + attempt,))
            conn.execute("DELETE FROM jobs WHERE unique_id=?", (NEWGEN + attempt,))


@pytest.mark.parametrize(
    ("mode", "edits"), [("worker", 1), ("settings", 1), ("roster", 1), ("roster", 2)]
)
def test_off_lock_edits_match_serial_full_plan(tmp_path, config_file, monkeypatch, mode, edits):
    with (
        paired_databases(tmp_path, config_file, populated=True) as (actual, reference, settings),
        closing(db.connect(tmp_path / "actual.db", busy_timeout_ms=0)) as independent,
    ):
        for attempt in range(1, edits + 1):
            edit_while_preparing(reference, mode, attempt)
        latest = load_settings(reference, config_file)
        expected = compare_run(reference, workload("sparse"), latest, reference=True)
        preview = reclassification.sync_candidates
        attempts = []

        def interleave(*args):
            candidates = preview(*args)
            attempts.append(len(attempts) + 1)
            if len(attempts) <= edits:
                # Zero busy timeout makes an unintended write lock fail deterministically.
                edit_while_preparing(independent, mode, attempts[-1])
            return candidates

        monkeypatch.setattr(reclassification, "sync_candidates", interleave)
        result = compare_run(
            actual,
            workload("sparse"),
            settings,
            read_settings=lambda: load_settings(actual, config_file),
        )
        assert_equivalent(expected, result)
        assert len(attempts) == (1 if mode == "worker" else 2)
        if mode == "worker":
            assert (
                actual.execute("SELECT seed FROM images WHERE unique_id=1001").fetchone()[0] == 51
            )
            assert publication.worker_due(actual)
        if edits == 2:
            assert result.work.classified["plan"] > 90  # second conflict took the locked fallback


def test_dry_run_failure_and_retry_preserve_database(tmp_path: Path, config_file: Path):
    with paired_databases(tmp_path, config_file, populated=True) as (actual, reference, settings):
        before = database_state(actual)
        snap = workload("sparse")
        dry = compare_run(actual, snap, settings, dry_run=True)
        assert dry.report.dry_run and dry.tables == before

        def fail():
            raise RuntimeError("before sync commit")

        with pytest.raises(RuntimeError, match="before sync commit"):
            compare_run(actual, snap, settings, before_commit=fail)
        assert database_state(actual) == before
        expected = compare_run(reference, snap, settings, reference=True)
        assert_equivalent(expected, compare_run(actual, snap, settings))
        assert (tmp_path / "actual.db-wal").stat().st_size == 0
