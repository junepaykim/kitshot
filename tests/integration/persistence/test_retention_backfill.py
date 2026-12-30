"""The schema-40 roster with incomplete retention backfill, versions and imports migrate in resumable writer transactions."""

import json
import sqlite3
from contextlib import closing

import pytest
from factories import ABROAD, player, snapshot
from fixtures.db.supported import capture_retention_bounds, install_supported

from kitshot.core.identity import fingerprint
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.persistence import db
from kitshot.persistence.retention import stamp_image
from kitshot.persistence.retention_backfill import backfill_batch, run_backfill
from kitshot.persistence.retention_owners import Observation, observe_owner
from kitshot.pipeline.sync import run_sync


def _open(path):
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _image(conn, uid, version, selected, *, render=None, held=None, rejected=False, folder=None):
    suffix = "-rejected" if rejected else ""
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,negative_prompt,"
        "seed,master_path,created_at,applied_at,check_result,render,held)"
        " VALUES(1,?,?,'initial','c','x','p','n',1,?,'100',?,?,?,?) RETURNING id",
        (
            uid,
            version,
            f"masters/c/{folder or uid}/v{version:03d}{suffix}.png",
            selected,
            json.dumps({"passed": not rejected}),
            json.dumps(render or {}),
            held,
        ),
    ).fetchone()[0]


def _legacy(conn):
    install_supported(conn)
    conn.executescript("""
        INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)
          VALUES(1,'c','c','x','0','0');
        INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,in_my_league,
                             in_continental,academy)
          VALUES(1,7,'Manager',0,0,1,1,0,0,0),(1,8,'Player',1,1,1,1,0,0,0),
                (1,9,'Unselected',1,1,1,1,0,0,0),(1,10,'Staff',1,1,1,1,0,0,0);
        INSERT INTO manager_import_history(career_id,unique_id,digest,png,applied_at) VALUES(1,7,'z',X'01','102');
        INSERT INTO custom_portraits(career_id,unique_id,digest,updated_at,png)
          VALUES(1,7,'active','104',X'02');
    """)
    conn.execute(
        "UPDATE players SET is_staff=1,staff_job=? WHERE unique_id=7", (HUMAN_MANAGER_JOB,)
    )
    conn.execute("UPDATE players SET is_staff=1,outfit_cadence=2 WHERE unique_id=10")
    # Equal application times use source and immutable version ID / digest tie breaks.
    ids = [_image(conn, 7, v, at) for v, at in enumerate(("101", "102", "103"), 1)]
    ids.append(_image(conn, 7, 4, None, held="studio"))
    ids.append(_image(conn, 7, 5, None, rejected=True))
    other = [_image(conn, 8, v, str(300 + v), folder=80) for v in range(1, 5)]
    conn.execute("UPDATE images SET is_current=1 WHERE id IN (?,?)", (ids[2], other[-1]))
    conn.execute(
        "UPDATE images SET held=NULL,applied_at=NULL,restored_at='103' WHERE id=?", (ids[2],)
    )
    return ids, other


def test_v40_keysets_resume_with_interleaved_application_and_do_no_work_once_done(tmp_path):
    path = tmp_path / "history.db"
    with closing(_open(path)) as conn:
        ids, other = _legacy(conn)
        capture_retention_bounds(conn)
        assert db.migrate(conn) == db.LATEST_VERSION
        original = conn.execute("SELECT upper_bounds FROM portrait_retention_backfill").fetchone()[
            0
        ]
        assert json.loads(original)["images"] == max(other)
        # Stop immediately after the newest legacy selection was seeded. Reopen from that cursor.
        while True:
            assert backfill_batch(conn, batch_size=1)
            stage, cursor = conn.execute(
                "SELECT pass,cursor_key FROM portrait_retention_backfill"
            ).fetchone()
            if stage == "classify" and (json.loads(cursor or "{}").get("seq") == -1):
                break

    with closing(_open(path)) as migration, closing(_open(path)) as live:
        with db.transaction(live):
            owner = live.execute(
                "SELECT retention_owner FROM images WHERE id=?", (ids[0],)
            ).fetchone()[0]
            stamp_image(live, owner, ids[0], applied_at="099")
        seen_stages = set()
        while backfill_batch(migration, batch_size=1):
            seen_stages.add(
                migration.execute("SELECT pass FROM portrait_retention_backfill").fetchone()[0]
            )
        assert seen_stages == {"classify", "done"}
        assert (
            migration.execute("SELECT upper_bounds FROM portrait_retention_backfill").fetchone()[0]
            == original
        )
        assert [
            r[0]
            for r in migration.execute(
                "SELECT apply_seq FROM images WHERE unique_id=7 ORDER BY version"
            )
        ] == [
            1,
            -4,
            -2,
            None,
            None,
        ]
        assert dict(migration.execute("SELECT digest,apply_seq FROM manager_import_history")) == {
            "active": -1,
            "z": -3,
        }
        assert {
            r[0] for r in migration.execute("SELECT id FROM images WHERE legacy_hold=1")
        } >= set(other)
        assert (
            migration.execute(
                "SELECT last_version FROM portrait_version_floor WHERE folder_uid=80"
            ).fetchone()[0]
            == 4
        )
        assert dict(
            migration.execute("SELECT unique_id,is_archive_tier FROM portrait_retention_owners")
        ) == {
            7: 0,
            8: 0,
            10: 1,
        }
        assert migration.execute("PRAGMA foreign_key_check").fetchall() == []
        trace = []
        migration.set_trace_callback(trace.append)
        assert not backfill_batch(migration)
        run_backfill(migration)
        assert trace == ["SELECT pass FROM portrait_retention_backfill WHERE singleton=1"] * 2

        with db.transaction(live):
            observe_owner(live, 1, 8, Observation("Player", "2005-04-01", True, False))
        assert (
            live.execute("SELECT SUM(legacy_hold) FROM images WHERE unique_id=8").fetchone()[0] == 0
        )
        assert dict(
            live.execute(
                "SELECT image_id,action FROM portrait_cleanup WHERE image_id>=?", (other[0],)
            )
        ) == {
            other[0]: "archive_version",
            other[1]: "archive_version",
        }


def test_standard_resolution_during_versions_releases_only_legacy_holds_and_starts_grace(
    tmp_path, monkeypatch
):
    from kitshot.persistence.retention_owners import resolve_standard

    with closing(_open(tmp_path / "holds.db")) as conn:
        _, other = _legacy(conn)
        capture_retention_bounds(conn)
        db.migrate(conn)
        while not conn.execute(
            "SELECT 1 FROM images WHERE unique_id=8 AND legacy_hold=1"
        ).fetchone():
            assert backfill_batch(conn, batch_size=1)
        owner = conn.execute(
            "SELECT retention_owner FROM images WHERE id=?", (other[0],)
        ).fetchone()[0]
        with db.transaction(conn):
            resolve_standard(conn, owner)
        monkeypatch.setattr("kitshot.persistence.retention.time.time", lambda: 600)
        run_backfill(conn)
        assert (
            conn.execute("SELECT SUM(legacy_hold) FROM images WHERE unique_id=8").fetchone()[0] == 0
        )
        assert (
            conn.execute(
                "SELECT is_archive_tier FROM portrait_retention_owners WHERE id=?", (owner,)
            ).fetchone()[0]
            == 0
        )
        assert [
            tuple(r)
            for r in conn.execute(
                "SELECT image_id,action,eligible_at FROM portrait_cleanup WHERE image_id>=? ORDER BY image_id",
                (other[0],),
            )
        ] == [(other[0], "delete_version", 600), (other[1], "delete_version", 600)]


def test_identity_change_before_version_pass_keeps_old_roster_evidence_and_sheet_provenance(
    tmp_path,
):
    with closing(_open(tmp_path / "recycled.db")) as conn:
        _, old_images = _legacy(conn)
        conn.execute(
            "UPDATE players SET birth_date='2000-01-01',active_traits_version=3 WHERE unique_id=8"
        )
        conn.execute(
            "INSERT INTO traits(career_id,unique_id,version,base_seed,sheet,created_at)"
            " VALUES(1,8,3,7,'{}','now')"
        )
        capture_retention_bounds(conn)
        db.migrate(conn)
        with db.transaction(conn):
            observe_owner(
                conn,
                1,
                8,
                Observation("New person", "2010-01-01", False, False),
                prior_dob="2000-01-01",
            )
            conn.execute(
                "UPDATE players SET name='New person', birth_date='2010-01-01',at_my_club=0 WHERE unique_id=8"
            )
        run_backfill(conn)
        retired, current = conn.execute(
            "SELECT * FROM portrait_retention_owners WHERE unique_id=8 ORDER BY current_identity"
        )
        assert all(
            row["legacy_hold"] and row["retention_owner"] == retired["id"]
            for row in conn.execute(
                "SELECT retention_owner,legacy_hold FROM images WHERE unique_id=8"
            )
        )
        assert not conn.execute(
            "SELECT image_id FROM portrait_cleanup WHERE image_id>=?", (old_images[0],)
        ).fetchall()
        assert json.loads(current["identity_evidence"])["traits_after_version"] == 3
        assert (
            conn.execute("SELECT active_traits_version FROM players WHERE unique_id=8").fetchone()[
                0
            ]
            is None
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM traits WHERE unique_id=8 AND version=3").fetchone()[
                0
            ]
            == 1
        )


def test_historical_outfit_event_promotes_only_its_pre_upgrade_lifetime(tmp_path):
    with closing(_open(tmp_path / "outfit.db")) as conn:
        _, originals = _legacy(conn)
        conn.execute(
            "UPDATE players SET birth_date='1970-01-01',is_staff=1,staff_job='coach',outfit_cadence=0"
            " WHERE unique_id=8"
        )
        conn.execute(
            "UPDATE images SET reason='redraw',render=? WHERE id=?",
            (json.dumps({"season_outfit": True, "outfit_tone": "smart"}), originals[2]),
        )
        capture_retention_bounds(conn)
        db.migrate(conn)
        with db.transaction(conn):
            observe_owner(
                conn,
                1,
                8,
                Observation("Next coach", "1980-01-01", False, False),
                prior_dob="1970-01-01",
            )
            conn.execute(
                "UPDATE players SET name='Next coach',birth_date='1980-01-01' WHERE unique_id=8"
            )
        run_backfill(conn)
        assert dict(
            conn.execute(
                "SELECT current_identity,is_archive_tier FROM portrait_retention_owners WHERE unique_id=8"
            )
        ) == {0: 1, 1: 0}
        assert not conn.execute(
            "SELECT 1 FROM images WHERE unique_id=8 AND legacy_hold=1"
        ).fetchone()
        assert dict(
            conn.execute(
                "SELECT i.id,q.action FROM portrait_cleanup q JOIN images i ON i.id=q.image_id WHERE i.unique_id=8"
            )
        ) == dict.fromkeys(originals[:-1], "archive_version")


@pytest.mark.parametrize("stage", ["owners", "versions"])
def test_live_transfer_before_backfill_preserves_only_original_legacy_club_evidence(
    tmp_path, settings, stage
):
    path = tmp_path / "transfer.db"
    with closing(_open(path)) as legacy:
        _, outgoing = _legacy(legacy)
        legacy.execute("UPDATE players SET at_my_club=0 WHERE unique_id=9")
        incoming = [_image(legacy, 9, v, str(v)) for v in range(1, 5)]
        # Explicit historical render evidence takes precedence over the roster fallback.
        legacy.execute("UPDATE images SET render=? WHERE id=?", ('{"my_club":false}', outgoing[0]))
        legacy.execute("UPDATE images SET render=? WHERE id=?", ('{"my_club":true}', incoming[0]))
        legacy.execute(
            "UPDATE careers SET fingerprint=?", (json.dumps(fingerprint((), None, "one.fm")),)
        )
    with closing(_open(path)) as conn:
        capture_retention_bounds(conn)
        db.migrate(conn)
        while conn.execute("SELECT pass FROM portrait_retention_backfill").fetchone()[0] != stage:
            assert backfill_batch(conn, batch_size=1)
        # No first-team observation for either player. The incoming player's modern
        # own-club flag is not evidence of a pre-upgrade stay at that club.
        people = [player(8, club_id=ABROAD), player(9, team_slot=None)]
        for _ in range(2):
            report = run_sync(
                conn, snapshot(people, file_name="one.fm"), settings, save_file="one.fm"
            )
            assert report.career.id == 1
        run_backfill(conn)
        assert {
            row[0]
            for row in conn.execute(
                "SELECT id FROM images WHERE legacy_hold=1 AND unique_id IN (8,9)"
            )
        } == {*outgoing[1:], incoming[0]}
        assert dict(
            conn.execute(
                "SELECT unique_id,is_archive_tier FROM portrait_retention_owners WHERE unique_id IN (8,9)"
            )
        ) == {8: 0, 9: 0}


def test_reused_upload_keeps_its_legacy_position_during_partial_backfill(tmp_path):
    from kitshot.persistence.retention import next_upload_seq, prior_manager_uploads
    from kitshot.persistence.retention_owners import Observation, observe_owner

    with closing(_open(tmp_path / "career.db")) as conn:
        _legacy(conn)
        conn.execute("UPDATE players SET birth_date='1980-01-01' WHERE unique_id=7")
        capture_retention_bounds(conn)
        db.migrate(conn)
        while backfill_batch(conn, batch_size=1):
            if conn.execute(
                "SELECT 1 FROM manager_import_history WHERE digest='active' AND apply_seq=-1"
            ).fetchone():
                break
        assert (
            conn.execute(
                "SELECT apply_seq FROM manager_import_history WHERE digest='z'"
            ).fetchone()[0]
            is None
        )
        with db.transaction(conn):
            old = conn.execute(
                "SELECT id FROM portrait_retention_owners WHERE unique_id=7"
            ).fetchone()[0]
            observe_owner(conn, 1, 7, Observation("New manager", "1995-01-01", False, True))
            live = conn.execute(
                "SELECT id FROM portrait_retention_owners WHERE unique_id=7 AND current_identity=1"
            ).fetchone()[0]
            seq = next_upload_seq(conn, live, "z")
            conn.execute(
                "UPDATE manager_import_history SET applied_at='200',apply_seq=? WHERE digest='z'",
                (seq,),
            )
        while backfill_batch(conn, batch_size=1):
            pass
        old_history = prior_manager_uploads(conn, 1, 7, 10, owner=old)
        assert [tuple(row) for row in old_history] == [("active", "104", -1), ("z", "102", -3)]
        new_history = prior_manager_uploads(conn, 1, 7, 10, owner=live)
        assert [tuple(row) for row in new_history] == [("z", "200", seq)]
