"""Retention writes use the existing transaction and inspect a bounded selection window."""

import json

import pytest

from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.persistence import db, review_seen
from kitshot.persistence.retention import (
    FULL_HISTORY_SQL,
    LATEST_FAILURE_SQL,
    next_upload_seq,
    reconcile_retention,
    reconcile_review_changes,
    retention_snapshot,
    seed_upload_window,
    stamp_image,
)


@pytest.fixture
def owner(conn):
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(1,'career','Career','x','0','0')"
    )
    conn.execute(
        "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
        " in_my_league,in_continental,academy) VALUES(1,7,'Person',1,1,1,0,0,0,0)"
    )
    return conn.execute(
        "INSERT INTO portrait_retention_owners(career_id,unique_id) VALUES(1,7)"
    ).lastrowid


def image(conn, owner, version, *, rejected=False):
    suffix = "-rejected" if rejected else ""
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
        " prompt,negative_prompt,seed,created_at,master_path) "
        "VALUES(1,7,?,?,'initial','a','model','p','n',0,'0',?)",
        (owner, version, f"masters/career/7/v{version:03d}{suffix}.png"),
    ).lastrowid


def select(conn, owner, image_id, *, now):
    before = retention_snapshot(conn, owner)
    conn.execute(
        "UPDATE images SET is_current=0 WHERE career_id=1 AND unique_id=7 AND is_current=1"
    )
    conn.execute("UPDATE images SET is_current=1 WHERE id=?", (image_id,))
    stamp_image(conn, owner, image_id)
    reconcile_retention(conn, owner, before=before, changed=[image_id], now=now)


def queued(conn):
    return {
        row["image_id"]: (row["action"], row["eligible_at"], row["scheduled_at"])
        for row in conn.execute("SELECT * FROM portrait_cleanup")
    }


def test_actual_rollback_displacement_replay_restore_and_outer_rollback(conn, owner):
    with db.transaction(conn):
        ids = [image(conn, owner, v) for v in range(1, 6)]
        for v, image_id in enumerate(ids, 1):
            select(conn, owner, image_id, now=v)
        expected = {
            ids[v]: ("delete_version", v + 3, v + 3 + RETENTION_GRACE_SECONDS) for v in range(3)
        }
        assert queued(conn) == expected
        reconcile_retention(conn, owner, changed=ids, now=500)
        assert queued(conn) == expected
    with db.transaction(conn, rollback=True):
        select(conn, owner, ids[1], now=600)
        assert set(queued(conn)) == {ids[0], ids[2], ids[3]}
        assert conn.execute("SELECT apply_seq FROM images WHERE id=?", (ids[1],)).fetchone()[0] == 6
    assert queued(conn) == expected
    assert conn.execute("SELECT last_apply_seq FROM portrait_retention_owners").fetchone()[0] == 5
    with pytest.raises(RuntimeError, match="transaction"):
        reconcile_retention(conn, owner)


def test_preparing_claim_retains_token_paths_and_replacement_intent(conn, owner):
    with db.transaction(conn):
        ids = [image(conn, owner, v) for v in (1, 2, 3)]
        for image_id in ids:
            select(conn, owner, image_id, now=5)
        paths = {"scratch": "private-stage", "paths": ["original", "candidate"]}
        conn.execute(
            "UPDATE portrait_cleanup SET phase='preparing',token='claim',manifest=?",
            (json.dumps(paths),),
        )
        # An owner promotion changes the requested action, preserving the claim.
        conn.execute("UPDATE portrait_retention_owners SET is_archive_tier=1")
        reconcile_retention(conn, owner, changed=[ids[0]], now=7)

        def check(replacement):
            row = conn.execute(
                "SELECT * FROM portrait_cleanup WHERE image_id=?", (ids[0],)
            ).fetchone()
            assert (row["phase"], row["action"], row["token"]) == (
                "preparing",
                "delete_version",
                "claim",
            )
            assert json.loads(row["manifest"]) == {**paths, "replacement": replacement}

        check("archive_version")
        select(conn, owner, ids[0], now=8)
        check(None)
        changes = conn.total_changes
        reconcile_retention(conn, owner, changed=[ids[0]], now=9)
        assert conn.total_changes == changes


def test_latest_review_offer_seen_no_pixels_and_replaced_failure(conn, owner):
    with db.transaction(conn):
        ids = [image(conn, owner, v, rejected=True) for v in (1, 2)]

        def job(status):
            return conn.execute(
                "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,"
                " created_at,updated_at) VALUES(1,7,'redraw','a',0,0,?,'test','0','0')",
                (status,),
            ).lastrowid

        # Even a malformed legacy application timestamp cannot make a rejected draw applied.
        conn.execute("UPDATE images SET applied_at='old timestamp' WHERE id=?", (ids[0],))
        latest = job("failed")
        review_seen.mark_seen(conn, 1, [f"job:{latest}"])
        reconcile_retention(conn, owner, now=2)
        assert set(queued(conn)) == {ids[0]}
        job("failed")  # later job had no image
        reconcile_retention(conn, owner, now=3)
        assert set(queued(conn)) == {ids[0]}
        before = retention_snapshot(conn, owner)
        job("failed")
        third = image(conn, owner, 3, rejected=True)
        reconcile_retention(conn, owner, before=before, changed=[third], now=4)
        assert set(queued(conn)) == set(ids)
        conn.execute("UPDATE players SET pin='never' WHERE unique_id=7")
        reconcile_review_changes(conn, 1, [999])
        assert third not in queued(conn)
        reconcile_review_changes(conn, 1, [7])
        assert set(queued(conn)) == {*ids, third}
        conn.execute("UPDATE players SET pin=NULL,age=NULL WHERE unique_id=7")
        conn.execute("UPDATE jobs SET error='age unknown'")
        reconcile_retention(conn, owner, now=6)
        assert third in queued(conn)
        conn.execute("UPDATE players SET age=22 WHERE unique_id=7")
        reconcile_review_changes(conn, 1, [7])
        assert third not in queued(conn)


def test_protected_drafts_lock_legacy_and_deleted_current(conn, owner):
    with db.transaction(conn):
        ids = [image(conn, owner, v) for v in range(8)]
        for image_id in ids[:3]:
            select(conn, owner, image_id, now=1)
        conn.execute("INSERT INTO portrait_locks VALUES(1,7,?,'0')", (ids[0],))
        conn.execute("UPDATE images SET held='studio' WHERE id=?", (ids[3],))
        conn.execute("UPDATE images SET held='locked' WHERE id=?", (ids[4],))
        conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (ids[5],))
        conn.execute("UPDATE images SET applied_at='unsequenced' WHERE id=?", (ids[6],))
        reconcile_retention(conn, owner, changed=ids, now=2)
        assert set(queued(conn)) == {ids[7]}
        before = retention_snapshot(conn, owner)
        conn.execute("UPDATE images SET is_current=0 WHERE is_current=1")
        conn.execute("DELETE FROM portrait_locks")
        reconcile_retention(conn, owner, before=before, now=3)
        assert set(queued(conn)) == {ids[0], ids[1], ids[7]}


def test_manager_history_displacement_uses_mixed_sequence_and_excludes_active_upload(conn, owner):
    with db.transaction(conn):
        conn.execute("UPDATE portrait_retention_owners SET was_human_manager=1")
        ids = [image(conn, owner, v) for v in range(1, 12)]
        for image_id in ids:
            select(conn, owner, image_id, now=1)
        assert not queued(conn)
        before = retention_snapshot(conn, owner)
        seq = next_upload_seq(conn, owner, "a")
        conn.execute("INSERT INTO manager_import_history VALUES(1,7,'a',X'01','1900',?)", (seq,))
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png,updated_at)"
            " VALUES(1,7,'a',X'01','1900')"
        )
        reconcile_retention(conn, owner, before=before, now=2)
        assert set(queued(conn)) == {ids[0]}
        before = retention_snapshot(conn, owner)
        seq = next_upload_seq(conn, owner, "b")
        conn.execute("INSERT INTO manager_import_history VALUES(1,7,'b',X'02','1800',?)", (seq,))
        conn.execute("UPDATE custom_portraits SET digest='b', png=X'02'")
        reconcile_retention(conn, owner, before=before, now=3)
        assert set(queued(conn)) == {ids[0], ids[1]}
        assert conn.execute("SELECT count(*) FROM manager_import_history").fetchone()[0] == 2


def test_indexed_redraw_cost_with_100000_unrelated_versions(conn, owner):
    with db.transaction(conn):
        ids = [image(conn, owner, v) for v in range(3)]
        select(conn, owner, ids[0], now=1)
        select(conn, owner, ids[1], now=2)
        conn.execute(
            "INSERT INTO portrait_retention_owners(id,career_id,unique_id) VALUES(12,1,12)"
        )
        conn.execute(
            "WITH RECURSIVE versions(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM versions WHERE n<100000)"
            " INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
            " prompt,negative_prompt,seed,created_at,master_path,apply_seq)"
            " SELECT 1,12,12,n,'initial','a','m','p','n',0,'0',"
            " CASE WHEN n%4=0 THEN n||'-rejected.png' ELSE n||'.png' END,"
            " CASE WHEN n%4!=0 THEN n END FROM versions"
        )
        checks = (
            (FULL_HISTORY_SQL, (owner, 2), "retention_full_history"),
            (LATEST_FAILURE_SQL, (owner,), "retention_latest_failure"),
            (
                (
                    "SELECT image_id FROM portrait_cleanup WHERE scheduled_at<=?"
                    " ORDER BY scheduled_at,image_id LIMIT ?"
                ),
                (0, 16),
                "portrait_cleanup_due",
            ),
            (
                "SELECT 1 FROM image_masks WHERE mask_path=? LIMIT 1",
                ("mask.png",),
                "retention_mask_path",
            ),
        )
        for sql, args, index in checks:
            plan = " ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, args))
            assert index in plan, plan
            assert "USE TEMP B-TREE" not in plan, plan
        # A full scan of even 1% of the unrelated versions exceeds this opcode budget.
        # Count the actual mutation, including both window reads and its queue writes.
        blocks = 0

        def count():
            nonlocal blocks
            blocks += 1
            return 0

        conn.set_progress_handler(count, 100)
        try:
            select(conn, owner, ids[2], now=3)
        finally:
            conn.set_progress_handler(None, 0)
        assert blocks < 40
        assert set(queued(conn)) == {ids[0]}


def test_closed_manager_history_survives_reimport_and_partially_seeded_history(conn, owner):
    from kitshot.persistence.retention_owners import Observation, observe_owner

    with db.transaction(conn):
        conn.execute(
            "UPDATE portrait_retention_owners SET was_human_manager=1,"
            ' identity_evidence=\'{"dob":"1980-01-01"}\' WHERE id=?',
            (owner,),
        )
        ids = [image(conn, owner, v) for v in range(1, 12)]
        conn.execute(
            "UPDATE images SET applied_at=printf('2025-01-%02d',version),"
            " is_current=(version=11),apply_seq=CASE WHEN version=11 THEN -1 END"
        )
        conn.execute(
            "INSERT INTO manager_import_history VALUES(1,7,'a',X'01','2025-01-10T23:59',NULL),"
            " (1,7,'b',X'02','2025-01-09T23:59',NULL)"
        )
        observe_owner(conn, 1, 7, Observation("New manager", "1995-01-01", False, True))
        frozen = conn.execute(
            "SELECT identity_evidence FROM portrait_retention_owners WHERE id=?", (owner,)
        ).fetchone()[0]
        # Two uploads and eight prior generated looks fill the ten mixed slots.
        assert json.loads(frozen)["manager_history"] == ids[2:]
        conn.execute(
            "UPDATE images SET apply_seq=version-14 WHERE retention_owner=? AND apply_seq IS NULL",
            (owner,),
        )
        conn.execute("UPDATE manager_import_history SET apply_seq=100+rowid")
        reconcile_retention(conn, owner, changed=ids, now=100)
        assert set(queued(conn)) == set(ids[:2])


def test_redraw_reads_bounded_upload_history_after_seeding(conn, owner):
    with db.transaction(conn):
        conn.execute(
            "UPDATE portrait_retention_owners SET was_human_manager=1,last_apply_seq=100000"
        )
        conn.execute(
            "WITH RECURSIVE numbers(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM numbers WHERE n<100000)"
            " INSERT INTO manager_import_history(career_id,unique_id,digest,png,applied_at,apply_seq)"
            " SELECT 1,7,printf('%d',n),X'01','0',n FROM numbers"
        )
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,7,'99999',X'01')"
        )
        assert seed_upload_window(conn, owner) == list(range(100000, 99989, -1))
        new_image = image(conn, owner, 1)
        # Abort if an ordinary redraw or same-digest reapplication traverses old uploads.
        conn.set_progress_handler(lambda: 1, 4000)
        try:
            select(conn, owner, new_image, now=1)
            seq = next_upload_seq(conn, owner, "99999")
            conn.execute(
                "UPDATE manager_import_history SET apply_seq=?"
                " WHERE career_id=1 AND unique_id=7 AND digest='99999'",
                (seq,),
            )
        finally:
            conn.set_progress_handler(None, 0)
        evidence = conn.execute(
            "SELECT identity_evidence FROM portrait_retention_owners WHERE id=?", (owner,)
        ).fetchone()[0]
        assert json.loads(evidence)["upload_seqs"] == [100002, 100000, *range(99998, 99989, -1)]
