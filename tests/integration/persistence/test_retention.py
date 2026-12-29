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


def _hold_owner(conn, career_id, uid, *, current=True, archive=False, name=None):
    return conn.execute(
        "INSERT INTO portrait_retention_owners"
        " (career_id,unique_id,current_identity,is_archive_tier,identity_evidence)"
        " VALUES(?,?,?,?,?) RETURNING id",
        (career_id, uid, current, archive, json.dumps({"name": name})),
    ).fetchone()[0]


def _held_image(conn, owner, version, *, hold=True, state="full"):
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
        " prompt,negative_prompt,seed,created_at,master_path,apply_seq,legacy_hold,storage_state)"
        " SELECT career_id,unique_id,id,?,'initial','a','m','p','n',0,'0','missing.png',?,?,?"
        " FROM portrait_retention_owners WHERE id=? RETURNING id",
        (version, version, hold, state, owner),
    ).fetchone()[0]


def _other_career(conn):
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(2,'other','Other Career','y','0','0')"
    )
    conn.execute("UPDATE careers SET last_save_mtime=1 WHERE id=1")


def test_held_status_disambiguation_and_sqlite_pagination(conn, owner, monkeypatch):
    from pathlib import Path

    from kitshot.persistence.retention_status import cleanup_status

    _other_career(conn)
    conn.execute("INSERT INTO clubs(career_id,club_id,name,gender) VALUES(1,8,'Club','men')")
    conn.execute("UPDATE players SET club_id=8 WHERE career_id=1 AND unique_id=7")
    conn.execute(
        "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
        " in_my_league,in_continental,academy,is_staff,staff_job,media_role)"
        " VALUES(2,7,'Person',1,1,1,0,0,0,0,1,'manager',NULL),"
        " (1,8,'Coach',1,0,1,0,0,0,0,1,'coach',NULL),"
        " (1,9,'Contact',1,0,1,0,0,0,0,0,NULL,'journalist')"
    )
    duplicate = _hold_owner(conn, 2, 7)
    closed = _hold_owner(conn, 1, 7, current=False, name="Former Person")
    missing = _hold_owner(conn, 1, 10, name="Missing")
    conn.execute("UPDATE portrait_retention_owners SET was_human_manager=1 WHERE id=?", (missing,))
    staff = _hold_owner(conn, 1, 8)
    media = _hold_owner(conn, 1, 9)
    ids = {
        person: _held_image(conn, person, 1 if person != closed else 5)
        for person in (owner, duplicate, closed, missing, staff, media)
    }
    preview = _held_image(conn, owner, 2)
    _held_image(conn, owner, 3, hold=False)
    _held_image(conn, owner, 4, state="archived")
    for uid in range(100, 125):
        person = _hold_owner(conn, 2, uid, name="Other Person")
        _held_image(conn, person, 1)

    def no_io(*args, **kwargs):
        pytest.fail("Held status accessed the filesystem")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", no_io)
        patch.setattr(Path, "open", no_io)
        patch.setattr("builtins.open", no_io)
        first = cleanup_status(conn, 0, held_page=-1)
        last = cleanup_status(conn, 0, held_page=10**100)
        active = cleanup_status(conn, 0, held_scope="active_career", held_page=99)
        small = cleanup_status(conn, 0, held_scope="active_career", held_page_size=2, held_page=3)
    assert (first.held_people, first.held_versions) == (31, 32)
    assert first.held_active_career_id == 1
    assert (first.held_active_career_people, first.held_active_career_versions) == (5, 6)
    assert (first.held_page, first.held_total_pages, first.held_page_size) == (1, 2, 20)
    assert (last.held_page, len(last.held)) == (2, 11)
    assert len({p.owner for p in first.held + last.held}) == 31
    assert (active.held_page, active.held_total_pages, len(active.held)) == (1, 1, 5)
    assert (active.held_people, active.held_versions) == (31, 32)
    assert all(p.is_active_career for p in active.held)
    assert (small.held_page, small.held_total_pages, len(small.held)) == (3, 3, 1)
    people = {p.owner: p for p in first.held}
    person = people[owner]
    assert (person.name, person.unique_id, person.club_name, person.role_kind) == (
        "Person",
        7,
        "Club",
        "player",
    )
    assert (person.career_id, person.career_name, person.is_active_career, person.linked) == (
        1,
        "Career",
        True,
        True,
    )
    assert (person.versions, person.preview_image_id) == (2, preview)
    other = people[duplicate]
    assert (other.name, other.unique_id, other.career_id, other.career_name) == (
        "Person",
        7,
        2,
        "Other Career",
    )
    assert (other.is_active_career, other.linked, other.role_kind) == (False, False, "manager")
    prior = people[closed]
    assert (prior.name, prior.current_identity, prior.linked, prior.club_name, prior.role_kind) == (
        "Former Person",
        False,
        False,
        None,
        None,
    )
    assert (people[missing].name, people[missing].linked) == ("Missing", False)
    assert people[missing].role_kind == "manager"
    assert people[staff].role_kind == "staff"
    assert people[media].role_kind == "media"
    for person in (duplicate, closed, missing, staff, media):
        assert people[person].preview_image_id == ids[person]
    conn.execute("UPDATE images SET legacy_hold=0 WHERE career_id=1")
    empty = cleanup_status(conn, 0, held_scope="active_career", held_page=99)
    assert (empty.held_page, empty.held_total_pages, empty.held) == (1, 1, ())


@pytest.mark.parametrize("choice", ["album", "standard"])
@pytest.mark.parametrize("scoped", [False, True])
def test_bulk_resolution_counts_sticky_album_and_grace(conn, owner, choice, scoped, monkeypatch):
    from kitshot.persistence.retention_owners import BulkHoldOutcome, resolve_holds_bulk

    _other_career(conn)
    album = _hold_owner(conn, 1, 8, archive=True)
    other = _hold_owner(conn, 2, 7)
    holds = {}
    for person in (owner, album, other):
        holds[person] = [_held_image(conn, person, version) for version in (1, 2)]
        _held_image(conn, person, 3, hold=False)
    monkeypatch.setattr("kitshot.persistence.retention.time.time", lambda: 500)
    career_id = 1 if scoped else None
    selected = [owner, album] if scoped else [owner, album, other]
    with pytest.raises(RuntimeError, match="transaction"):
        resolve_holds_bulk(conn, choice=choice, career_id=career_id)
    with db.transaction(conn):
        with pytest.raises(ValueError, match="choice"):
            resolve_holds_bulk(conn, choice="invalid", career_id=career_id)
        assert not queued(conn)
    with db.transaction(conn, rollback=True):
        outcome = resolve_holds_bulk(conn, choice=choice, career_id=career_id)
        assert outcome.resolved_people == len(selected)
    assert not queued(conn)
    assert conn.execute("SELECT SUM(legacy_hold) FROM images").fetchone()[0] == 6
    with db.transaction(conn):
        outcome = resolve_holds_bulk(conn, choice=choice, career_id=career_id)
    album_count = len(selected) if choice == "album" else 1
    assert outcome == BulkHoldOutcome(
        len(selected), album_count, len(selected) - album_count, 2 * len(selected)
    )
    expected = {
        image_id: (
            "archive_version" if choice == "album" or person == album else "delete_version",
            500,
            500 + RETENTION_GRACE_SECONDS,
        )
        for person in selected
        for image_id in holds[person]
    }
    assert queued(conn) == expected
    for person, ids in holds.items():
        tier, evidence = conn.execute(
            "SELECT is_archive_tier,identity_evidence FROM portrait_retention_owners WHERE id=?",
            (person,),
        ).fetchone()
        assert bool(tier) == (person == album or (person in selected and choice == "album"))
        if person in selected and person != album and choice == "standard":
            assert json.loads(evidence)["legacy_standard"] == 1
        for image_id in ids:
            assert conn.execute(
                "SELECT legacy_hold FROM images WHERE id=?", (image_id,)
            ).fetchone()[0] == (person not in selected)
    with db.transaction(conn):
        assert resolve_holds_bulk(conn, choice=choice, career_id=career_id) == BulkHoldOutcome(
            0, 0, 0, 0
        )
    assert queued(conn) == expected


def test_bulk_resolution_wakes_once_after_commit(tmp_path):
    from contextlib import closing
    from threading import Event

    from kitshot.persistence import retention_events
    from kitshot.persistence.retention_owners import resolve_holds_bulk

    class WakeCounter(Event):
        count = 0

        def set(self):
            self.count += 1
            super().set()

    path = tmp_path / "retention.db"
    event = WakeCounter()
    with closing(db.connect(path)) as conn:
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
            " VALUES(1,'career','Career','x','0','0')"
        )
        for uid in (7, 8):
            person = _hold_owner(conn, 1, uid)
            _held_image(conn, person, 1)
            _held_image(conn, person, 2, hold=False)
        with retention_events.listen(path, event):
            with db.transaction(conn, rollback=True):
                resolve_holds_bulk(conn, choice="album")
            assert event.count == 0
            with db.transaction(conn):
                resolve_holds_bulk(conn, choice="album")
                assert event.count == 0
            assert event.count == 1
            with db.transaction(conn):
                resolve_holds_bulk(conn, choice="album")
            assert event.count == 1
