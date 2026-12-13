"""Dashboard generations across committed writes, independent connections and rollbacks."""

from __future__ import annotations

from contextlib import closing

import pytest
from factories import MANUAL, NEWGEN, RIVAL, player, snapshot

from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import db, photo_index
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.sync import run_sync


def test_sync_manual_and_history_change_only_the_affected_career(tmp_path):
    path = tmp_path / "test.db"
    person = player(NEWGEN + 3, ca=120, pa=125, club_id=RIVAL)
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as reader:
        settings = set_overrides(writer, MANUAL)
        other = run_sync(writer, snapshot(career="other"), settings, save_file="other.fm").career.id
        other_key = photo_index.dashboard_revision(reader, other)
        roster = snapshot([person])
        first = run_sync(writer, roster, settings, save_file="test.fm").career.id

        def observed():
            assert photo_index.dashboard_revision(reader, other) == other_key
            return (
                photo_index.dashboard_revision(reader, first),
                photo_index.player_counts(reader, first, include_groups=True),
            )

        initial, counts = observed()
        assert initial[0] > 0 and initial[1] == 0 and counts["c"] == 1
        run_sync(writer, roster, settings, save_file="test.fm")
        assert observed() == (initial, counts)
        settings_history.save(writer, {"cutoffs.manual.c_ca": 126})
        changed, outside = observed()
        assert changed > initial and outside["c"] == 0
        settings_history.undo(writer)
        undone, restored = observed()
        assert undone > changed and restored == counts
        settings_history.redo(writer)
        redone, redone_counts = observed()
        assert redone > undone and redone_counts == outside
        manual.set_pin(writer, first, [person.unique_id], "b", load_settings(writer))
        pinned, manual_counts = observed()
        assert pinned > redone and manual_counts["b"] == manual_counts["pinned"] == 1
        run_sync(writer, snapshot([]), settings, save_file="test.fm", dry_run=True)
        assert observed() == (pinned, manual_counts)
        run_sync(writer, snapshot([]), settings, save_file="test.fm")
        absent, absent_counts = observed()
        assert absent > pinned and not any(absent_counts.values())


def test_snapshot_key_and_totals_stay_together_across_concurrent_commit(tmp_path):
    path = tmp_path / "test.db"
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as reader:
        settings = load_settings(writer)
        career = run_sync(writer, snapshot([player(3)]), settings, save_file="test.fm").career.id
        read = lambda: photo_index.dashboard_revision(reader, career)
        before = read()
        reader.execute("BEGIN")
        assert read() == before
        totals = photo_index.player_counts(reader, career, include_groups=True)
        with db.transaction(writer):
            writer.execute("UPDATE players SET youth_team=1-youth_team")
            writer.execute("INSERT INTO photos(unique_id,game) VALUES (3,1)")
            during = photo_index.dashboard_revision(writer, career)
            assert during[0] > before[0] and during[1] > before[1]
            assert read() == before
        assert read() == before
        assert photo_index.player_counts(reader, career, include_groups=True) == totals
        reader.execute("COMMIT")
        assert read() == during
        after = photo_index.player_counts(reader, career, include_groups=True)
        assert after["youth"] != totals["youth"]
        with db.transaction(writer, rollback=True):
            writer.execute("UPDATE players SET present=0")
            writer.execute("DELETE FROM photos")
            assert photo_index.dashboard_revision(writer, career) != during
            assert read() == during
        assert read() == during
        assert photo_index.player_counts(reader, career, include_groups=True) == after


def test_bulk_scan_replacements_partial_coverage_and_stale_scan(tmp_path):
    path = tmp_path / "test.db"
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as reader:
        settings = load_settings(writer)
        career = run_sync(
            writer, snapshot([player(3), player(7)]), settings, save_file="test.fm"
        ).career.id

        def store(index, *, state=None, error=None, base=None):
            scan = PhotoScan({"configs": {}, **(state or {})}, index, error, base)
            with db.transaction(writer):
                photo_index.store(writer, scan)
            return photo_index.dashboard_revision(reader, career)[1]

        def counts():
            return photo_index.player_counts(reader, career, include_groups=True)

        ids = frozenset(range(3, 7))
        known = PhotoIndex(ids, frozenset())
        key = store(known)
        assert key > 0 and counts()["with_photo"] == counts()["without_photo"] == 1
        assert store(known, state={"irrelevant": "changed"}) == key
        # Provenance can move to another source without changing joined membership.
        assert store(PhotoIndex(frozenset(), ids)) == key
        assert store(None, state={"retry": True}, error="Could not read optional metadata") == key
        partial = store(
            None, state={"retry": True}, error="Could not scan external facepacks: busy"
        )
        assert partial > key and counts()["with_photo"] == counts()["without_photo"] == 0
        assert store(None, state={"facepack_incomplete": True}, error="still busy") == partial
        # Keep prior pack IDs on a partial scan while refreshing native IDs.
        more = store(
            PhotoIndex(frozenset({7}), frozenset()),
            state={"facepack_incomplete": True},
            error="busy",
        )
        assert more > partial and counts()["with_photo"] == 0
        assert reader.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == len(ids) + 1
        recovered = store(PhotoIndex(frozenset({7}), ids))
        assert recovered > more and counts()["with_photo"] == 2
        assert store(known, base={"old": 1}) == recovered
        # Replace the same number of IDs with different people.
        replacement = store(PhotoIndex(frozenset({8}), ids))
        assert replacement > recovered and counts()["with_photo"] == 1


def test_independent_roster_writes_and_identity_replacement(tmp_path):
    path = tmp_path / "test.db"
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as reader:
        settings = load_settings(writer)
        first = run_sync(writer, snapshot([player(3)]), settings, save_file="one.fm").career.id
        second = run_sync(
            writer, snapshot(career="other"), settings, save_file="other.fm"
        ).career.id
        other = photo_index.dashboard_revision(reader, second)

        def key():
            return photo_index.dashboard_revision(reader, first)

        for field, value in (
            ("group_name", "b"),
            ("pin", "never"),
            ("tracked", 0),
            ("at_my_club", 0),
            ("youth_team", 1),
            ("is_staff", 1),
            ("media_role", "journalist"),
            ("is_newgen", 1),
            ("in_scope", 0),
            ("unique_id", 99),
            ("present", 0),
        ):
            old = writer.execute(
                f"SELECT {field} FROM players WHERE career_id=? AND unique_id IN (3,99)", (first,)
            ).fetchone()[0]
            if old == value:
                value = int(not old)
            before = key()
            writer.execute(
                f"UPDATE players SET {field}=? WHERE career_id=? AND unique_id IN (3,99)",
                (value, first),
            )
            assert key()[0] > before[0], field
            assert photo_index.dashboard_revision(reader, second) == other
            before = key()
            writer.execute(
                f"UPDATE players SET {field}={field}, name=name WHERE career_id=?", (first,)
            )
            assert key() == before
        before = key()
        writer.execute(
            "UPDATE players SET name='Absent', youth_team=0 WHERE career_id=? AND unique_id=99",
            (first,),
        )
        assert key() == before
        writer.execute("UPDATE players SET present=1 WHERE career_id=? AND unique_id=99", (first,))
        before = key()
        writer.execute(
            "UPDATE players SET career_id=? WHERE career_id=? AND unique_id=99", (second, first)
        )
        assert key()[0] > before[0] and photo_index.dashboard_revision(reader, second)[0] > other[0]
        previous = photo_index.dashboard_revision(reader, second)
        writer.execute("DELETE FROM players WHERE career_id=? AND unique_id=99", (second,))
        assert photo_index.dashboard_revision(reader, second)[0] > previous[0]


def test_nested_bulk_changes_coalesce_without_leaking_after_failure(conn):
    read = lambda: photo_index.dashboard_revision(conn, 1)[1]
    empty = read()
    with (
        pytest.raises(ValueError, match="abort"),
        photo_index.revision_batch(conn, "photos", bulk=True),
    ):
        conn.executemany("INSERT INTO photos(unique_id) VALUES (?)", [(1,), (2,)])
        with photo_index.revision_batch(conn, "photos", bulk=True):
            conn.execute("DELETE FROM photos WHERE unique_id=1")
        conn.execute("INSERT INTO photos(unique_id) VALUES (4)")
        assert read() == empty + 1
        raise ValueError("abort")
    assert read() == empty and not conn.execute("SELECT * FROM photos").fetchall()
    conn.execute("INSERT INTO photos(unique_id) VALUES (3)")
    assert read() == empty + 1


def test_independent_photo_identity_replacement_and_coverage_deletion(conn):
    with db.transaction(conn):
        photo_index.store(conn, PhotoScan({"configs": {}}, PhotoIndex(frozenset({3}), frozenset())))
    before = photo_index.dashboard_revision(conn, 1)
    conn.execute("UPDATE photos SET unique_id=4 WHERE unique_id=3")
    moved = photo_index.dashboard_revision(conn, 1)
    assert moved[0] == before[0] and moved[1] > before[1]
    conn.execute("DELETE FROM photo_scan")
    lost = photo_index.dashboard_revision(conn, 1)
    assert lost[0] == before[0] and lost[1] > moved[1]
    assert photo_index.status(conn) is None
