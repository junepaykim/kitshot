from __future__ import annotations

import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path, PureWindowsPath

import pytest
from fixtures.db import bridge
from fixtures.db.schema_v20 import SCHEMA_V20, SCHEMA_V22, SCHEMA_V36, SCHEMA_V37, normalized_sql
from fixtures.db.supported import finish_fixture, install_supported
from fixtures.db.v18 import install_v18

from kitshot.persistence import db, jobs
from kitshot.persistence.player_queries import MY_CLUB_ROSTER
from kitshot.persistence.settings import load_settings
from kitshot.platform.locking import file_lock

TABLES = {"careers", "clubs", "players", "traits", "images", "jobs", "settings", "sync_runs"}


def _job(conn: sqlite3.Connection, status: str, unique_id: int = 7) -> None:
    conn.execute(
        "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status, reason,"
        " created_at, updated_at) VALUES (1, ?, 'initial', 'a', 1, 0, ?, 'test', 'now', 'now')",
        (unique_id, status),
    )


@pytest.fixture
def with_career(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'c1', 'Career', '[]', 'now', 'now')"
    )
    return conn


def test_connect_creates_every_table(conn: sqlite3.Connection) -> None:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert TABLES <= names
    assert db.schema_version(conn) == db.LATEST_VERSION


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"Z:\data #?%\state.db", "file:///Z:/data%20%23%3F%25/state.db"),
        (r"\\server\share\data #?%\state.db", "file:////server/share/data%20%23%3F%25/state.db"),
        (r"\\?\C:\data #?%\state.db", "file:///C:/data%20%23%3F%25/state.db"),
        (
            r"\\?\UNC\server\share\data #?%\state.db",
            "file:////server/share/data%20%23%3F%25/state.db",
        ),
    ],
)
def test_immutable_uri_windows_paths(path: str, expected: str) -> None:
    assert db._immutable_uri(PureWindowsPath(path)) == expected + "?mode=ro&immutable=1"


def test_migrate_is_idempotent(conn: sqlite3.Connection) -> None:
    assert db.migrate(conn) == db.LATEST_VERSION
    assert db.migrate(conn) == db.LATEST_VERSION


def test_v21_to_v22_indexes_existing_club_members_and_preserves_rows(tmp_path: Path) -> None:
    path = tmp_path / "v21.db"
    with closing(sqlite3.connect(path)) as old:
        # v21 formalized three tables already present in this v20 snapshot.
        old.executescript(SCHEMA_V20)
        old.executescript("""
            PRAGMA user_version = 21;
            INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)
                VALUES (1, 'c1', 'Club', '[]', '', '');
            INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,
                at_my_club, in_my_league, in_continental, academy)
                VALUES (1, 7, 'Member', 100, 0, 1, 1, 0, 0, 0),
                       (1, 8, 'Rival', 100, 0, 1, 0, 0, 0, 0);
        """)
        before = old.execute("SELECT * FROM players ORDER BY unique_id").fetchall()

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == db.LATEST_VERSION
        indexes = {r["name"]: r["partial"] for r in upgraded.execute("PRAGMA index_list(players)")}
        assert indexes["players_my_club"] == 1
        members = upgraded.execute(
            f"SELECT unique_id FROM players p INDEXED BY players_my_club WHERE {MY_CLUB_ROSTER}",
            (1,),
        )
        assert [r[0] for r in members] == [7]
        assert [tuple(r) for r in upgraded.execute("SELECT * FROM players ORDER BY unique_id")] == [
            (*row, 0, None, 0, 0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0, 0) for row in before
        ]
        assert upgraded.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_v22_to_v23_preserves_people_and_accepts_assistant(
    tmp_path: Path, conn: sqlite3.Connection
) -> None:
    path = tmp_path / "v22.db"
    insert = (
        "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,"
        " in_my_league, in_continental, academy, is_staff, staff_job, media_role,"
        " local_media, fm_skin_tone, fm_hair_colour, pin, why)"
        " VALUES (1, ?, ?, 101, 0, 1, 1, 0, 0, 0, ?, ?, ?, ?, 4, 12, 'b', '[]')"
    )
    with closing(sqlite3.connect(path)) as old:
        old.executescript(SCHEMA_V22)
        old.executescript("""
            PRAGMA user_version = 22;
            INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)
                VALUES (1, 'c1', 'Club', '[]', '', '');
            CREATE TRIGGER player_name_required BEFORE UPDATE OF name ON players
                WHEN NEW.name = '' BEGIN SELECT RAISE(ABORT, 'empty name'); END;
        """)
        old.executemany(
            insert,
            [
                (1, "Player", 0, None, None, 0),
                (2, "Coach", 1, "coach", None, 0),
                (3, "Reporter", 0, None, "journalist", 0),
                (4, "Officer", 0, None, "press officer", 1),
            ],
        )
        before = old.execute("SELECT * FROM players ORDER BY unique_id").fetchall()
        old.commit()

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == db.LATEST_VERSION
        assert [tuple(r) for r in upgraded.execute("SELECT * FROM players ORDER BY unique_id")] == [
            (*row, 0, None, 0, 0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0, 0) for row in before
        ]
        with pytest.raises(sqlite3.IntegrityError, match="empty name"):
            upgraded.execute("UPDATE players SET name = '' WHERE unique_id = 1")
        upgraded.execute("DROP TRIGGER player_name_required")

        def schema(database: sqlite3.Connection) -> dict:
            return {
                (kind, name): normalized_sql(sql) if sql else None
                for kind, name, sql in database.execute("SELECT type, name, sql FROM sqlite_schema")
            }

        assert schema(upgraded) == schema(conn)
        upgraded.execute(insert, (5, "Assistant", 0, None, "personal assistant", 1))
        with pytest.raises(sqlite3.IntegrityError):
            upgraded.execute(insert, (6, "Unknown", 0, None, "unknown role", 1))
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        assert upgraded.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_file_database_uses_wal(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "sub" / "facegen.db")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


def test_checkpoint_truncates_large_wal_with_an_idle_connection(tmp_path: Path) -> None:
    path = tmp_path / "facegen.db"
    wal = Path(f"{path}-wal")
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as idle:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("CREATE TABLE probe (data BLOB)")
        writer.execute("INSERT INTO probe VALUES (zeroblob(?))", (db.WAL_SIZE_LIMIT_BYTES,))
        assert wal.stat().st_size > db.WAL_SIZE_LIMIT_BYTES
        assert db.checkpoint_wal(writer) == (0, 0, 0)
        assert wal.stat().st_size == 0
        assert (
            idle.execute("SELECT length(data) FROM probe").fetchone()[0] == db.WAL_SIZE_LIMIT_BYTES
        )


@pytest.mark.parametrize("holder", ["reader", "writer"])
def test_checkpoint_bounds_lock_wait_and_restores_timeout(tmp_path: Path, holder: str) -> None:
    path = tmp_path / "facegen.db"
    with (
        closing(db.connect(path, busy_timeout_ms=5000)) as conn,
        closing(db.connect(path)) as other,
    ):
        conn.execute("CREATE TABLE probe (n INTEGER)")
        other.execute("BEGIN" if holder == "reader" else "BEGIN IMMEDIATE")
        if holder == "reader":
            other.execute("SELECT * FROM probe").fetchall()  # pin the reader's WAL end mark
            conn.execute("INSERT INTO probe VALUES (1)")
        start = time.monotonic()
        busy, _, _ = db.checkpoint_wal(conn, timeout_ms=20)
        assert time.monotonic() - start < 1
        assert busy == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        other.rollback()
        assert db.checkpoint_wal(conn) == (0, 0, 0)


def test_checkpoint_skips_memory_and_own_transaction(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    assert db.checkpoint_wal(conn) == (0, 0, 0)
    with closing(db.connect(tmp_path / "on-disk.db")) as disk, db.transaction(disk):
        assert db.checkpoint_wal(disk) == (0, 0, 0)
        assert disk.in_transaction


def test_checkpoint_handles_an_open_cursor_on_the_same_connection(tmp_path: Path) -> None:
    with (
        closing(db.connect(tmp_path / "on-disk.db")) as disk,
        closing(disk.execute("SELECT name FROM sqlite_schema")) as reading,
    ):
        assert db.checkpoint_wal(disk)[0] == 1
        assert reading.fetchall()


@pytest.mark.parametrize(
    "truncate_error", [sqlite3.OperationalError, sqlite3.DatabaseError, sqlite3.ProgrammingError]
)
def test_checkpoint_restores_timeout_after_a_truncate_error(
    tmp_path: Path, truncate_error: type[sqlite3.Error]
) -> None:
    class FailingTruncate(sqlite3.Connection):
        def execute(self, sql: str, parameters: tuple = ()) -> sqlite3.Cursor:
            if sql == "PRAGMA wal_checkpoint(TRUNCATE)":
                assert super().execute("PRAGMA busy_timeout").fetchone()[0] == 0
                raise truncate_error("simulated checkpoint I/O error")
            return super().execute(sql, parameters)

    path = tmp_path / "facegen.db"
    db.connect(path).close()
    with closing(sqlite3.connect(path, factory=FailingTruncate)) as conn:
        conn.execute("PRAGMA busy_timeout = 3030")
        assert db.checkpoint_wal(conn, timeout_ms=-1)[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 3030


def test_checkpoint_handles_connection_closing_during_truncate(tmp_path: Path) -> None:
    class ClosingConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters: tuple = ()) -> sqlite3.Cursor:
            if sql == "PRAGMA wal_checkpoint(TRUNCATE)":
                self.close()
            return super().execute(sql, parameters)

    path = tmp_path / "facegen.db"
    db.connect(path).close()
    with closing(sqlite3.connect(path, factory=ClosingConnection)) as conn:
        assert db.checkpoint_wal(conn) == (1, -1, -1)  # timeout restoration also fails
        assert db.checkpoint_wal(conn) == (1, -1, -1)  # already closed on entry


def test_an_older_database_is_migrated_by_one_connection_at_a_time(tmp_path: Path) -> None:
    path = tmp_path / "facegen.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as old:
        install_supported(old)
        finish_fixture(old)
    results: list[object] = []

    def open_it() -> None:
        try:
            with closing(db.connect(path)) as conn:
                results.append(db.schema_version(conn))
        except Exception as exc:  # noqa: BLE001 - the test reports it
            results.append(exc)

    # Two of the app's processes open it together after an update: both wait for the lock,
    # and the second finds the first has migrated it, rather than adding the same columns.
    with file_lock(db.migration_lock(path)):
        threads = [threading.Thread(target=open_it) for _ in range(2)]
        for t in threads:
            t.start()
        time.sleep(0.3)
        assert all(t.is_alive() for t in threads) and results == [], results
    for t in threads:
        t.join(20)
    assert results == [db.LATEST_VERSION] * 2


def test_an_up_to_date_database_opens_without_the_migration_lock(tmp_path: Path) -> None:
    path = tmp_path / "facegen.db"
    db.connect(path).close()
    db.migration_lock(path).unlink()
    with file_lock(db.migration_lock(path)):  # held elsewhere: no wait for it
        db.connect(path).close()


def test_newer_schema_is_refused(conn: sqlite3.Connection) -> None:
    conn.execute(f"PRAGMA user_version = {db.LATEST_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        db.migrate(conn)


def test_one_active_job_per_player(with_career: sqlite3.Connection) -> None:
    _job(with_career, "queued")
    with pytest.raises(sqlite3.IntegrityError):
        _job(with_career, "running")


def test_finished_jobs_do_not_block_a_new_one(with_career: sqlite3.Connection) -> None:
    for status in ("done", "failed", "cancelled"):
        _job(with_career, status)
    _job(with_career, "queued")
    assert with_career.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 4


def test_job_kind_and_status_are_checked(with_career: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        _job(with_career, "paused")


def test_one_current_image_per_player(with_career: sqlite3.Connection) -> None:
    sql = (
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, model, prompt,"
        " negative_prompt, seed, is_current, created_at) VALUES (1, 7, ?, 'initial', 'a', 'm',"
        " 'p', 'n', 1, 1, 'now')"
    )
    with_career.execute(sql, (1,))
    with pytest.raises(sqlite3.IntegrityError):
        with_career.execute(sql, (2,))


def test_transaction_commits(with_career: sqlite3.Connection) -> None:
    with db.transaction(with_career):
        _job(with_career, "done")
    assert with_career.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_transaction_rolls_back_on_request(with_career: sqlite3.Connection) -> None:
    with db.transaction(with_career, rollback=True):
        _job(with_career, "done")
    assert with_career.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_transaction_rolls_back_on_error(with_career: sqlite3.Connection) -> None:
    with pytest.raises(ValueError), db.transaction(with_career):
        _job(with_career, "done")
        raise ValueError
    assert with_career.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_failed_commit_releases_write_lock_and_connection(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"), db.transaction(conn):
            conn.execute("PRAGMA defer_foreign_keys = ON")
            _job(conn, "done")  # missing career is detected only at COMMIT

        assert not conn.in_transaction
        with db.transaction(other):
            assert other.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
        with db.transaction(conn):
            assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_sqlite_automatic_rollback_preserves_constraint_error(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE probe (value INTEGER UNIQUE ON CONFLICT ROLLBACK)")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"), db.transaction(conn):
        conn.executemany("INSERT INTO probe VALUES (?)", [(1,), (1,)])
    assert not conn.in_transaction
    assert conn.execute("SELECT * FROM probe").fetchall() == []


def test_rollback_failure_preserves_commit_error(conn: sqlite3.Connection) -> None:
    def deny_rollback(action, arg, *unused):
        if action == sqlite3.SQLITE_TRANSACTION and arg == "ROLLBACK":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(deny_rollback)
    try:
        with (
            pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY") as error,
            db.transaction(conn),
        ):
            conn.execute("PRAGMA defer_foreign_keys = ON")
            _job(conn, "done")
        assert any("not authorized" in note for note in error.value.__notes__)
    finally:
        conn.set_authorizer(None)
        conn.rollback()


def test_active_career_falls_back_to_the_last_synced(with_career: sqlite3.Connection) -> None:
    conn = with_career
    assert db.active_career_id(conn) == 1
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (2, 'c2', 'Two', '[]', 'now', 'now, and later')"
    )
    assert db.active_career_id(conn) == 2  # neither has a save time: the last synced
    conn.execute("UPDATE careers SET last_save_mtime = 5 WHERE id = 1")
    assert db.active_career_id(conn) == 1  # a known save time beats none


def test_queue_flag_and_pin_reads_use_their_partial_indexes(conn: sqlite3.Connection) -> None:
    """The worker's queue read walks the queue index in order (no sort of the whole queue)."""

    def plan(sql: str) -> str:
        return " ".join(r["detail"] for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}"))

    queue = plan(
        "SELECT j.id FROM jobs j WHERE j.career_id = 1"
        f" AND j.status = 'queued' ORDER BY {jobs.QUEUE_ORDER} LIMIT 3"
    )
    assert "jobs_queue" in queue and "TEMP B-TREE" not in queue
    assert "images_flagged" in plan(
        "SELECT unique_id FROM images WHERE career_id = 1"
        " AND flagged_at IS NOT NULL AND is_current = 1"
    )
    assert "players_pinned" in plan(
        "SELECT unique_id FROM players WHERE career_id = 1 AND pin IS NOT NULL"
    )


def _at_v18() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    install_v18(conn)
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'c1', 'Career', '[]', 'now', 'now')"
    )
    return conn


@pytest.mark.parametrize("old_colours", [(None, None), (13, None), (13, 4)])
def test_migration_20_keeps_player_and_any_known_fm_colours(
    old_colours: tuple[int | None, int | None],
) -> None:
    with closing(_at_v18()) as conn:
        conn.execute(
            "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,"
            " at_my_club, in_my_league, in_continental, academy)"
            " VALUES (1, 7, 'P', 100, 1, 1, 0, 0, 0, 0)"
        )
        hair, skin = old_colours
        if hair is not None:
            conn.execute(
                "ALTER TABLE players ADD COLUMN fm_hair_colour"
                " INTEGER CHECK (fm_hair_colour BETWEEN 1 AND 18)"
            )
            conn.execute("UPDATE players SET fm_hair_colour = ?", (hair,))
        if skin is not None:
            conn.execute(
                "ALTER TABLE players ADD COLUMN fm_skin_tone"
                " INTEGER CHECK (fm_skin_tone BETWEEN 0 AND 19)"
            )
            conn.execute("UPDATE players SET fm_skin_tone = ?", (skin,))
        assert bridge.convert_connection(conn) == db.LATEST_VERSION
        assert db.migrate(conn) == db.LATEST_VERSION
        row = conn.execute("SELECT name, fm_hair_colour, fm_skin_tone FROM players").fetchone()
        assert tuple(row) == ("P", hair, skin)
        conn.execute("UPDATE players SET fm_skin_tone = 0, fm_hair_colour = 18")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE players SET fm_skin_tone = 20")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE players SET fm_hair_colour = 0")


def _history(conn: sqlite3.Connection, before: dict, after: dict) -> None:
    conn.execute(
        "INSERT INTO settings_history (at, label, before, after) VALUES ('now', 'edit', ?, ?)",
        (json.dumps(before), json.dumps(after)),
    )


def test_old_global_gender_converts_both_role_choices_and_undo_sides(tmp_path: Path) -> None:
    from kitshot.pipeline import settings_history

    path = tmp_path / "settings.db"
    with closing(db.connect(path)) as conn:
        conn.execute(
            "INSERT INTO settings VALUES ('style.gender', ?, '2026-11-01')", (json.dumps("woman"),)
        )
        _history(conn, {"style.gender": "man"}, {"style.gender": "woman"})
    with closing(db.connect(path)) as conn:
        style = load_settings(conn).style
        assert (style.player_gender, style.staff_gender) == ("female", "female")
        assert db.rename_settings(conn) == 0
        settings_history.undo(conn)
        style = load_settings(conn).style
        assert (style.player_gender, style.staff_gender) == ("male", "male")
        settings_history.redo(conn)
        style = load_settings(conn).style
        assert (style.player_gender, style.staff_gender) == ("female", "female")
        settings_history.save_defaults(conn)
        assert (
            load_settings(conn).style.player_gender
            == load_settings(conn).style.staff_gender
            == "in_game"
        )


def test_the_mens_football_switch_becomes_the_football_choice_at_connect(tmp_path: Path) -> None:
    """User, 2026-11-29: "men's football only" off is "all"; Undo still works across it."""
    path = tmp_path / "facegen.db"
    conn = db.connect(path)
    conn.execute(
        "INSERT INTO settings (key, value, updated_at)"
        " VALUES ('eligibility.mens_football_only', 'false', 'then')"
    )
    _history(
        conn, {"eligibility.mens_football_only": None}, {"eligibility.mens_football_only": False}
    )
    conn.close()

    conn = db.connect(path)
    stored = dict(conn.execute("SELECT key, value FROM settings").fetchall())
    assert stored == {"eligibility.football": '"all"'}
    row = conn.execute("SELECT before, after FROM settings_history").fetchone()
    assert (json.loads(row[0]), json.loads(row[1])) == (
        {"eligibility.football": None},
        {"eligibility.football": "all"},
    )
    assert db.rename_settings(conn) == 0


def test_an_old_key_written_again_by_an_older_kitshot_wins(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO settings (key, value, updated_at)"
        " VALUES ('eligibility.football', '\"men\"', 'a')"
    )
    conn.execute(
        "INSERT INTO settings (key, value, updated_at)"
        " VALUES ('eligibility.mens_football_only', 'false', 'b')"
    )
    assert db.rename_settings(conn) == 1
    assert conn.execute("SELECT key, value, updated_at FROM settings").fetchall()[0][:] == (
        "eligibility.football",
        '"all"',
        "b",
    )


def test_with_nothing_to_rename_a_connection_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "facegen.db"
    db.connect(path).close()
    reader = db.connect(path)
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")  # a sync holding the write lock
    try:
        with closing(db.connect(path, busy_timeout_ms=100)) as quick:  # would time out on a write
            assert (
                quick.execute("PRAGMA journal_size_limit").fetchone()[0] == db.WAL_SIZE_LIMIT_BYTES
            )
    finally:
        writer.execute("ROLLBACK")
        writer.close()
        reader.close()


def test_upgrade_from_36_preserves_current_pictures_and_populates_live_indexes(tmp_path: Path):
    path = tmp_path / "schema36.db"
    insert_image = """INSERT INTO images(career_id, unique_id, version, reason, group_name, model,
                      prompt, negative_prompt, seed, is_current, created_at, storage_state)
                      VALUES (1, ?, ?, 'initial', 'a', '', '', '', 0, ?, '', ?)"""
    with closing(sqlite3.connect(path)) as old:
        old.executescript(SCHEMA_V36)
        old.execute("PRAGMA user_version=36")
        old.execute("""INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}')""")
        old.execute("""INSERT INTO careers(id, key, display_name, fingerprint, created_at, updated_at)
                       VALUES (1, 'one', 'First', '[]', '', '')""")
        old.executemany(insert_image, [(1, 1, 1, "full"), (2, 1, 1, "purged"), (1, 2, 0, "full")])
        old.execute("""INSERT INTO players(career_id, unique_id, name, ca, is_newgen, in_scope,
                    at_my_club, in_my_league, in_continental, academy, is_staff, staff_job)
                    VALUES (1,7,'Manager',100,0,1,0,0,0,0,1,'manager (you)')""")
        old.commit()

    bridge.convert(path)
    with closing(db.connect(path)) as conn:
        assert db.schema_version(conn) == db.LATEST_VERSION
        assert list(
            map(
                tuple,
                conn.execute(
                    "SELECT unique_id, version, is_current, storage_state FROM images ORDER BY id"
                ),
            )
        ) == [(1, 1, 1, "full"), (2, 1, 1, "purged"), (1, 2, 0, "full")]
        assert (
            conn.execute(
                "SELECT unique_id FROM players INDEXED BY players_present_staff "
                "WHERE present=1 AND is_staff=1 AND career_id=1"
            ).fetchone()[0]
            == 7
        )
        row = conn.execute(
            "SELECT MAX(id), COUNT(*), TOTAL(id) FROM images "
            "INDEXED BY images_visible_current WHERE is_current=1 AND storage_state!='purged'"
        ).fetchone()
        assert tuple(row) == (1, 1, 1.0)
        # The older unique index still protects every current image, even one already purged.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert_image, (2, 2, 1, "full"))
        schema_cookie = conn.execute("PRAGMA schema_version").fetchone()[0]

    with closing(db.connect(path)) as reopened:
        assert reopened.execute("PRAGMA schema_version").fetchone()[0] == schema_cookie
        assert reopened.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_dashboard_generations_upgrade_an_existing_v37_roster(tmp_path: Path) -> None:
    from kitshot.persistence import photo_index

    path = tmp_path / "v37.db"
    with closing(sqlite3.connect(path)) as old:
        old.executescript(SCHEMA_V37)
        old.execute("PRAGMA user_version=37")
        old.execute("INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}')")
        old.execute("""INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)
                       VALUES (1,'one','Test','[]','','')""")
        old.execute("""INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,
                    at_my_club,in_my_league,in_continental,academy) VALUES (1,7,'P',10,0,1,1,0,0,0)""")
        old.execute("INSERT INTO photos(unique_id,game) VALUES (7,1)")
        old.commit()
    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert photo_index.dashboard_revision(upgraded, 1) == (0, 0)
        assert tuple(upgraded.execute("SELECT unique_id, name FROM players").fetchone()) == (7, "P")
        upgraded.execute("UPDATE players SET tracked=1")
        upgraded.execute("DELETE FROM photos")
        assert photo_index.dashboard_revision(upgraded, 1) == (1, 1)


@pytest.mark.parametrize("existing", [False, True])
def test_concurrent_new_database_creation(tmp_path, monkeypatch, existing):
    path = tmp_path / "concurrent.db"
    if existing:
        path.touch()
    start = threading.Barrier(2)
    actual_preflight = db._preflight
    observed = threading.local()
    under_lock_versions = []

    def synchronized_preflight(path, timeout):
        version = actual_preflight(path, timeout)
        if getattr(observed, "initial", False):
            under_lock_versions.append(version)
        else:
            assert version == 0
            observed.initial = True
            # Both callers classify an empty database before either can acquire the lock.
            start.wait(timeout=10)
        return version

    def open_database():
        with closing(db.connect(path)) as conn:
            return db.schema_version(conn)

    with monkeypatch.context() as patch:
        patch.setattr(db, "_preflight", synchronized_preflight)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(open_database) for _ in range(2)]
            assert [future.result(timeout=20) for future in futures] == [db.LATEST_VERSION] * 2
    assert sorted(under_lock_versions) == [0, db.LATEST_VERSION]
    with closing(db.connect(path)) as conn:
        assert tuple(conn.execute("SELECT origin, decision FROM model_onboarding").fetchone()) == (
            "new",
            "pending",
        )
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@pytest.mark.parametrize("stage", ["setup", "migration", "repair"])
def test_failed_connect_closes_connection_and_can_resume(tmp_path, monkeypatch, stage):
    path = tmp_path / "interrupted.db"
    if stage == "repair":
        with closing(db.connect(path)) as conn:
            conn.execute("DROP TABLE journalist_pack_repairs")
    else:
        with closing(sqlite3.connect(path)) as conn:
            install_supported(conn)
            finish_fixture(conn)
            conn.commit()

    actual_connect = sqlite3.connect
    opened = []
    failure = RuntimeError("synthetic open failure")

    class SetupFailure(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if sql.startswith("PRAGMA busy_timeout"):
                raise failure
            return super().execute(sql, parameters)

    def track_open(*args, **kwargs):
        if stage == "setup" and not kwargs.get("uri"):
            kwargs["factory"] = SetupFailure
        conn = actual_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    def fail_repair(conn):
        conn.execute("CREATE TABLE incomplete_repair (value)")
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", track_open)
        if stage == "migration":
            patch.setitem(
                db.UPGRADES, 42, "CREATE TABLE incomplete_migration (value); SELECT missing;"
            )
            with pytest.raises(sqlite3.OperationalError, match="no such column: missing"):
                db.connect(path)
        else:
            if stage == "repair":
                patch.setattr(db, "_repair_media_ids", fail_repair)
            with pytest.raises(RuntimeError) as error:
                db.connect(path)
            assert error.value is failure
        assert opened
        for conn in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")

    with closing(actual_connect(path)) as conn:
        expected = {"setup": 40, "migration": 41, "repair": db.LATEST_VERSION}
        assert db.schema_version(conn) == expected[stage]
        assert (
            conn.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'incomplete_%'").fetchall()
            == []
        )
    with closing(db.connect(path)) as resumed:
        assert db.schema_version(resumed) == db.LATEST_VERSION
        assert resumed.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            resumed.execute(
                "SELECT name FROM sqlite_schema WHERE name='journalist_pack_repairs'"
            ).fetchone()
            is not None
        )


@pytest.mark.parametrize("stage", ["create", "version", "commit"])
def test_direct_creation_failure_is_atomic_and_retries_as_new(tmp_path, monkeypatch, stage):
    path = tmp_path / "new.db"
    actual_connect = sqlite3.connect
    blocked = []

    def authorize(action, arg1, arg2, database, source):
        denied = (
            (stage == "create" and action == sqlite3.SQLITE_CREATE_TABLE)
            or (
                stage == "version"
                and action == sqlite3.SQLITE_PRAGMA
                and arg1 == "user_version"
                and arg2 is not None
            )
            or (stage == "commit" and action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT")
        )
        if denied:
            blocked.append(action)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def connect_with_failure(*args, **kwargs):
        conn = actual_connect(*args, **kwargs)
        if not kwargs.get("uri"):
            conn.set_authorizer(authorize)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_with_failure)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            db.connect(path)
    assert len(blocked) == 1
    with closing(actual_connect(path)) as conn:
        assert db.schema_version(conn) == 0
        assert conn.execute("SELECT * FROM sqlite_schema").fetchall() == []
    with closing(db.connect(path)) as conn:
        assert db.schema_version(conn) == 43
        assert list(map(tuple, conn.execute("SELECT * FROM model_onboarding"))) == [
            (1, "new", "pending")
        ]


def test_future_upgrade_runs_once_from_creation_version(tmp_path, monkeypatch):
    path = tmp_path / "future.db"
    calls = []

    def upgrade(conn):
        calls.append(db.schema_version(conn))
        return "CREATE TABLE synthetic_upgrade (id INTEGER PRIMARY KEY); INSERT INTO synthetic_upgrade VALUES (1);"

    monkeypatch.setattr(db, "UPGRADES", {44: upgrade})
    monkeypatch.setattr(db, "LATEST_VERSION", 44)
    for _ in range(2):
        with closing(db.connect(path)) as conn:
            assert db.schema_version(conn) == 44
            assert list(map(tuple, conn.execute("SELECT * FROM synthetic_upgrade"))) == [(1,)]
            assert list(map(tuple, conn.execute("SELECT * FROM model_onboarding"))) == [
                (1, "new", "pending")
            ]
    assert calls == [43]
