"""Frozen supported schemas and separate recovery bridge regression cases."""

import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from fixtures.db import bridge
from fixtures.db.schema_v20 import (
    SCHEMA_V20,
    SCHEMA_V23,
    SCHEMA_V25,
    SCHEMA_V26,
    SCHEMA_V27,
    SCHEMA_V28,
    SCHEMA_V29,
    SCHEMA_V30,
    SCHEMA_V31,
    SCHEMA_V38,
    SCHEMA_V39,
    normalized_sql,
)
from fixtures.db.supported import GOLDEN_SCHEMA, finish_fixture, install_supported, populate_fixture
from fixtures.db.v18 import install_v18

from kitshot.core.manager_studio import StudioSettings
from kitshot.persistence import club_queries, db, image_store, publication, review_seen
from kitshot.platform.procs import run_quiet

EXPECTED_USER_VERSION = 43


def test_migration_path_contains_only_supported_upgrades():
    assert db.MIN_SUPPORTED_VERSION == 40
    assert db.CREATE_VERSION == db.LATEST_VERSION == EXPECTED_USER_VERSION
    assert set(db.UPGRADES) == {41, 42, 43}


def _schema(conn: sqlite3.Connection) -> dict[tuple[str, str], dict[str, object]]:
    objects = {}
    for kind, name, sql in conn.execute("SELECT type, name, sql FROM sqlite_schema"):
        # Includes CHECK clauses, partial index predicates and entire trigger bodies.
        details: dict[str, object] = {"sql": normalized_sql(sql) if sql is not None else None}
        if kind == "table":
            columns = conn.execute(
                'SELECT name, type, "notnull", dflt_value, pk FROM pragma_table_info(?) ORDER BY cid',
                (name,),
            )
            details["columns"] = list(map(tuple, columns))
            keys = conn.execute(
                "SELECT * FROM pragma_foreign_key_list(?) ORDER BY id, seq", (name,)
            )
            details["foreign_keys"] = list(map(tuple, keys))
            # Includes implicit UNIQUE and PRIMARY KEY indexes, even on WITHOUT ROWID tables.
            indexes = conn.execute(
                'SELECT i.name, i."unique", i.origin, i.partial, x.name, x.desc, x.coll, x.key'
                " FROM pragma_index_list(?) AS i, pragma_index_xinfo(i.name) AS x"
                " ORDER BY i.name, x.seqno",
                (name,),
            )
            details["indexes"] = list(map(tuple, indexes))
        objects[kind, name] = details
    return objects


def test_fresh_database_matches_golden_schema(conn: sqlite3.Connection) -> None:
    assert conn.execute("PRAGMA user_version").fetchone()[0] == EXPECTED_USER_VERSION
    with closing(sqlite3.connect(":memory:")) as golden:
        golden.executescript(GOLDEN_SCHEMA)
        assert _schema(conn) == _schema(golden)


def _install_fresh_reference(conn: sqlite3.Connection) -> None:
    conn.executescript(GOLDEN_SCHEMA)
    conn.executescript("""
        PRAGMA user_version=43;
        INSERT INTO model_onboarding VALUES (1, 'new', 'pending');
        INSERT INTO portrait_retention_backfill VALUES
            (1, 'done', NULL, '{"players":0,"images":0,"career_images":{},"imports":0,"custom":0}');
    """)


def _assert_fresh_state(actual: sqlite3.Connection, expected: sqlite3.Connection) -> None:
    assert db.schema_version(actual) == db.schema_version(expected) == EXPECTED_USER_VERSION
    assert _schema(actual) == _schema(expected)
    for kind, name in _schema(expected):
        if kind == "table":
            assert list(map(tuple, actual.execute(f'SELECT * FROM "{name}"'))) == list(
                map(tuple, expected.execute(f'SELECT * FROM "{name}"'))
            ), name
            # Index list sequence is significant for equal-cost planner ties.
            for pragma in ("index_list", "foreign_key_list"):
                assert list(map(tuple, actual.execute(f"PRAGMA {pragma}('{name}')"))) == list(
                    map(tuple, expected.execute(f"PRAGMA {pragma}('{name}')"))
                ), (name, pragma)
    for conn in (actual, expected):
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    for query in (
        "SELECT unique_id FROM images WHERE career_id=1 AND flagged_at IS NOT NULL AND is_current=1",
        "SELECT id FROM jobs WHERE career_id=1 AND unique_id=7 AND status IN ('queued','running') ORDER BY id",
        "SELECT id FROM jobs WHERE status='queued' ORDER BY skipped,tier,rank,id",
        "SELECT unique_id FROM players WHERE career_id=1 AND pin IS NOT NULL",
    ):
        assert [row[3] for row in actual.execute("EXPLAIN QUERY PLAN " + query)] == [
            row[3] for row in expected.execute("EXPLAIN QUERY PLAN " + query)
        ]


@pytest.mark.parametrize("on_disk", [False, True])
def test_direct_creation_matches_frozen_reference_before_and_after_lazy_tables(
    tmp_path, monkeypatch, on_disk
):
    # A fresh production open must be independent of every historic upgrade.
    monkeypatch.setattr(db, "UPGRADES", {})
    path = tmp_path / "fresh.db" if on_disk else ":memory:"
    with (
        closing(db.connect(path)) as actual,
        closing(sqlite3.connect(":memory:", isolation_level=None)) as expected,
    ):
        expected.execute("PRAGMA foreign_keys=ON")
        _install_fresh_reference(expected)
        _assert_fresh_state(actual, expected)
        for conn in (actual, expected):
            populate_fixture(conn)
            with db.transaction(conn):
                publication.mark_pending(conn)
                assert publication.first_portrait_policy_check(conn, 1)
                review_seen.mark_seen(conn, 1, {"job:1"})
                image_store.mark_pictures_changed(conn, 1)
            assert publication.pending(conn)
            assert review_seen.seen_keys(conn, 1) == {"job:1"}
            assert image_store.picture_revision(conn, 1) == 1
            # Exercise the update and mask cancellation triggers with real rows.
            conn.execute(
                "INSERT INTO image_masks (image_id,master_path,model,status)"
                " SELECT id,master_path,'fixture','queued' FROM images"
            )
            conn.execute("UPDATE images SET is_current=0")
            assert conn.execute("SELECT * FROM image_masks").fetchall() == []
            conn.execute("UPDATE players SET agent_status=2")
            assert (
                conn.execute("SELECT revision FROM dashboard_revisions WHERE scope='1'").fetchone()[
                    0
                ]
                == 2
            )
            for sql in (
                "UPDATE players SET agent_status=256",
                "UPDATE jobs SET drafts=5",
                "UPDATE images SET career_id=99",
                "INSERT INTO model_onboarding VALUES (2,'new','pending')",
            ):
                with pytest.raises(sqlite3.IntegrityError):
                    conn.execute(sql)
        _assert_fresh_state(actual, expected)


def test_v18_upgrade_matches_fresh_schema_and_preserves_rows(
    tmp_path: Path, conn: sqlite3.Connection
) -> None:
    path = tmp_path / "synthetic-v18.db"
    with closing(sqlite3.connect(path)) as legacy:
        legacy.row_factory = sqlite3.Row
        legacy.execute("PRAGMA foreign_keys = ON")
        install_v18(legacy)
        populate_fixture(legacy)
        assert legacy.execute("PRAGMA user_version").fetchone()[0] == 18
        before = {}
        for table in (
            "careers",
            "players",
            "traits",
            "images",
            "jobs",
            "settings",
            "settings_history",
        ):
            (row,) = legacy.execute(f"SELECT * FROM {table}")
            before[table] = dict(row)

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == EXPECTED_USER_VERSION
        assert _schema(upgraded) == _schema(conn)
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        for table, expected in before.items():
            # Compare every v18 column by name so newly added columns are allowed.
            columns = ", ".join(expected)
            (row,) = upgraded.execute(f"SELECT {columns} FROM {table}")
            assert dict(row) == expected, table


@pytest.mark.parametrize(
    ("version", "schema"),
    [
        (23, SCHEMA_V23),
        (25, SCHEMA_V25),
        (26, SCHEMA_V26),
        (27, SCHEMA_V27),
        (28, SCHEMA_V28),
        (29, SCHEMA_V29),
    ],
)
def test_upgrade_adds_empty_facts_and_preserves_rows(
    tmp_path: Path, conn: sqlite3.Connection, version: int, schema: str
) -> None:
    path = tmp_path / f"synthetic-v{version}.db"
    with closing(sqlite3.connect(path)) as old:
        old.executescript(schema)
        old.executescript(f"PRAGMA user_version = {version}; PRAGMA foreign_keys = ON;")
        populate_fixture(old)
        if version >= 25:
            old.execute("UPDATE players SET regular_journalist = 1")
        if version >= 27:
            old.execute("UPDATE players SET conference_regular = 1")
        if version >= 28:
            old.execute("UPDATE players SET youth_coach_only = 1, outfit_requires_youth_squad = 1")
        if version >= 29:
            old.execute("UPDATE images SET held = 'locked'")
            old.execute(
                "INSERT INTO portrait_locks (career_id, unique_id, image_id, locked_at)"
                " SELECT career_id, unique_id, id, created_at FROM images"
            )
        old.execute(
            "INSERT INTO image_masks (image_id, master_path, model, status)"
            " SELECT id, master_path, 'test', 'queued' FROM images"
        )
        old.commit()
        old.row_factory = sqlite3.Row
        saved = {
            table: dict(old.execute(f"SELECT * FROM {table}").fetchone())
            for table in ("players", "careers", "jobs", "images", "image_masks")
        }

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == EXPECTED_USER_VERSION
        assert _schema(upgraded) == _schema(conn)
        for table, row in saved.items():
            assert dict(upgraded.execute(f"SELECT {', '.join(row)} FROM {table}").fetchone()) == row
        assert tuple(
            upgraded.execute("SELECT outfit_cadence, staff_team_slot FROM players").fetchone()
        ) == (0, None)
        assert tuple(
            upgraded.execute(
                "SELECT regular_journalist, conference_regular FROM players"
            ).fetchone()
        ) == (int(version >= 25), int(version >= 27))
        assert tuple(
            upgraded.execute(
                "SELECT youth_coach_only, outfit_requires_youth_squad FROM players"
            ).fetchone()
        ) == (int(version >= 28), int(version >= 28))
        assert upgraded.execute("SELECT * FROM manager_studio").fetchall() == []
        assert upgraded.execute("SELECT drafts FROM jobs").fetchone()[0] is None
        locks = upgraded.execute(
            "SELECT career_id, unique_id, image_id, locked_at FROM portrait_locks"
        )
        assert list(map(tuple, locks)) == (
            [(1, 2000000101, 1, "2026-01-01")] if version >= 29 else []
        )
        assert upgraded.execute("SELECT held FROM images").fetchone()[0] == (
            "locked" if version >= 29 else None
        )
        assert upgraded.execute("SELECT outfit_period FROM images").fetchone()[0] is None
        assert upgraded.execute("SELECT target_outfit FROM jobs").fetchone()[0] is None
        assert tuple(
            upgraded.execute(
                "SELECT season_year, season_first, season_last FROM careers"
            ).fetchone()
        ) == (None, None, None)
        with pytest.raises(sqlite3.IntegrityError):
            upgraded.execute("UPDATE players SET outfit_cadence = 1")
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []


def _database_files(path: Path) -> dict[str, bytes]:
    # Snapshot from another process. Closing a raw main-file descriptor in
    # this process can release SQLite's POSIX locks held by the writer.
    result = run_quiet(
        [
            sys.executable,
            "-c",
            (
                "import json, pathlib, sys; "
                # Windows locks byte zero beyond EOF on the empty migration lock.
                "print(json.dumps({p.name: p.read_bytes().hex() if p.stat().st_size else '' "
                "for p in pathlib.Path(sys.argv[1]).iterdir()}))"
            ),
            str(path.parent),
        ],
        timeout=10,
        check=True,
        capture_output=True,
    )
    return {name: bytes.fromhex(value) for name, value in json.loads(result.stdout).items()}


@pytest.mark.parametrize("journal", ["delete", "wal"])
@pytest.mark.parametrize(
    "version", [0, *range(1, 40), EXPECTED_USER_VERSION + 1, EXPECTED_USER_VERSION + 2]
)
def test_connect_rejects_unsupported_version(tmp_path: Path, version: int, journal: str) -> None:
    path = tmp_path / "unsupported # space.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as existing:
        assert existing.execute(f"PRAGMA journal_mode={journal}").fetchone()[0] == journal
        existing.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        existing.execute("INSERT INTO unrelated VALUES (123)")
        existing.execute(f"PRAGMA user_version = {version}")

    before = _database_files(path)
    with (
        pytest.raises(db.UnsupportedSchemaError, match="unversioned|older|newer") as error,
        closing(db.connect(path)),
    ):
        pass
    assert ("recovery-backup --standard" in str(error.value)) == (18 <= version < 40)
    assert _database_files(path) == before
    with closing(sqlite3.connect(path, isolation_level=None)) as existing:
        with pytest.raises(db.UnsupportedSchemaError):
            db.migrate(existing)
        assert not existing.in_transaction
        assert existing.total_changes == 0
        assert existing.execute("PRAGMA journal_mode").fetchone()[0] == journal
        assert db.schema_version(existing) == version
        assert existing.execute("SELECT * FROM unrelated").fetchall() == [(123,)]


def test_connect_rejects_unversioned_database_with_existing_table(tmp_path: Path) -> None:
    path = tmp_path / "unversioned.db"
    with closing(sqlite3.connect(path)) as existing:
        existing.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")

    with pytest.raises(RuntimeError), closing(db.connect(path)):
        pass


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_refusal_preserves_initialized_version_zero_without_tables(tmp_path, journal):
    path = tmp_path / "initialized.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("VACUUM")
        writer.execute(f"PRAGMA journal_mode={journal}")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA user_version=0")
        assert writer.execute("SELECT * FROM sqlite_schema").fetchall() == []
        before = _database_files(path)
        with pytest.raises(db.UnsupportedSchemaError, match="unversioned database is not empty"):
            db.connect(path)
        assert _database_files(path) == before
        with pytest.raises(db.UnsupportedSchemaError, match="unversioned database is not empty"):
            db.migrate(writer)
        assert _database_files(path) == before


def test_preflight_reader_allows_last_connection_to_remove_wal(tmp_path):
    path = tmp_path / "closing.db"
    wal = Path(f"{path}-wal")
    # Close the SQLite writer before releasing the preflight reader.
    with ExitStack() as reader, closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION}")
        reader.enter_context(db.open_shared_read(wal))
    assert not wal.exists()


def test_transient_windows_denial_cannot_hide_newer_wal_schema(tmp_path, monkeypatch):
    path = tmp_path / "denied.db"
    real_open = db.open_shared_read
    attempts = iter([5, "commit", 32, 33])
    elapsed = []
    committed = {}

    def interrupted(wal):
        match next(attempts, None):
            case "commit":
                # Another writer changes the snapshot. Its work takes longer than
                # the denial limit, but leaves time on the overall busy timeout.
                writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION + 1}")
                committed.update(_database_files(path))
                elapsed.append(0.3)
            case int(code):
                error = PermissionError(13, "denied", str(wal))
                error.winerror = code
                raise error
        return real_open(wal)

    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION}")
        writer.execute("PRAGMA journal_mode=WAL")
        monkeypatch.setattr(db, "open_shared_read", interrupted)
        monkeypatch.setattr(
            db, "time", SimpleNamespace(monotonic=lambda: sum(elapsed), sleep=elapsed.append)
        )
        with pytest.raises(db.UnsupportedSchemaError, match="newer"):
            db.validate_schema(path)
        assert next(attempts, None) is None
        assert _database_files(path) == committed


@pytest.mark.parametrize(
    "timeout_ms,winerror,wait", [(0, 5, 0), (12, 32, 0.012), (60000, 5, 0.25), (5000, None, 0)]
)
def test_denied_wal_preserves_error_and_bounds_wait(
    tmp_path, monkeypatch, timeout_ms, winerror, wait
):
    path = tmp_path / "access.db"
    denied = PermissionError(13, "denied", f"{path.resolve()}-wal")
    if winerror is not None:
        denied.winerror = winerror
    sleeps = []

    def blocked(wal):
        raise denied

    monkeypatch.setattr(db, "open_shared_read", blocked)
    monkeypatch.setattr(
        db, "time", SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append)
    )
    with pytest.raises(PermissionError) as caught:
        db.validate_schema(path, busy_timeout_ms=timeout_ms)
    assert caught.value is denied
    assert sum(sleeps) == pytest.approx(wait)


def test_connect_reads_version_committed_in_wal(tmp_path: Path) -> None:
    path = tmp_path / "wal-version.db"
    with closing(db.connect(path)) as initial:
        assert db.schema_version(initial) == EXPECTED_USER_VERSION

    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION + 1}")
        before = _database_files(path)
        assert int.from_bytes(before[path.name][60:64], "big") == EXPECTED_USER_VERSION
        with pytest.raises(RuntimeError, match="newer"), closing(db.connect(path)):
            pass
        assert _database_files(path) == before
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION}")
        with closing(db.connect(path)) as supported:
            assert db.schema_version(supported) == EXPECTED_USER_VERSION


@pytest.mark.parametrize("version", [0, 17, 39, EXPECTED_USER_VERSION + 1])
@pytest.mark.parametrize("missing_shm", [False, True])
def test_refusal_preserves_unprimed_wal_and_sidecars(tmp_path, version, missing_shm):
    path = tmp_path / "live.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        writer.execute("INSERT INTO unrelated VALUES (123)")
        writer.execute(f"PRAGMA user_version={version}")
        before = _database_files(path)
        assert path.name + "-wal" in before
        assert path.name + "-shm" in before
        if missing_shm:
            # Model an interrupted writer with an intact WAL and missing index.
            # Use an isolated copy so the live writer's SHM is never removed.
            crash = tmp_path / "crash"
            crash.mkdir()
            for name, contents in before.items():
                if not name.endswith("-shm"):
                    (crash / name).write_bytes(contents)
            path = crash / path.name
            before = _database_files(path)
        with (
            pytest.raises(RuntimeError, match="unversioned|older|newer"),
            closing(db.connect(path)),
        ):
            pass
        assert _database_files(path) == before
        with closing(sqlite3.connect(path)) as reader:
            assert db.schema_version(reader) == version
            assert reader.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert reader.execute("SELECT * FROM unrelated").fetchall() == [(123,)]


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_connect_rechecks_schema_after_waiting_for_migration_lock(tmp_path, monkeypatch, journal):
    path = tmp_path / "lock-race.db"
    with closing(sqlite3.connect(path)) as existing:
        install_supported(existing)
        finish_fixture(existing)
        existing.commit()
        assert existing.execute(f"PRAGMA journal_mode={journal}").fetchone()[0] == journal

    actual_lock = db.file_lock
    after = {}

    @contextmanager
    def racing_lock(lock_path):
        with actual_lock(lock_path), closing(sqlite3.connect(path, isolation_level=None)) as writer:
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION + 1}")
            after.update(_database_files(path))
            try:
                yield
            finally:
                assert _database_files(path) == after

    monkeypatch.setattr(db, "file_lock", racing_lock)
    with pytest.raises(RuntimeError, match="newer"), closing(db.connect(path)):
        pass
    assert after


def test_refusal_preserves_an_existing_sqlite_write_lock(tmp_path):
    path = tmp_path / "locked.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        writer.execute("PRAGMA user_version=17")
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(RuntimeError, match="older"):
            db.connect(path)
        result = run_quiet(
            [
                sys.executable,
                "-c",
                (
                    "import sqlite3, sys; "
                    "conn = sqlite3.connect(sys.argv[1], timeout=0); "
                    "conn.execute('BEGIN IMMEDIATE')"
                ),
                str(path),
            ],
            timeout=10,
            capture_output=True,
        )
        assert result.returncode != 0
        assert b"database is locked" in result.stderr
        writer.execute("ROLLBACK")


def test_supported_wal_version_supersedes_older_main(tmp_path):
    path = tmp_path / "wal-upgrade.db"
    with closing(db.connect(path)) as initial:
        initial.execute("PRAGMA user_version=17")
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION}")
        before = _database_files(path)
        assert int.from_bytes(before[path.name][60:64], "big") == 17
        with closing(db.connect(path)) as upgraded:
            assert db.schema_version(upgraded) == EXPECTED_USER_VERSION


@pytest.mark.parametrize("damage", ["truncated", "checksum"])
def test_refusal_ignores_invalid_wal_tail(tmp_path, damage):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "database.db"
    with closing(db.connect(path)):
        pass
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA user_version=17")
        writer.execute(f"PRAGMA user_version={EXPECTED_USER_VERSION + 1}")
        snapshot = _database_files(path)

    crash = tmp_path / "crash"
    crash.mkdir()
    path = crash / path.name
    path.write_bytes(snapshot[path.name])
    wal = snapshot[path.name + "-wal"]
    if damage == "truncated":
        wal = wal[:-1]
    else:
        wal = wal[:-1] + bytes([wal[-1] ^ 1])
    (crash / (path.name + "-wal")).write_bytes(wal)
    before = _database_files(path)
    with pytest.raises(RuntimeError, match="older"):
        db.connect(path)
    assert _database_files(path) == before
    with closing(sqlite3.connect(path)) as reader:
        assert db.schema_version(reader) == 17


def test_connect_does_not_replace_invalid_file(tmp_path: Path) -> None:
    path = tmp_path / "invalid.db"
    path.write_bytes(b"synthetic invalid SQLite data")
    before = _database_files(path)
    with pytest.raises(sqlite3.DatabaseError), closing(db.connect(path)):
        pass
    assert _database_files(path) == before


def test_v20_upgrade_preserves_existing_rows(tmp_path: Path) -> None:
    path = tmp_path / "synthetic-v20.db"
    with closing(sqlite3.connect(path)) as legacy:
        legacy.executescript(SCHEMA_V20)
        legacy.executescript("""
            PRAGMA foreign_keys = ON;
            PRAGMA user_version = 20;
            INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)
                VALUES (1, 'career', 'Career', 'fingerprint', '2026-01-01', '2026-01-02');
            INSERT INTO settings_history (id, at, label, before, after)
                VALUES (2, '2026-01-02', 'change', '{}', '{}');
            INSERT INTO custom_portraits (career_id, unique_id, digest, updated_at, published, png)
                VALUES (1, 42, 'digest', '2026-01-02', 1, X'010203');
            INSERT INTO settings_history_values (id, inherited_before, inherited_after)
                VALUES (2, '["before"]', '["after"]');
            INSERT INTO worker_pack_due (career_id, generation) VALUES (1, 7);
        """)
        tables = ("custom_portraits", "settings_history_values", "worker_pack_due")
        before = {table: legacy.execute(f"SELECT * FROM {table}").fetchone() for table in tables}

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == EXPECTED_USER_VERSION
        for table, expected in before.items():
            (row,) = upgraded.execute(f"SELECT * FROM {table}")
            assert tuple(row) == expected, table
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []


def test_concurrent_v40_connections_upgrade_to_current_version(tmp_path: Path) -> None:
    path = tmp_path / "concurrent-v18.db"
    with closing(sqlite3.connect(path)) as legacy:
        install_supported(legacy)
        finish_fixture(legacy)
        legacy.commit()

    start = Barrier(2)

    def connect_and_read_version() -> int:
        start.wait(timeout=10)
        with closing(db.connect(path)) as upgraded:
            return upgraded.execute("PRAGMA user_version").fetchone()[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        connections = [pool.submit(connect_and_read_version) for _ in range(2)]
        assert [result.result() for result in connections] == [EXPECTED_USER_VERSION] * 2


@pytest.mark.parametrize("occupied", [False, True])
def test_media_id_repair_moves_lock_or_clears_retired_selection(tmp_path, occupied):
    path = tmp_path / "repair.db"
    with closing(db.connect(path)) as conn:
        populate_fixture(conn)
        person = conn.execute("SELECT career_id, unique_id FROM players").fetchone()
        cid, uid = person
        image = conn.execute(
            "SELECT id FROM images WHERE career_id=? AND unique_id=?", person
        ).fetchone()[0]
        conn.execute("UPDATE players SET is_staff=0, media_role='journalist'")
        conn.execute("UPDATE images SET is_current=1")
        conn.execute("INSERT INTO portrait_locks VALUES (?,?,?,'now')", (cid, uid, image))
        conn.execute(
            "INSERT INTO manager_studio(career_id,unique_id,updated_at) VALUES (?,?,'today')",
            (cid, uid),
        )
        if occupied:
            conn.execute(
                "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(?,?,?,?)",
                (cid, uid + 1, "d" * 64, b"synthetic"),
            )
        conn.execute("DROP TABLE journalist_pack_repairs")
    with closing(db.connect(path)) as repaired:
        locks = list(map(tuple, repaired.execute("SELECT unique_id,image_id FROM portrait_locks")))
        looks = [r[0] for r in repaired.execute("SELECT unique_id FROM manager_studio")]
        assert looks == ([] if occupied else [uid + 1])
        assert locks == ([] if occupied else [(uid + 1, image)])
        assert repaired.execute("SELECT is_current FROM images WHERE id=?", (image,)).fetchone()[
            0
        ] == int(not occupied)
        repaired.execute("DELETE FROM images WHERE id=?", (image,))
        assert repaired.execute("SELECT * FROM portrait_locks").fetchall() == []


def test_v29_backfills_only_previously_applied_pictures(tmp_path):
    path = tmp_path / "schema29.db"
    with closing(sqlite3.connect(path)) as old:
        old.executescript(SCHEMA_V29)
        populate_fixture(old)
        old.execute("PRAGMA user_version=29")
        for version, restored, held, evidence in [
            (2, "restored", "locked", '{"passed":true}'),
            (3, None, "locked", '{"passed":true}'),
            (4, None, None, '{"passed":false}'),
            (5, None, None, '{"passed":true}'),
            (6, None, None, '{"passed":1}'),
            (7, None, None, "invalid"),
        ]:
            old.execute(
                "INSERT INTO images (career_id,unique_id,version,reason,group_name,model,prompt,"
                "negative_prompt,seed,is_current,created_at,restored_at,held,check_result)"
                " SELECT career_id,unique_id,?,reason,group_name,model,prompt,negative_prompt,seed,"
                "0,'created',?,?,? FROM images WHERE id=1",
                (version, restored, held, evidence),
            )
        old.commit()
    bridge.convert(path)
    with closing(db.connect(path)) as conn:
        assert [r[0] for r in conn.execute("SELECT applied_at FROM images ORDER BY version")] == [
            "2026-01-01",
            "restored",
            None,
            None,
            "created",
            None,
            None,
        ]
        assert conn.execute("SELECT * FROM studio_presets").fetchall() == []
        assert conn.execute("SELECT * FROM manager_studio").fetchall() == []


def test_v30_studio_keeps_old_outfit_and_distinguishes_cleared_appearance(tmp_path):
    path = tmp_path / "studio.db"
    with closing(sqlite3.connect(path)) as legacy:
        legacy.executescript(SCHEMA_V30)
        populate_fixture(legacy)
        legacy.execute("PRAGMA user_version=30")
        legacy.execute("INSERT INTO manager_studio VALUES (1,42,'woman','a wool coat','today')")
        legacy.commit()
    bridge.convert(path)
    with closing(db.connect(path)) as conn:
        assert club_queries.studio_settings(conn, 1, 42) == StudioSettings(
            gender="woman", outfit_prompt="a wool coat", appearance_prompt=None
        )
        cleared = StudioSettings(gender="man", outfit_prompt="silver jacket", appearance_prompt="")
        club_queries.store_studio(conn, 1, 42, cleared)
    with closing(db.connect(path)) as conn:
        assert club_queries.studio_settings(conn, 1, 42) == cleared
        assert club_queries.studio_settings(conn, 1, 43) == StudioSettings()


def test_v31_upgrade_captures_retention_bounds_and_keeps_foreign_keys(tmp_path):
    path = tmp_path / "synthetic-v31.db"
    with closing(sqlite3.connect(path)) as old:
        old.row_factory = sqlite3.Row
        old.executescript(SCHEMA_V31)
        old.executescript("PRAGMA user_version=31; PRAGMA foreign_keys=ON;")
        populate_fixture(old)
        old.commit()
        bridge.convert_connection(old)
        assert tuple(
            old.execute(
                "SELECT pass, cursor_key, json_extract(upper_bounds,'$.images')"
                " FROM portrait_retention_backfill"
            ).fetchone()
        ) == ("owners", None, 1)
        assert tuple(
            old.execute(
                "SELECT retention_owner,apply_seq,storage_state,archive_path,legacy_hold FROM images"
            ).fetchone()
        ) == (None, None, "full", None, 0)
        with pytest.raises(sqlite3.IntegrityError):
            old.execute("UPDATE images SET retention_owner=99")
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == EXPECTED_USER_VERSION
        assert upgraded.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            upgraded.execute("SELECT pass FROM portrait_retention_backfill").fetchone()[0] == "done"
        )


def test_v38_upgrade_keeps_existing_three_draft_jobs_and_extends_the_constraint(tmp_path):
    path = tmp_path / "studio-draft-count.db"
    with closing(sqlite3.connect(path)) as old:
        old.row_factory = sqlite3.Row
        old.executescript(SCHEMA_V38)
        old.executescript("PRAGMA user_version=38; PRAGMA foreign_keys=ON;")
        populate_fixture(old)
        old.execute("INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}')")
        old.execute("UPDATE jobs SET drafts=3")
        old.commit()
        before = dict(old.execute("SELECT * FROM jobs").fetchone())

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == EXPECTED_USER_VERSION
        assert dict(upgraded.execute("SELECT * FROM jobs").fetchone()) == before
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        for count in (1, 2, 4, 8, None):
            upgraded.execute("UPDATE jobs SET drafts=?", (count,))
            assert upgraded.execute("SELECT drafts FROM jobs").fetchone()[0] == count
        for count in (0, 5):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                upgraded.execute("UPDATE jobs SET drafts=?", (count,))


def test_v39_upgrade_preserves_people_portraits_pins_and_dashboard_triggers(tmp_path):
    path = tmp_path / "support-contacts.db"
    with closing(sqlite3.connect(path)) as old:
        old.executescript(SCHEMA_V39)
        old.executescript("PRAGMA user_version=39; PRAGMA foreign_keys=ON;")
        populate_fixture(old)
        old.executescript("""
            UPDATE players SET rowid = 12, pin = 'b' WHERE unique_id = 2000000101;
            INSERT INTO players (
                rowid, career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,
                in_my_league, in_continental, academy, media_role, local_media, pin, outfit_cadence
            ) VALUES (21, 1, 201, 'Assistant', 0, 0, 1, 0, 0, 0, 0, 'personal assistant', 1, 'a', 2),
                     (30, 1, 202, 'Press officer', 0, 0, 1, 0, 0, 0, 0, 'press officer', 1, NULL, 3),
                     (45, 1, 203, 'Journalist', 0, 0, 1, 0, 0, 0, 0, 'journalist', 1, 'never', 3);
            INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}');
            INSERT INTO custom_portraits (career_id, unique_id, digest, published, png)
                VALUES (1, 201, 'synthetic', 1, X'010203');
            INSERT INTO portrait_locks (career_id, unique_id, image_id, locked_at)
                VALUES (1, 2000000101, 1, '2026-01-02');
        """)
        tables = (
            "careers",
            "players",
            "images",
            "jobs",
            "traits",
            "settings",
            "settings_history",
            "custom_portraits",
            "portrait_locks",
            "dashboard_revisions",
            "portrait_retention_backfill",
        )
        selects = {}
        for table in tables:
            columns = [row[1] for row in old.execute(f"PRAGMA table_info({table})")]
            if table == "players":
                columns.insert(0, "rowid")
            selects[table] = f"SELECT {', '.join(columns)} FROM {table} ORDER BY 1"
        before = {table: old.execute(query).fetchall() for table, query in selects.items()}
        revision = old.execute(
            "SELECT revision FROM dashboard_revisions WHERE scope='1'"
        ).fetchone()[0]

    bridge.convert(path)
    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == EXPECTED_USER_VERSION
        for table, saved in before.items():
            rows = upgraded.execute(selects[table])
            assert list(map(tuple, rows)) == saved, table
        assert upgraded.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []

        upgraded.execute(
            "UPDATE players SET media_role = 'player liaison officer' WHERE unique_id = 201"
        )
        upgraded.execute(
            "UPDATE players SET media_role = 'supporter spokesperson' WHERE unique_id = 202"
        )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            upgraded.execute("UPDATE players SET media_role = 'unknown role' WHERE unique_id = 203")
        assert (
            upgraded.execute("SELECT revision FROM dashboard_revisions WHERE scope='1'").fetchone()[
                0
            ]
            == revision + 2
        )
        assert club_queries.tab_uids(upgraded, 1, "staff") == [201, 202]


def test_v40_migration_preserves_rows_roles_portraits_and_queue_tiers(tmp_path):
    path = tmp_path / "agents.db"
    with closing(sqlite3.connect(path)) as old:
        old.row_factory = sqlite3.Row
        install_supported(old, 40)
        old.executescript("PRAGMA user_version=40; PRAGMA foreign_keys=ON;")
        populate_fixture(old)
        old.executescript("""
            UPDATE players SET rowid=12, pin='b' WHERE unique_id=2000000101;
            INSERT INTO players (
                rowid, career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,
                in_my_league, in_continental, academy, media_role, is_staff, local_media, pin,
                outfit_cadence
            ) VALUES (21, 1, 201, 'Coach', 0, 0, 1, 1, 1, 0, 0, NULL, 1, 0, 'a', 2),
                     (30, 1, 202, 'Press officer', 0, 0, 1, 0, 0, 0, 0, 'press officer', 0, 1, NULL, 3),
                     (45, 1, 203, 'Journalist', 0, 0, 1, 0, 0, 0, 0, 'journalist', 0, 1, 'never', 3),
                     (48, 1, 204, 'Liaison', 0, 0, 1, 0, 0, 0, 0, 'player liaison officer', 0, 1, 'a', 2),
                     (52, 1, 205, 'Spokesperson', 0, 0, 1, 0, 0, 0, 0, 'supporter spokesperson', 0, 1, 'b', 2),
                     (56, 1, 206, 'Assistant', 0, 0, 1, 0, 0, 0, 0, 'personal assistant', 0, 1, 'a', 2);
            INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}');
            INSERT INTO custom_portraits (career_id, unique_id, digest, published, png)
                VALUES (1, 201, 'synthetic', 1, X'010203');
            INSERT INTO portrait_locks (career_id, unique_id, image_id, locked_at)
                VALUES (1, 2000000101, 1, '2026-01-02');
            INSERT INTO jobs (id,career_id,unique_id,kind,group_name,tier,rank,status,manual,
                reason,created_at,updated_at,revision,skipped)
            VALUES (2,1,201,'initial','c',4,-100,'queued',0,'fixture','before','now',2,1),
                   (3,1,202,'initial','c',4,-90,'running',0,'fixture','before','now',3,0),
                   (4,1,203,'initial','c',4,-80,'done',0,'fixture','before','now',4,2),
                   (5,1,204,'redraw','c',0,-70,'queued',1,'fixture','before','now',5,0),
                   (6,1,205,'initial','b',3,-60,'queued',0,'fixture','before','now',6,0);
        """)
        tables = (
            "careers",
            "players",
            "images",
            "jobs",
            "traits",
            "settings",
            "settings_history",
            "custom_portraits",
            "portrait_locks",
            "dashboard_revisions",
            "portrait_retention_backfill",
        )
        selects = {}
        for table in tables:
            columns = [row[1] for row in old.execute(f"PRAGMA table_info({table})")]
            if table == "players":
                columns.insert(0, "rowid")
            selects[table] = f"SELECT {', '.join(columns)} FROM {table} ORDER BY 1"
        before = {
            table: [dict(row) for row in old.execute(query)] for table, query in selects.items()
        }
        for job in before["jobs"]:
            if job["group_name"] == "c" and job["tier"] == 4:
                job["tier"] = 5
        old.commit()

    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == EXPECTED_USER_VERSION
        for table, saved in before.items():
            assert [dict(row) for row in upgraded.execute(selects[table])] == saved, table
        assert upgraded.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        assert [
            tuple(r)
            for r in upgraded.execute(
                "SELECT agent_status,agent_client_count,agent_elite_client_count,"
                "agent_priority_client_count,agent_max_client_ca,agent_my_club_client_count,"
                "agent_my_league_client_count FROM players"
            )
        ] == [(None, 0, 0, 0, 0, 0, 0)] * 7
        upgraded.execute("""
            INSERT INTO players (
                career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,in_my_league,
                in_continental,academy,media_role,agent_status,agent_client_count,
                agent_elite_client_count,agent_priority_client_count,agent_max_client_ca,
                agent_my_club_client_count,agent_my_league_client_count
            ) VALUES (1,701,'Agent',0,0,1,0,0,0,0,'agent',2,8,3,5,175,1,2),
                     (1,702,'Intermediary',0,0,1,0,0,0,0,'intermediary',3,0,0,0,0,0,0);
        """)
        assert tuple(
            upgraded.execute(
                "SELECT agent_status,agent_client_count,agent_elite_client_count,"
                "agent_priority_client_count,agent_max_client_ca,agent_my_club_client_count,"
                "agent_my_league_client_count FROM players WHERE unique_id=701"
            ).fetchone()
        ) == (2, 8, 3, 5, 175, 1, 2)
        for field, value in (
            ("media_role", "'unknown'"),
            ("agent_status", 256),
            ("agent_client_count", -1),
            ("agent_elite_client_count", -1),
            ("agent_max_client_ca", 201),
            ("agent_priority_client_count", -1),
            ("agent_my_club_client_count", -1),
            ("agent_my_league_client_count", -1),
        ):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                upgraded.execute(f"UPDATE players SET {field}={value} WHERE unique_id=701")
        assert db.migrate(upgraded) == db.LATEST_VERSION
        assert upgraded.execute("SELECT tier FROM jobs WHERE id=2").fetchone()[0] == 5


def test_v41_migration_preserves_agent_rows_portraits_pins_and_jobs(tmp_path):
    path = tmp_path / "agents-v41.db"
    with closing(sqlite3.connect(path)) as old:
        old.row_factory = sqlite3.Row
        install_supported(old, 41)
        old.executescript("PRAGMA user_version=41; PRAGMA foreign_keys=ON;")
        populate_fixture(old)
        old.executescript("""
            INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}');
            INSERT INTO players (
                rowid,career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,
                in_my_league,in_continental,academy,media_role,agent_status,
                agent_elite_client_count,agent_my_league_client_count,group_name,pin
            ) VALUES
                (21,1,701,'Agent A',0,1,1,0,0,0,0,'agent',2,3,1,'a',NULL),
                (33,1,702,'Agent B',0,1,1,0,0,0,0,'agent',1,0,1,'b','b'),
                (45,1,703,'Drawn intermediary',0,1,1,0,0,0,0,'intermediary',3,0,0,'a','never');
            INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,
                negative_prompt,seed,is_current,created_at,published_path)
                VALUES(1,703,1,'initial','a','model','prompt','negative',1,1,'now','photo.png');
            INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,manual,
                reason,created_at,updated_at)
                VALUES (1,701,'initial','a',3,-100,'queued',0,'fixture','before','now'),
                       (1,702,'initial','b',4,-90,'queued',0,'fixture','before','now');
            INSERT INTO custom_portraits (career_id,unique_id,digest,published,png)
                VALUES (1,702,'custom',1,X'010203');
        """)
        selects = {}
        for table in ("players", "images", "jobs", "custom_portraits", "dashboard_revisions"):
            columns = [row[1] for row in old.execute(f"PRAGMA table_info({table})")]
            if table == "players":
                columns.insert(0, "rowid")
            selects[table] = f"SELECT {', '.join(columns)} FROM {table} ORDER BY 1"
        before = {
            table: [dict(row) for row in old.execute(query)] for table, query in selects.items()
        }
        old.commit()

    with closing(db.connect(path)) as upgraded:
        assert db.schema_version(upgraded) == 43
        for table, saved in before.items():
            assert [dict(row) for row in upgraded.execute(selects[table])] == saved, table
        fields = (
            "agent_adjacent_client_count, agent_continental_client_count, agent_in_my_continent"
        )
        assert [tuple(row) for row in upgraded.execute(f"SELECT {fields} FROM players")] == [
            (0, 0, 0)
        ] * 4
        upgraded.execute(
            "UPDATE players SET agent_adjacent_client_count=2, agent_continental_client_count=3,"
            " agent_in_my_continent=1 WHERE unique_id=701"
        )
        assert tuple(
            upgraded.execute(f"SELECT {fields} FROM players WHERE unique_id=701").fetchone()
        ) == (2, 3, 1)
        for field, value in (
            ("agent_adjacent_client_count", -1),
            ("agent_continental_client_count", -1),
            ("agent_in_my_continent", 2),
        ):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                upgraded.execute(f"UPDATE players SET {field}={value} WHERE unique_id=701")
        assert upgraded.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.migrate(upgraded) == db.LATEST_VERSION


@pytest.mark.parametrize("version", [40, 41, 42])
def test_supported_upgrade_matches_frozen_reference_and_reopens(tmp_path, version):
    path = tmp_path / f"supported-{version}.db"
    with (
        closing(sqlite3.connect(path, isolation_level=None)) as old,
        closing(sqlite3.connect(":memory:", isolation_level=None)) as expected,
    ):
        old.execute("PRAGMA foreign_keys=ON")
        expected.execute("PRAGMA foreign_keys=ON")
        install_supported(old, version)
        _install_fresh_reference(expected)
        old.execute(
            "INSERT INTO portrait_retention_backfill VALUES "
            '(1,\'done\',NULL,\'{"players":0,"images":0,"career_images":{},"imports":0,"custom":0}\')'
        )
        expected.execute("UPDATE model_onboarding SET origin='upgrade'")
        for conn in (old, expected):
            populate_fixture(conn)
            conn.execute("UPDATE players SET rowid=12,pin='b'")
            conn.execute("""
                INSERT INTO players (rowid,career_id,unique_id,name,ca,is_newgen,in_scope,
                    at_my_club,in_my_league,in_continental,academy,media_role,pin)
                VALUES (51,1,702,'Liaison',0,0,1,0,0,0,0,'player liaison officer','a')
            """)
            conn.execute("UPDATE jobs SET group_name='c',drafts=3")
            conn.execute("UPDATE jobs SET tier=?", (4 if conn is old and version == 40 else 5,))
            conn.execute("UPDATE images SET applied_at=created_at")
            conn.execute("INSERT INTO portrait_locks VALUES (1,2000000101,1,'fixture')")
            conn.execute(
                "INSERT INTO custom_portraits(career_id,unique_id,digest,png) "
                "VALUES (1,702,'fixture',X'010203')"
            )
            conn.execute("INSERT INTO settings_history_values VALUES (1,'{}','{}')")
            if version >= 41:
                conn.execute("UPDATE players SET agent_status=2 WHERE unique_id=702")

        with closing(db.connect(path)) as upgraded:
            _assert_fresh_state(upgraded, expected)
            assert [
                tuple(row)
                for row in upgraded.execute("SELECT rowid,unique_id FROM players ORDER BY rowid")
            ] == [(12, 2000000101), (51, 702)]
        with closing(db.connect(path)) as reopened:
            _assert_fresh_state(reopened, expected)
