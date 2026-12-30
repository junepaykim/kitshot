"""Migration recovery uses synthetic databases and an independent frozen bridge."""

import hashlib
import shutil
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest
from fixtures.db import bridge, v18
from fixtures.db.supported import finish_fixture, install_supported, populate_fixture

from kitshot.persistence import db, db_backup
from kitshot.platform.procs import run_quiet


def legacy(path: Path, version: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        if version >= 40:
            install_supported(conn, version)
        else:
            v18.install_v18(conn)
        populate_fixture(conn)
        conn.execute("""INSERT INTO players (
            career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,in_my_league,
            in_continental,academy) VALUES (1,2000000102,'Second fixture',110,1,1,0,1,0,0)""")
        if version >= 40:
            finish_fixture(conn)
            # This recovery fixture represents a database whose lazy repairs
            # have never run, just like the pinned numbered-only reference.
            conn.execute("DROP TABLE press_officer_pack_repairs")
            conn.execute("DROP TABLE journalist_pack_repairs")
        conn.commit()
    if version < 40:
        bridge.convert(path, version)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE players SET rowid=23 WHERE unique_id=2000000101")
        conn.execute("UPDATE players SET rowid=51 WHERE unique_id=2000000102")
        conn.commit()


def backups(path: Path) -> list[Path]:
    return sorted(path.parent.glob(f"{path.name}.before-v*/{path.name}"))


def logical_rows(path: Path) -> dict:
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        tables = conn.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchall()
        return {
            name: sorted(conn.execute(f'SELECT * FROM "{name}"').fetchall(), key=repr)
            for (name,) in tables
        }


@pytest.mark.parametrize("version", [18, 20, 22, 31, 36, 39, 40, 41, 42])
def test_bridge_and_direct_upgrade_have_pinned_logical_results(tmp_path, version):
    path = tmp_path / "external" / "facegen.db"
    legacy(path, version)
    original = logical_rows(path)
    user_file = path.parent / "synthetic-portrait.png"
    user_file.write_bytes(b"synthetic image bytes")
    reference = tmp_path / "bridge.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE players SET name='Committed WAL player' WHERE unique_id=2000000101")
        with closing(sqlite3.connect(path)) as reader:
            expected = reader.execute(
                "SELECT name FROM players WHERE unique_id=2000000101"
            ).fetchone()[0]
        with closing(
            sqlite3.connect(db_backup.sqlite_file_uri(path, "mode=ro&immutable=1"), uri=True)
        ) as main_only:
            assert (
                main_only.execute("SELECT name FROM players WHERE unique_id=2000000101").fetchone()[
                    0
                ]
                == "Fixture Player"
            )
        assert expected == "Committed WAL player"
        backup = db_backup.recovery_backup(path)
        shutil.copyfile(backup, reference)
        run_quiet(
            [sys.executable, "-I", "-S", str(Path(bridge.__file__).resolve()), str(reference)],
            check=True,
            timeout=20,
        )
        assert db.schema_version(writer) == version
        assert logical_rows(backup)["players"] != original["players"]
        pinned_digest = (
            "29be8dc77d5a5505d3a7275a4f5f7d6e4bbbba696c86e730680138f988c66416"
            if version == 31
            else "a5f612b8acfde03609baf977513a23b07d5a85c20cc2888cdabd088a9cfe883d"
        )
        # Generated using the actual pinned Git source, in an isolated Python
        # interpreter with no site packages. The fixture works without Git history.
        assert (
            hashlib.sha256(repr(sorted(logical_rows(reference).items())).encode()).hexdigest()
            == pinned_digest
        )
        if version >= db.MIN_SUPPORTED_VERSION:
            with closing(sqlite3.connect(path, isolation_level=None)) as upgrade:
                upgrade.execute("PRAGMA foreign_keys=ON")
                assert db.migrate(upgrade) == 43
            assert len(backups(path)) == 2
            assert logical_rows(path) == logical_rows(reference)
        else:
            with pytest.raises(RuntimeError, match="older than the minimum"):
                db.connect(path)
            assert len(backups(path)) == 1
            assert logical_rows(path) == logical_rows(backup)
        for saved in backups(path):
            db_backup.verify_copy(saved, version)
            with closing(sqlite3.connect(saved)) as copy:
                assert copy.execute("SELECT rowid,name FROM players ORDER BY rowid").fetchall() == [
                    (23, expected),
                    (51, "Second fixture"),
                ]
        with closing(sqlite3.connect(reference)) as converted:
            assert converted.execute("SELECT rowid FROM players ORDER BY rowid").fetchall() == (
                [(1,), (2,)] if version <= 22 else [(23,), (51,)]
            )
    # The matching app can reopen a disposable copy; sibling user files survive.
    restored_dir = tmp_path / "restored-data"
    restored_dir.mkdir()
    restored = restored_dir / "facegen.db"
    shutil.copyfile(backup, restored)
    shutil.copyfile(user_file, restored_dir / user_file.name)
    assert logical_rows(restored) == logical_rows(backup)
    run_quiet(
        [sys.executable, "-I", "-S", str(Path(bridge.__file__).resolve()), str(restored)],
        check=True,
        timeout=20,
    )
    assert logical_rows(restored) == logical_rows(reference)
    assert user_file.read_bytes() == b"synthetic image bytes"
    assert (restored_dir / user_file.name).read_bytes() == b"synthetic image bytes"
    with closing(db.connect(reference)) as converted:
        assert db.schema_version(converted) == 43


@pytest.mark.parametrize("journal", ["delete", "wal"])
@pytest.mark.parametrize("version", [40, 41, 42])
def test_competing_openers_create_one_backup_and_current_needs_none(tmp_path, journal, version):
    path = tmp_path / "external" / "facegen.db"
    legacy(path, version)

    def open_version():
        with closing(db.connect(path)) as conn:
            return db.schema_version(conn)

    with closing(sqlite3.connect(path, isolation_level=None)) as idle:
        idle.execute(f"PRAGMA journal_mode={journal}")
        idle.execute("PRAGMA wal_autocheckpoint=0")
        idle.execute(
            "UPDATE players SET name='Committed before openers' WHERE unique_id=2000000101"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(lambda _: open_version(), range(2))) == [43, 43]
        saved = backups(path)
        assert len(saved) == 1
        with closing(sqlite3.connect(saved[0])) as copy:
            assert copy.execute(
                "SELECT name FROM players WHERE unique_id=2000000101"
            ).fetchone() == ("Committed before openers",)
    assert len(backups(path)) == 1
    assert open_version() == 43
    assert len(backups(path)) == 1
    fresh = tmp_path / "fresh.db"
    db.connect(fresh).close()
    assert backups(fresh) == []
    empty = tmp_path / "empty.db"
    empty.touch()
    db.connect(empty).close()
    assert backups(empty) == []
    db.connect(":memory:").close()


@pytest.mark.parametrize("failure", ["busy", "space", "copy", "invalid"])
def test_backup_failure_leaves_schema_and_rows_unchanged(tmp_path, monkeypatch, failure):
    path = tmp_path / "facegen.db"
    legacy(path, 40)
    before = logical_rows(path)
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        if failure == "busy":
            writer.execute("BEGIN IMMEDIATE")
        elif failure == "space":
            monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        elif failure == "copy":
            original_connect = sqlite3.connect

            class BrokenBackup(sqlite3.Connection):
                def backup(self, *args, **kwargs):
                    raise sqlite3.OperationalError("synthetic copy error")

            def fail(database, *args, **kwargs):
                if str(database).endswith("?mode=ro"):
                    kwargs["factory"] = BrokenBackup
                return original_connect(database, *args, **kwargs)

            monkeypatch.setattr(sqlite3, "connect", fail)
        else:
            original_verify = db_backup.verify_copy

            def invalid(partial, version):
                partial.write_bytes(b"invalid SQLite copy")
                original_verify(partial, version)

            monkeypatch.setattr(db_backup, "verify_copy", invalid)
        with pytest.raises((db_backup.BackupError, sqlite3.OperationalError)):
            db.connect(path, busy_timeout_ms=10)
        writer.rollback()
        assert db.schema_version(writer) == 40
    assert backups(path) == []
    assert not list(path.parent.glob(f"{path.name}.before-v*"))
    assert logical_rows(path) == before


def test_interruption_preserves_original_backup_and_new_retry(tmp_path, monkeypatch):
    path = tmp_path / "facegen.db"
    legacy(path, 40)
    original = logical_rows(path)
    with monkeypatch.context() as patch:
        patch.setitem(db.UPGRADES, 42, "SELECT missing_column;")
        with pytest.raises(sqlite3.OperationalError):
            db.connect(path)
    with closing(sqlite3.connect(path)) as interrupted:
        assert db.schema_version(interrupted) == 41
    saved = backups(path)[0]
    assert logical_rows(saved) == original
    db.connect(path).close()
    assert len(backups(path)) == 2
    assert logical_rows(saved) == original


def test_backup_and_first_schema_change_exclude_another_sqlite_writer(tmp_path, monkeypatch):
    path = tmp_path / "facegen.db"
    legacy(path, 40)
    actual_verify = db_backup.verify_copy
    attempts = []
    with closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as competing:
        competing.execute("PRAGMA journal_mode=WAL")

        def check_lock():
            assert db.schema_version(competing) == 40
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                competing.execute("BEGIN IMMEDIATE")
            attempts.append(True)

        def verify(copy, version):
            actual_verify(copy, version)
            check_lock()

        actual_upgrade = db.UPGRADES[41]

        def first_upgrade(conn):
            check_lock()
            assert len(backups(path)) == 1
            return actual_upgrade(conn)

        monkeypatch.setattr(db_backup, "verify_copy", verify)
        monkeypatch.setitem(db.UPGRADES, 41, first_upgrade)
        db.connect(path).close()
    assert attempts == [True, True]


@pytest.mark.parametrize(
    ("path", "uri"),
    [
        (r"D:\data with spaces\facegen.db", "file:///D:/data%20with%20spaces/facegen.db"),
        (r"\\server\share\facegen.db", "file:////server/share/facegen.db"),
        (r"\\?\UNC\server\share\facegen.db", "file:////server/share/facegen.db"),
    ],
)
def test_backup_uses_sqlite_compatible_windows_uris(path, uri):
    assert db_backup.sqlite_file_uri(PureWindowsPath(path), "mode=ro") == uri + "?mode=ro"
