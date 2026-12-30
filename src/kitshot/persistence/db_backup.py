"""Standalone, WAL-aware recovery snapshots for Standard SQLite databases."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path, PurePath, PureWindowsPath


class BackupError(RuntimeError):
    """A verified recovery snapshot could not be produced."""


def sqlite_file_uri(path: PurePath, query: str) -> str:
    """SQLite file URIs, including Windows extended and UNC paths."""
    if isinstance(path, PureWindowsPath):
        name = str(path)
        if name.startswith("\\\\?\\"):
            tail = name[4:]
            if tail[:4].upper() == "UNC\\":
                tail = "\\\\" + tail[4:]
            path = PureWindowsPath(tail)
    uri = path.as_uri()
    # SQLite requires an empty URI authority, even for Windows UNC paths.
    if not uri.startswith("file:///"):
        uri = "file:////" + uri.removeprefix("file://")
    return f"{uri}?{query}"


def verify_copy(path: Path, version: int) -> None:
    """Check the standalone file, including relational integrity and schema version."""
    with closing(
        sqlite3.connect(sqlite_file_uri(path.resolve(), "mode=ro&immutable=1"), uri=True)
    ) as copy:
        if copy.execute("PRAGMA user_version").fetchone()[0] != version:
            raise BackupError("backup schema version differs from the source")
        if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise BackupError("backup integrity check failed")
        if copy.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise BackupError("backup foreign key check failed")


def backup_locked(conn: sqlite3.Connection, path: Path, version: int) -> Path:
    """Snapshot committed pages while conn holds BEGIN IMMEDIATE on the source.

    The separate read connection is necessary because SQLite cannot back up from
    a connection with an active write transaction. A unique sibling directory
    reserves the destination; only the verified, closed file gets its final name.
    """
    path = path.resolve()
    directory: Path | None = None
    try:
        required = (
            conn.execute("PRAGMA page_count").fetchone()[0]
            * conn.execute("PRAGMA page_size").fetchone()[0]
        )
        if shutil.disk_usage(path.parent).free < required:
            raise BackupError("insufficient free space for database backup")
        directory = Path(
            tempfile.mkdtemp(prefix=f"{path.name}.before-v{version}-", dir=path.parent)
        )
        partial = directory / f".{path.name}.incomplete"
        target = directory / path.name
        timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0] / 1000
        deadline = time.monotonic() + timeout

        def progress(status: int, remaining: int, total: int) -> None:
            if (
                status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                and time.monotonic() >= deadline
            ):
                raise BackupError("database backup timed out")

        with (
            closing(
                sqlite3.connect(sqlite_file_uri(path, "mode=ro"), uri=True, timeout=timeout)
            ) as source,
            closing(sqlite3.connect(partial)) as destination,
        ):
            source.backup(destination, pages=256, progress=progress, sleep=0.05)
            if destination.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise BackupError("backup could not be made standalone")
        verify_copy(partial, version)
        with partial.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(partial, target)
        # Persist the directory entries before any schema transaction may commit.
        # Windows does not expose a directory fsync via Python's file descriptors.
        if os.name != "nt":
            for folder in (directory, directory.parent):
                descriptor = os.open(folder, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        return target
    except (OSError, sqlite3.Error, BackupError) as exc:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        raise BackupError(
            f"Cannot create a verified database backup: {exc}. Close all Kitshot installations, "
            "check free space and permissions, then retry. See README.md for database recovery."
        ) from exc


def recovery_backup(path: Path, *, busy_timeout_ms: int = 5000) -> Path:
    """Explicit recovery of a closed Standard installation, independent of the schema floor."""
    with closing(
        sqlite3.connect(
            sqlite_file_uri(path.resolve(), "mode=rw"),
            uri=True,
            isolation_level=None,
            timeout=busy_timeout_ms / 1000,
        )
    ) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version < 18:
                raise BackupError("recovery requires an existing Standard schema 18 or newer")
            return backup_locked(conn, path, version)
        finally:
            conn.rollback()
