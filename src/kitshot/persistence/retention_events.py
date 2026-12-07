"""Wake the installation's retention service after a foreground transaction commits."""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path


@dataclass
class _Mutation:
    conn: sqlite3.Connection
    database: Path | None = None


_mutation: ContextVar[_Mutation | None] = ContextVar("portrait_mutation_notice", default=None)
_listeners: dict[Path, set[threading.Event]] = {}
_lock = threading.Lock()


@contextmanager
def listen(db_path: Path, event: threading.Event) -> Iterator[None]:
    try:
        key = db_path.resolve()
    except (OSError, RuntimeError):
        # Keep manual wake and shutdown responsive while an unavailable DB is retried.
        key = db_path.absolute()
    with _lock:
        _listeners.setdefault(key, set()).add(event)
    try:
        yield
    finally:
        with _lock:
            _listeners[key].remove(event)
            if not _listeners[key]:
                del _listeners[key]


def portrait_changed(conn: sqlite3.Connection) -> None:
    mutation = _mutation.get()
    if mutation is not None and mutation.conn is conn and mutation.database is None:
        # Capture SQLite's main database filename before COMMIT. An in-memory
        # database is private to tests and cannot have a disk-backed service.
        filename = conn.execute("PRAGMA database_list").fetchone()[2]
        if filename:
            mutation.database = Path(filename)


def _wake_database(path: Path) -> None:
    with _lock:
        if not _listeners:
            return
        listeners = tuple(_listeners.get(path, ()))
    if not listeners:
        # SQLite VFSes may report a junction/alias as the main database filename.
        # Resolve only the database path, outside SQLite's write transaction.
        try:
            canonical = path.resolve()
        except (OSError, RuntimeError):
            return  # The service also checks the durable queue on its fallback poll.
        with _lock:
            listeners = tuple(_listeners.get(canonical, ()))
    for event in listeners:
        event.set()


@contextmanager
def notify_on_commit(conn: sqlite3.Connection, *, rollback: bool) -> Iterator[None]:
    """Enclose the caller's COMMIT. A dry run or a failed write emits no signal."""
    if rollback:
        yield
        return
    mutation = _Mutation(conn)
    token = _mutation.set(mutation)
    try:
        yield
        if mutation.database is not None:
            _wake_database(mutation.database)
    finally:
        _mutation.reset(token)


def wake(db_path: Path) -> bool:
    """Wake this process's service for `db_path` (Storage's "Clean up now"). False when no
    service listens here; the durable queue is still processed on its own schedule."""
    try:
        key = db_path.resolve()
    except (OSError, RuntimeError):
        key = db_path.absolute()
    with _lock:
        listeners = tuple(_listeners.get(key, ()))
    for event in listeners:
        event.set()
    return bool(listeners)
