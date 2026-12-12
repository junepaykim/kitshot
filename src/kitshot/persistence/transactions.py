"""Write transactions for Kitshot SQLite connections."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from kitshot.persistence.retention_events import notify_on_commit


@contextmanager
def transaction(
    conn: sqlite3.Connection, *, rollback: bool = False
) -> Iterator[sqlite3.Connection]:
    """Run a block in one write transaction. With rollback=True nothing is kept (dry runs)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        with notify_on_commit(conn, rollback=rollback):
            yield conn
            conn.execute("ROLLBACK" if rollback else "COMMIT")
    except BaseException as original:
        try:
            if conn.in_transaction:  # SQLite can roll back a failed statement itself.
                conn.execute("ROLLBACK")
        except sqlite3.Error as cleanup:
            original.add_note(f"Rolling back the transaction also failed: {cleanup}")
        raise
