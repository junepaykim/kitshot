"""Durable intent to bring the active FM graphics pack up to date."""

from __future__ import annotations

import sqlite3


def mark_pending(conn: sqlite3.Connection) -> None:
    """Commit with a sync, pin or policy change. One fresh pack covers all pending changes."""
    # An older build can still use the same database: this private table is additive,
    # and neither the schema of the shared tables nor their migration version changes.
    conn.execute("CREATE TABLE IF NOT EXISTS pending_publication (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT OR IGNORE INTO pending_publication (id) VALUES (1)")


def first_portrait_policy_check(conn: sqlite3.Connection, career_id: int) -> bool:
    """Check the on-disk pack once per policy revision, including stale copies without a path.

    Store this revision in the same transaction that queues the repair. The normal pending
    publication retry handles a crash before the replacement pack is written.
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS portrait_policy_revisions ("
        " career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,"
        " revision INTEGER NOT NULL, PRIMARY KEY (career_id, revision))"
    )
    added = conn.execute(
        "INSERT OR IGNORE INTO portrait_policy_revisions (career_id, revision) VALUES (?, 2)",
        (career_id,),
    )
    return (
        bool(added.rowcount)
        and conn.execute(
            "SELECT 1 FROM images WHERE career_id = ? AND is_current = 1 LIMIT 1", (career_id,)
        ).fetchone()
        is not None
    )


def pending(conn: sqlite3.Connection) -> bool:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'pending_publication'"
    ).fetchone()
    return (
        exists is not None
        and conn.execute("SELECT 1 FROM pending_publication").fetchone() is not None
    )


def finish(conn: sqlite3.Connection) -> None:
    """A complete active pack is on disk and the publisher still owns the DB write lock."""
    if pending(conn):
        conn.execute("DELETE FROM pending_publication")
