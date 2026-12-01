"""The Review entries the user has already seen: the sidebar counts only the new ones.

An entry's key names what put the person there: `job:<id>` for a failed draw (a retry that
fails again is a new job, so a new entry) and `flag:<image id>:<flagged_at>` for a picture
sent to Review. Opening Review stores the keys it lists, replacing the earlier set.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable

# Like `pending_publication`, a private additive table: an older build can still open the
# database, as neither the shared tables nor the migration version change.
_CREATE = (
    "CREATE TABLE IF NOT EXISTS review_seen ("
    " career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,"
    " key TEXT NOT NULL, PRIMARY KEY (career_id, key))"
)


def seen_keys(conn: sqlite3.Connection, career_id: int) -> set[str]:
    """The keys seen when Review was last opened for this career (none before the first)."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'review_seen'"
    ).fetchone()
    if exists is None:
        return set()
    rows = conn.execute("SELECT key FROM review_seen WHERE career_id = ?", (career_id,))
    return {row[0] for row in rows}


def mark_seen(conn: sqlite3.Connection, career_id: int, keys: Iterable[str]) -> None:
    """Store `keys` as everything seen; call inside the write transaction that read them."""
    conn.execute(_CREATE)
    conn.execute("DELETE FROM review_seen WHERE career_id = ?", (career_id,))
    conn.executemany(
        "INSERT OR IGNORE INTO review_seen (career_id, key) VALUES (?, ?)",
        ((career_id, key) for key in keys),
    )
