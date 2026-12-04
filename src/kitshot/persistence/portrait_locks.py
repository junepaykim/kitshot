"""Per-person AI portrait selections. Mutations share the selecting action's transaction."""

import sqlite3

from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.persistence.jobs import now


def image_id(conn: sqlite3.Connection, career_id: int, uid: int) -> int | None:
    row = conn.execute(
        "SELECT image_id FROM portrait_locks WHERE career_id=? AND unique_id=?", (career_id, uid)
    ).fetchone()
    return row[0] if row else None


def set_lock(conn: sqlite3.Connection, career_id: int, uid: int, image_id: int) -> None:
    """Keep the current master after its caller has verified its QC and identity."""
    changed = conn.execute(
        "INSERT INTO portrait_locks (career_id, unique_id, image_id, locked_at) VALUES (?,?,?,?)"
        " ON CONFLICT(career_id, unique_id) DO UPDATE SET image_id=excluded.image_id,"
        " locked_at=excluded.locked_at WHERE portrait_locks.image_id != excluded.image_id",
        (career_id, uid, image_id, now()),
    )
    if changed.rowcount:
        mark_pictures_changed(conn, career_id)


def move(conn: sqlite3.Connection, career_id: int, uid: int, image_id: int) -> None:
    """Follow a checked restore only if the previous selection was locked."""
    if conn.execute(
        "UPDATE portrait_locks SET image_id=?, locked_at=? WHERE career_id=? AND unique_id=?",
        (image_id, now(), career_id, uid),
    ).rowcount:
        mark_pictures_changed(conn, career_id)


def clear(conn: sqlite3.Connection, career_id: int, uid: int) -> None:
    if conn.execute(
        "DELETE FROM portrait_locks WHERE career_id=? AND unique_id=?", (career_id, uid)
    ).rowcount:
        mark_pictures_changed(conn, career_id)
