"""What Settings' Storage card shows about portrait cleanup (FEAT-013 step 5).

Read from the cleanup queue, committed counters, the backfill singleton and the partial
`retention_legacy_hold` index only: painting the page never stats a picture.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from kitshot.persistence.db import active_career_id
from kitshot.persistence.retention_queue import PARKED_UNTIL

BACKFILL_PASSES = ("owners", "versions", "classify")
HELD_PEOPLE_SHOWN = 10


@dataclass(frozen=True, slots=True)
class HeldPerson:
    owner: int
    unique_id: int
    name: str | None
    versions: int
    linked: bool
    """The active career's live identity for this UID: the one `/players/<uid>` shows."""


@dataclass(frozen=True, slots=True)
class CleanupStatus:
    waiting: int
    """Versions in their grace period."""
    due: int
    """Past grace (or a retry time) and runnable now."""
    working: int
    """Under a live preparation lease."""
    to_archive: int
    to_delete: int
    next_at: int | None
    """The earliest future grace end (UTC seconds)."""
    errors: int
    """Retried after a failure; each keeps its own capped backoff."""
    parked: int
    """An older look that cannot be rebuilt faithfully: its full source is kept."""
    archived_versions: int
    deleted_versions: int
    freed_bytes: int
    archive_bytes: int
    held_versions: int
    held_people: int
    held: tuple[HeldPerson, ...]
    backfill_pass: str
    backfill_step: int
    """1-based pass while migrating; 0 once done."""
    backfill_percent: int

    @property
    def saved_bytes(self) -> int:
        """Bytes the sweeps released, less the WebPs the album gained."""
        return max(0, self.freed_bytes - self.archive_bytes)

    @property
    def migrating(self) -> bool:
        return self.backfill_pass != "done"


def _backfill(conn: sqlite3.Connection) -> tuple[str, int, int]:
    stage, cursor_key, bounds_text = conn.execute(
        "SELECT pass,cursor_key,upper_bounds FROM portrait_retention_backfill WHERE singleton=1"
    ).fetchone()
    if stage not in BACKFILL_PASSES:
        return "done", 0, 100
    try:
        cursor = json.loads(cursor_key or "{}")
        bounds = json.loads(bounds_text)
    except ValueError:
        return stage, BACKFILL_PASSES.index(stage) + 1, 0
    done, total = {
        "owners": (cursor.get("after", 0), bounds.get("players", 0)),
        "versions": (cursor.get("after", 0), bounds.get("images", 0)),
        "classify": (cursor.get("owner", 0), cursor.get("owner_max", 0)),
    }[stage]
    percent = 0
    if isinstance(done, int) and isinstance(total, int) and total > 0:
        percent = max(0, min(99, done * 100 // total))
    return stage, BACKFILL_PASSES.index(stage) + 1, percent


def cleanup_status(conn: sqlite3.Connection, now: int) -> CleanupStatus:
    queue = conn.execute(
        "SELECT"
        " COALESCE(SUM(phase='waiting' AND scheduled_at>? AND last_error IS NULL),0),"
        # Due exactly as the worker's DUE_SQL sees it, an expired preparing lease included.
        " COALESCE(SUM(scheduled_at<=?),0),"
        # Only a live lease is in progress; a sweep waiting out a retry backoff is an error.
        " COALESCE(SUM(phase='preparing' AND scheduled_at>?),0),"
        " COALESCE(SUM(action='archive_version'),0),"
        " COALESCE(SUM(action='delete_version'),0),"
        " MIN(CASE WHEN phase='waiting' AND last_error IS NULL AND scheduled_at>?"
        " THEN scheduled_at END),"
        " COALESCE(SUM(last_error IS NOT NULL AND scheduled_at<?),0),"
        " COALESCE(SUM(scheduled_at>=?),0)"
        " FROM portrait_cleanup",
        (now, now, now, now, PARKED_UNTIL, PARKED_UNTIL),
    ).fetchone()
    totals = conn.execute(
        "SELECT deleted_versions,archived_versions,freed_bytes,archive_bytes"
        " FROM portrait_cleanup_totals WHERE singleton=1"
    ).fetchone()
    # Both read through the partial index: only held rows are visited.
    held_versions, held_people = conn.execute(
        "SELECT COUNT(*),COUNT(DISTINCT retention_owner) FROM images"
        " WHERE legacy_hold=1 AND storage_state='full'"
    ).fetchone()
    held = tuple(
        HeldPerson(r[0], r[1], r[2], r[3], bool(r[4]))
        for r in conn.execute(
            "SELECT o.id,o.unique_id,"
            " (SELECT name FROM players p WHERE p.career_id=o.career_id AND p.unique_id=o.unique_id),"
            " h.n,o.current_identity=1 AND o.career_id IS ? FROM (SELECT retention_owner,COUNT(*) AS n"
            " FROM images WHERE legacy_hold=1 AND storage_state='full' GROUP BY retention_owner"
            " ORDER BY retention_owner LIMIT ?) h"
            " JOIN portrait_retention_owners o ON o.id=h.retention_owner ORDER BY o.id",
            (active_career_id(conn), HELD_PEOPLE_SHOWN),
        )
    )
    stage, step, percent = _backfill(conn)
    return CleanupStatus(
        waiting=queue[0],
        due=queue[1],
        working=queue[2],
        to_archive=queue[3],
        to_delete=queue[4],
        next_at=queue[5],
        errors=queue[6],
        parked=queue[7],
        deleted_versions=totals[0],
        archived_versions=totals[1],
        freed_bytes=totals[2],
        archive_bytes=totals[3],
        held_versions=held_versions,
        held_people=held_people,
        held=held,
        backfill_pass=stage,
        backfill_step=step,
        backfill_percent=percent,
    )


def retry_failed(conn: sqlite3.Connection, now: int) -> int:
    """Make failed work runnable now, parked reconstructions included. Grace never shortens:
    a row only carries an error after it was already due, and a preparing lease is kept."""
    return conn.execute(
        "UPDATE portrait_cleanup SET scheduled_at=? WHERE last_error IS NOT NULL"
        " AND phase IN ('waiting','sweeping') AND scheduled_at>?",
        (now, now),
    ).rowcount
