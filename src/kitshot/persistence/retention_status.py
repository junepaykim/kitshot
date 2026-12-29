"""What Settings' Storage card shows about portrait cleanup (FEAT-013 step 5).

Read from SQLite, including the partial `retention_legacy_hold` index and roster
metadata: painting the page never stats a picture.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from kitshot.core.records import is_first_team_manager
from kitshot.persistence.db import ACTIVE_CAREER_ORDER
from kitshot.persistence.retention_queue import PARKED_UNTIL

BACKFILL_PASSES = ("owners", "versions", "classify")
DEFAULT_HELD_PAGE_SIZE = 20


@dataclass(frozen=True, slots=True)
class HeldPerson:
    owner: int
    unique_id: int
    name: str | None
    versions: int
    linked: bool
    """The active career's live identity for this UID: the one `/players/<uid>` shows."""
    career_id: int
    career_name: str
    is_active_career: bool
    current_identity: bool
    club_name: str | None
    role_kind: str | None
    preview_image_id: int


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
    held_active_career_id: int | None
    held_active_career_people: int
    held_active_career_versions: int
    held_page: int
    held_page_size: int
    held_total_pages: int
    held_scope: str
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


def _role_kind(row: sqlite3.Row) -> str | None:
    if row["person_uid"] is None:
        return "manager" if row["was_human_manager"] else None
    if row["media_role"]:
        return "media"
    if row["is_staff"]:
        return "manager" if is_first_team_manager(row["staff_job"]) else "staff"
    return "player"


def cleanup_status(
    conn: sqlite3.Connection,
    now: int,
    *,
    held_page: int = 1,
    held_page_size: int = DEFAULT_HELD_PAGE_SIZE,
    held_scope: str = "all",
) -> CleanupStatus:
    if held_scope not in ("all", "active_career"):
        raise ValueError("Invalid held history scope")
    if held_page_size < 1:
        raise ValueError("Held page size must be positive")
    # Request parameters can exceed SQLite's signed integer binding range.
    held_page = min(max(1, held_page), 2**63 - 1)
    held_page_size = min(held_page_size, 2**63 - 1)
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
    # Aggregate through the partial index, then page owner IDs before joining roster
    # metadata. Counts, scope and the clamped page share one SQLite read snapshot.
    rows = conn.execute(
        f"""
        WITH active AS (SELECT id FROM careers ORDER BY {ACTIVE_CAREER_ORDER} LIMIT 1),
        holds AS (
            SELECT o.id AS owner, o.career_id, COUNT(*) AS versions, MAX(i.id) AS preview_image_id
            FROM images i INDEXED BY retention_legacy_hold
            JOIN portrait_retention_owners o ON o.id=i.retention_owner
            WHERE i.legacy_hold=1 AND i.storage_state='full'
            GROUP BY i.retention_owner
        ),
        counts AS (
            SELECT (SELECT id FROM active) AS active_career_id,
                   COUNT(*) AS people, COALESCE(SUM(versions),0) AS versions,
                   COUNT(CASE WHEN career_id=(SELECT id FROM active) THEN 1 END) AS active_people,
                   COALESCE(SUM(CASE WHEN career_id=(SELECT id FROM active)
                                     THEN versions END),0) AS active_versions
            FROM holds
        ),
        pages AS (
            SELECT *, MAX(1, ((CASE WHEN :scope='all' THEN people ELSE active_people END)
                              - 1) / :size + 1) AS total_pages FROM counts
        ),
        page AS (
            SELECT *, MIN(MAX(1,:page),total_pages) AS page_number FROM pages
        ),
        selected AS (
            SELECT * FROM holds
            WHERE :scope='all' OR career_id=(SELECT id FROM active)
            ORDER BY owner LIMIT :size OFFSET (SELECT (page_number-1)*:size FROM page)
        )
        SELECT page.*, h.owner, h.versions AS owner_versions, h.preview_image_id,
               o.unique_id, o.career_id, c.display_name AS career_name,
               COALESCE(o.career_id=(SELECT id FROM active),0) AS is_active_career,
               o.current_identity, o.was_human_manager,
               COALESCE(p.name,json_extract(o.identity_evidence,'$.name')) AS name,
               p.unique_id AS person_uid, p.is_staff, p.staff_job, p.media_role,
               club.name AS club_name
        FROM page LEFT JOIN selected h ON 1
        LEFT JOIN portrait_retention_owners o ON o.id=h.owner
        LEFT JOIN careers c ON c.id=o.career_id
        LEFT JOIN players p ON p.career_id=o.career_id AND p.unique_id=o.unique_id
                           AND o.current_identity=1
        LEFT JOIN clubs club ON club.career_id=p.career_id AND club.club_id=p.club_id
        ORDER BY h.owner
        """,
        {"scope": held_scope, "size": held_page_size, "page": held_page},
    ).fetchall()
    counts = rows[0]
    held = tuple(
        HeldPerson(
            owner=r["owner"],
            unique_id=r["unique_id"],
            name=r["name"],
            versions=r["owner_versions"],
            linked=bool(r["is_active_career"] and r["person_uid"] is not None),
            career_id=r["career_id"],
            career_name=r["career_name"],
            is_active_career=bool(r["is_active_career"]),
            current_identity=bool(r["current_identity"]),
            club_name=r["club_name"],
            role_kind=_role_kind(r),
            preview_image_id=r["preview_image_id"],
        )
        for r in rows
        if r["owner"] is not None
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
        held_versions=counts["versions"],
        held_people=counts["people"],
        held_active_career_id=counts["active_career_id"],
        held_active_career_people=counts["active_people"],
        held_active_career_versions=counts["active_versions"],
        held_page=counts["page_number"],
        held_page_size=held_page_size,
        held_total_pages=counts["total_pages"],
        held_scope=held_scope,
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
