"""Web read models for dashboard."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from kitshot.core.domain import display_job_kind
from kitshot.core.estimate import Drawn
from kitshot.persistence import photo_index
from kitshot.persistence.jobs import QUEUE_ORDER
from kitshot.web.queries.portraits import NO_CUSTOM_PORTRAIT_SQL, current_image_sql
from kitshot.web.queries.review import review_count


@dataclass
class _RosterCounts:
    revision: tuple[int, int]
    values: dict[str, int] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class DashboardRosterCache:
    """One app's recent career aggregates. Call only in the dashboard read transaction."""

    def __init__(self, limit: int = 4) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._entries: OrderedDict[int, _RosterCounts] = OrderedDict()

    def counts(self, conn: sqlite3.Connection, career_id: int) -> dict[str, int]:
        revision = photo_index.dashboard_revision(conn, career_id)
        with self._lock:
            entry = self._entries.get(career_id)
            if entry is None or entry.revision < revision:
                entry = self._entries[career_id] = _RosterCounts(revision)
            if entry.revision > revision:
                # This request's read transaction predates an already cached
                # generation. Its older result is private to this request.
                entry = _RosterCounts(revision)
            else:
                self._entries.move_to_end(career_id)
                if len(self._entries) > self._limit:
                    self._entries.popitem(last=False)
        # Coordinate fills only for this career and generation. Replaced or
        # evicted entries are detached, so a delayed fill cannot reinstall one.
        with entry.lock:
            if entry.values is None:
                entry.values = photo_index.player_counts(conn, career_id, include_groups=True)
            return entry.values.copy()


def counts(
    conn: sqlite3.Connection, career_id: int, *, roster_cache: DashboardRosterCache | None = None
) -> dict[str, int]:
    out = (
        photo_index.player_counts(conn, career_id, include_groups=True)
        if roster_cache is None
        else roster_cache.counts(conn, career_id)
    )
    pics = conn.execute(
        "SELECT COUNT(*) AS current, COALESCE(SUM(published), 0) AS published FROM ("
        " SELECT published_path IS NOT NULL AS published FROM images i"
        f" WHERE i.career_id = ? AND {current_image_sql('i')} AND {NO_CUSTOM_PORTRAIT_SQL}"
        " UNION ALL SELECT published FROM custom_portraits WHERE career_id = ?)",
        (career_id, career_id),
    ).fetchone()
    out.update(pictures=pics["current"], published=pics["published"])
    out["review"] = review_count(conn, career_id)
    return out


def queue(conn: sqlite3.Connection, career_id: int, limit: int = 15) -> list[dict[str, Any]]:
    return [
        dict(r, display_kind=display_job_kind(r["kind"], r["manual"]))
        for r in conn.execute(
            "SELECT j.id, j.unique_id, j.kind, j.group_name, j.manual, j.tier, j.status, j.reason,"
            " j.skipped,"
            " p.name, p.at_my_club, p.is_staff, p.media_role, p.female, c.gender AS club_gender,"
            " ms.gender AS gender_override, c.name AS club, i.master_path, i.model, i.gender, j.drafts FROM jobs j"
            " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
            " LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id"
            " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
            " LEFT JOIN images i ON i.career_id = j.career_id AND i.unique_id = j.unique_id"
            f"  AND {current_image_sql('i')}"
            " WHERE j.career_id = ? AND j.status IN ('queued', 'running')"
            f" ORDER BY j.status = 'queued', {QUEUE_ORDER} LIMIT ?",
            (career_id, limit),
        )
    ]


TIMING_PICTURES = 400
"""The latest pictures the estimate reads (core.estimate keeps 30 per group and model)."""


def drawn_times(conn: sqlite3.Connection, limit: int = TIMING_PICTURES) -> list[Drawn]:
    """The latest pictures of every career with their drawing times and models: how fast this
    PC draws does not depend on the career."""
    out = []
    for group, at, render, model in conn.execute(
        "SELECT group_name, created_at, render, model FROM images WHERE storage_state!='purged' ORDER BY id DESC LIMIT ?",
        (limit,),
    ):
        try:
            seconds = json.loads(render).get("seconds") if render else None
        except (ValueError, AttributeError):
            seconds = None
        out.append(Drawn(group, at, float(seconds) if seconds is not None else None, model or ""))
    return out


def queued_count(conn: sqlite3.Connection, career_id: int) -> int:
    """Pictures waiting in the career's queue (the one being drawn is not counted)."""
    return conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE career_id = ? AND status = 'queued'", (career_id,)
    ).fetchone()[0]


def queued_by_group(conn: sqlite3.Connection, career_id: int) -> dict[str, tuple[int, int]]:
    """Group -> (queued jobs, of them requested by hand)."""
    return {
        group: (n, manual or 0)
        for group, n, manual in conn.execute(
            "SELECT group_name, COUNT(*), SUM(manual) FROM jobs"
            " WHERE career_id = ? AND status = 'queued' GROUP BY group_name",
            (career_id,),
        )
    }


def recent_pictures(
    conn: sqlite3.Connection, career_id: int, limit: int = 8
) -> list[dict[str, Any]]:
    """The latest pictures that passed their checks, newest first."""
    return [
        dict(r)
        for r in conn.execute(
            "SELECT i.id, i.unique_id, i.version, i.group_name, i.reason, i.created_at,"
            " i.is_current, i.master_path, p.name"
            " FROM images i JOIN players p"
            " ON p.career_id = i.career_id AND p.unique_id = i.unique_id"
            " WHERE i.career_id = ? AND i.master_path IS NOT NULL AND i.storage_state!='purged'"
            " AND NOT EXISTS (SELECT 1 FROM portrait_retention_owners o"
            " WHERE o.id=i.retention_owner AND o.current_identity=0)"
            " AND i.master_path NOT LIKE '%-rejected.png'"
            f" AND {NO_CUSTOM_PORTRAIT_SQL}"
            " ORDER BY i.id DESC LIMIT ?",
            (career_id, limit),
        )
    ]


def first_picture_at(conn: sqlite3.Connection, career_id: int) -> str | None:
    """When the career's first picture was made (the guide's finish, Phase 12f)."""
    row = conn.execute(
        "SELECT MIN(created_at) FROM images WHERE career_id = ? AND master_path IS NOT NULL AND storage_state!='purged'"
        " AND master_path NOT LIKE '%-rejected.png'",
        (career_id,),
    ).fetchone()
    return row[0] if row else None
