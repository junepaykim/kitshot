"""Read models for the live queue and whole-save quick addition."""

from __future__ import annotations

import sqlite3
from typing import Any

from kitshot.core.classify import GROUP_RANK, Group
from kitshot.core.domain import display_job_kind
from kitshot.core.records import CLUB_MEDIA_ROLES
from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries
from kitshot.persistence.player_queries import _substring_pattern, name_or_id_match
from kitshot.pipeline.manual_common import REFUSAL_CODES, REFUSALS, _refusal
from kitshot.pipeline.manual_groups import apply_group
from kitshot.web.filters import QueueFilter
from kitshot.web.queries.portraits import current_image_sql

PER_PAGE = 100
_DEFAULT_FILTER = QueueFilter()

_ACTIVE = """
    FROM jobs j
    JOIN players p ON p.career_id=j.career_id AND p.unique_id=j.unique_id
    LEFT JOIN clubs c ON c.career_id=p.career_id AND c.club_id=p.club_id
    WHERE j.career_id=? AND j.status IN ('queued','running')
    AND NOT EXISTS (SELECT 1 FROM custom_portraits cp
        WHERE cp.career_id=j.career_id AND cp.unique_id=j.unique_id)
"""


def _filters(f: QueueFilter) -> tuple[str, list[Any]]:
    conditions, args = [], []
    if f.scope != "all":
        conditions.append("j.manual=?")
        args.append(int(f.scope == "manual"))
    if f.group != "any":
        conditions.append("j.group_name=?")
        args.append(f.group)
    if f.q:
        match, values = name_or_id_match(f.q)
        conditions.append(f"({match} OR c.name LIKE ? ESCAPE '!')")
        args.extend([*values, _substring_pattern(f.q)])
    return "".join(f" AND {condition}" for condition in conditions), args


def queue_page(
    conn: sqlite3.Connection,
    career_id: int,
    f: QueueFilter = _DEFAULT_FILTER,
    *,
    hide_abilities: bool = True,
    role_models: tuple[str, str, str] | None = None,
    resident_model: str | None = None,
    per_page: int = PER_PAGE,
) -> tuple[list[dict[str, Any]], int]:
    """Page in execution order, with ability-ranked buckets alphabetized when hidden.

    Group heads are calculated over the whole eligible queue, before display filters.
    Filtering therefore keeps the relative order that the worker would use.
    """
    filters, args = _filters(f)
    total = conn.execute("SELECT COUNT(*)" + _ACTIVE + filters, (career_id, *args)).fetchone()[0]
    players, staff, journalists = role_models or ("", "", "")
    staff_roles = ",".join("?" for _ in CLUB_MEDIA_ROLES)
    hidden = int(hide_abilities)
    rows = conn.execute(
        f"""
        WITH eligible AS (
            SELECT j.id, j.skipped, j.tier, j.rank, j.status,
                CASE WHEN p.is_staff <> 0 OR p.media_role IN ({staff_roles}) THEN ?
                     WHEN p.media_role IS NOT NULL THEN ? ELSE ? END AS model_key
            {_ACTIVE}
        ), ordered AS (
            SELECT *, model_key IS ? AS resident,
                FIRST_VALUE(rank) OVER model_group AS head_rank,
                FIRST_VALUE(id) OVER model_group AS head_id
            FROM eligible
            WINDOW model_group AS (PARTITION BY status, skipped, tier, model_key ORDER BY rank,id)
        )
        SELECT j.id, j.unique_id, j.kind, j.group_name, j.manual, j.tier, j.status,
            j.reason, j.skipped, j.target_outfit, j.drafts, j.revision,
            p.name, p.at_my_club, p.is_staff, p.media_role, p.female,
            c.gender AS club_gender, c.name AS club, ms.gender AS gender_override,
            i.master_path, i.model, i.gender
        FROM ordered q JOIN jobs j ON j.id=q.id
        JOIN players p ON p.career_id=j.career_id AND p.unique_id=j.unique_id
        LEFT JOIN clubs c ON c.career_id=p.career_id AND c.club_id=p.club_id
        LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id
        LEFT JOIN images i ON i.career_id=j.career_id AND i.unique_id=j.unique_id
            AND {current_image_sql("i")}
        WHERE 1=1 {filters}
        ORDER BY j.status='queued', j.skipped, j.tier,
            CASE WHEN {hidden} AND j.status='queued' AND j.tier>=2 THEN p.name END COLLATE NOCASE,
            CASE WHEN {hidden} AND j.status='queued' AND j.tier>=2 THEN j.unique_id END,
            q.resident DESC, q.head_rank, q.head_id, j.rank, j.id
        LIMIT ? OFFSET ?
        """,
        (
            *CLUB_MEDIA_ROLES,
            staff,
            journalists,
            players,
            career_id,
            resident_model,
            *args,
            per_page,
            (f.page - 1) * per_page,
        ),
    )
    return [
        dict(
            r,
            display_kind=display_job_kind(
                r["kind"], r["manual"], reason=r["reason"], target_outfit=r["target_outfit"]
            ),
        )
        for r in rows
    ], total


def queue_counts(conn: sqlite3.Connection, career_id: int) -> dict[str, int]:
    """Unfiltered active-job counts for the tabs and group summaries."""
    result = {"total": 0, "manual": 0, "auto": 0, "a": 0, "b": 0, "c": 0, "queued": 0}
    for row in conn.execute(
        "SELECT j.group_name, j.manual, j.status, COUNT(*) AS n"
        + _ACTIVE
        + " GROUP BY j.group_name,j.manual,j.status",
        (career_id,),
    ):
        n = row["n"]
        result["total"] += n
        result["manual" if row["manual"] else "auto"] += n
        result[row["group_name"]] += n
        if row["status"] == "queued":
            result["queued"] += n
    return result


def quick_search(
    conn: sqlite3.Connection,
    career_id: int,
    q: str,
    settings: Settings,
    group: str = "b",
    *,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Whole-save eligible and refused matches, including protected existing players."""
    q = q.strip()[:100]
    if not q:
        return []
    match, args = name_or_id_match(q)
    rows = conn.execute(
        f"""
        SELECT p.*, c.name AS club, i.id AS image_id, i.group_name AS image_group,
            i.master_path, pl.image_id AS locked_image_id,
            ph.game AS photo_game, ph.facepack AS photo_facepack,
            cp.unique_id IS NOT NULL AS custom_portrait,
            j.id AS job_id, j.status AS job_status, j.manual AS job_manual,
            j.group_name AS job_group
        FROM players p
        LEFT JOIN clubs c ON c.career_id=p.career_id AND c.club_id=p.club_id
        LEFT JOIN images i ON i.career_id=p.career_id AND i.unique_id=p.unique_id
            AND {current_image_sql("i")}
        LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id
        LEFT JOIN photos ph ON ph.unique_id=p.unique_id
        LEFT JOIN custom_portraits cp ON cp.career_id=p.career_id AND cp.unique_id=p.unique_id
        LEFT JOIN jobs j ON j.career_id=p.career_id AND j.unique_id=p.unique_id
            AND j.status IN ('queued','running')
        WHERE p.career_id=? AND p.present=1 AND {match}
        ORDER BY p.name COLLATE NOCASE,p.unique_id LIMIT ?
        """,
        (career_id, *args, limit),
    )
    managed = club_queries.managed_club_id(conn, career_id)
    result = []
    for p in rows:
        reason = _refusal(p)
        if p["locked_image_id"] is not None:
            reason = REFUSALS["portrait_locked"]
        target = group or p["group_name"] or apply_group(p, settings, managed)
        if reason:
            action = None
        elif p["job_status"] == "queued":
            action = "queued" if p["job_manual"] else "prioritize"
        elif (
            not p["image_group"] or GROUP_RANK[Group(target)] < GROUP_RANK[Group(p["image_group"])]
        ):
            action = "generate"
        elif p["pin"] == "never":
            action, reason = None, REFUSALS["never"]
        else:
            action = "redraw"
        fields = (
            "unique_id",
            "name",
            "club",
            "group_name",
            "image_group",
            "image_id",
            "custom_portrait",
            "locked_image_id",
            "pin",
            "job_id",
            "job_status",
            "job_manual",
            "job_group",
            "master_path",
            "photo_game",
            "photo_facepack",
        )
        result.append(
            dict(
                {key: p[key] for key in fields},
                action=action,
                refusal=REFUSAL_CODES.get(reason),
                target_group=target,
            )
        )
    return result
