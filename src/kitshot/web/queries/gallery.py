"""Web read models for gallery."""

from __future__ import annotations

import sqlite3
from typing import Any

from kitshot.persistence import player_queries
from kitshot.persistence.role_filters import (
    AGENT_ROLE_FILTER,
    MEDIA_ROLE_FILTER,
    NON_AGENT_ROLE_FILTER,
    STAFF_ROLE_FILTER,
)
from kitshot.web.filters import GALLERY_SORTS, GalleryFilter
from kitshot.web.queries.portraits import NO_CUSTOM_PORTRAIT_SQL, current_image_sql

GALLERY_PER_PAGE = 60


def gallery_page(
    conn: sqlite3.Connection, career_id: int, f: GalleryFilter, per_page: int | None = None
) -> tuple[list[dict[str, Any]], int]:
    """One page of current pictures matching the filter, and how many match in all. A
    current picture is the one FM27 shows, so it passed its checks."""
    per_page = per_page or GALLERY_PER_PAGE
    # A locked player's retained AI version belongs in their history. Only the effective
    # portrait appears on the wall. Project metadata here, never the PNG blobs.
    portraits = (
        "WITH portraits AS (SELECT i.id, i.unique_id, i.version, i.group_name, i.created_at,"
        f" i.master_path, NULL AS digest FROM images i WHERE i.career_id = ? AND {current_image_sql('i')}"
        f" AND i.master_path IS NOT NULL AND {NO_CUSTOM_PORTRAIT_SQL}"
        " UNION ALL SELECT NULL, unique_id, NULL, NULL, updated_at, NULL, digest"
        " FROM custom_portraits WHERE career_id = ?)"
    )
    clauses = []
    args: list[Any] = [career_id, career_id, career_id]
    if f.q:
        name_match, name_args = player_queries.name_or_id_match(f.q, uid_source="i")
        clauses.append(name_match)
        args += name_args
    match f.where:
        case "mine":
            clauses.append("p.at_my_club = 1")
        case "league":
            clauses.append("p.in_my_league = 1")
        case "other":
            clauses.append("p.at_my_club = 0 AND p.in_my_league = 0")
    if f.group != "any":
        clauses.append("COALESCE(i.group_name, p.group_name) = ?")
        args.append(f.group)
    match f.role:
        case "players":
            clauses.append("p.is_staff = 0 AND p.media_role IS NULL")
        case "youth":
            clauses.append(f"p.youth_team = 1 AND {NON_AGENT_ROLE_FILTER}")
        case "staff":
            clauses.append(STAFF_ROLE_FILTER)
        case "media":
            clauses.append(MEDIA_ROLE_FILTER)
        case "agents":
            clauses.append(AGENT_ROLE_FILTER)
        case "agent" | "intermediary":
            clauses.append("p.media_role = ?")
            args.append(f.role)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    joins = " FROM portraits i LEFT JOIN players p ON p.career_id = ? AND p.unique_id = i.unique_id"
    total = conn.execute(f"{portraits} SELECT COUNT(*){joins}{where}", args).fetchone()[0]
    rows = conn.execute(
        f"{portraits} SELECT i.id, i.unique_id, i.version, COALESCE(i.group_name,p.group_name)"
        " AS group_name, i.created_at, i.master_path, i.digest, p.name,"
        " p.at_my_club, p.is_staff, p.staff_job, p.media_role, p.local_media,"
        " p.agent_status, p.agent_elite_client_count, c.name AS club"
        f"{joins} LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f"{where} ORDER BY {GALLERY_SORTS[f.sort]} LIMIT ? OFFSET ?",
        (*args, per_page, (f.page - 1) * per_page),
    ).fetchall()
    return [dict(r) for r in rows], total
