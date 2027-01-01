"""Web read models for portraits."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Any

from kitshot.core.settings_values import Settings


# Shared visibility predicates for web reads. Counting and Review allow a missing
# master; Gallery requires one. Queue and detail reads may show retained AI
# metadata even when a custom portrait takes precedence.
def current_image_sql(alias: str = "") -> str:
    prefix = f"{alias}." if alias else ""
    return f"{prefix}is_current = 1 AND {prefix}storage_state!='purged'"


# Images are aliased as i in reads where a custom portrait takes precedence.
NO_CUSTOM_PORTRAIT_SQL = (
    "NOT EXISTS (SELECT 1 FROM custom_portraits cp"
    " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
)


def portrait_gender(person: Mapping[str, Any], settings: Settings) -> str:
    return settings.style.portrait_gender(
        staff_or_media=bool(person["is_staff"] or person["media_role"]),
        female=person["female"],
        club_gender=person["club_gender"],
        override=person.get("gender_override"),
    )


def current_picture_id(conn: sqlite3.Connection, career_id: int, unique_id: int) -> int | None:
    row = conn.execute(
        f"SELECT id FROM images WHERE career_id = ? AND unique_id = ? AND {current_image_sql()}"
        " AND master_path IS NOT NULL",
        (career_id, unique_id),
    ).fetchone()
    return row[0] if row else None
