"""Queue eligibility facts for a page of Players, or a single requested person."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

from kitshot.persistence.player_queries import _FROM, _LATEST_JOB, _decode_player


def queue_people(
    conn: sqlite3.Connection, career_id: int, uids: Sequence[int]
) -> dict[int, dict[str, Any]]:
    if not uids:
        return {}
    placeholders = ",".join("?" for _ in uids)
    rows = conn.execute(
        f"""SELECT p.*, i.id AS image_id, i.group_name AS image_group,
            i.master_path, i.published_path, i.flagged_at AS flagged,
            cp.unique_id IS NOT NULL AS custom_portrait,
            cp.unique_id IS NOT NULL AS custom_override,
            pl.image_id AS locked_image_id,
            j.status AS job_status, j.manual AS job_manual, j.kind AS job_kind,
            j.reason AS job_reason, j.target_outfit AS job_outfit,
            {_LATEST_JOB} AS latest_job
        {_FROM}
        LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id
        WHERE p.career_id=? AND p.unique_id IN ({placeholders})""",
        (career_id, *uids),
    )
    return {row["unique_id"]: _decode_player(row) for row in rows}
