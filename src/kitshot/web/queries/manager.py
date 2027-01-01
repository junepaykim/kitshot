"""Web read models for manager."""

from __future__ import annotations

import sqlite3
from typing import Any

from kitshot.core.job_records import Career
from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries
from kitshot.pipeline import manager_portrait


def manager_cards(
    conn: sqlite3.Connection,
    career: Career,
    settings: Settings,
    *,
    uid: int | None = None,
) -> list[dict[str, Any]]:
    cards = []
    for person in club_queries.human_managers(conn, career.id, settings.paths.data_dir, uid=uid):
        publication = manager_portrait.publication_state(
            conn, settings, career, person["unique_id"]
        )
        if person["job_status"]:
            state = person["job_status"]
        elif person["pin"] == "never":
            state = "never"
        elif publication.selection is None:
            state = "history" if person["applied"] or person["drafts_tab"] else "empty"
        elif publication.state in {"stale", "file_missing", "mapping_missing"}:
            state = "repair"
        else:
            state = publication.state
        cards.append(
            dict(
                person,
                draft_count=sum(
                    len(im["candidates"]) if im["held"] == "studio" else 1
                    for im in person["drafts_tab"]
                ),
                publication=publication,
                state=state,
                custom_override=person["custom_portrait"],
            )
        )
    return cards
