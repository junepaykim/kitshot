"""Web read models for sync."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Any

from kitshot.core.records import CLUB_CHANGE_NUMBERS


def careers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every career, the active one (newest save) first."""
    from kitshot.persistence.db import ACTIVE_CAREER_ORDER

    return [
        dict(r)
        for r in conn.execute(
            "SELECT id, key, display_name, last_save_file, last_game_date FROM careers"
            f" ORDER BY {ACTIVE_CAREER_ORDER}"
        )
    ]


def last_sync(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    out = dict(row)
    out["counts"] = json.loads(out["counts"] or "{}")
    return out


def club_change_counts(numbers: Mapping[str, int]) -> list[tuple[str, int]]:
    """The positive club changes from a live status or a stored sync."""
    return [(key, numbers[key]) for key in CLUB_CHANGE_NUMBERS if numbers.get(key)]
