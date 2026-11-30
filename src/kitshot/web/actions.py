"""Bulk portrait actions shared by the Players and My Club pages."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from functools import partial

from kitshot.core.settings_values import Settings
from kitshot.i18n import Translator
from kitshot.pipeline import manual
from kitshot.web.messages import manual_summary

BULK_ACTIONS = {
    "new-picture": (manual.new_pictures, "msg.bulk.new_picture"),
    "new-face": (manual.new_faces, "msg.bulk.new_face"),
    "retry": (manual.retry_many, "msg.bulk.retry"),
}


def run_bulk(
    conn: sqlite3.Connection,
    career_id: int,
    uids: list[int],
    settings: Settings,
    action: str,
    settings_now: Callable[[sqlite3.Connection], Settings],
    t: Translator,
) -> tuple[manual.ActionResult, str]:
    operation, message_key = BULK_ACTIONS[action]
    result = operation(
        conn, career_id, uids, settings, active_only=True, read_settings=partial(settings_now, conn)
    )
    return result, t(message_key, summary=manual_summary(result, t))
