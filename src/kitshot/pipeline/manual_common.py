"""Shared manual-request errors, refusal rules, player lookup, and action transactions."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import Settings
from kitshot.persistence import publication, retention
from kitshot.persistence.db import active_career_id, transaction
from kitshot.pipeline.publish import (
    publication_needs_reconciliation,
    publish_active,
    publish_pack,
)

PINS = ("a", "b", "c", "never")
DEFAULT_GROUP = "b"
"""A hand-picked player's group unless the user picks another."""


class ManualError(ValueError):
    """A request that cannot be carried out. The message is for the user in English (logs, the
    command line); `code` and `values` let a page say it in its own language (Phase 12e)."""

    def __init__(self, message: str, code: str = "", **values: Any) -> None:
        super().__init__(message)
        self.code = code
        self.values = values


class CareerChanged(ManualError):
    def __init__(self) -> None:
        super().__init__(
            "This form no longer matches the active career. Reload the page and try again.",
            "career_changed",
        )


SettingsReader = Callable[[], Settings]
"""Reads the settings saved now, from the action's own connection."""


@contextmanager
def _action_transaction(
    conn: sqlite3.Connection,
    career_id: int,
    active_only: bool,
    settings: Settings,
    read_settings: SettingsReader | None,
) -> Iterator[Settings]:
    """A form's target must still be active when the writer acquires the database. Yields the
    settings to act with: those saved by then (`read_settings`), else `settings`."""
    with transaction(conn):
        if active_only and active_career_id(conn) != career_id:
            raise CareerChanged()
        yield settings if read_settings is None else read_settings()


REFUSALS: dict[str, str] = {
    "portrait_locked": "portrait is kept; unlock it first",
    "absent": "not in the latest save",
    "not_mens": "not in the chosen football",
    "drawing": "being drawn right now",
    "age_unknown": "age is unknown in the save",
    "never": "pinned to never; unpin first",
    "no_picture": "no picture to draw again; use Draw",
    "no_group": "in no group; use Draw and choose one",
    "no_failed": "no failed picture to retry",
    "custom_portrait": "remove the custom portrait first",
}
"""Why no job can be queued for a player, by code: the reasons ActionResult.skipped and
ManualError carry."""
REFUSAL_CODES = {text: code for code, text in REFUSALS.items()}


@dataclass
class RemovalResult:
    removed: list[int] = field(default_factory=list)
    skipped: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class ActionResult:
    queued: list[int] = field(default_factory=list)
    """Players with a manual job queued by this request."""
    pinned: list[int] = field(default_factory=list)
    """Players pinned without a new job (they already have a good enough picture)."""
    skipped: list[tuple[int, str]] = field(default_factory=list)
    """Players left alone, with the reason."""

    def summary(self) -> str:
        parts = []
        if self.queued:
            parts.append(f"{len(self.queued)} queued")
        if self.pinned:
            parts.append(f"{len(self.pinned)} pinned (already have a picture)")
        if self.skipped:
            why = sorted({reason for _, reason in self.skipped})
            parts.append(f"{len(self.skipped)} skipped ({'; '.join(why)})")
        return ", ".join(parts) or "nothing to do"


def request_rank(now: float | None = None, position: int = 0) -> float:
    """Queue rank of a manual request: the newest request runs first.

    The request time in microseconds, negated, plus the player's position in the request,
    so players ticked together run in the order given. Whole numbers below 2**53, so exact.
    """
    micros = int((time.time() if now is None else now) * 1_000_000)
    return -float(micros) + position


def _player(
    conn: sqlite3.Connection, career_id: int, uid: int, *, manager_only: bool = False
) -> sqlite3.Row:
    row = conn.execute(
        "SELECT p.*, i.id AS image_id, pl.image_id AS locked_image_id, custom.digest AS custom_digest,"
        " i.group_name AS image_group, i.master_path,"
        " custom.unique_id IS NOT NULL AS custom_portrait,"
        " (SELECT status FROM jobs j WHERE j.career_id = p.career_id"
        "   AND j.unique_id = p.unique_id AND j.status IN ('queued', 'running')) AS job_status"
        " FROM players p LEFT JOIN images i ON i.career_id = p.career_id"
        "   AND i.unique_id = p.unique_id AND i.is_current = 1"
        " LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id"
        " LEFT JOIN custom_portraits custom ON custom.career_id = p.career_id"
        "   AND custom.unique_id = p.unique_id"
        " WHERE p.career_id = ? AND p.unique_id = ?",
        (career_id, uid),
    ).fetchone()
    if manager_only and (
        row is None
        or not row["present"]
        or not row["is_staff"]
        or row["staff_job"] != HUMAN_MANAGER_JOB
    ):
        raise ManualError("This person is no longer a human manager in this career.", "not_manager")
    if row is None:
        raise ManualError(f"no player {uid} in this career", "no_player", uid=uid)
    return row


def require_selection(p: sqlite3.Row, expected: int | str | None) -> None:
    """The custom digest identifies the exact upload, including replacement uploads."""
    selected = p["custom_digest"] if p["custom_portrait"] else p["image_id"]
    if selected != expected:
        raise ManualError("The selected portrait has changed. Reload the page.", "picture_changed")


def _refusal(p: sqlite3.Row) -> str | None:
    """Why no job can be queued for this player now (REFUSALS), or None."""
    if p["custom_portrait"]:
        return REFUSALS["custom_portrait"]
    if not p["present"]:
        return REFUSALS["absent"]
    if not p["in_scope"]:
        return REFUSALS["not_mens"]
    if p["job_status"] == "running":
        return REFUSALS["drawing"]
    if p["age"] is None:
        return REFUSALS["age_unknown"]
    return None


def _refused(why: str, **values: Any) -> ManualError:
    """A refusal as an error; with a name, the message names the player."""
    name = values.get("name")
    if why == REFUSALS["no_failed"] and "name" in values:
        return ManualError(f"{name} has nothing to retry", "nothing_to_retry", **values)
    return ManualError(f"{name}: {why}" if name else why, REFUSAL_CODES.get(why, ""), **values)


def _require_ai_portrait(p: sqlite3.Row) -> None:
    """A stale AI history or remove form must not change the selected custom portrait."""
    if p["custom_portrait"]:
        raise _refused(REFUSALS["custom_portrait"], name=p["name"])


def _require_idle(p: sqlite3.Row) -> None:
    if p["job_status"] == "running":
        raise ManualError(
            f"{p['name']} is being drawn right now; try again in a moment",
            "busy",
            name=p["name"],
        )


def _set_pin(conn: sqlite3.Connection, career_id: int, uid: int, pin: str | None) -> None:
    conn.execute(
        "UPDATE players SET pin = ? WHERE career_id = ? AND unique_id = ?", (pin, career_id, uid)
    )


def _generate_reason(group: str) -> str:
    return f"requested: generate as {group.upper()}"


@contextmanager
def _pin_transaction(
    conn: sqlite3.Connection,
    career_id: int,
    active_only: bool,
    settings: Settings,
    read_settings: SettingsReader | None,
    selected: list[int],
) -> Iterator[Settings]:
    """Commit changed pins and publication intent together, then update the active pack."""
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        yield current
        # A pin or cancellation can hide or expose the last rejected picture in Review.
        retention.reconcile_review_changes(conn, career_id, selected)
        republish = publication_needs_reconciliation(
            conn,
            career_id,
            current.facepacks.ignore_at_my_club,
            selected=selected,
            data_dir=current.paths.data_dir,
            ignore_everywhere=current.facepacks.ignore_everywhere,
        )
        if republish:
            publication.mark_pending(conn)
    if republish and current.paths.fm_user_dir is not None:
        if active_career_id(conn) != career_id:
            key = conn.execute("SELECT key FROM careers WHERE id = ?", (career_id,)).fetchone()[0]
            publish_pack(conn, current, career_id, key, read_settings=read_settings)
        publish_active(conn, current, read_settings=read_settings)
