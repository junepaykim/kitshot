"""Pin, My Club Apply, and Unapply actions."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable

from kitshot.core.age import age_wording, audience
from kitshot.core.classify import CLUB_SUPPORT_GROUPS, GROUP_RANK, Group, agent_default_group
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries, jobs
from kitshot.pipeline import manual_common
from kitshot.pipeline.manual_common import (
    DEFAULT_GROUP,
    PINS,
    REFUSALS,
    ActionResult,
    ManualError,
    SettingsReader,
    _generate_reason,
    _player,
    _refusal,
    _set_pin,
    request_rank,
)
from kitshot.pipeline.picture_history import _clear_flag
from kitshot.pipeline.reclassification import classify_and_plan, current_group

MY_CLUB_PART_FALLBACK = {"first_team": "a", "youth": "b", "loans": "b"}
"""Apply's group for a part of my club set to Manual only ("-")."""


def set_pin(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    pin: str | None,
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
    enable_manager: bool = False,
) -> ActionResult:
    """Pin players to a group (a hand-pick: Generate), to "never", or clear the pin (None)."""
    if pin in ("a", "b", "c"):
        return apply_players(
            conn,
            career_id,
            uids,
            settings,
            pin,
            now=now,
            active_only=active_only,
            read_settings=read_settings,
        )
    if pin is not None and pin not in PINS:
        raise ManualError(f"unknown pin {pin!r}")
    result = ActionResult()
    selected = list(dict.fromkeys(uids))
    with manual_common._pin_transaction(
        conn, career_id, active_only, settings, read_settings, selected
    ) as current:
        for uid in selected:
            p = _player(conn, career_id, uid, manager_only=enable_manager)
            if enable_manager and p["pin"] != "never":
                continue
            if pin == "never":
                _pin_never(conn, career_id, uid)
            else:
                _set_pin(conn, career_id, uid, pin)
                _cancel_generate(conn, career_id, uid, "pin cleared")
            result.pinned.append(uid)
        classify_and_plan(conn, career_id, current, only=selected)
    return result


def _cancel_generate(conn: sqlite3.Connection, career_id: int, uid: int, reason: str) -> None:
    """Cancel a superseded hand-pick, preserving separate Redraw and New face requests."""
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', error = ?, updated_at = ?"
        " WHERE career_id = ? AND unique_id = ? AND status = 'queued'"
        " AND manual = 1 AND reason LIKE ?",
        (reason, jobs.now(), career_id, uid, _generate_reason("%")),
    )


def _pin_never(conn: sqlite3.Connection, career_id: int, uid: int) -> None:
    """Pin to never: cancel the player's queued or running jobs and clear any Review flag.
    The caller's `_pin_transaction` withdraws the published picture; masters stay."""
    _set_pin(conn, career_id, uid, "never")
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', error = 'pinned to never',"
        " updated_at = ? WHERE career_id = ? AND unique_id = ?"
        " AND status IN ('queued', 'running')",
        (jobs.now(), career_id, uid),
    )
    _clear_flag(conn, career_id, uid)


def apply_group(p: sqlite3.Row, settings: Settings, managed_club_id: int | None) -> str:
    """The group Apply pins a person to when none is chosen (My Club workspace).

    A player at my club takes their part's configured tier (`cutoffs.my_club.*`), or, with
    that part set to Manual only, A for the first team and B for youth and loans. My club's
    staff, support contacts and agents use their role's quality, other media B, and anyone
    else the hand-pick default.
    """
    if media_role := p["media_role"]:
        if media_role in AGENT_ROLES:
            return agent_default_group(
                media_role, p["agent_status"], p["agent_elite_client_count"]
            ).value
        return CLUB_SUPPORT_GROUPS.get(media_role, Group.B).value
    if p["at_my_club"]:
        if p["is_staff"]:
            return "b" if p["youth_coach_only"] else "a"
        loaned = (
            managed_club_id is not None
            and p["loan_parent_club_id"] == managed_club_id
            and p["club_id"] != managed_club_id
        )
        part = "loans" if loaned else ("youth" if p["youth_team"] else "first_team")
        configured = getattr(settings.cutoffs.my_club, part)
        return configured if configured in ("a", "b", "c") else MY_CLUB_PART_FALLBACK[part]
    return DEFAULT_GROUP


def _apply_kind(p: sqlite3.Row, target: str, settings: Settings, redraw: bool) -> str | None:
    image = p["image_group"]
    if (
        image is None
        or not p["master_path"]
        or not (settings.paths.data_dir / p["master_path"]).is_file()
    ):
        return "initial"
    if GROUP_RANK[Group(target)] < GROUP_RANK[Group(image)]:
        return "upgrade"
    return "redraw" if redraw else None


def apply_players(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    group: str | None = None,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
    manager_request: bool = False,
    single: bool = False,
) -> ActionResult:
    """Apply (My Club workspace): pin each person to `group`, or to the group `apply_group`
    gives them, and queue a picture only for those who need one.

    A person whose current master is already at that quality or better (say, after Unapply)
    is not drawn again: the pin alone puts the existing master back in FM27's pack.
    """
    if group is not None and group not in ("a", "b", "c"):
        raise ManualError(f"unknown group {group!r}")
    result = ActionResult()
    if now is None:
        now = time.time()
    selected = list(dict.fromkeys(uids))
    with manual_common._pin_transaction(
        conn, career_id, active_only, settings, read_settings, selected
    ) as current:
        managed = club_queries.managed_club_id(conn, career_id) if group is None else None
        for uid in selected:
            p = _player(conn, career_id, uid, manager_only=manager_request)
            if manager_request and p["locked_image_id"] is not None:
                raise manual_common._refused(REFUSALS["portrait_locked"], name=p["name"])
            if why := _refusal(p):
                if manager_request:
                    raise manual_common._refused(why, name=p["name"])
                result.skipped.append((uid, why))
                continue
            if manager_request:
                # The fallback is the tier used for my club's staff in core.classify.rule_matches.
                target = (current_group(conn, career_id, uid, current) or Group.A).value
            else:
                target = group or apply_group(p, current, managed)
            kind = _apply_kind(p, target, current, redraw=manager_request)
            if kind and p["locked_image_id"] is not None:
                if single:
                    raise manual_common._refused(REFUSALS["portrait_locked"], name=p["name"])
                result.skipped.append((uid, REFUSALS["portrait_locked"]))
                continue
            _set_pin(conn, career_id, uid, target)
            if kind is None:
                _cancel_generate(conn, career_id, uid, "current master meets requested quality")
                # Accept this master for the player's club and age today. Future changes still
                # trigger the usual redraw without altering the original drawing or its history.
                band = age_wording(
                    p["age"], target, bool(p["at_my_club"]), current.age, **audience(p)
                )
                conn.execute(
                    "UPDATE images SET restored_group = group_name, restored_club_id = ?,"
                    " restored_band = ? WHERE career_id = ? AND unique_id = ? AND is_current = 1",
                    (p["club_id"], band, career_id, uid),
                )
                result.pinned.append(uid)
                continue
            rank = request_rank(now, len(result.queued))
            jobs.queue_manual(
                conn, career_id, p, kind, target, rank, _generate_reason(target), current
            )
            result.queued.append(uid)
        classify_and_plan(conn, career_id, current, only=selected)
    return result


def apply(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    group: str | None = None,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """`apply_players` for one person (the My Club toggle)."""
    return apply_players(
        conn,
        career_id,
        [uid],
        settings,
        group,
        single=True,
        now=now,
        active_only=active_only,
        read_settings=read_settings,
    )


def unapply_players(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """Unapply (My Club workspace): pin each person to never, as `set_pin(..., "never")`.

    Their queued or running jobs are cancelled and any Review flag cleared; the published
    picture and its config.xml mappings are withdrawn while masters, sheets and history stay
    in data/. A person with a custom portrait is skipped: remove that portrait first.
    """
    result = ActionResult()
    selected = list(dict.fromkeys(uids))
    with manual_common._pin_transaction(
        conn, career_id, active_only, settings, read_settings, selected
    ) as current:
        for uid in selected:
            p = _player(conn, career_id, uid)
            if p["custom_portrait"]:
                result.skipped.append((uid, REFUSALS["custom_portrait"]))
                continue
            _pin_never(conn, career_id, uid)
            result.pinned.append(uid)
        classify_and_plan(conn, career_id, current, only=selected)
    return result


def unapply(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """`unapply_players` for one person (the My Club toggle)."""
    return unapply_players(
        conn, career_id, [uid], settings, active_only=active_only, read_settings=read_settings
    )
