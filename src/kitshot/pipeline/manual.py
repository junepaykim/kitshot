"""Manual requests from the UI (docs/spec.md section 7). No GPU, no web.

Each action runs in one transaction: it writes pins and manual jobs, then re-plans its own
players from the stored snapshot, as a settings change does for everyone. It uses the settings
saved by the time it holds the write lock (`read_settings`), as a sync does, so a settings
change saved meanwhile is not undone. The worker picks the jobs up.

- **Generate** pins the ticked players to the chosen group (group B unless another is
  chosen) and queues a manual job: a first picture, or an upgrade when the chosen group is
  above the current picture's. Hand-picking is a pin (decisions.md).
- **New face** re-rolls the character sheet and draws from it ("reroll").
- **New picture** keeps the sheet and draws again ("redraw"), for one player or many. At my
  club it uses the current picture as a reference (spec section 5).
- **Pin** to a group is a hand-pick, exactly as Generate. Pin to "never" cancels every
  queued job of the player, requests included; clearing a pin cancels a queued Generate
  request (the hand-pick is undone) and lets the rules decide.
- **Apply** and **Unapply** (the My Club workspace) pin to the person's configured group
  (or one chosen), drawing only when no good-enough master exists, and pin to "never".
- **Remove picture** takes the picture out of FM27's pack (the game's own photo comes back),
  cancels the player's queued jobs and pins them to "never", so nothing re-queues them.
- **Retry** queues a review-list job again, with new seeds.
- **Cancel** withdraws a queued request; for a Generate request it also clears the pin.
- **Restore** makes an earlier picture from the player's history current again and
  publishes it. It then stands for the player as they are now, so it is not re-drawn until
  their club, age band or group changes again.
- **Pick** shows another candidate of the current picture in FM27 instead of the one the
  check chose. Only a candidate that passed the check can be picked; picking the check's
  own choice again puts its master back.
- **Send to Review** pins the current picture for later. A replacement, restore or candidate
  pick clears the pin. **Unpin picture** clears it while keeping the current picture.
  Never draw withdraws the published picture and clears its flag, retaining the master.

Manual jobs run before everything else (spec section 2). Among them the newest request runs
first, so one "new face" click is drawn next even behind a large selection; within one
request, players run in the order given.

Players outside the chosen football (`eligibility.football`) are refused: the rules ignore them even when pinned.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kitshot.core.age import age_wording, audience
from kitshot.core.classify import GROUP_RANK, Group
from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries, image_checks, jobs, publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import (
    manual_encode_lock,
    mark_manual_encoding,
    mark_pictures_changed,
    save_png,
)
from kitshot.persistence.sheet_store import select_sheet
from kitshot.pipeline.publish import (
    PublishReport,
    publication_needs_reconciliation,
    publish_active,
    publish_lock,
    publish_pack,
    unpublish,
)
from kitshot.pipeline.reclassification import classify_and_plan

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
    "absent": "not in the latest save",
    "not_mens": "not in the chosen football",
    "drawing": "being drawn right now",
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


def _player(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT p.*, i.group_name AS image_group, i.master_path,"
        " custom.unique_id IS NOT NULL AS custom_portrait,"
        " (SELECT status FROM jobs j WHERE j.career_id = p.career_id"
        "   AND j.unique_id = p.unique_id AND j.status IN ('queued', 'running')) AS job_status"
        " FROM players p LEFT JOIN images i ON i.career_id = p.career_id"
        "   AND i.unique_id = p.unique_id AND i.is_current = 1"
        " LEFT JOIN custom_portraits custom ON custom.career_id = p.career_id"
        "   AND custom.unique_id = p.unique_id"
        " WHERE p.career_id = ? AND p.unique_id = ?",
        (career_id, uid),
    ).fetchone()
    if row is None:
        raise ManualError(f"no player {uid} in this career", "no_player", uid=uid)
    return row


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
        republish = publication_needs_reconciliation(
            conn,
            career_id,
            current.facepacks.ignore_at_my_club,
            selected=selected,
            data_dir=current.paths.data_dir,
        )
        if republish:
            publication.mark_pending(conn)
    if republish and current.paths.fm_user_dir is not None:
        if active_career_id(conn) != career_id:
            key = conn.execute("SELECT key FROM careers WHERE id = ?", (career_id,)).fetchone()[0]
            publish_pack(conn, current, career_id, key, read_settings=read_settings)
        publish_active(conn, current, read_settings=read_settings)


def _generate_reason(group: str) -> str:
    return f"requested: generate as {group.upper()}"


def generate(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    group: str = DEFAULT_GROUP,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """Pin the players to `group` and queue a picture for those who need one."""
    if group not in ("a", "b", "c"):
        raise ManualError(f"unknown group {group!r}")
    return apply_players(
        conn,
        career_id,
        uids,
        settings,
        group,
        now=now,
        active_only=active_only,
        read_settings=read_settings,
    )


def _last_failed(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT kind, group_name FROM jobs WHERE career_id = ? AND unique_id = ?"
        " AND status = 'failed' ORDER BY id DESC LIMIT 1",
        (career_id, uid),
    ).fetchone()


def _redraw_job(
    conn: sqlite3.Connection, career_id: int, p: sqlite3.Row, action: str
) -> tuple[str, str, str]:
    """Resolve a redraw or retry to its job kind, group and queue reason."""
    if why := _refusal(p):
        raise _refused(why)
    if p["pin"] == "never":
        raise _refused(REFUSALS["never"])
    if action == "redraw" and p["image_group"] is None:
        raise _refused(REFUSALS["no_picture"])
    failed = _last_failed(conn, career_id, p["unique_id"])
    if action == "retry":
        if failed is None:
            raise _refused(REFUSALS["no_failed"])
        return failed["kind"], failed["group_name"], "requested: retry"
    group = p["group_name"] or p["image_group"] or (failed["group_name"] if failed else None)
    if group is None:
        raise _refused(REFUSALS["no_group"])
    reason = "requested: new face" if action == "reroll" else "requested: new picture"
    return action, group, reason


def _redraw_core(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    action: str,
    now: float | None,
    active_only: bool,
    read_settings: SettingsReader | None,
    *,
    single: bool = False,
) -> ActionResult:
    """Queue eligible players in order. A refused single request rolls back the action."""
    result = ActionResult()
    if now is None and not single:
        now = time.time()
    selected = list(dict.fromkeys(uids))
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        for uid in selected:
            p = _player(conn, career_id, uid)
            try:
                kind, group, reason = _redraw_job(conn, career_id, p, action)
            except ManualError as exc:
                if single:
                    raise _refused(str(exc), name=p["name"]) from None
                result.skipped.append((uid, str(exc)))
                continue
            rank = request_rank(now, len(result.queued))
            jobs.queue_manual(conn, career_id, p, kind, group, rank, reason, current)
            result.queued.append(uid)
        classify_and_plan(conn, career_id, current, only=selected)
    return result


def new_face(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """Re-roll the character sheet and draw a picture from the new one."""
    return _redraw_core(
        conn, career_id, [uid], settings, "reroll", now, active_only, read_settings, single=True
    )


def new_picture(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """Keep the character sheet and draw a new picture."""
    return _redraw_core(
        conn, career_id, [uid], settings, "redraw", now, active_only, read_settings, single=True
    )


def new_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """New picture for many players at once (the players page)."""
    return _redraw_core(conn, career_id, uids, settings, "redraw", now, active_only, read_settings)


def new_faces(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """New face for many players at once (the review page, Phase 12i)."""
    return _redraw_core(conn, career_id, uids, settings, "reroll", now, active_only, read_settings)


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
) -> ActionResult:
    """Pin players to a group (a hand-pick: Generate), to "never", or clear the pin (None)."""
    if pin in ("a", "b", "c"):
        return generate(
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
    with _pin_transaction(
        conn, career_id, active_only, settings, read_settings, selected
    ) as current:
        for uid in selected:
            _player(conn, career_id, uid)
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


MY_CLUB_PART_FALLBACK = {"first_team": "a", "youth": "b", "loans": "b"}
"""Apply's group for a part of my club set to Manual only ("-")."""


def apply_group(p: sqlite3.Row, settings: Settings, managed_club_id: int | None) -> str:
    """The group Apply pins a person to when none is chosen (My Club workspace).

    A player at my club takes their part's configured tier (`cutoffs.my_club.*`), or, with
    that part set to Manual only, A for the first team and B for youth and loans. My club's
    staff are A, media B, anyone else the hand-pick default.
    """
    if p["media_role"]:
        return "b"
    if p["at_my_club"]:
        if p["is_staff"]:
            return "a"
        loaned = (
            managed_club_id is not None
            and p["loan_parent_club_id"] == managed_club_id
            and p["club_id"] != managed_club_id
        )
        part = "loans" if loaned else ("youth" if p["youth_team"] else "first_team")
        configured = getattr(settings.cutoffs.my_club, part)
        return configured if configured in ("a", "b", "c") else MY_CLUB_PART_FALLBACK[part]
    return DEFAULT_GROUP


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
    with _pin_transaction(
        conn, career_id, active_only, settings, read_settings, selected
    ) as current:
        managed = club_queries.managed_club_id(conn, career_id) if group is None else None
        for uid in selected:
            p = _player(conn, career_id, uid)
            if why := _refusal(p):
                result.skipped.append((uid, why))
                continue
            target = group or apply_group(p, current, managed)
            _set_pin(conn, career_id, uid, target)
            image = p["image_group"]
            if (
                image is None
                or not p["master_path"]
                or not (current.paths.data_dir / p["master_path"]).is_file()
            ):
                kind = "initial"
            elif GROUP_RANK[Group(target)] < GROUP_RANK[Group(image)]:
                kind = "upgrade"
            else:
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
    with _pin_transaction(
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


def remove_picture(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> bool:
    """Take the player's picture out of FM27 and keep them from being drawn again.

    The master pictures and their history stay in data/. Returns whether a published
    picture or mapping was removed.
    """
    # The publish lock before the transaction, as publish_pack takes them.
    with (
        publish_lock(settings.paths.data_dir),
        _action_transaction(conn, career_id, active_only, settings, read_settings) as current,
    ):
        p = _player(conn, career_id, uid)
        _require_ai_portrait(p)
        _require_idle(p)
        conn.execute(
            "UPDATE jobs SET status = 'cancelled', error = 'picture removed', updated_at = ?"
            " WHERE career_id = ? AND unique_id = ? AND status = 'queued'",
            (jobs.now(), career_id, uid),
        )
        _set_pin(conn, career_id, uid, "never")
        active = active_career_id(conn) == career_id
        fm_user_dir = current.paths.fm_user_dir
        removed = unpublish(
            conn,
            career_id,
            career_key,
            uid,
            fm_user_dir,
            active=active,
            ignore_at_my_club=current.facepacks.ignore_at_my_club,
            data_dir=current.paths.data_dir,
        )
        classify_and_plan(conn, career_id, current, only=(uid,))
    return removed


def retry(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """Queue the player's job from the review list again; it draws with new seeds."""
    return _redraw_core(
        conn, career_id, [uid], settings, "retry", now, active_only, read_settings, single=True
    )


def retry_many(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    *,
    now: float | None = None,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> ActionResult:
    """`retry` for many players at once (the review page, Phase 12i): each one's failed job
    queued again with new seeds; those who cannot be retried are skipped with the reason."""
    return _redraw_core(conn, career_id, uids, settings, "retry", now, active_only, read_settings)


def cancel(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> bool:
    """Cancel the player's queued manual request, then let the rules decide again.

    Cancelling a Generate request also clears the pin it set, so the hand-pick is undone;
    any other pin stays.
    """
    with _pin_transaction(conn, career_id, active_only, settings, read_settings, [uid]) as current:
        job = conn.execute(
            "SELECT id, group_name, reason FROM jobs WHERE career_id = ? AND unique_id = ?"
            " AND status = 'queued' AND manual = 1",
            (career_id, uid),
        ).fetchone()
        if job is None:
            return False
        conn.execute(
            "UPDATE jobs SET status = 'cancelled', error = 'cancelled in the UI', updated_at = ?"
            " WHERE id = ?",
            (jobs.now(), job["id"]),
        )
        if job["reason"] == _generate_reason(job["group_name"]):
            conn.execute(
                "UPDATE players SET pin = NULL WHERE career_id = ? AND unique_id = ? AND pin = ?",
                (career_id, uid, job["group_name"]),
            )
        classify_and_plan(conn, career_id, current, only=(uid,))
    return True


def _clear_flag(conn: sqlite3.Connection, career_id: int, uid: int) -> bool:
    """Take the player's current picture off Review's flagged list; whether it was on it."""
    return (
        conn.execute(
            "UPDATE images SET flagged_at = NULL WHERE career_id = ? AND unique_id = ?"
            " AND is_current = 1 AND flagged_at IS NOT NULL",
            (career_id, uid),
        ).rowcount
        == 1
    )


def flag(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> bool:
    """Send the player's current picture to Review (Phase 17m, D7). Nothing is queued and
    nothing leaves FM27: Review lists the player until another picture becomes current or the
    picture is kept. Returns False if it was already there."""
    with _action_transaction(conn, career_id, active_only, settings, read_settings):
        p = _player(conn, career_id, uid)
        _require_ai_portrait(p)
        if p["pin"] == "never":
            raise _refused(REFUSALS["never"], name=p["name"])
        if p["image_group"] is None:
            raise ManualError(f"{p['name']} has no picture", "no_current", name=p["name"])
        return (
            conn.execute(
                "UPDATE images SET flagged_at = ? WHERE career_id = ? AND unique_id = ?"
                " AND is_current = 1 AND flagged_at IS NULL",
                (jobs.now(), career_id, uid),
            ).rowcount
            == 1
        )


def keep_picture(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> bool:
    """Keep the picture sent to Review: the player leaves Review's flagged list (a failed job
    still keeps them there). Returns False if the picture was not flagged."""
    with _action_transaction(conn, career_id, active_only, settings, read_settings):
        _player(conn, career_id, uid)
        return _clear_flag(conn, career_id, uid)


@dataclass(frozen=True, slots=True)
class Restored:
    version: int
    pinned_never: bool
    """The player stays pinned to never, with the restored master withheld from FM27."""
    publish: PublishReport


def restore_picture(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    uid: int,
    image_id: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> Restored:
    """Make an earlier picture from the player's history current again, and publish it.

    Only a picture that passed the quality check and whose file is still in data/ can come
    back (spec section 3: a picture that failed the check is never published). It stands for
    the player's group, club and age band now, so the rules do not re-draw it until one of
    them changes; queued automatic jobs it makes unnecessary are cancelled. Pins and manual
    requests are left alone.
    """
    data_dir: Path = settings.paths.data_dir
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        p = _player(conn, career_id, uid)
        _require_ai_portrait(p)
        _require_idle(p)
        img = conn.execute(
            "SELECT * FROM images WHERE id = ? AND career_id = ? AND unique_id = ?",
            (image_id, career_id, uid),
        ).fetchone()
        if img is None:
            raise ManualError(
                f"{p['name']} has no picture {image_id}", "no_image", name=p["name"], image=image_id
            )
        version = img["version"]
        if img["is_current"]:
            raise ManualError(
                f"v{version} is already the current picture", "already_current", version=version
            )
        check = image_checks.json_record(img["check_result"])
        render = image_checks.json_record(img["render"])
        if (
            img["master_path"]
            and not (data_dir / img["master_path"]).is_file()
            and image_checks.restorable(
                img["master_path"], check, version=version, seed=img["seed"], render=render
            )
        ):
            raise ManualError(
                f"v{version}'s picture file is missing from data/", "file_missing", version=version
            )
        if not image_checks.selected_master_passed(img, check, render, data_dir, restoring=True):
            raise ManualError(
                f"v{version} failed the quality check; it is never published",
                "failed_check",
                version=version,
            )
        group = p["group_name"] or img["group_name"]
        band = age_wording(p["age"], group, bool(p["at_my_club"]), current.age, **audience(p))
        conn.execute(
            "UPDATE images SET is_current = 0, published_path = NULL"
            " WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (career_id, uid),
        )
        conn.execute(
            "UPDATE images SET is_current = 1, published_path = NULL, restored_at = ?,"
            " restored_group = ?, restored_club_id = ?, restored_band = ?, flagged_at = NULL"
            " WHERE id = ?",
            (jobs.now(), group, p["club_id"], band, image_id),
        )
        if img["traits_version"] is not None:
            select_sheet(conn, career_id, uid, img["traits_version"])
        # A queued keep-face redraw must follow the restored selection. A pending
        # new-face request retains its separately allocated sheet.
        conn.execute(
            "UPDATE jobs SET traits_version = NULL, revision = revision + 1"
            " WHERE career_id = ? AND unique_id = ? AND status = 'queued' AND kind != 'reroll'",
            (career_id, uid),
        )
        classify_and_plan(conn, career_id, current, only=(uid,))
    report = publish_pack(conn, current, career_id, career_key, read_settings=read_settings)
    return Restored(img["version"], p["pin"] == "never", report)


@dataclass(frozen=True, slots=True)
class Picked:
    version: int
    publish: PublishReport


def pick_candidate(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    uid: int,
    attempt: int,
    index: int,
    settings: Settings,
    *,
    active_only: bool = False,
    version: int | None = None,
    read_settings: SettingsReader | None = None,
) -> Picked:
    """Show another candidate of the current picture in FM27, and publish it.

    Only a candidate that passed the quality check can be picked (spec section 3). It is
    written as `vNNN-pick-aAcI.png` beside the master and becomes the picture's master; the
    check's own choice is kept under `auto` in the check result, so picking it again puts its
    master (with the detail pass, when there was one) back. Group, club and age band stay the
    same, so nothing is re-planned.

    `version` is the picture the page showed: when another has been drawn since, nothing is
    picked. The pick is stored before the pack is written; picking the same candidate again
    while it is not published yet (that write failed) publishes it.
    """
    data_dir: Path = settings.paths.data_dir
    with (
        manual_encode_lock(data_dir, settings.paths.fm_user_dir) as marker,
        _action_transaction(conn, career_id, active_only, settings, read_settings) as current,
    ):
        p = _player(conn, career_id, uid)
        _require_ai_portrait(p)
        _require_idle(p)
        img = conn.execute(
            "SELECT * FROM images WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (career_id, uid),
        ).fetchone()
        if img is None:
            raise ManualError(f"{p['name']} has no picture", "no_current", name=p["name"])
        if version is not None and img["version"] != version:
            raise ManualError(
                f"v{img['version']} has been drawn since the page showed v{version}",
                "picture_changed",
                version=img["version"],
            )
        version = img["version"]
        check = image_checks.json_record(img["check_result"]) or {}
        cand = image_checks.candidate(check, attempt, index)
        if cand is None:
            raise ManualError(
                f"v{version} has no candidate {attempt}/{index}", "no_candidate", version=version
            )
        master = img["master_path"]
        source = image_checks.source_path(master, version, cand) if master else None
        if (
            not image_checks.passed(check)
            or not image_checks.passed(cand)
            or not source
            or master.endswith("-rejected.png")
        ):
            raise ManualError(
                "that candidate failed the quality check; it is never published",
                "candidate_failed",
            )
        chosen = check.get("chosen")
        if not isinstance(chosen, dict) or chosen.get("seed") != img["seed"]:
            raise ManualError("invalid selected candidate", "candidate_failed")
        if (chosen.get("attempt"), chosen.get("index")) != (attempt, index):
            _choose(conn, data_dir, marker, img, check, cand, source)
        elif not image_checks.selected_master_passed(
            img, check, image_checks.json_record(img["render"]), data_dir
        ):
            raise ManualError("the selected master failed the quality check", "candidate_failed")
        elif img["published_path"] is not None:
            raise ManualError(
                f"that candidate is already v{version}'s picture",
                "already_picked",
                version=version,
            )
    report = publish_pack(conn, current, career_id, career_key, read_settings=read_settings)
    return Picked(version, report)


def _choose(
    conn: sqlite3.Connection,
    data_dir: Path,
    marker: Path,
    img: sqlite3.Row,
    check: dict[str, Any],
    cand: dict[str, Any],
    source: str,
) -> None:
    """Select the checked base candidate or the original (possibly detailed) automatic master."""
    version = img["version"]
    attempt, index, seed = cand["attempt"], cand["index"], cand["seed"]
    folder = Path(source).parent.parent
    original = (folder / f"v{version:03d}.png").as_posix()
    auto = check.get("auto")
    if auto is None:
        if img["master_path"].replace("\\", "/") != original:
            raise ManualError("invalid automatic master", "candidate_failed")
        auto = {**check["chosen"], "master": original}
    if not isinstance(auto, dict):
        raise ManualError("invalid automatic pick", "candidate_failed")
    automatic = (auto.get("attempt"), auto.get("index")) == (attempt, index)
    if automatic:
        recorded = auto.get("master")
        if (
            not isinstance(recorded, str)
            or recorded.replace("\\", "/") != original
            or auto.get("seed") != seed
        ):
            raise ManualError("invalid automatic pick", "candidate_failed")
        master = original
        check.pop("auto")
    else:
        master = (folder / f"v{version:03d}-pick-a{attempt}c{index}.png").as_posix()
        check["auto"] = auto
    check["chosen"] = {"attempt": attempt, "index": index, "seed": seed}
    if not image_checks.restorable(
        master, check, version=version, seed=seed, render=image_checks.json_record(img["render"])
    ):
        raise ManualError("the selected master failed the quality check", "candidate_failed")
    if automatic:
        if not (data_dir / master).is_file():
            raise ManualError(
                f"v{version}'s picture file is missing from data/", "file_missing", version=version
            )
        if not image_checks.png_matches(data_dir / master, img, seed, None):
            raise ManualError("invalid automatic master", "candidate_failed")
    elif (data_dir / source).is_file():
        with mark_manual_encoding(marker):
            _write_pick(data_dir / source, data_dir / master, img, seed, attempt, index)
    elif not image_checks.png_matches(
        data_dir / master, img, seed, {"attempt": attempt, "index": index}
    ):
        raise ManualError(
            f"v{version}'s candidate file is missing from data/",
            "candidate_missing",
            version=version,
        )
    conn.execute(
        "UPDATE images SET master_path = ?, seed = ?, published_path = NULL,"
        " check_result = ?, flagged_at = NULL WHERE id = ?",
        (master, seed, json.dumps(check), img["id"]),
    )
    mark_pictures_changed(conn, img["career_id"])


def _write_pick(
    source: Path, dest: Path, img: sqlite3.Row, seed: int, attempt: int, index: int
) -> None:
    """The picked candidate (WebP, already 3:4) as a PNG master, as the publisher reads."""
    from PIL import Image

    with Image.open(source) as im:
        picture = im.convert("RGB")
    render = image_checks.json_record(img["render"]) or {}
    meta = {
        "model": img["model"],
        "prompt": img["prompt"],
        "negative": img["negative_prompt"],
        "seed": seed,
        "picked": {"attempt": attempt, "index": index},
        **{
            key: render[key]
            for key in ("sdxl_late_cfg_skip", "tagger_keep_on_gpu")
            if key in render
        },
    }
    save_png(dest, picture, meta)
