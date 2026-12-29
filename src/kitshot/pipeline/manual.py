"""Manual requests from the UI (docs/spec/app-ui.md#user-interface). No GPU, no web.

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

import sqlite3
import time
from collections.abc import Iterable

from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import Settings
from kitshot.persistence import jobs, publication, retention
from kitshot.persistence.retention import current_job_sql
from kitshot.pipeline import manual_common
from kitshot.pipeline.manual_common import (
    DEFAULT_GROUP,
    PINS,
    REFUSAL_CODES,
    REFUSALS,
    ActionResult,
    CareerChanged,
    ManualError,
    RemovalResult,
    SettingsReader,
    _generate_reason,
    _player,
    _refusal,
    _refused,
    _require_ai_portrait,
    _require_idle,
    _set_pin,
    request_rank,
)
from kitshot.pipeline.manual_groups import (
    MY_CLUB_PART_FALLBACK,
    apply,
    apply_group,
    apply_players,
    set_pin,
    unapply,
    unapply_players,
)
from kitshot.pipeline.picture_history import (
    Picked,
    Restored,
    flag,
    keep_picture,
    lock_portrait,
    pick_candidate,
    restore_picture,
)
from kitshot.pipeline.publish import (
    _MAX_ATTEMPTS,
    FolderNotSetError,
    PublishConflictError,
    _current_pictures,
    _finish_bulk_removal,
    _finish_removal,
    _pack_metadata,
    _prepare_bulk_removal,
    _removal_folder,
    _removal_settings,
    _retire_picture,
    _retire_pictures,
    _rollback_removal_files,
    _settings_rows,
    _version,
    pack_dir,
    publish_lock,
)
from kitshot.pipeline.reclassification import classify_and_plan

__all__ = [
    "DEFAULT_GROUP",
    "MY_CLUB_PART_FALLBACK",
    "PINS",
    "REFUSALS",
    "REFUSAL_CODES",
    "ActionResult",
    "CareerChanged",
    "ManualError",
    "Picked",
    "RemovalResult",
    "Restored",
    "SettingsReader",
    "apply",
    "apply_group",
    "apply_players",
    "cancel",
    "flag",
    "generate",
    "keep_picture",
    "lock_portrait",
    "new_face",
    "new_faces",
    "new_picture",
    "new_pictures",
    "pick_candidate",
    "remove_picture",
    "remove_pictures",
    "request_rank",
    "restore_picture",
    "retry",
    "retry_many",
    "set_pin",
    "unapply",
    "unapply_players",
]


def generate(
    conn: sqlite3.Connection,
    career_id: int,
    uids: Iterable[int],
    settings: Settings,
    group: str = DEFAULT_GROUP,
    *,
    manager_request: bool = False,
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
        manager_request=manager_request,
        now=now,
        active_only=active_only,
        read_settings=read_settings,
    )


def _last_failed(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT kind, group_name, drafts FROM jobs j WHERE career_id = ? AND unique_id = ?"
        f" AND {current_job_sql('j')} AND status = 'failed' ORDER BY id DESC LIMIT 1",
        (career_id, uid),
    ).fetchone()


def _redraw_job(
    conn: sqlite3.Connection, career_id: int, p: sqlite3.Row, action: str
) -> tuple[str, str, str, int | None]:
    """Resolve a redraw or retry to its job kind, group and queue reason."""
    failed = _last_failed(conn, career_id, p["unique_id"])
    drafts = failed["drafts"] if failed and action == "retry" else None
    if p["locked_image_id"] is not None and drafts is None:
        raise _refused(REFUSALS["portrait_locked"])
    if why := _refusal(p):
        raise _refused(why)
    if p["pin"] == "never":
        raise _refused(REFUSALS["never"])
    if action == "redraw" and p["image_group"] is None:
        raise _refused(REFUSALS["no_picture"])
    if action == "retry":
        if drafts and p["staff_job"] != HUMAN_MANAGER_JOB:
            raise ManualError("This person is no longer a human manager.", "not_manager")
        if failed is None:
            raise _refused(REFUSALS["no_failed"])
        return failed["kind"], failed["group_name"], "requested: retry", drafts
    group = p["group_name"] or p["image_group"] or (failed["group_name"] if failed else None)
    if group is None:
        raise _refused(REFUSALS["no_group"])
    reason = "requested: new face" if action == "reroll" else "requested: new picture"
    return action, group, reason, None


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
    with manual_common._action_transaction(
        conn, career_id, active_only, settings, read_settings
    ) as current:
        for uid in selected:
            p = _player(conn, career_id, uid)
            try:
                kind, group, reason, drafts = _redraw_job(conn, career_id, p, action)
            except ManualError as exc:
                if single:
                    if exc.code == "not_manager":
                        raise
                    raise _refused(str(exc), name=p["name"]) from None
                result.skipped.append((uid, str(exc)))
                continue
            rank = request_rank(now, len(result.queued))
            jobs.queue_manual(conn, career_id, p, kind, group, rank, reason, current, drafts=drafts)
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
    with publish_lock(settings.paths.data_dir):
        while True:
            # Loading settings can read TOML and resolve paths. Check just the saved
            # overrides under the writer lock before acting on the preflight.
            saved, current = (
                _removal_settings(conn, read_settings) if read_settings else (None, settings)
            )
            fm_user_dir = current.paths.fm_user_dir
            folder = _removal_folder(fm_user_dir, career_key, uid)
            assert fm_user_dir is not None
            with manual_common._action_transaction(conn, career_id, active_only, current, None):
                if saved is not None and saved != _settings_rows(conn):
                    continue
                p = _player(conn, career_id, uid)
                _require_ai_portrait(p)
                _require_idle(p)
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', error = 'picture removed', updated_at = ?"
                    " WHERE career_id = ? AND unique_id = ? AND status = 'queued'",
                    (jobs.now(), career_id, uid),
                )
                _set_pin(conn, career_id, uid, "never")
                generation = _retire_picture(conn, career_id, uid)
                classify_and_plan(conn, career_id, current, only=(uid,))
            break
        return _finish_removal(
            conn,
            career_id,
            folder,
            uid,
            fm_user_dir,
            generation,
            active=None,
            ignore_at_my_club=current.facepacks.ignore_at_my_club,
            data_dir=current.paths.data_dir,
            read_settings=read_settings,
            ignore_everywhere=current.facepacks.ignore_everywhere,
        )


def _removal_selection(
    conn: sqlite3.Connection, career_id: int, selected: list[int]
) -> tuple[list[sqlite3.Row | None], RemovalResult]:
    players = []
    result = RemovalResult()
    for uid in selected:
        try:
            p = _player(conn, career_id, uid)
        except ManualError as exc:
            players.append(None)
            result.skipped.append((uid, str(exc)))
            continue
        players.append(p)
        if p["custom_portrait"]:
            reason = REFUSALS["custom_portrait"]
        elif p["job_status"] == "running":
            reason = REFUSALS["drawing"]
        elif p["image_id"] is None:
            reason = REFUSALS["no_picture"]
        else:
            result.removed.append(uid)
            continue
        result.skipped.append((uid, reason))
    return players, result


def remove_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    uids: Iterable[int],
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
) -> RemovalResult:
    """Remove selected current AI portraits together, skipping ineligible players."""
    selected = list(dict.fromkeys(uids))
    with publish_lock(settings.paths.data_dir):
        for _ in range(_MAX_ATTEMPTS):
            before = _version(conn)
            saved, current = (
                _removal_settings(conn, read_settings) if read_settings else (None, settings)
            )
            metadata = _pack_metadata(conn, career_id)
            if active_only and metadata.active_id != career_id:
                raise CareerChanged()
            if metadata.career is not None and metadata.career["key"] != career_key:
                raise PublishConflictError("Career pack changed during picture removal")
            if saved is not None and saved != metadata.settings:
                continue
            fm_user_dir = current.paths.fm_user_dir
            if fm_user_dir is None or not fm_user_dir.is_dir():
                raise FolderNotSetError()
            players, result = _removal_selection(conn, career_id, selected)
            pictures = tuple(_current_pictures(conn, career_id, published_only=True))
            with _rollback_removal_files(fm_user_dir) as originals:
                if result.removed:
                    # Media repairs may still own a selected numeric filename.
                    if metadata.repairs:
                        raise PublishConflictError("Media ID repair pending during picture removal")
                    folder = pack_dir(fm_user_dir, career_key)
                    paths = _prepare_bulk_removal(folder, fm_user_dir, result.removed, originals)
                    _finish_bulk_removal(
                        folder,
                        paths,
                        current,
                        pictures,
                        result.removed,
                        active=metadata.active_id == career_id,
                    )
                with manual_common._action_transaction(conn, career_id, active_only, current, None):
                    # Other connections can write during file I/O. Unrelated commits
                    # need not force another attempt, but the pack and eligibility
                    # snapshots must still match before retiring any selected image.
                    if _version(conn) != before and (
                        metadata != _pack_metadata(conn, career_id)
                        or players != _removal_selection(conn, career_id, selected)[0]
                        or pictures
                        != tuple(_current_pictures(conn, career_id, published_only=True))
                    ):
                        raise PublishConflictError("Selection changed during picture removal")
                    if not result.removed:
                        return result
                    for uid in result.removed:
                        conn.execute(
                            "UPDATE jobs SET status = 'cancelled', error = 'picture removed', updated_at = ?"
                            " WHERE career_id = ? AND unique_id = ? AND status = 'queued'",
                            (jobs.now(), career_id, uid),
                        )
                        _set_pin(conn, career_id, uid, "never")
                    generation = _retire_pictures(conn, career_id, result.removed)
                    classify_and_plan(conn, career_id, current, only=result.removed)
                    retention.reconcile_review_changes(conn, career_id, result.removed)
                    if generation == 1:
                        publication.clear_worker_due(conn, career_id, generation)
                return result
    raise PublishConflictError("Database changed repeatedly during picture removal")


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
    with manual_common._pin_transaction(
        conn, career_id, active_only, settings, read_settings, [uid]
    ) as current:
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
