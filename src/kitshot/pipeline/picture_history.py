"""Portrait history actions: Review flagging, restoring earlier masters, and picking candidates."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kitshot.core.age import age_wording, audience
from kitshot.core.settings_values import MASKED_BACKGROUNDS, Settings
from kitshot.persistence import image_checks, jobs, masks, portrait_locks
from kitshot.persistence.image_store import (
    manual_encode_lock,
    mark_manual_encoding,
    mark_pictures_changed,
    save_png,
)
from kitshot.persistence.sheet_store import select_sheet
from kitshot.pipeline import manual_common
from kitshot.pipeline.manual_common import (
    REFUSALS,
    ManualError,
    SettingsReader,
    _player,
    _refused,
    _require_ai_portrait,
    _require_idle,
)
from kitshot.pipeline.masking import model_ready
from kitshot.pipeline.publish import PublishReport, publish_pack
from kitshot.pipeline.reclassification import classify_and_plan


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
    with manual_common._action_transaction(conn, career_id, active_only, settings, read_settings):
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
    with manual_common._action_transaction(conn, career_id, active_only, settings, read_settings):
        _player(conn, career_id, uid)
        return _clear_flag(conn, career_id, uid)


def _require_checked_master(img: sqlite3.Row, data_dir: Path) -> None:
    version = img["version"]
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


def lock_portrait(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int,
    settings: Settings,
    *,
    active_only: bool = False,
    read_settings: SettingsReader | None = None,
    manager_only: bool = False,
) -> int:
    """Keep the displayed AI picture, even if a replacement is already rendering."""
    with manual_common._action_transaction(
        conn, career_id, active_only, settings, read_settings
    ) as current:
        p = _player(conn, career_id, uid, manager_only=manager_only)
        manual_common.require_selection(p, image_id)
        _require_ai_portrait(p)
        img = conn.execute(
            "SELECT * FROM images WHERE career_id=? AND unique_id=? AND id=? AND is_current=1",
            (career_id, uid, image_id),
        ).fetchone()
        if img is None:
            raise ManualError(f"{p['name']} has no picture", "no_current", name=p["name"])
        _require_checked_master(img, current.paths.data_dir)
        portrait_locks.set_lock(conn, career_id, uid, image_id)
        classify_and_plan(conn, career_id, current, only=(uid,))
        return img["version"]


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
    lock: bool = False,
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
    with manual_common._action_transaction(
        conn, career_id, active_only, settings, read_settings
    ) as current:
        p = _player(conn, career_id, uid)
        version = _restore_selection(conn, career_id, uid, image_id, current, p, lock=lock)
    report = publish_pack(conn, current, career_id, career_key, read_settings=read_settings)
    return Restored(version, p["pin"] == "never", report)


def _queue_held_mask(
    conn: sqlite3.Connection, img: sqlite3.Row, master: str, settings: Settings
) -> None:
    # A held draft or locked alternative only becomes eligible for a mask when selected.
    if (
        img["held"]
        and settings.picture.background in MASKED_BACKGROUNDS
        and model_ready(masks.MODEL)
    ):
        masks.enqueue_new(conn, img["id"], master)


def _restore_selection(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int,
    current: Settings,
    p: sqlite3.Row,
    *,
    lock: bool,
    allow_current: bool = False,
) -> int:
    """Select a history master under the caller's write lock. Publish after commit."""
    data_dir = current.paths.data_dir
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
    if img["is_current"] and not allow_current:
        raise ManualError(
            f"v{version} is already the current picture", "already_current", version=version
        )
    _require_checked_master(img, data_dir)
    group = p["group_name"] or img["group_name"]
    band = age_wording(p["age"], group, bool(p["at_my_club"]), current.age, **audience(p))
    conn.execute(
        "UPDATE images SET is_current = 0, published_path = NULL"
        " WHERE career_id = ? AND unique_id = ? AND is_current = 1 AND id != ?",
        (career_id, uid, image_id),
    )
    applied = datetime.now(UTC).isoformat(timespec="microseconds")
    conn.execute(
        "UPDATE images SET is_current = 1, published_path = NULL, restored_at = ?, applied_at = ?,"
        " restored_group = ?, restored_club_id = ?, restored_band = ?, flagged_at = NULL"
        " WHERE id = ?",
        (applied, applied, group, p["club_id"], band, image_id),
    )
    _queue_held_mask(conn, img, img["master_path"], current)
    if lock:
        portrait_locks.set_lock(conn, career_id, uid, image_id)
    else:
        portrait_locks.move(conn, career_id, uid, image_id)
    if img["traits_version"] is not None:
        select_sheet(conn, career_id, uid, img["traits_version"])
    # A queued keep-face redraw must follow the restored selection. A pending
    # new-face request retains its separately allocated sheet.
    conn.execute(
        "UPDATE jobs SET traits_version = NULL, revision = revision + 1"
        " WHERE career_id = ? AND unique_id = ? AND status = 'queued' AND kind != 'reroll'",
        (career_id, uid),
    )
    # The restored master is this period's chosen look as well.
    classify_and_plan(conn, career_id, current, only=(uid,), start_outfits=True)
    return version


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
        manual_common._action_transaction(
            conn, career_id, active_only, settings, read_settings
        ) as current,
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
        master = _pick_checked_candidate(
            conn, data_dir, marker, img, attempt, index, refuse_published=True
        )
        _queue_held_mask(conn, img, master, current)
    report = publish_pack(conn, current, career_id, career_key, read_settings=read_settings)
    return Picked(version, report)


def _pick_checked_candidate(
    conn: sqlite3.Connection,
    data_dir: Path,
    marker: Path,
    img: sqlite3.Row,
    attempt: int,
    index: int,
    *,
    refuse_published: bool,
) -> str:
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
        return _choose(conn, data_dir, marker, img, check, cand, source)
    elif not image_checks.selected_master_passed(
        img, check, image_checks.json_record(img["render"]), data_dir
    ):
        raise ManualError("the selected master failed the quality check", "candidate_failed")
    elif refuse_published and img["published_path"] is not None:
        raise ManualError(
            f"that candidate is already v{version}'s picture",
            "already_picked",
            version=version,
        )
    return master


def _choose(
    conn: sqlite3.Connection,
    data_dir: Path,
    marker: Path,
    img: sqlite3.Row,
    check: dict[str, Any],
    cand: dict[str, Any],
    source: str,
) -> str:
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
    return master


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
