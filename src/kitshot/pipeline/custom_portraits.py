"""Normalize user-selected portraits, protect their UIDs and publish the active pack."""

from __future__ import annotations

import hashlib
import io
import logging
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageOps

from kitshot.persistence import masks, publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.persistence.jobs import now
from kitshot.persistence.portrait_mutation import PortraitMutation, portrait_mutation
from kitshot.persistence.retention import next_upload_seq
from kitshot.pipeline.publish import FolderNotSetError, PublishError, publish_active
from kitshot.pipeline.reclassification import classify_and_plan
from kitshot.platform.procs import run_quiet
from kitshot.render.picture import crop_to_aspect, published_size
from kitshot.setup.models import cache_env

if TYPE_CHECKING:
    from pathlib import Path

    from kitshot.core.settings_values import Settings

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_MULTIPART_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
MAX_PIXELS = 32_000_000
PORTRAIT_SIZE = 512
_matting_lock = Lock()


class CustomPortraitError(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class PublicationPendingError(PublishError):
    """The edit is durable; publication will be retried by the normal publisher."""


def _png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.info.clear()
    image.save(output, format="PNG")
    return output.getvalue()


def _remove_background(image: Image.Image, model_cache_dir: Path | None = None) -> None:
    # The web process owns no ML weights or CUDA context. Bound concurrent model loads.
    if not _matting_lock.acquire(blocking=False):
        raise CustomPortraitError("cutout_busy")
    try:
        result = run_quiet(
            [sys.executable, "-m", "kitshot.render.cutout"],
            env=cache_env(model_cache_dir),  # the chosen model folder (FEAT-015)
            timeout=180,
            input=_png(image.convert("RGB")),
            capture_output=True,
        )
        if result.returncode == 2:
            raise CustomPortraitError("model_unavailable")
        if result.returncode:
            logging.getLogger("kitshot").warning(
                "Custom portrait matting failed: %s", result.stderr[-1000:].decode(errors="replace")
            )
            raise CustomPortraitError("cutout_failed")
        with Image.open(io.BytesIO(result.stdout), formats=("PNG",)) as mask:
            if mask.mode != "L" or mask.size != image.size:
                raise CustomPortraitError("cutout_failed")
            low, high = mask.getextrema()
            if low == high:
                raise CustomPortraitError("cutout_failed")
            alpha = (
                ImageChops.multiply(image.getchannel("A"), mask) if image.mode == "RGBA" else mask
            )
            image.putalpha(alpha)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CustomPortraitError("cutout_failed") from exc
    finally:
        _matting_lock.release()


def normalize_picture(
    data: bytes,
    *,
    remove_background: bool = False,
    manager_shape: tuple[int, tuple[int, int]] | None = None,
    model_cache_dir: Path | None = None,
) -> bytes:
    """Decode the selected crop (or center a direct upload), orient it and strip metadata.
    `model_cache_dir`: where the cutout model's files are (FEAT-015); None: the default."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise CustomPortraitError("too_large")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "WEBP", "PNG")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise CustomPortraitError("too_large")
            mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
            oriented = ImageOps.exif_transpose(source).convert(mode)
            if manager_shape is None:
                image = ImageOps.fit(
                    oriented, (PORTRAIT_SIZE, PORTRAIT_SIZE), Image.Resampling.LANCZOS
                )
            else:
                long_edge, aspect = manager_shape
                cropped = crop_to_aspect(oriented, aspect)
                image = cropped.resize(published_size(long_edge, aspect), Image.Resampling.LANCZOS)
    except Image.DecompressionBombError as exc:
        raise CustomPortraitError("too_large") from exc
    except CustomPortraitError:
        raise
    except (OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise CustomPortraitError("invalid_image") from exc
    if remove_background:
        _remove_background(image, model_cache_dir)
    return _png(image)


def set_portrait(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    uid: int,
    png: bytes,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> None:
    """Register the PNG returned by normalize_picture. Lock even a UID absent from the save."""
    _change_portrait(conn, settings, career_id, uid, png, read_settings)


def clear_portrait(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    uid: int,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> None:
    """Remove the custom picture and let current eligibility and portrait policy apply."""
    _change_portrait(conn, settings, career_id, uid, None, read_settings)


def _change_portrait(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    uid: int,
    png: bytes | None,
    read_settings: Callable[[], Settings] | None,
) -> None:
    if not 1 <= uid <= 0xFFFFFFFF:
        raise CustomPortraitError("invalid_id")
    with transaction(conn):
        if active_career_id(conn) != career_id:
            raise CustomPortraitError("career_changed")
        if read_settings is not None:
            settings = read_settings()
        if settings.paths.fm_user_dir is None:
            raise FolderNotSetError()
        select_custom(conn, settings, career_id, uid, png)
    # An interrupted write or a concurrent career switch is recovered from the database.
    try:
        publish_active(conn, settings, read_settings=read_settings)
    except (OSError, PublishError, sqlite3.Error) as exc:
        raise PublicationPendingError(str(exc)) from exc


def select_custom(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    uid: int,
    png: bytes | None,
    *,
    restore_underlying: bool = True,
) -> str | None:
    """Change the selected upload inside the caller's transaction; publish after commit."""
    with portrait_mutation(conn, career_id, uid, creating_image=png is not None) as mutation:
        return store_custom_selection(
            conn, settings, career_id, uid, png, mutation, restore_underlying=restore_underlying
        )


def store_custom_selection(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    uid: int,
    png: bytes | None,
    mutation: PortraitMutation,
    *,
    restore_underlying: bool = True,
) -> str | None:
    """Also used within a manager choice that replaces an upload and selects an AI portrait."""
    digest = hashlib.sha256(png).hexdigest() if png is not None else None
    key = (career_id, uid)
    at = datetime.now(UTC).isoformat(timespec="microseconds")
    previous = conn.execute(
        "SELECT digest FROM custom_portraits WHERE career_id=? AND unique_id=?", key
    ).fetchone()
    old_digest = previous[0] if previous else None
    if digest == old_digest:
        return digest
    owner = mutation.owner
    manager = (
        owner is not None
        and conn.execute(
            "SELECT was_human_manager FROM portrait_retention_owners WHERE id=?", (owner,)
        ).fetchone()[0]
    )
    if manager:
        # A schema-31 upload (or one imported before this person became a manager)
        # can still live only in custom_portraits. Preserve its original application.
        conn.execute(
            "INSERT OR IGNORE INTO manager_import_history (career_id,unique_id,digest,png,applied_at)"
            " SELECT career_id,unique_id,digest,png,updated_at FROM custom_portraits"
            " WHERE career_id=? AND unique_id=?",
            key,
        )
        if digest is not None:
            seq = next_upload_seq(conn, owner, digest)
            conn.execute(
                "INSERT INTO manager_import_history (career_id,unique_id,digest,png,applied_at,apply_seq)"
                " VALUES (?,?,?,?,?,?) ON CONFLICT(career_id,unique_id,digest) DO UPDATE SET"
                " applied_at=excluded.applied_at, apply_seq=excluded.apply_seq",
                (*key, digest, png, at, seq),
            )
            conn.execute(
                "UPDATE images SET applied_at=COALESCE(restored_at, created_at, ?)"
                " WHERE career_id=? AND unique_id=? AND is_current=1 AND applied_at IS NULL",
                (at, *key),
            )
    if png is None and restore_underlying:
        current = conn.execute(
            "SELECT id FROM images WHERE career_id=? AND unique_id=? AND is_current=1", key
        ).fetchone()
        if current:
            mutation.applied(current[0], at)
    if png is None:
        conn.execute("DELETE FROM custom_portraits WHERE career_id=? AND unique_id=?", key)
    else:
        conn.execute(
            "INSERT INTO custom_portraits (career_id, unique_id, digest, png, updated_at)"
            " VALUES (?,?,?,?,?)"
            " ON CONFLICT(career_id, unique_id) DO UPDATE SET digest=excluded.digest,"
            " png=excluded.png, updated_at=excluded.updated_at, published=0"
            " WHERE digest != excluded.digest",
            (*key, digest, png, at),
        )
        conn.execute(
            "UPDATE jobs SET status='cancelled', error='custom portrait', updated_at=?"
            " WHERE career_id=? AND unique_id=? AND status IN ('queued','running')",
            (now(), *key),
        )
        masks.defer_for_custom(conn, career_id, uid)
    classify_and_plan(conn, career_id, settings, only=(uid,))
    mark_pictures_changed(conn, career_id)
    publication.mark_pending(conn)
    return digest
