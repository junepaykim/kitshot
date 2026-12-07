"""Process due portrait cleanup journal entries without holding SQLite across file work."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from kitshot.persistence import image_checks, masks
from kitshot.persistence import retention_queue as queue
from kitshot.persistence.db import transaction
from kitshot.persistence.image_store import manual_encode_lock
from kitshot.persistence.retention import current_action
from kitshot.pipeline import retention_archive, retention_paths
from kitshot.pipeline.archive_appearance import UnreconstructableAppearance
from kitshot.pipeline.pack_files import PUBLISH_LOCK
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.retention_locks import private_path, private_root, retention_slot

BATCH_SIZE = 16
LEASE_SECONDS = 120
SWEEP_CHUNK = 8
_PARKED_UNTIL = queue.PARKED_UNTIL
_RETRYABLE = (OSError, ValueError, LockBusy, sqlite3.OperationalError)


def _manifest(row: sqlite3.Row) -> dict:
    manifest = json.loads(row["manifest"] or "null")
    sweeping = row["phase"] == "sweeping"
    if (
        not isinstance(manifest, dict)
        or manifest.get("protocol")
        != {"archive_version": "archive-v1", "delete_version": "delete-v1"}.get(row["action"])
        or not isinstance(row["token"], str)
        or not row["token"]
        or type(manifest.get("owner")) is not int
        or type(manifest.get("version")) is not int
        or type(manifest.get("lease_until")) is not int
        or not isinstance(manifest.get("selection"), str)
        or not isinstance(manifest.get("master_path"), str)
        or not isinstance(manifest.get("paths"), list)
        or not all(isinstance(path, str) for path in manifest["paths"])
        or manifest["master_path"].replace("\\", "/") not in manifest["paths"]
        or (sweeping and not isinstance(manifest.get("remaining"), list))
    ):
        raise ValueError("Unrecognized cleanup journal")
    return manifest


def _claim(
    conn: sqlite3.Connection, image_id: int, now: int, *, allow_archive: bool = True
) -> sqlite3.Row | None:
    """Run under BEGIN IMMEDIATE after taking the OS slot. All ownership reads are SQL-only."""
    job = queue.entry(conn, image_id)
    if job is None or job["scheduled_at"] > now:
        return None
    if job["phase"] == "sweeping":
        return job
    if job["action"] == "archive_version" and not allow_archive:
        return None
    image = queue.image(conn, image_id)
    action = current_action(conn, image["retention_owner"], image_id)
    revision = queue.fingerprint(image, archive=job["action"] == "archive_version")
    if job["phase"] == "preparing":
        old = _manifest(job)
        if job["action"] == "archive_version":
            raise ValueError("An archive preparation must recover before a new claim")
        if "replacement" in old or old["selection"] != revision:
            queue.replace_decision(conn, image_id, action, now)
            return None
    if action is None or action != job["action"]:
        queue.replace_decision(conn, image_id, action, now)
        return None
    if queue.busy(conn, image):
        raise LockBusy("Portrait work or publication is pending")
    token = uuid4().hex
    manifest = {
        "protocol": "archive-v1" if action == "archive_version" else "delete-v1",
        "owner": image["retention_owner"],
        "version": image["version"],
        "master_path": image["master_path"],
        "selection": revision,
        "paths": retention_paths.owned_paths(conn, image_id, archive=action == "archive_version"),
        "lease_until": now + LEASE_SECONDS,
    }
    if action == "archive_version":
        manifest["archive_path"], manifest["temp_path"] = retention_paths.archive_names(
            image["key"], image["retention_owner"], image_id, token
        )
    return queue.prepare(conn, image_id, token, manifest)


def _commit(
    conn: sqlite3.Connection, job: sqlite3.Row, remaining: list[dict], now: int
) -> sqlite3.Row | None:
    image_id = job["image_id"]
    live = queue.entry(conn, image_id)
    if not live or live["phase"] != "preparing" or live["token"] != job["token"]:
        return None
    manifest = _manifest(live)
    if now >= min(live["scheduled_at"], manifest["lease_until"]):
        return None
    image = queue.image(conn, image_id)
    action = current_action(conn, image["retention_owner"], image_id)
    archiving = live["action"] == "archive_version"
    if (
        action != live["action"]
        or "replacement" in manifest
        or queue.fingerprint(image, archive=archiving) != manifest["selection"]
    ):
        if live["action"] == "delete_version":
            queue.replace_decision(conn, image_id, action, now)
        return None
    if queue.busy(conn, image):
        raise LockBusy("Portrait work or publication is pending")
    if manifest["paths"] != retention_paths.owned_paths(conn, image_id, archive=archiving):
        raise ValueError("Portrait ownership changed during cleanup")
    if archiving and (
        not isinstance(manifest.get("verified"), dict)
        or manifest.pop("source_files", None) != remaining
    ):
        raise ValueError("Archive sources changed during preparation")
    manifest["remaining"] = remaining
    queue.detach(conn, image, manifest, now)
    return queue.entry(conn, image_id)


def _sweep(
    conn: sqlite3.Connection,
    data_dir: Path,
    fm_user_dir: Path | None,
    job: sqlite3.Row,
    stopping: Callable[[], bool],
) -> None:
    manifest = _manifest(job)
    remaining = manifest["remaining"]
    key = (job["image_id"], job["token"])
    detached = queue.image(conn, job["image_id"])
    if (
        detached["storage_state"]
        != ("archived" if job["action"] == "archive_version" else "purged")
        or detached["archive_path"] != manifest.get("archive_path")
        or detached["master_path"] is not None
        or detached["version"] != manifest["version"]
        or detached["retention_owner"] != manifest["owner"]
    ):
        raise ValueError("Cleanup journal does not match the detached portrait")
    if job["action"] == "archive_version":
        target, _ = retention_archive.locations(data_dir, fm_user_dir, job, detached, manifest)
        metadata = (image_checks.json_record(detached["render"]) or {}).get("archive")
        if not isinstance(metadata, dict) or not retention_archive.matches(target, metadata):
            raise ValueError("Committed archive is missing or changed; retaining remaining sources")
        # The Storage card nets the album's new bytes against what the sweep released.
        manifest["archive_bytes"] = metadata["bytes"]
    for _ in range(SWEEP_CHUNK):
        if stopping():
            return
        if remaining:
            freed = retention_paths.sweep_path(
                conn, data_dir, *key, remaining[0], fm_user_dir=fm_user_dir
            )
            # Persisted with the same checkpoint that drops the path: a crash between the
            # unlink and this commit replays a missing file, which counts nothing.
            manifest["freed_bytes"] = manifest.get("freed_bytes", 0) + freed
            remaining.pop(0)
        with transaction(conn):
            # A crash after the unlink replays this one identity-checked path.
            if not queue.checkpoint_sweep(conn, job, manifest):
                return
        time.sleep(0)


def _discard_archive(
    conn: sqlite3.Connection,
    data_dir: Path,
    fm_user_dir: Path | None,
    job: sqlite3.Row,
    now: int,
    *,
    error: Exception | None = None,
    parked_reason: str | None = None,
) -> None:
    """Retain the token until both private names are gone, then classify the live selection."""
    manifest = _manifest(job)
    image_id = job["image_id"]
    image = queue.image(conn, image_id)
    target, part = retention_archive.locations(data_dir, fm_user_dir, job, image, manifest)
    # A committed pointer always wins, including a crash immediately after COMMIT.
    attached = conn.execute(
        "SELECT 1 FROM images WHERE archive_path IS NOT NULL"
        " AND lower(replace(archive_path,char(92),'/'))=? LIMIT 1",
        (manifest["archive_path"].lower(),),
    ).fetchone()
    if attached:
        return
    part.unlink(missing_ok=True)
    target.unlink(missing_ok=True)
    with transaction(conn):
        live = queue.entry(conn, image_id)
        if not live or live["token"] != job["token"] or live["phase"] != "preparing":
            return
        image = queue.image(conn, image_id)
        action = current_action(conn, image["retention_owner"], image_id)
        if (
            action != live["action"]
            or "replacement" in _manifest(live)
            or queue.fingerprint(image, archive=True) != manifest["selection"]
        ):
            queue.replace_decision(conn, image_id, action, now)
        else:
            waiting = conn.execute(
                "UPDATE portrait_cleanup SET phase='waiting',token=NULL,manifest=NULL,"
                " scheduled_at=?,last_error=COALESCE(?,last_error) WHERE image_id=? RETURNING *",
                (_PARKED_UNTIL if parked_reason is not None else now, parked_reason, image_id),
            ).fetchone()
            if error is not None:
                queue.retry(conn, waiting, now, error)


def _recover_archive(
    conn: sqlite3.Connection, data_dir: Path, fm_user_dir: Path | None, job: sqlite3.Row, now: int
) -> sqlite3.Row | None:
    """Resume only the original verified bytes under the OS slot. Re-encodes get a fresh name."""
    manifest = _manifest(job)
    image = queue.image(conn, job["image_id"])
    target, part = retention_archive.locations(data_dir, fm_user_dir, job, image, manifest)
    if (
        isinstance(manifest.get("verified"), dict)
        and "replacement" not in manifest
        and queue.fingerprint(image, archive=True) == manifest["selection"]
        and (
            retention_archive.matches(target, manifest["verified"])
            or retention_archive.matches(part, manifest["verified"])
        )
        and manifest.get("source_files")
        == retention_paths.identify_paths(data_dir, manifest["paths"], fm_user_dir=fm_user_dir)
    ):
        with transaction(conn):
            if current_action(conn, image["retention_owner"], image["id"]) == "archive_version":
                resumed = conn.execute(
                    "UPDATE portrait_cleanup SET scheduled_at=?,manifest=json_set(manifest,'$.lease_until',?)"
                    " WHERE image_id=? AND token=? AND phase='preparing'"
                    " AND json_type(manifest,'$.replacement') IS NULL RETURNING *",
                    (now + LEASE_SECONDS, now + LEASE_SECONDS, image["id"], job["token"]),
                ).fetchone()
                if resumed is not None:
                    return resumed
    _discard_archive(conn, data_dir, fm_user_dir, job, now)
    return None


def _run_locked(
    conn: sqlite3.Connection,
    data_dir: Path,
    fm_user_dir: Path | None,
    image_id: int,
    clock: Callable[[], float],
    stopping: Callable[[], bool],
    *,
    allow_archive: bool,
) -> None:
    # Record exactly which row a failure belongs to, including failures of the commit itself.
    job = queue.entry(conn, image_id)
    now = int(clock())
    if job is None or job["scheduled_at"] > now:
        return
    if job["action"] == "archive_version" and job["phase"] != "sweeping" and not allow_archive:
        return
    try:
        claimed = None
        if job["action"] == "archive_version" and job["phase"] == "preparing":
            claimed = _recover_archive(conn, data_dir, fm_user_dir, job, now)
        if claimed is None:
            with transaction(conn):
                claimed = _claim(conn, image_id, now, allow_archive=allow_archive)
        if claimed is None:
            return
        job = claimed
        if job["phase"] == "preparing":
            manifest = _manifest(job)
            remaining = retention_paths.identify_paths(
                data_dir, manifest["paths"], fm_user_dir=fm_user_dir
            )
            archiving = job["action"] == "archive_version"
            if archiving:
                image = queue.image(conn, image_id)
                if queue.fingerprint(image, archive=True) != manifest["selection"]:
                    _discard_archive(conn, data_dir, fm_user_dir, job, int(clock()))
                    return
                target, part = retention_archive.locations(
                    data_dir, fm_user_dir, job, image, manifest
                )
                metadata = retention_archive.install(
                    conn, data_dir, job, image, manifest, remaining, target, part
                )
                if metadata is None:
                    _discard_archive(conn, data_dir, fm_user_dir, job, int(clock()))
                    return
            publish_lock = data_dir / PUBLISH_LOCK
            require_outside_fm(fm_user_dir, publish_lock)
            if publish_lock.is_symlink() or publish_lock.is_junction():
                raise ValueError("Unsafe publisher lock path")
            with (
                file_lock(publish_lock, blocking=False),
                manual_encode_lock(data_dir, fm_user_dir, blocking=False),
                masks.output_lock(data_dir, blocking=False) if archiving else nullcontext(),
            ):
                if archiving:
                    if not retention_archive.matches(target, metadata):
                        raise ValueError("Installed archive differs from the verified WebP")
                    remaining = retention_paths.identify_paths(
                        data_dir, manifest["paths"], fm_user_dir=fm_user_dir
                    )
                with transaction(conn):
                    committed = _commit(conn, job, remaining, int(clock()))
            if committed is None:
                if archiving:
                    _discard_archive(conn, data_dir, fm_user_dir, job, int(clock()))
                return
            job = committed
        _sweep(conn, data_dir, fm_user_dir, job, stopping)
    except UnreconstructableAppearance as exc:
        _discard_archive(
            conn,
            data_dir,
            fm_user_dir,
            job,
            int(clock()),
            parked_reason=f"{type(exc).__name__}: {exc}",
        )
    except _RETRYABLE as exc:
        if job["action"] == "archive_version" and job["phase"] == "preparing":
            _discard_archive(conn, data_dir, fm_user_dir, job, int(clock()), error=exc)
        else:
            with transaction(conn):
                queue.retry(conn, job, int(clock()), exc)


def run_due_batch(
    conn: sqlite3.Connection,
    data_dir: Path,
    *,
    fm_user_dir: Path | None = None,
    clock: Callable[[], float] = time.time,
    stopping: Callable[[], bool] = lambda: False,
) -> int:
    """Process at most 16 indexed jobs; an idle poll does not touch the filesystem."""
    if conn.in_transaction:
        raise RuntimeError("Portrait cleanup requires a connection outside a transaction")
    due = queue.due_images(conn, int(clock()), BATCH_SIZE)
    archive_attempted = False
    for image_id in due:
        if stopping():
            break
        try:
            require_outside_fm(fm_user_dir, data_dir / "locks")
            with retention_slot(data_dir, image_id):
                job = queue.entry(conn, image_id)
                if job is None:
                    continue
                archiving = job["action"] == "archive_version" and job["phase"] != "sweeping"
                if archiving and archive_attempted:
                    continue
                if archiving:
                    archive_attempted = True
                    root = private_root(data_dir)
                    lock = private_path(root, root / "locks" / "archive-prepare.lock")
                with file_lock(lock, blocking=False) if archiving else nullcontext():
                    _run_locked(
                        conn,
                        data_dir,
                        fm_user_dir,
                        image_id,
                        clock,
                        stopping,
                        allow_archive=archiving,
                    )
        except _RETRYABLE as exc:
            # A collision on the modulo slot must not starve later deadlines. Moving
            # the retry time never extends a predecessor's immutable manifest lease.
            with transaction(conn):
                job = queue.entry(conn, image_id)
                now = int(clock())
                if job is not None and job["scheduled_at"] <= now:
                    queue.retry(conn, job, now, exc)
        time.sleep(0)
    return len(due)
