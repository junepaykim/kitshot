"""Durable requests for masks of immutable, QC-passed master files."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from typing import Literal

from kitshot.core.settings_values import CUTOUT_MODEL
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_checks import PASSED_SQL
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.persistence.jobs import JobGone, claim_transaction
from kitshot.persistence.publication import mark_pending, mark_worker_due
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.retention_locks import is_redirect, private_root

MODEL = CUTOUT_MODEL
type Publisher = Literal["worker", "sync"]

_output_mutex = Lock()


@contextmanager
def output_lock(data_dir: Path, *, blocking: bool = True) -> Iterator[None]:
    """Fence physical matte installation through its DB commit, and final release."""
    path = private_root(data_dir) / "mask-output.lock"
    if not _output_mutex.acquire(blocking=blocking):
        raise LockBusy(str(path))
    try:
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode) or is_redirect(info):
                raise ValueError(f"Invalid mask output lock: {path}")
        with file_lock(path, blocking=blocking):
            yield
    finally:
        _output_mutex.release()


def is_referenced(conn: sqlite3.Connection, mask_path: str) -> bool:
    """A mask row, a full selection, or a legacy appearance can still need this matte."""
    if conn.execute(
        "SELECT 1 FROM image_masks WHERE mask_path = ? LIMIT 1", (mask_path,)
    ).fetchone():
        return True
    normalized = "lower(replace(mask_path,char(92),'/'))"
    if conn.execute(
        f"SELECT 1 FROM image_masks WHERE mask_path IS NOT NULL AND mask_path!={normalized}"
        f" AND {normalized}=? LIMIT 1",
        (mask_path,),
    ).fetchone():
        return True
    for field in ("selected_appearance", "appearance"):
        recipe = f"CASE WHEN json_valid(render) THEN json_extract(render,'$.{field}.mask_path') END"
        # Both partial indexes require the IN predicate, even for a full-only lookup.
        if conn.execute(
            "SELECT 1 FROM images WHERE storage_state IN ('full','archived') AND "
            f"{recipe} IS NOT NULL AND lower(replace({recipe},char(92),'/'))=?"
            " AND (storage_state='full' OR ?) LIMIT 1",
            (mask_path, field == "appearance"),
        ).fetchone():
            return True
    return False


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_file(data_dir: Path, name: str, folder: str) -> Path:
    return _resolved_file(data_dir.resolve(), name, folder)


def _resolved_file(root: Path, name: str, folder: str) -> Path:
    requested = root / name
    path = requested.resolve()
    if os.name == "nt" and path.drive != root.drive:
        # If another writer creates the parent during resolve(), Windows can retain
        # its extended path prefix. Resolve afresh before checking containment.
        path = requested.resolve()
    if not path.is_relative_to(root / folder):
        raise ValueError(f"Invalid {folder} file: {name}")
    return path


def verified_mask(
    data_dir: Path,
    master_path: str,
    source_sha256: str | None,
    mask_path: str | None,
    source_size: int | None = None,
    source_mtime_ns: int | None = None,
) -> Path | None:
    """Use the immutable source's stat fast path; recheck its digest if it changed."""
    if not mask_path or not source_sha256:
        return None
    try:
        root = data_dir.resolve()
        master = _resolved_file(root, master_path, "masters")
        info = master.stat()
    except (ValueError, OSError):
        return None
    return _mask_for_source(
        root, master, info, source_sha256, mask_path, source_size, source_mtime_ns
    )


def _mask_for_source(
    root: Path,
    master: Path,
    info: os.stat_result,
    source_sha256: str | None,
    mask_path: str | None,
    source_size: int | None,
    source_mtime_ns: int | None,
) -> Path | None:
    if not mask_path or not source_sha256:
        return None
    try:
        mask = _resolved_file(root, mask_path, "masks")
        if not mask.is_file():
            return None
        same_file = (info.st_size, info.st_mtime_ns) == (source_size, source_mtime_ns)
        if not same_file and digest(master) != source_sha256:
            return None
        return mask
    except (ValueError, OSError):
        return None


def mask_path(conn: sqlite3.Connection, image_id: int, master_path: str, model: str) -> str | None:
    row = conn.execute(
        "SELECT mask_path FROM image_masks WHERE image_id=? AND master_path=?"
        " AND model=? AND status='done'",
        (image_id, master_path, model),
    ).fetchone()
    return row[0] if row else None


@dataclass(frozen=True, slots=True)
class MaskBatchStatus:
    eligible: int
    queued: int
    running: int
    done: int
    failed: int


_WITHOUT_CUSTOM = (
    "NOT EXISTS (SELECT 1 FROM custom_portraits cp"
    " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
)

_SOURCES = f"""
SELECT i.id, i.master_path, m.status, m.revision, m.mask_path, m.source_sha256,
       m.source_size, m.source_mtime_ns
FROM images i
LEFT JOIN image_masks m ON m.image_id=i.id AND m.master_path=i.master_path AND m.model=?
WHERE i.career_id=? AND i.is_current=1 AND i.master_path IS NOT NULL
      AND {_WITHOUT_CUSTOM}
      AND i.master_path NOT LIKE '%-rejected.png'
      AND {PASSED_SQL}
ORDER BY i.id
"""


def current_failures(conn: sqlite3.Connection) -> sqlite3.Cursor:
    """Failed masks whose AI master still supplies the person's portrait."""
    return conn.execute(
        "SELECT i.career_id, m.image_id, m.master_path, m.error"
        " FROM image_masks m JOIN images i ON i.id=m.image_id AND i.master_path=m.master_path"
        f" WHERE i.is_current=1 AND m.status='failed' AND {_WITHOUT_CUSTOM} ORDER BY m.image_id"
    )


type _Candidate = tuple[int, str, int | None]


def _scan_batch(
    conn: sqlite3.Connection,
    career_id: int,
    model: str,
    data_dir: Path,
    candidates: list[_Candidate] | None,
) -> MaskBatchStatus:
    if model != MODEL:
        raise ValueError(f"Unknown cutout model {model!r}")
    counts = {"eligible": 0, "queued": 0, "running": 0, "done": 0, "failed": 0}
    root = None
    for row in conn.execute(_SOURCES, (model, career_id)):
        state = row["status"]
        if state in ("queued", "running", "failed"):
            counts[state] += 1
        if state in ("queued", "running"):
            continue
        try:
            if root is None:
                root = data_dir.resolve()
            master = _resolved_file(root, row["master_path"], "masters")
            info = master.stat()
        except (ValueError, OSError):
            continue
        if state == "done" and _mask_for_source(
            root,
            master,
            info,
            row["source_sha256"],
            row["mask_path"],
            row["source_size"],
            row["source_mtime_ns"],
        ):
            counts["done"] += 1
        elif stat.S_ISREG(info.st_mode):
            counts["eligible"] += 1
            if candidates is not None:
                candidates.append((row["id"], row["master_path"], row["revision"]))
    return MaskBatchStatus(**counts)


def _batch(
    conn: sqlite3.Connection, career_id: int, model: str, data_dir: Path
) -> tuple[MaskBatchStatus, list[_Candidate]]:
    candidates: list[_Candidate] = []
    return _scan_batch(conn, career_id, model, data_dir, candidates), candidates


def batch_status(
    conn: sqlite3.Connection, career_id: int, model: str, data_dir: Path
) -> MaskBatchStatus:
    return _scan_batch(conn, career_id, model, data_dir, None)


def enqueue_batch(conn: sqlite3.Connection, career_id: int, model: str, data_dir: Path) -> int:
    _, candidates = _batch(conn, career_id, model, data_dir)
    with transaction(conn):
        if active_career_id(conn) != career_id:
            raise ValueError("The active career changed")
        count = 0
        for image_id, master, revision in candidates:
            count += conn.execute(
                "INSERT INTO image_masks (image_id,master_path,model,status)"
                " SELECT id,master_path,?,'queued' FROM images i WHERE id=? AND is_current=1"
                f" AND master_path=? AND career_id=? AND {_WITHOUT_CUSTOM}"
                " ON CONFLICT(image_id,master_path,model) DO UPDATE SET status='queued',error=NULL,"
                " revision=image_masks.revision+1 WHERE image_masks.revision=?"
                " AND image_masks.status IN ('done','failed')",
                (model, image_id, master, career_id, revision),
            ).rowcount
    return count


def enqueue_new(conn: sqlite3.Connection, image_id: int, master: str) -> None:
    """The caller commits the checked image and this request together."""
    conn.execute(
        "INSERT OR IGNORE INTO image_masks (image_id,master_path,model,status)"
        " VALUES (?,?,?,'queued')",
        (image_id, master, MODEL),
    )


def defer_for_custom(conn: sqlite3.Connection, career_id: int, uid: int) -> None:
    """Invalidate in-flight masks in the portrait registration transaction. Keep the requests
    queued so they can resume on release if their AI master is still current."""
    conn.execute(
        "UPDATE image_masks SET status='queued',revision=revision+1 WHERE status='running'"
        " AND image_id IN (SELECT id FROM images WHERE career_id=? AND unique_id=?)",
        (career_id, uid),
    )


@dataclass(frozen=True, slots=True)
class Task:
    image_id: int
    master: str
    model: str
    revision: int


_QUEUED = (
    " FROM image_masks m JOIN images i ON i.id=m.image_id WHERE m.status='queued'"
    f" AND i.career_id=? AND i.is_current=1 AND i.master_path=m.master_path AND {_WITHOUT_CUSTOM}"
)


def has_work(conn: sqlite3.Connection, career_id: int) -> bool:
    return conn.execute("SELECT 1" + _QUEUED + " LIMIT 1", (career_id,)).fetchone() is not None


def queued_count(conn: sqlite3.Connection, career_id: int) -> int:
    return conn.execute("SELECT COUNT(*)" + _QUEUED, (career_id,)).fetchone()[0]


def claim(
    conn: sqlite3.Connection,
    career_id: int,
    image_id: int | None = None,
    *,
    exclude_people: tuple[int, ...] = (),
    cancelled: Event | None = None,
) -> Task | None:
    with claim_transaction(conn, cancelled):
        if image_id is None and active_career_id(conn) != career_id:
            return None
        queued = _QUEUED
        params = [career_id]
        if image_id is not None:
            queued += " AND i.id=?"
            params.append(image_id)
        if exclude_people:
            placeholders = ",".join("?" for _ in exclude_people)
            queued += f" AND i.unique_id NOT IN ({placeholders})"
            params.extend(exclude_people)
        row = conn.execute(
            "SELECT m.image_id,m.master_path,m.model,m.revision"
            + queued
            + " ORDER BY m.image_id LIMIT 1",
            params,
        ).fetchone()
        if row is None:
            return None
        image_id, master, model, previous = row
        conn.execute(
            "UPDATE image_masks SET status='running',revision=revision+1"
            " WHERE image_id=? AND master_path=? AND model=?",
            (image_id, master, model),
        )
        if cancelled is not None and cancelled.is_set():
            raise JobGone("Mask claim interrupted before commit")
        return Task(image_id, master, model, previous + 1)


def is_running(conn: sqlite3.Connection, task: Task) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM image_masks WHERE image_id=? AND master_path=? AND model=?"
            " AND revision=? AND status='running'",
            (task.image_id, task.master, task.model, task.revision),
        ).fetchone()
        is not None
    )


def recover(conn: sqlite3.Connection) -> None:
    """Only the process holding the worker lock may recover interrupted tasks."""
    conn.execute(
        "UPDATE image_masks SET status='queued',revision=revision+1 WHERE status='running'"
    )


def release(conn: sqlite3.Connection, task: Task) -> None:
    conn.execute(
        "UPDATE image_masks SET status='queued',revision=revision+1"
        " WHERE image_id=? AND master_path=? AND model=? AND revision=? AND status='running'",
        (task.image_id, task.master, task.model, task.revision),
    )


def fail(conn: sqlite3.Connection, task: Task, error: str) -> None:
    conn.execute(
        "UPDATE image_masks SET status='failed',error=?,revision=revision+1"
        " WHERE image_id=? AND master_path=? AND model=? AND revision=? AND status='running'",
        (error[:500], task.image_id, task.master, task.model, task.revision),
    )


def finish(
    conn: sqlite3.Connection,
    career_id: int,
    task: Task,
    source_sha: str,
    stat: os.stat_result,
    mask: str,
    *,
    publish_cutout: bool | Callable[[], bool],
    publish: bool = True,
    publisher: Publisher = "sync",
) -> bool:
    with transaction(conn):
        key = (task.image_id, task.master, task.model, task.revision)
        still_current = conn.execute(
            "SELECT 1 FROM images WHERE id=? AND career_id=? AND is_current=1 AND master_path=?",
            (task.image_id, career_id, task.master),
        ).fetchone()
        if not still_current:
            conn.execute(
                "DELETE FROM image_masks WHERE image_id=? AND master_path=? AND model=?"
                " AND revision=? AND status='running'",
                key,
            )
            return False
        changed = conn.execute(
            "UPDATE image_masks SET status='done',revision=revision+1,source_sha256=?,"
            " source_size=?,source_mtime_ns=?,mask_path=?,error=NULL"
            " WHERE image_id=? AND master_path=? AND model=? AND revision=? AND status='running'",
            (source_sha, stat.st_size, stat.st_mtime_ns, mask, *key),
        ).rowcount
        if changed:
            mark_pictures_changed(conn, career_id)
            selected = publish_cutout() if callable(publish_cutout) else publish_cutout
            if selected:
                conn.execute("UPDATE images SET published_path=NULL WHERE id=?", (task.image_id,))
                if publish:
                    if publisher == "worker":
                        mark_worker_due(conn, career_id)
                    else:
                        mark_pending(conn)
        return bool(changed)
