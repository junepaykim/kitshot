"""Image history and atomic master/candidate writes; no GPU dependencies."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from kitshot.core.job_records import Career, Job
from kitshot.core.prompt import Prompt
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.core.wardrobe import PreviousOutfit
from kitshot.persistence.jobs import now
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import file_lock

if TYPE_CHECKING:
    from PIL.Image import Image


def master_dir(data_dir: Path, career_key: str, unique_id: int) -> Path:
    return data_dir / "masters" / career_key / str(unique_id)


def mark_pictures_changed(conn: sqlite3.Connection, career_id: int) -> None:
    """Record a change to existing pictures inside its write transaction."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS picture_revisions ("
        "career_id INTEGER PRIMARY KEY REFERENCES careers(id) ON DELETE CASCADE,"
        " revision INTEGER NOT NULL)"
    )
    conn.execute(
        "INSERT INTO picture_revisions VALUES (?, 1) ON CONFLICT(career_id)"
        " DO UPDATE SET revision = revision + 1",
        (career_id,),
    )


def picture_revision(conn: sqlite3.Connection, career_id: int) -> int:
    """A cheap live-page check, including databases created before manual picks."""
    if not conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'picture_revisions'"
    ).fetchone():
        return 0
    row = conn.execute(
        "SELECT revision FROM picture_revisions WHERE career_id = ?", (career_id,)
    ).fetchone()
    return row[0] if row else 0


def reference_problem(
    settings: Settings,
    current: Mapping[str, Any] | sqlite3.Row | None,
    *,
    gender: str,
    renderer_model: str | None = None,
    adapter: bool = True,
) -> str | None:
    """Why the current master cannot guide a redraw, or None if it can be used."""
    model = IMAGE_MODELS[settings.style.model]
    if not model.reference or not adapter:
        return f"{model.name} takes no reference picture"
    if current is None or not current["master_path"]:
        return "no current picture"
    if current["gender"] != gender:
        return f"the current picture is of a {current['gender']}"
    if current["model"] != (renderer_model or model.repo):
        return f"the current picture was drawn by {current['model']}"
    if not (settings.paths.data_dir / current["master_path"]).is_file():
        return f"picture file missing: {current['master_path']}"
    return None


class ImageStore:
    def __init__(self, conn: sqlite3.Connection, data_dir: Path, career: Career) -> None:
        self.conn = conn
        self.data_dir = data_dir
        self.career = career

    def next_version(self, unique_id: int) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM images WHERE career_id = ? AND unique_id = ?",
            (self.career.id, unique_id),
        ).fetchone()
        version = int(row[0])
        folder = master_dir(self.data_dir, self.career.key, unique_id)
        if any(folder.glob(f"v{version:03d}*")):
            # A rekeyed journalist's or press officer's masters stay in their original folder.
            # If this UID now owns that folder, allocate past the other person's versions.
            prefix = self.rel(folder) + "/"
            reserved = self.conn.execute(
                "SELECT MAX(version) FROM images WHERE career_id = ? AND unique_id != ?"
                " AND substr(master_path, 1, ?) = ?",
                (self.career.id, unique_id, len(prefix), prefix),
            ).fetchone()[0]
            version = max(version, (reserved or 0) + 1)
        return version

    def rel(self, path: Path) -> str:
        return path.relative_to(self.data_dir).as_posix()

    def current_reference(self, unique_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT id, version, master_path, model, gender, seed,"
            " CASE WHEN json_valid(render) THEN json_extract(render, '$.framing')"
            " END AS framing"
            " FROM images WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (self.career.id, unique_id),
        ).fetchone()

    def current_outfit(self, unique_id: int) -> PreviousOutfit | None:
        row = self.conn.execute(
            "SELECT version, CASE WHEN json_valid(render) THEN json_extract(render, '$.outfit') END,"
            " CASE WHEN json_valid(render) THEN json_extract(render, '$.outfit_tone') END"
            " FROM images WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (self.career.id, unique_id),
        ).fetchone()
        return PreviousOutfit(*row) if row else None

    def insert_image(
        self,
        job: Job,
        version: int,
        sheet_version: int,
        wording: str,
        prompt: Prompt,
        seed: int,
        master: Path,
        render: dict[str, Any],
        check_result: dict[str, Any],
        *,
        current: bool,
        model: str,
        gender: str,
        aspect: str = "3:4",
    ) -> int:
        """`gender` is who the picture shows: "woman" or "man"; `aspect` its
        shape, "3:4" or "1:1" (`picture.aspect` when it was drawn)."""
        cur = self.conn.execute(
            "INSERT INTO images (career_id, unique_id, version, reason, group_name, club_id,"
            " age_band, traits_version, model, prompt, negative_prompt, seed, master_path,"
            " published_path, check_result, is_current, created_at, render, gender, aspect, outfit_period, applied_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.career.id,
                job.unique_id,
                version,
                job.kind,
                job.group,
                job.target_club_id,
                wording,
                sheet_version,
                model,
                prompt.positive,
                prompt.negative,
                seed,
                self.rel(master),
                json.dumps(check_result),
                int(current),
                now(),
                json.dumps(render),
                gender,
                aspect,
                job.target_outfit,
                datetime.now(UTC).isoformat(timespec="microseconds") if current else None,
            ),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    @staticmethod
    def save_master(
        path: Path,
        image: Image,
        prompt: Prompt,
        seed: int,
        model: str,
        render_settings: dict[str, Any],
    ) -> None:
        meta = {
            "model": model,
            "prompt": prompt.positive,
            "negative": prompt.negative,
            "seed": seed,
            **render_settings,
        }
        save_png(path, image, meta, worker_file=True)


def worker_temp_path(path: Path) -> Path:
    """Same-directory staging reserved for workers, identifiable after a forced exit."""
    return path.with_name(f".kitshot-encode-{uuid4().hex}.part")


@contextmanager
def manual_encode_lock(data_dir: Path, fm_user_dir: Path | None) -> Iterator[Path]:
    """Exclude archive recovery and other picks. Acquire before a database transaction."""
    root = data_dir.resolve()
    marker = root / "manual-encodes.active"
    lock = root / "manual-encodes.lock"
    require_outside_fm(fm_user_dir, marker, lock)
    if marker.is_symlink() or lock.is_symlink():
        raise ValueError("Manual encode session files must be inside Kitshot data")
    with file_lock(lock):
        yield marker


@contextmanager
def mark_manual_encoding(marker: Path) -> Iterator[None]:
    """Mark a validated pick under the manual encode lock for recovery after interruption."""
    already_dirty = marker.exists()
    marker.touch()
    yield
    if not already_dirty:
        marker.unlink()


@contextmanager
def manual_encode_session(data_dir: Path, fm_user_dir: Path | None) -> Iterator[None]:
    """Protect a live manual encode from recovery."""
    with manual_encode_lock(data_dir, fm_user_dir) as marker, mark_manual_encoding(marker):
        yield


def begin_encode_session(data_dir: Path, fm_user_dir: Path | None) -> Path:
    """Under exclusive ownership, recover interrupted encodes and mark this session active."""
    marker = data_dir.resolve() / "worker-encodes.active"
    require_outside_fm(fm_user_dir, marker)
    with manual_encode_lock(data_dir, fm_user_dir) as manual:
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            if marker.is_symlink() or not marker.is_file():
                raise ValueError(f"Invalid worker encode session marker: {marker}") from None
            recover = True
        else:
            recover = manual.exists()
        if recover:
            cleanup_interrupted_encodes(data_dir, fm_user_dir)
            manual.unlink(missing_ok=True)
    return marker


def cleanup_interrupted_encodes(data_dir: Path, fm_user_dir: Path | None) -> None:
    """Cold start under exclusive ownership of worker and manual encodes."""
    for folder in ("masters", "masks"):
        root = data_dir.resolve() / folder
        if root.resolve() != root:
            raise ValueError(f"Worker images folder must be inside Kitshot data: {root}")
        for path in root.rglob(".*.part"):
            worker = re.fullmatch(r"\.kitshot-encode-[0-9a-f]{32}\.part", path.name)
            manual = folder == "masters" and re.fullmatch(
                r"\..+\.png\.[0-9a-f]{32}\.part", path.name
            )
            if (worker or manual) and path.resolve() == path and path.is_file():
                require_outside_fm(fm_user_dir, path)
                path.unlink(missing_ok=True)


@contextmanager
def atomic_image(path: Path, *, worker_file: bool = True) -> Iterator[Path]:
    """Install the completed encoding, preserving any earlier file and encoder error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = (
        worker_temp_path(path)
        if worker_file
        else path.with_name(f".{path.name}.{uuid4().hex}.part")
    )
    failure = None
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:
            if failure is None:
                raise
            failure.add_note(f"Removing incomplete image {tmp.name} also failed: {exc}")


def _save_rgb(path: Path, image: Image, format: str, *, worker_file: bool, **options: Any) -> None:
    with atomic_image(path, worker_file=worker_file) as tmp:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        rgb.save(tmp, format=format, **options)


def save_webp(path: Path, image: Image) -> None:
    _save_rgb(path, image, "WEBP", worker_file=True, quality=90)


def save_png(path: Path, image: Image, meta: dict[str, Any], *, worker_file: bool = False) -> None:
    """A master picture as RGB PNG with Kitshot's metadata, written atomically."""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("facegen", json.dumps(meta))
    _save_rgb(path, image, "PNG", worker_file=worker_file, pnginfo=info)
