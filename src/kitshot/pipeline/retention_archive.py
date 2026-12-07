"""Install and recover the one immutable WebP belonging to an archive claim."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import stat
from pathlib import Path

from kitshot.persistence import masks
from kitshot.persistence.db import transaction
from kitshot.pipeline import retention_paths
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.retention_locks import private_path, private_root


def locations(
    data_dir: Path, fm_user_dir: Path | None, job: sqlite3.Row, image: sqlite3.Row, manifest: dict
) -> tuple[Path, Path]:
    archive, temp = retention_paths.archive_names(
        image["key"], manifest["owner"], job["image_id"], job["token"]
    )
    if (manifest.get("archive_path"), manifest.get("temp_path")) != (archive, temp):
        raise ValueError("Archive journal paths do not match this claim")
    root = private_root(data_dir)
    target = private_path(root, root / archive)
    part = private_path(root, root / temp)
    require_outside_fm(fm_user_dir, target, part)
    return target, part


def matches(path: Path, metadata: dict) -> bool:
    """Only a previously fully decoded, fsynced stream can supply a recovery digest."""
    try:
        info = path.lstat()
        return (
            stat.S_ISREG(info.st_mode)
            and metadata.get("bytes") == info.st_size
            and masks.digest(path) == metadata.get("sha256")
        )
    except FileNotFoundError:
        return False


def install(
    conn: sqlite3.Connection,
    data_dir: Path,
    job: sqlite3.Row,
    image: sqlite3.Row,
    manifest: dict,
    remaining: list[dict],
    target: Path,
    part: Path,
) -> dict | None:
    """Persist the verified stream's identity before the rename so either side is recoverable."""
    if "verified" in manifest:
        metadata = manifest["verified"]
        installed = matches(target, metadata)
        if not installed and not matches(part, metadata):
            raise ValueError("Verified archive staging file changed")
    else:
        from PIL import Image

        from kitshot.pipeline.archive_appearance import selected_raster
        from kitshot.pipeline.archive_encoding import write_archive

        installed = False
        try:
            raster, background = selected_raster(data_dir, image)
            with raster:
                private_path(private_root(data_dir), target).parent.mkdir(
                    parents=True, exist_ok=True
                )
                metadata = write_archive(part, raster, image, data_dir, background=background)
        except (Image.DecompressionBombError, EOFError, SyntaxError) as exc:
            raise ValueError(f"Unable to decode archive input or output: {exc}") from exc
        metadata["background"] = background

        with transaction(conn):
            ready = conn.execute(
                "UPDATE portrait_cleanup SET manifest=json_set(manifest,'$.verified',json(?),"
                " '$.source_files',json(?)) WHERE image_id=? AND token=? AND phase='preparing'"
                " AND json_type(manifest,'$.replacement') IS NULL",
                (json.dumps(metadata), json.dumps(remaining), job["image_id"], job["token"]),
            ).rowcount
        if not ready:
            return None
    root = private_root(data_dir)
    private_path(root, part)
    private_path(root, target)
    if installed:
        part.unlink(missing_ok=True)
    else:
        os.replace(part, target)
    if os.name == "posix":
        # The first archive may have created every directory between the file and data_dir.
        for folder in target.parents:
            fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(fd)
            except OSError as exc:
                # Some mounted filesystems support syncing files but not directories.
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                    raise
            finally:
                os.close(fd)
            if folder == root:
                break
    return metadata
