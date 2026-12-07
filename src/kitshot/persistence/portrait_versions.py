"""Durable shared high-water marks for logical IDs and physical portrait folders."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import PurePosixPath

_MAX_OUTPUT_PROBES = 8


def _advance(conn: sqlite3.Connection, career_id: int, uids: set[int], version: int) -> None:
    conn.executemany(
        "INSERT INTO portrait_version_floor(career_id,folder_uid,last_version) VALUES(?,?,?)"
        " ON CONFLICT(career_id,folder_uid) DO UPDATE SET last_version=excluded.last_version"
        " WHERE last_version<excluded.last_version",
        ((career_id, uid, version) for uid in uids),
    )


def _folder_uid(path: str | None) -> int | None:
    if path:
        folder = PurePosixPath(path.replace("\\", "/")).parent.name
        if folder.isascii() and folder.isdecimal() and len(folder) <= 19:
            uid = int(folder)
            if uid <= 2**63 - 1:
                return uid
    return None


def seed_image_floor(
    conn: sqlite3.Connection,
    career_id: int,
    unique_id: int,
    version: int,
    master_path: str | None,
    published_path: str | None,
) -> None:
    """Remember old physical folder IDs, even when the stored logical ID was corrected."""
    namespaces = {unique_id}
    for path in (master_path, published_path):
        if (uid := _folder_uid(path)) is not None:
            namespaces.add(uid)
    _advance(conn, career_id, namespaces, version)


def _known_next_version(
    conn: sqlite3.Connection, career_id: int, unique_id: int, physical_uid: int
) -> int:
    return conn.execute(
        "SELECT 1+MAX(COALESCE((SELECT MAX(version) FROM images WHERE career_id=?"
        " AND unique_id=?),0), COALESCE((SELECT MAX(last_version) FROM portrait_version_floor"
        " WHERE career_id=? AND folder_uid IN (?,?)),0))",
        (career_id, unique_id, career_id, unique_id, physical_uid),
    ).fetchone()[0]


def peek_version(
    conn: sqlite3.Connection, career_id: int, unique_id: int, *, folder_uid: int | None = None
) -> int:
    """Read the indexed floor without reserving. During backfill a preview is provisional."""
    physical_uid = unique_id if folder_uid is None else folder_uid
    return _known_next_version(conn, career_id, unique_id, physical_uid)


def reserve_version(
    conn: sqlite3.Connection,
    career_id: int,
    unique_id: int,
    *,
    folder_uid: int | None = None,
    output_occupied: Callable[[int], bool] | None = None,
) -> int | None:
    """Reserve for a fresh claim. None commits a bounded advance past legacy orphan files."""
    if not conn.in_transaction:
        raise RuntimeError("Portrait reservation requires the claim transaction")
    physical_uid = unique_id if folder_uid is None else folder_uid
    version = _known_next_version(conn, career_id, unique_id, physical_uid)
    # Before the version pass reaches the career's last legacy image, an unrelated
    # logical UID could still own files in this folder. The captured career-wide
    # ceiling proves when our next version is already above every such image.
    pending = conn.execute(
        "SELECT json_extract(upper_bounds,?) FROM portrait_retention_backfill"
        " WHERE singleton=1 AND pass IN ('owners','versions') AND json_extract(upper_bounds,?)>"
        " CASE WHEN pass='versions' THEN COALESCE(json_extract(cursor_key,'$.after'),0) ELSE 0 END",
        (f'$.career_images."{career_id}"[1]', f'$.career_images."{career_id}"[0]'),
    ).fetchone()
    if pending and (output_occupied is None or version <= pending[0]):
        raise sqlite3.OperationalError("Portrait folder is awaiting version-floor migration")
    for _ in range(_MAX_OUTPUT_PROBES):
        if output_occupied is None or not output_occupied(version):
            break
        if pending:
            raise sqlite3.OperationalError("Portrait folder is awaiting version-floor migration")
        # An interrupted pre-reservation writer can have installed files without any
        # database evidence. Leave its exact output alone and advance the durable floor.
        version += 1
    else:
        _advance(conn, career_id, {unique_id, physical_uid}, version - 1)
        return None
    _advance(conn, career_id, {unique_id, physical_uid}, version)
    return version


def move_logical_floor(
    conn: sqlite3.Connection, career_id: int, old_uid: int, new_uid: int
) -> None:
    """Move a logical namespace without releasing old numbers in either physical folder."""
    # The migration will still seed every stored physical path. At this point only
    # the logical history and any previous reservations move with the person.
    floor = _known_next_version(conn, career_id, old_uid, old_uid) - 1
    if floor:
        _advance(conn, career_id, {old_uid, new_uid}, floor)
    # The same number in a new destination could belong to another image. Invalidate
    # any in-progress encoding and reserve again when the corrected job is claimed.
    conn.execute(
        "UPDATE jobs SET status='queued', reserved_portrait_version=NULL, revision=revision+1"
        " WHERE career_id=? AND unique_id=? AND status IN ('queued','running')"
        " AND (status='running' OR reserved_portrait_version IS NOT NULL)",
        (career_id, old_uid),
    )
