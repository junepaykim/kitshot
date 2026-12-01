"""Publish portraits only inside <FM27 user dir>/graphics/kitshot/<career key>/.

Each pack has <unique_id>.png portraits and config.xml mappings for numeric and r- IDs.
Portrait height is the group's published size; non-3:4 masters are cropped centrally.
FM27 loads changes on Reload Skin or restart.

Never draw and existing native or external pictures suppress Kitshot's pack copy and both
aliases while retaining its master. Publication checks the person, pin and photo index each
time, including after they leave a club or disappear from the latest roster.

Newgen IDs repeat across careers, so only the career with the newest save maps pictures.
Other packs keep their PNGs with empty mappings. `publish_pack` and `publish_active` hold
`publish_lock` to serialize worker/sync writes. Under it they write the pictures that are due
first (`stage_pictures`, each chunk recorded in a short transaction), then bring the pack in
line in one transaction that holds SQLite's write lock only for checks and mappings. Every path
is checked before writing or deleting; atomic replacement and skipping unchanged files make
publishing idempotent.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.persistence import publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.pipeline.pack_encoding import _CHUNK, published_bytes, published_pictures
from kitshot.pipeline.pack_files import (
    CUSTOM_PACK,
    PACKS,
    PUBLISH_LOCK,
    PublishError,
    _guard,
    _is_link,
    _published_png,
    _write_atomic,
    config_xml,
    deactivate_packs,
    pack_dir,
    packs_root,
    remove_packs,
    write_config,
)
from kitshot.pipeline.pack_plan import (
    PublishReport,
    _current_pictures,
    _encoded,
    _Outstanding,
    _plan,
    _withdraw,
    _withheld_reason,
    publication_needs_reconciliation,
)
from kitshot.platform.locking import file_lock

if TYPE_CHECKING:
    from kitshot.core.settings_values import Settings

__all__ = [
    "CUSTOM_PACK",
    "PACKS",
    "RELOAD_HINT",
    "FolderNotSetError",
    "PublishError",
    "PublishReport",
    "config_xml",
    "deactivate_packs",
    "pack_dir",
    "packs_root",
    "publication_needs_reconciliation",
    "publish_active",
    "publish_career",
    "publish_lock",
    "publish_pack",
    "published_bytes",
    "published_pictures",
    "remove_packs",
    "stage_pictures",
    "unpublish",
    "write_config",
]

RELOAD_HINT = "In FM27: Settings -> Reload Skin (스킨 다시 불러오기) to load the pictures."


class FolderNotSetError(PublishError):
    """FM27's user folder is neither set nor found: there is nowhere to publish to."""

    def __init__(self) -> None:
        from kitshot.persistence.settings import folder_not_set_message

        super().__init__(folder_not_set_message())


def _repair_officer_pack(
    conn: sqlite3.Connection, career_id: int, folder: Path, fm_user_dir: Path
) -> None:
    """Finish the press officer ID correction before staging pictures at the new paths."""
    pending = "SELECT 1 FROM press_officer_pack_repairs WHERE career_id = ?"
    if conn.execute(pending, (career_id,)).fetchone() is None:
        return
    if _is_link(folder):
        raise PublishError(f"refusing to move press officer portraits in a linked pack: {folder}")
    with nullcontext() if conn.in_transaction else transaction(conn):
        repairs = conn.execute(
            "SELECT r.old_uid, r.new_uid, i.id, i.unique_id, i.is_current, i.published_path"
            " FROM press_officer_pack_repairs r JOIN images i ON i.id = r.image_id"
            " AND i.career_id = r.career_id WHERE r.career_id = ? ORDER BY r.old_uid DESC",
            (career_id,),
        ).fetchall()
        for row in repairs:
            old = folder / f"{row['old_uid']}.png"
            if row["published_path"] != str(old):
                continue
            _guard(old, fm_user_dir)
            claims = conn.execute(
                "SELECT i.published_path, r.image_id AS moving_here FROM images i"
                " LEFT JOIN press_officer_pack_repairs r ON r.image_id = i.id"
                " AND r.career_id = i.career_id AND r.new_uid = i.unique_id"
                " WHERE i.career_id = ? AND i.is_current = 1 AND i.id != ?"
                " AND (i.unique_id = ? OR i.published_path = ?)",
                (career_id, row["id"], row["old_uid"], str(old)),
            ).fetchall()
            # With adjacent officers the lower one is moving into this slot. The higher
            # officer moves out first, but after a rollback the slot may already hold its
            # new owner's picture. Leave it there when the higher one's destination exists.
            can_move = all(c["moving_here"] and c["published_path"] != str(old) for c in claims)
            published = None
            if row["is_current"] and row["unique_id"] == row["new_uid"]:
                dest = folder / f"{row['new_uid']}.png"
                _guard(dest, fm_user_dir)
                # A user may already have renamed the PNG, or an interrupted publish may
                # have moved it before its database transaction committed.
                other = conn.execute(
                    "SELECT 1 FROM images WHERE career_id = ? AND is_current = 1"
                    " AND id != ? AND published_path = ?",
                    (career_id, row["id"], str(dest)),
                ).fetchone()
                if other is None and not _is_link(dest):
                    if _published_png(dest):
                        published = str(dest)
                    elif can_move and _published_png(old):
                        old.replace(dest)
                        published = str(dest)
            if not claims and not _is_link(old) and old.is_file():
                old.unlink()
            conn.execute(
                "UPDATE images SET published_path = ? WHERE id = ?", (published, row["id"])
            )
        conn.execute("DELETE FROM press_officer_pack_repairs WHERE career_id = ?", (career_id,))
        mark_pictures_changed(conn, career_id)


def stage_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    background: str = "studio",
) -> frozenset[int]:
    """Write the career's pictures that are not in place yet, outside any long transaction;
    returns the IDs of the images written and recorded.

    The caller holds `publish_lock` and no transaction. Encoding takes up to 0.4 s a picture
    without the Rust encoder, and a whole pack can be due at once (1490 pictures after the
    Phase 17o move): inside the publish transaction that held SQLite's write lock for ten
    minutes, and syncs waiting behind it failed after their busy timeout (2026-11-25). Each
    chunk is recorded in a short transaction of its own, and only while its row still asks for
    the picture that was written: one picked or restored meanwhile stays due, and
    `publish_career` puts it in place. Files written but not recorded (an error in the chunk)
    are written again by the next publish.
    """
    assert not conn.in_transaction, "staging records each chunk in a transaction of its own"
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    plan = _plan(
        conn, career_id, folder, fm_user_dir, sizes, data_dir, ignore_at_my_club, background
    )
    if not plan.outstanding:
        return frozenset()
    folder.mkdir(parents=True, exist_ok=True)
    recorded: set[int] = set()
    chunk: list[_Outstanding] = []

    def record() -> None:
        with transaction(conn):
            now = {
                item.image_id
                for item in chunk
                if conn.execute(
                    "UPDATE images SET published_path = ?, published_background = ? WHERE id = ? AND is_current = 1"
                    " AND master_path IS ? AND group_name IS ? AND aspect IS ?",
                    (
                        str(item.dest),
                        item.background,
                        item.image_id,
                        item.master_path,
                        item.group,
                        item.aspect,
                    ),
                ).rowcount
            }
            if now:
                mark_pictures_changed(conn, career_id)
        recorded.update(now)
        chunk.clear()

    for item, data in _encoded(plan.outstanding):
        _write_atomic(item.dest, data)
        chunk.append(item)
        if len(chunk) == _CHUNK:
            record()
    if chunk:
        record()
    return frozenset(recorded)


_CUSTOM_NAME = re.compile(r"[0-9]+-[a-f0-9]{64}")


def _prepare_custom(
    conn: sqlite3.Connection, career_id: int, fm_user_dir: Path
) -> tuple[dict[int, str], set[str]]:
    """Stage missing custom PNGs without a long write transaction when restoring a pack."""
    folder = packs_root(fm_user_dir) / CUSTOM_PACK
    names = {
        uid: f"{uid}-{digest}"
        for uid, digest in conn.execute(
            "SELECT unique_id, digest FROM custom_portraits WHERE career_id = ?", (career_id,)
        )
    }
    if not names and not folder.exists():
        return {}, set()
    _guard(folder, fm_user_dir)
    if _is_link(folder):
        raise PublishError(f"refusing to write to a linked custom pack: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for uid, name in names.items():
        if not _CUSTOM_NAME.fullmatch(name):
            raise PublishError(f"invalid digest for custom portrait {uid}")
        dest = folder / f"{name}.png"
        if _is_link(dest):
            raise PublishError(f"refusing a linked custom picture: {dest}")
        if not dest.is_file():
            _guard(dest, fm_user_dir)
            # The row can change while staging, before SQLite's write lock is taken.
            row = conn.execute(
                "SELECT png FROM custom_portraits WHERE career_id=? AND unique_id=? AND digest=?",
                (career_id, uid, name.partition("-")[2]),
            ).fetchone()
            if row is not None:
                _write_atomic(dest, row[0])
                written.add(name)
    return names, written


def _publish_custom(
    conn: sqlite3.Connection, career_id: int, fm_user_dir: Path, staged: Collection[str]
) -> tuple[int, int, bool, int]:
    """Switch both aliases together, then remove old content-versioned PNGs."""
    names, written = _prepare_custom(conn, career_id, fm_user_dir)
    folder = packs_root(fm_user_dir) / CUSTOM_PACK
    if not names and not folder.exists():
        return 0, 0, False, 0
    changed = write_config(folder, names, fm_user_dir, custom_names=names)
    current = set(names.values())
    removed = 0
    for path in folder.glob("*.png"):
        if _CUSTOM_NAME.fullmatch(path.stem) and path.stem not in current:
            _guard(path, fm_user_dir)
            path.unlink()
            removed += 1
    conn.execute(
        "UPDATE custom_portraits SET published=1 WHERE career_id=? AND published=0", (career_id,)
    )
    return len(written | current.intersection(staged)), len(names), changed, removed


def publish_career(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    background: str = "studio",
    active: bool = True,
    staged: Collection[int] = (),
    staged_custom: Collection[str] = (),
) -> PublishReport:
    """Bring the career's pack in line with its current pictures.

    `sizes` maps group to published size (the picture's height) in pixels. A picture already
    published to its place is left alone; config.xml is rewritten only if the mapping changes.
    A pack that is not `active` gets its pictures but a config.xml that maps nothing.
    `staged` are images `stage_pictures` wrote for this publish: in place now, counted as
    written.
    """
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    plan = _plan(
        conn, career_id, folder, fm_user_dir, sizes, data_dir, ignore_at_my_club, background
    )
    if plan.outstanding:
        folder.mkdir(parents=True, exist_ok=True)
    for item, data in _encoded(plan.outstanding):
        _write_atomic(item.dest, data)
        conn.execute(
            "UPDATE images SET published_path = ?, published_background = ? WHERE id = ?",
            (str(item.dest), item.background, item.image_id),
        )
    withdrawn = _withdraw(conn, plan.kept, folder, fm_user_dir)
    if plan.outstanding or withdrawn:
        mark_pictures_changed(conn, career_id)
    restaged = len(set(plan.in_place).intersection(staged))
    shown = plan.mapped if active else ()
    config_changed = (
        write_config(folder, shown, fm_user_dir) if plan.mapped or folder.exists() else False
    )
    custom_written, custom_count, custom_changed, custom_removed = (
        _publish_custom(conn, career_id, fm_user_dir, staged_custom) if active else (0, 0, False, 0)
    )
    return PublishReport(
        folder,
        len(plan.outstanding) + restaged + custom_written,
        len(plan.in_place) - restaged + custom_count - custom_written,
        plan.missing,
        config_changed or custom_changed,
        len(shown) + custom_count,
        active,
        facepack_kept=plan.facepack_kept,
        withdrawn=withdrawn + custom_removed,
    )


@contextmanager
def publish_lock(data_dir: Path) -> Iterator[None]:
    """One writer of FM27's packs at a time, across threads and processes.

    Take it before any database transaction that publishing runs in, never inside one.
    """
    with file_lock(data_dir / PUBLISH_LOCK):
        yield


def _fm_user_dir(settings: Settings) -> Path:
    fm_user_dir = settings.paths.fm_user_dir
    if fm_user_dir is None:
        raise FolderNotSetError()
    return fm_user_dir


@dataclass(frozen=True, slots=True)
class _Staged:
    images: frozenset[int] = frozenset()
    custom: frozenset[str] = frozenset()
    worker_generation: int | None = None


def _stage(
    conn: sqlite3.Connection, settings: Settings, career_id: int, career_key: str
) -> _Staged:
    """Stage both kinds of pictures for this career before the publish transaction."""
    generation = publication.worker_generation(conn, career_id)
    images = stage_pictures(
        conn,
        career_id,
        career_key,
        _fm_user_dir(settings),
        settings.groups.published_sizes(),
        data_dir=settings.paths.data_dir,
        background=settings.picture.background,
        ignore_at_my_club=settings.facepacks.ignore_at_my_club,
    )
    custom = set()
    if active_career_id(conn) == career_id:
        _, custom = _prepare_custom(conn, career_id, _fm_user_dir(settings))
    return _Staged(images, frozenset(custom), generation)


def _publish_locked(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    active: bool,
    staged: _Staged,
) -> PublishReport:
    """The pack brought in line inside the publish transaction: pictures staged before it are
    already in place, so it reads, checks and writes mappings, and writes only pictures that
    became due since."""
    fm_user_dir = _fm_user_dir(settings)
    report = publish_career(
        conn,
        career_id,
        career_key,
        fm_user_dir,
        settings.groups.published_sizes(),
        data_dir=settings.paths.data_dir,
        background=settings.picture.background,
        ignore_at_my_club=settings.facepacks.ignore_at_my_club,
        active=active,
        staged=staged.images,
        staged_custom=staged.custom,
    )
    if active:
        report = replace(report, deactivated=deactivate_packs(fm_user_dir, career_key))
    if staged.worker_generation is not None:
        publication.clear_worker_due(conn, career_id, staged.worker_generation)
    return report


def publish_pack(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport:
    """Publish one career's pictures. If it is active, unmap every other career's pack.

    The pictures are written first, outside the transaction (`stage_pictures`); the
    transaction then holds SQLite's write lock only to check them and write the mappings."""
    with publish_lock(settings.paths.data_dir):
        if read_settings is not None:
            settings = read_settings()
        staged = _stage(conn, settings, career_id, career_key)
        with transaction(conn):
            if read_settings is not None:
                settings = read_settings()
            active = active_career_id(conn) == career_id
            return _publish_locked(
                conn, settings, career_id, career_key, active=active, staged=staged
            )


def publish_active(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport | None:
    """Show FM27 the active career's pack and no other; None if there is no career yet.

    Run after every sync: a save from another career switches the pack. Its pictures are
    written first, outside the transaction, as in `publish_pack`.
    """

    def active_career() -> sqlite3.Row | None:
        return conn.execute(
            "SELECT id, key FROM careers WHERE id = ?", (active_career_id(conn),)
        ).fetchone()

    with publish_lock(settings.paths.data_dir):
        before = active_career()
        staged = _Staged()
        if before is not None:
            current = read_settings() if read_settings is not None else settings
            staged = _stage(conn, current, before["id"], before["key"])
        with transaction(conn):
            row = active_career()
            if row is None:
                return None
            # Settings edits and career changes cannot race the writer while it applies and
            # acknowledges the committed sync. An ordinary worker publishing an older job
            # does not acknowledge this marker with its own snapshot of the settings. A
            # career that became active while pictures were staged has its own written here.
            if read_settings is not None:
                settings = read_settings()
            if before is None or row["id"] != before["id"]:
                staged = _Staged(worker_generation=publication.worker_generation(conn, row["id"]))
            report = _publish_locked(
                conn, settings, row["id"], row["key"], active=True, staged=staged
            )
            publication.finish(conn)
        return report


def unpublish(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    unique_id: int,
    fm_user_dir: Path | None,
    *,
    active: bool = True,
    ignore_at_my_club: bool = False,
    data_dir: Path | None = None,
) -> bool:
    """Remove a player's published picture and mapping; FM27 then shows its own photo again.

    The picture stops being current; the master and the database history are kept. The
    planner would queue an eligible player again, so the UI's "remove picture"
    pairs this with a "never" pin. A pack that is not `active` keeps mapping nothing.
    Returns whether anything was removed. Callers hold `publish_lock`. Raises
    FolderNotSetError without FM27's folder, before anything changes.
    """
    if fm_user_dir is None:
        raise FolderNotSetError()
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    dest = folder / f"{unique_id}.png"
    _guard(dest, fm_user_dir)
    existed = dest.is_file()
    dest.unlink(missing_ok=True)
    conn.execute(
        "UPDATE images SET published_path = NULL, is_current = 0"
        " WHERE career_id = ? AND unique_id = ?",
        (career_id, unique_id),
    )
    ids = [
        r["unique_id"]
        for r in _current_pictures(conn, career_id, published_only=True)
        if not _withheld_reason(r, ignore_at_my_club, data_dir)
    ]
    changed = write_config(folder, ids if active else (), fm_user_dir) if folder.exists() else False
    return existed or changed
