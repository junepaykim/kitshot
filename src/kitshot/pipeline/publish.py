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
first (`stage_pictures`, each chunk recorded in a short transaction), then write the mappings
outside SQLite. A short transaction validates the snapshot before acknowledging publication.
Every path is checked before writing or deleting. Atomic replacement and skipping unchanged
files make publishing idempotent.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.persistence import portrait_locks, publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.persistence.media_repairs import MEDIA_ID_REPAIRS
from kitshot.persistence.portrait_mutation import portrait_mutation
from kitshot.pipeline.archive_appearance import publication_render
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
    _folder_entries,
    _Outstanding,
    _Plan,
    _plan,
    _unlink_slot,
    _withdraw,
    _withheld_reason,
    publication_needs_reconciliation,
    withheld_reason,
)
from kitshot.platform.locking import file_lock

if TYPE_CHECKING:
    from kitshot.core.settings_values import Settings

__all__ = [
    "CUSTOM_PACK",
    "PACKS",
    "RELOAD_HINT",
    "FolderNotSetError",
    "PublishConflictError",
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
    "publish_pack_locked",
    "published_bytes",
    "published_pictures",
    "remove_packs",
    "stage_pictures",
    "unpublish",
    "withheld_reason",
    "write_config",
]

RELOAD_HINT = "In FM27: Settings -> Reload Skin (스킨 다시 불러오기) to load the pictures."


class PublishConflictError(PublishError):
    """Concurrent pack edits exhausted the optimistic retries, leaving publication due."""


class FolderNotSetError(PublishError):
    """FM27's user folder is neither set nor found: there is nowhere to publish to."""

    def __init__(self) -> None:
        from kitshot.persistence.settings import folder_not_set_message

        super().__init__(folder_not_set_message())


_MAX_ATTEMPTS = 8

# Both migrations can leave adjacent IDs to move in the same pack. Keep the table
# identity so each successful move acknowledges only its own migration row.
_PENDING_MEDIA = " UNION ALL ".join(
    f"SELECT '{repair.table}' AS repair_table, career_id, old_uid, new_uid, image_id"
    f" FROM {repair.table}"
    for repair in MEDIA_ID_REPAIRS
)


def _version(conn: sqlite3.Connection) -> tuple[int, int]:
    """Detect other connections' commits and changes made on this connection."""
    return conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes


@dataclass(frozen=True, slots=True)
class _MediaRepair:
    row: sqlite3.Row
    claims: tuple[sqlite3.Row, ...]


def _next_media_repair(
    conn: sqlite3.Connection, career_id: int, folder: Path
) -> _MediaRepair | None:
    row = conn.execute(
        "SELECT r.repair_table, r.old_uid, r.new_uid, r.image_id, i.id, i.unique_id,"
        f" i.is_current, i.published_path FROM ({_PENDING_MEDIA}) r"
        " LEFT JOIN images i ON i.id = r.image_id AND i.career_id = r.career_id"
        " WHERE r.career_id = ? ORDER BY r.old_uid DESC, r.repair_table LIMIT 1",
        (career_id,),
    ).fetchone()
    if row is None:
        return None
    claims = conn.execute(
        "SELECT i.id, i.unique_id, i.published_path, r.image_id AS moving_here FROM images i"
        f" LEFT JOIN ({_PENDING_MEDIA}) r ON r.image_id = i.id"
        " AND r.career_id = i.career_id AND r.new_uid = i.unique_id"
        " WHERE i.career_id = ? AND i.is_current = 1 AND i.id != ?"
        " AND (i.unique_id = ? OR i.published_path IN (?, ?, ?)) ORDER BY i.id",
        (
            career_id,
            row["image_id"],
            row["old_uid"],
            str(folder / f"{row['old_uid']}.png"),
            str(folder / f"r-{row['old_uid']}.png"),
            str(folder / f"{row['new_uid']}.png"),
        ),
    )
    return _MediaRepair(row, tuple(claims))


def _move_media_png(
    repair: _MediaRepair, folder: Path, fm_user_dir: Path
) -> tuple[bool, str | None]:
    """Move a recorded source or withdraw its orphaned slot. Return any changed DB path."""
    row = repair.row
    old_paths = (folder / f"{row['old_uid']}.png", folder / f"r-{row['old_uid']}.png")
    slots = tuple(map(str, old_paths))
    source = next((p for p in old_paths if str(p) == row["published_path"]), None)
    if source is None and row["published_path"] is not None:
        return False, None  # The publication record names a different location.
    claims = [
        c for c in repair.claims if c["unique_id"] == row["old_uid"] or c["published_path"] in slots
    ]
    # With adjacent IDs the lower one is moving into this slot. The higher
    # ID moves out first, but after a rollback the slot may already hold its
    # new owner's picture. Leave it there when the higher one's destination exists.
    can_move = all(c["moving_here"] and c["published_path"] not in slots for c in claims)
    published = None
    if source is not None and row["is_current"] and row["unique_id"] == row["new_uid"]:
        _guard(source, fm_user_dir)
        dest = folder / f"{row['new_uid']}.png"
        _guard(dest, fm_user_dir)
        # A user may already have renamed the PNG, or an interrupted publish may
        # have moved it before its database transaction committed.
        if not any(c["published_path"] == str(dest) for c in repair.claims) and not _is_link(dest):
            if _published_png(dest):
                published = str(dest)
            elif can_move and _published_png(source):
                _guard(source, fm_user_dir)
                _guard(dest, fm_user_dir)
                source.replace(dest)
                published = str(dest)
    if not claims:
        for path in old_paths:
            _guard(path, fm_user_dir)
            if not _is_link(path) and path.is_file():
                _guard(path, fm_user_dir)
                path.unlink()
    return source is not None, published


def _repair_media_pack(
    conn: sqlite3.Connection, career_id: int, folder: Path, fm_user_dir: Path
) -> None:
    """Finish interrupted media ID moves in descending order before ordinary staging."""
    assert not conn.in_transaction, "media PNG moves must run outside a database transaction"
    revisions = 0
    while True:
        before = _version(conn)
        repair = _next_media_repair(conn, career_id, folder)
        if repair is None:
            return
        row = repair.row
        if _is_link(folder):
            raise PublishError(f"refusing to move media portraits in a linked pack: {folder}")
        move, published = _move_media_png(repair, folder, fm_user_dir)
        with transaction(conn):
            if _version(conn) != before and _next_media_repair(conn, career_id, folder) != repair:
                revisions += 1
                if revisions == _MAX_ATTEMPTS:
                    raise PublishConflictError("Media records changed repeatedly during repair")
                continue
            if move:
                conn.execute(
                    "UPDATE images SET published_path = ? WHERE id = ?", (published, row["id"])
                )
            conn.execute(
                f"DELETE FROM {row['repair_table']} WHERE career_id=? AND old_uid=?",
                (career_id, row["old_uid"]),
            )
            mark_pictures_changed(conn, career_id)


@dataclass(frozen=True, slots=True)
class _PackSettings:
    fm_user_dir: Path
    sizes: dict[str, int]
    data_dir: Path
    ignore_at_my_club: bool
    background: str
    install_dir: Path | None = None
    """FM27's install folder: its kits colour 건조폼 cards."""
    ignore_everywhere: bool = False
    """`facepacks.ignore_everywhere` (BUG-020): no photo withholds a picture at any club."""

    @classmethod
    def from_settings(cls, settings: Settings) -> _PackSettings:
        fm_user_dir = settings.paths.fm_user_dir
        if fm_user_dir is None:
            raise FolderNotSetError()
        return cls(
            fm_user_dir,
            settings.groups.published_sizes(),
            settings.paths.data_dir,
            settings.facepacks.ignore_at_my_club,
            settings.picture.background,
            settings.paths.fm_install_dir,
            settings.facepacks.ignore_everywhere,
        )


@dataclass(frozen=True, slots=True)
class _PackMetadata:
    active_id: int | None
    career: sqlite3.Row | None
    settings: tuple[sqlite3.Row, ...]
    custom: tuple[sqlite3.Row, ...]
    photo_scan: sqlite3.Row | None
    repairs: tuple[sqlite3.Row, ...]
    generation: int | None
    pending: bool | None


def _settings_rows(conn: sqlite3.Connection) -> tuple[sqlite3.Row, ...]:
    return tuple(conn.execute("SELECT key, value FROM settings ORDER BY key"))


def _removal_settings(
    conn: sqlite3.Connection, read_settings: Callable[[], Settings]
) -> tuple[tuple[sqlite3.Row, ...], Settings]:
    """Read the saved overrides and resolved settings from the same WAL snapshot."""
    conn.execute("BEGIN")
    with conn:
        return _settings_rows(conn), read_settings()


def _pack_metadata(
    conn: sqlite3.Connection, career_id: int, *, check_pending: bool = False
) -> _PackMetadata:
    return _PackMetadata(
        active_career_id(conn),
        conn.execute("SELECT id, key FROM careers WHERE id=?", (career_id,)).fetchone(),
        _settings_rows(conn),
        tuple(
            conn.execute(
                "SELECT unique_id, digest FROM custom_portraits"
                " WHERE career_id=? ORDER BY unique_id",
                (career_id,),
            )
        ),
        conn.execute("SELECT scanned_at, changed_at FROM photo_scan").fetchone(),
        tuple(
            conn.execute(
                f"SELECT repair_table, old_uid, new_uid, image_id FROM ({_PENDING_MEDIA})"
                " WHERE career_id=? ORDER BY old_uid, repair_table",
                (career_id,),
            )
        ),
        publication.worker_generation(conn, career_id),
        publication.pending(conn) if check_pending else None,
    )


@dataclass(frozen=True, slots=True)
class _Staged:
    folder: Path
    plan: _Plan
    before: tuple[int, int]
    own_changes: int
    recorded_render: dict[int, str]
    metadata: _PackMetadata

    @property
    def images(self) -> frozenset[int]:
        return frozenset(self.recorded_render)

    @property
    def version(self) -> tuple[int, int]:
        return self.before[0], self.before[1] + self.own_changes

    @property
    def all_matched(self) -> bool:
        return len(self.images) == len(self.plan.outstanding)

    def matches(self, conn: sqlite3.Connection, career_id: int) -> bool:
        """Compare only pack inputs after an intervening SQLite write."""
        if (
            _pack_metadata(conn, career_id, check_pending=self.metadata.pending is not None)
            != self.metadata
        ):
            return False
        recorded = {
            i.image_id: i for i in self.plan.outstanding if i.image_id in self.recorded_render
        }
        originals = iter(self.plan.pictures)
        for current in _current_pictures(conn, career_id):
            original = next(originals, None)
            if original is None:
                return False
            if item := recorded.get(original["id"]):
                expected = dict(original)
                expected.update(
                    published_path=str(item.dest),
                    published_background=item.background,
                    render=self.recorded_render[item.image_id],
                )
                if expected != dict(current):
                    return False
            elif original != current:
                return False
        return next(originals, None) is None


def _stage_plan(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    options: _PackSettings,
    *,
    check_pending: bool = False,
) -> _Staged:
    assert not conn.in_transaction, "staging records each chunk in a transaction of its own"
    folder = pack_dir(options.fm_user_dir, career_key)
    for attempt in range(_MAX_ATTEMPTS + 1):
        before = _version(conn)
        metadata = _pack_metadata(conn, career_id, check_pending=check_pending)
        if not metadata.repairs:
            break
        if attempt == _MAX_ATTEMPTS:
            raise PublishConflictError("New media repairs kept arriving during publication")
        _repair_media_pack(conn, career_id, folder, options.fm_user_dir)
    plan = _plan(
        conn,
        career_id,
        folder,
        options.fm_user_dir,
        options.sizes,
        options.data_dir,
        options.ignore_at_my_club,
        options.background,
        options.install_dir,
        options.ignore_everywhere,
    )
    if plan.outstanding:
        _guard(folder, options.fm_user_dir)
        folder.mkdir(parents=True, exist_ok=True)
    own_changes = 0
    recorded: dict[int, str] = {}
    rows = {row["id"]: row for row in plan.pictures}
    chunk: list[tuple[_Outstanding, str]] = []

    def record() -> None:
        nonlocal own_changes
        with transaction(conn):
            before = conn.total_changes
            count = 0
            for item, render in chunk:
                row = rows[item.image_id]
                if conn.execute(
                    "UPDATE images SET published_path=?, published_background=?, render=?"
                    " WHERE id=? AND is_current=1 AND storage_state='full' AND master_path IS ?"
                    " AND group_name IS ? AND aspect IS ? AND apply_seq IS ? AND seed IS ?"
                    " AND render IS ? AND check_result IS ? AND NOT EXISTS ("
                    f" SELECT 1 FROM ({_PENDING_MEDIA}) r"
                    " WHERE r.career_id=images.career_id AND r.image_id=images.id)",
                    (
                        str(item.dest),
                        item.background,
                        render,
                        item.image_id,
                        item.master_path,
                        item.group,
                        item.aspect,
                        row["apply_seq"],
                        row["seed"],
                        row["render"],
                        row["accepted_check"],
                    ),
                ).rowcount:
                    recorded[item.image_id] = render
                    count += 1
            if count:
                mark_pictures_changed(conn, career_id)
            own_changes += conn.total_changes - before
        chunk.clear()

    for item, data, mask_sha in _encoded(plan.outstanding, options.data_dir):
        entry = plan.entries.get(item.dest.name)
        dest = item.dest.with_name(entry.name) if entry is not None else item.dest
        _guard(dest, options.fm_user_dir)
        render = publication_render(
            rows[item.image_id], item.background, item.size, item.card, mask_sha, data
        )
        _write_atomic(dest, data)
        chunk.append((item, render))
        if len(chunk) == _CHUNK:
            record()
    if chunk:
        record()
    return _Staged(folder, plan, before, own_changes, recorded, metadata)


def stage_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    ignore_everywhere: bool = False,
    background: str = "studio",
    install_dir: Path | None = None,
    capture: Callable[[_Staged], None] | None = None,
    check_pending: bool = False,
) -> frozenset[int]:
    """Write outstanding PNGs under the caller's publish lock and return recorded image IDs.

    Record each chunk in a short transaction, conditional on its selected master and shape.
    The publisher can reuse the plan while its database snapshot is still current.
    """
    options = _PackSettings(
        fm_user_dir, sizes, data_dir, ignore_at_my_club, background, install_dir, ignore_everywhere
    )
    staged = _stage_plan(conn, career_id, career_key, options, check_pending=check_pending)
    if capture is not None:
        capture(staged)
    return staged.images


_CUSTOM_NAME = re.compile(r"[0-9]+-[a-f0-9]{64}")


def portrait_png(folder: Path, name: int | str) -> Path:
    return folder / f"{name}.png"


def custom_pack_dir(fm_user_dir: Path) -> Path:
    return packs_root(fm_user_dir) / CUSTOM_PACK


def custom_name(uid: int, digest: str) -> str:
    return f"{uid}-{digest}"


def _publish_custom(
    conn: sqlite3.Connection,
    career_id: int,
    fm_user_dir: Path,
    custom: tuple[sqlite3.Row, ...],
    staged: set[str],
) -> tuple[int, int, bool, int] | None:
    """Publish the snapshotted digests. Retry if a missing PNG's source was replaced."""
    folder = custom_pack_dir(fm_user_dir)
    names = {uid: custom_name(uid, digest) for uid, digest in custom}
    if not names and not folder.exists():
        return 0, 0, False, 0
    _guard(folder, fm_user_dir)
    if _is_link(folder):
        raise PublishError(f"refusing to write to a linked custom pack: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    for uid, name in names.items():
        if not _CUSTOM_NAME.fullmatch(name):
            raise PublishError(f"invalid digest for custom portrait {uid}")
        dest = portrait_png(folder, name)
        if _is_link(dest):
            raise PublishError(f"refusing a linked custom picture: {dest}")
        if not dest.is_file():
            # The row can change while staging, before SQLite's write lock is taken.
            row = conn.execute(
                "SELECT png FROM custom_portraits WHERE career_id=? AND unique_id=? AND digest=?",
                (career_id, uid, name.partition("-")[2]),
            ).fetchone()
            if row is None:
                return None
            _guard(dest, fm_user_dir)
            _write_atomic(dest, row[0])
            staged.add(name)
    changed = write_config(folder, names, fm_user_dir, custom_names=names)
    current = set(names.values())
    removed = 0
    for path in folder.glob("*.png"):
        if _CUSTOM_NAME.fullmatch(path.stem) and path.stem not in current:
            _guard(path, fm_user_dir)
            path.unlink()
            removed += 1
    return len(current.intersection(staged)), len(names), changed, removed


@contextmanager
def publish_lock(data_dir: Path) -> Iterator[None]:
    """One writer of FM27's packs at a time, across threads and processes.

    Take it before any database transaction that publishing runs in, never inside one.
    """
    with file_lock(data_dir / PUBLISH_LOCK):
        yield


def _stage(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    options: _PackSettings,
    *,
    check_pending: bool,
) -> _Staged:
    captured: list[_Staged] = []
    stage_pictures(
        conn,
        career_id,
        career_key,
        options.fm_user_dir,
        options.sizes,
        data_dir=options.data_dir,
        background=options.background,
        install_dir=options.install_dir,
        ignore_at_my_club=options.ignore_at_my_club,
        ignore_everywhere=options.ignore_everywhere,
        capture=captured.append,
        check_pending=check_pending,
    )
    return captured[0]


@dataclass(slots=True)
class _Writes:
    """Disk changes made for this career, including attempts superseded by a DB write."""

    images: set[int] = field(default_factory=set)
    custom: set[str] = field(default_factory=set)
    withdrawn: set[int] = field(default_factory=set)
    removed_custom: int = 0
    config_changed: bool = False
    deactivated: set[str] = field(default_factory=set)


def _finalize_files(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    staged: _Staged,
    writes: _Writes,
    *,
    active: bool,
    deactivate: bool,
) -> tuple[PublishReport, bool] | None:
    plan, folder = staged.plan, staged.folder
    writes.withdrawn.update(_withdraw(plan, folder, fm_user_dir))
    shown = plan.mapped if active else ()
    if plan.mapped or folder.exists():
        writes.config_changed |= write_config(folder, shown, fm_user_dir)
    custom_written, custom_count = 0, 0
    if active:
        custom = _publish_custom(
            conn, career_id, fm_user_dir, staged.metadata.custom, writes.custom
        )
        if custom is None:
            return None
        custom_written, custom_count, changed, removed = custom
        writes.config_changed |= changed
        writes.removed_custom += removed
        if deactivate:
            writes.deactivated.update(deactivate_packs(fm_user_dir, career_key))
    written = len(staged.images) + len(writes.images.intersection(plan.in_place))
    report = PublishReport(
        folder,
        written + custom_written,
        len(plan.mapped) - written + custom_count - custom_written,
        plan.missing,
        writes.config_changed,
        len(shown) + custom_count,
        active,
        deactivated=tuple(sorted(writes.deactivated)) if active else (),
        facepack_kept=plan.facepack_kept,
        withdrawn=len(writes.withdrawn) + writes.removed_custom,
    )
    return report, bool(custom_count)


def _read_options(
    conn: sqlite3.Connection,
    career_id: int,
    read_options: Callable[[], _PackSettings],
    previous: _PackSettings | None,
    version: tuple[int, int],
    images: set[int],
) -> tuple[_PackSettings, tuple[int, int]]:
    """Bind these settings to the read version and dirty any size/source we must restage."""
    current = read_options()
    if previous is None or not images:
        return current, version
    groups = [
        name
        for name, size in current.sizes.items()
        if previous.data_dir != current.data_dir or previous.sizes.get(name) != size
    ]
    if groups:
        # The marker stores neither source root nor encoded height. Only portraits written
        # in this publish are due again under the new options.
        with transaction(conn):
            before = conn.total_changes
            conn.execute(
                "UPDATE images SET published_path=NULL WHERE career_id=? AND is_current=1"
                " AND published_path IS NOT NULL AND group_name IN (SELECT value FROM json_each(?))"
                " AND id IN (SELECT value FROM json_each(?))",
                (career_id, json.dumps(groups), json.dumps(sorted(images))),
            )
            version = (version[0], version[1] + conn.total_changes - before)
    return current, version


def _publish_locked(
    conn: sqlite3.Connection,
    selected: tuple[int, str] | None,
    read_options: Callable[[], _PackSettings],
    *,
    active_override: bool | None = None,
    writes: _Writes | None = None,
    acknowledge: bool = True,
) -> PublishReport | None:
    """Apply a single optimistic plan under the pack lock. Only SQLite writes take its lock."""
    target = None
    writes = writes or _Writes()
    options = None
    settings_version = None
    generation = None
    active_files_may_be_stale = False
    follow_career_key = selected is None
    for attempt in range(_MAX_ATTEMPTS):
        active_id = active_career_id(conn)
        if active_files_may_be_stale and selected is not None and active_id != selected[0]:
            # The worker was publishing an active pack when another career took over.
            # Repair that career's aliases and shared custom pack before acknowledging the
            # selected worker. A sync still owns the pending publication for the new save.
            _publish_locked(conn, None, read_options, acknowledge=False)
            active_files_may_be_stale = False
            continue
        career_id = active_id if selected is None else selected[0]
        row = conn.execute("SELECT id, key FROM careers WHERE id=?", (career_id,)).fetchone()
        if row is None and selected is None:
            return None
        # Keep an explicitly supplied pack key, but follow a career rename if the caller
        # selected its stored key. A retry must repair mappings under the current name.
        if target is None and selected is not None and row is not None:
            follow_career_key = selected[1] == row["key"]
        if follow_career_key:
            if row is None:
                raise PublishError("The selected career no longer exists")
            career = (row["id"], row["key"])
        else:
            assert selected is not None
            career = selected
        career_id, career_key = career
        first_stage = career != target
        if first_stage:
            if target is None or target[0] != career_id:
                generation = publication.worker_generation(conn, career_id)
            if target is not None:
                writes = _Writes()
            target = career
        before = _version(conn)
        if settings_version != before:
            options, settings_version = _read_options(
                conn, career_id, read_options, options, before, writes.images
            )
        assert options is not None
        staged = (_stage if first_stage else _stage_plan)(
            conn, career_id, career_key, options, check_pending=selected is None
        )
        writes.images.update(staged.images)

        # A change during staging can be another connection's commit or a same-connection
        # edit outside our chunk transactions. Only reads still matching that plan can
        # share its filesystem snapshot. Keep the captured worker generation on retry.
        now = _version(conn)
        if attempt == 0 or staged.before != settings_version or staged.version != now:
            latest, settings_version = _read_options(
                conn, career_id, read_options, options, now, writes.images
            )
        else:
            latest = options
            settings_version = now
        if (
            latest != options
            or not staged.all_matched
            or active_id != staged.metadata.active_id
            or (follow_career_key and staged.metadata.career != row)
            or (staged.version != now and not staged.matches(conn, career_id))
        ):
            options = latest
            continue

        active = active_id == career_id if active_override is None else active_override
        finalized_files = _finalize_files(
            conn,
            career_id,
            career_key,
            options.fm_user_dir,
            staged,
            writes,
            active=active,
            deactivate=active_override is None,
        )
        if finalized_files is None:
            active_files_may_be_stale = active and active_override is None
            continue
        report, has_custom = finalized_files
        withdrawn_rows = [(i,) for i, _, path in staged.plan.kept if path is not None]
        # Recheck outside the write lock whenever possible. A writer that slips between
        # this check and BEGIN IMMEDIATE is covered by the final version comparison.
        finalized = _version(conn)
        if finalized != now and not staged.matches(conn, career_id):
            active_files_may_be_stale = active and active_override is None
            continue
        with transaction(conn):
            if finalized != _version(conn) and not staged.matches(conn, career_id):
                active_files_may_be_stale = active and active_override is None
                continue
            if withdrawn_rows:
                conn.executemany("UPDATE images SET published_path=NULL WHERE id=?", withdrawn_rows)
            if writes.withdrawn:
                mark_pictures_changed(conn, career_id)
            if has_custom:
                conn.execute(
                    "UPDATE custom_portraits SET published=1 WHERE career_id=? AND published=0",
                    (career_id,),
                )
            if acknowledge and active_override is None and generation is not None:
                publication.clear_worker_due(conn, career_id, generation)
            if acknowledge and selected is None:
                publication.finish(conn)
        return report
    if target is not None and writes.images:
        # A height or source change during the last XML write still invalidates the
        # pixels we staged. The next publisher will have no in-memory record of them.
        _read_options(conn, target[0], read_options, options, _version(conn), writes.images)
    raise PublishConflictError(
        "Database changed repeatedly during publication; the pack needs another pass"
    )


def publish_career(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    ignore_everywhere: bool = False,
    background: str = "studio",
    install_dir: Path | None = None,
    active: bool = True,
    staged: Collection[int] = (),
    staged_custom: Collection[str] = (),
) -> PublishReport:
    """Publish with an explicit mapping choice, outside any database transaction.

    Concurrent callers hold `publish_lock`. Staging and acknowledgement take their own
    short transactions so SQLite writers can proceed during pack I/O.
    """
    options = _PackSettings(
        fm_user_dir, sizes, data_dir, ignore_at_my_club, background, install_dir, ignore_everywhere
    )
    report = _publish_locked(
        conn,
        (career_id, career_key),
        lambda: options,
        active_override=active,
        writes=_Writes(set(staged), set(staged_custom)),
    )
    assert report is not None
    return report


def publish_pack(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    read_settings: Callable[[], Settings] | None = None,
    before_publish: Callable[[], None] | None = None,
) -> PublishReport:
    """Publish one career's pictures. If it is active, unmap every other career's pack."""
    with publish_lock(settings.paths.data_dir):
        if before_publish is not None:
            before_publish()
        return publish_pack_locked(
            conn, settings, career_id, career_key, read_settings=read_settings
        )


def publish_pack_locked(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport:
    """Publish a batch under the caller's existing publish lock, after its DB commit."""
    report = _publish_locked(
        conn,
        (career_id, career_key),
        lambda: _PackSettings.from_settings(read_settings() if read_settings else settings),
    )
    assert report is not None
    return report


def publish_active(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport | None:
    """Publish the newest save's career and acknowledge pending changes once it is on disk."""
    with publish_lock(settings.paths.data_dir):
        return _publish_locked(
            conn,
            None,
            lambda: _PackSettings.from_settings(read_settings() if read_settings else settings),
        )


def _removal_folder(
    fm_user_dir: Path | None, career_key: str, uid: int, *, deferred: bool = False
) -> Path:
    if fm_user_dir is None:
        raise FolderNotSetError()
    folder = pack_dir(fm_user_dir, career_key)
    name = portrait_png(folder, uid).name
    # A deferred removal scans and guards the actual filename only after commit.
    entries = {} if deferred else _folder_entries(folder)
    for filename in (name, "r-" + name):
        _guard(folder / filename, fm_user_dir)
        entry = entries.get(filename)
        if entry is not None and entry.name != filename:
            _guard(folder / entry.name, fm_user_dir)
    return folder


def _retire_picture(conn: sqlite3.Connection, career_id: int, uid: int) -> int:
    """Retain the masters and commit a retryable removal in the caller's transaction."""
    return _retire_pictures(conn, career_id, (uid,))


def _retire_pictures(conn: sqlite3.Connection, career_id: int, uids: Collection[int]) -> int:
    """Retire a batch with one publication intent, retaining all master history."""
    for uid in uids:
        with portrait_mutation(conn, career_id, uid):
            portrait_locks.clear(conn, career_id, uid)
            conn.execute(
                "UPDATE images SET published_path = NULL, is_current = 0"
                " WHERE career_id = ? AND unique_id = ? AND (is_current=1 OR published_path IS NOT NULL)",
                (career_id, uid),
            )
    mark_pictures_changed(conn, career_id)
    publication.mark_worker_due(conn, career_id)
    generation = publication.worker_generation(conn, career_id)
    assert generation is not None
    return generation


@contextmanager
def _rollback_removal_files(fm_user_dir: Path) -> Iterator[dict[Path, bytes | None]]:
    """Restore the original pack on failure, attempting every saved path.

    If restoration itself fails or the process is interrupted before commit, the
    unchanged DB remains authoritative. The worker's initial full publish repairs
    missing PNGs and mappings even when no worker publication generation is due.
    """
    originals: dict[Path, bytes | None] = {}
    try:
        yield originals
    except BaseException as error:
        for path, data in originals.items():
            try:
                _guard(path, fm_user_dir)
                if data is None:
                    if path.exists():
                        path.unlink()
                elif not path.exists() or path.read_bytes() != data:
                    _write_atomic(path, data)
            except (OSError, PublishError, RuntimeError) as restore_error:
                error.add_note(f"Could not restore {path.name}: {restore_error}")
        raise


def _prepare_bulk_removal(
    folder: Path,
    fm_user_dir: Path,
    uids: Collection[int],
    originals: dict[Path, bytes | None],
) -> tuple[Path, ...]:
    """Preflight all selected slots and the XML before changing either store."""
    if _is_link(folder):
        raise PublishError("Invalid linked portrait pack")
    entries = _folder_entries(folder)
    slots: dict[str, list[Path]] = {}
    for uid in uids:
        for name in (f"{uid}.png", f"r-{uid}.png"):
            _guard(folder / name, fm_user_dir)
            slots[name] = []
    # On case-sensitive filesystems more than one spelling can occupy a slot.
    for name, entry in entries.items():
        if name == entry.name and name.casefold() in slots:
            slots[name.casefold()].append(folder / name)
    paths = [path for aliases in slots.values() for path in aliases]
    config = folder / "config.xml"
    for path in (*paths, config):
        _guard(path, fm_user_dir)
        if _is_link(path) or (path.exists() and not path.is_file()):
            raise PublishError("Invalid portrait pack file")
        originals[path] = path.read_bytes() if path.exists() else None
    return tuple(paths)


def _finish_bulk_removal(
    folder: Path,
    paths: Collection[Path],
    settings: Settings,
    pictures: Collection[sqlite3.Row],
    removed: Collection[int],
    *,
    active: bool,
) -> None:
    """Apply file changes from the snapshot before the retirement transaction."""
    fm_user_dir = settings.paths.fm_user_dir
    assert fm_user_dir is not None
    removed_ids = set(removed)
    ids = [
        row["unique_id"]
        for row in pictures
        if row["unique_id"] not in removed_ids
        and not _withheld_reason(
            row,
            settings.facepacks.ignore_at_my_club,
            settings.paths.data_dir,
            settings.facepacks.ignore_everywhere,
        )
    ]
    for path in paths:
        _guard(path, fm_user_dir)
        path.unlink()
    if folder.exists():
        write_config(folder, ids if active else (), fm_user_dir)


def _finish_removal(
    conn: sqlite3.Connection,
    career_id: int,
    folder: Path,
    uid: int,
    fm_user_dir: Path,
    generation: int,
    *,
    active: bool | None,
    ignore_at_my_club: bool,
    data_dir: Path | None,
    read_settings: Callable[[], Settings] | None = None,
    ignore_everywhere: bool = False,
) -> bool:
    """Unlink the retired PNG and map the remaining published pictures under the pack lock."""
    assert not conn.in_transaction
    _repair_media_pack(conn, career_id, folder, fm_user_dir)
    changed = _unlink_slot(_folder_entries(folder), uid, folder, fm_user_dir)
    for _ in range(_MAX_ATTEMPTS):
        before = _version(conn)
        metadata = _pack_metadata(conn, career_id)
        pictures = tuple(_current_pictures(conn, career_id, published_only=True))
        if read_settings is not None:
            saved, current = _removal_settings(conn, read_settings)
            if saved != metadata.settings:
                continue
            ignore_at_my_club = current.facepacks.ignore_at_my_club
            ignore_everywhere = current.facepacks.ignore_everywhere
            data_dir = current.paths.data_dir
        show = metadata.active_id == career_id if active is None else active
        if folder.exists():
            ids = (
                r["unique_id"]
                for r in pictures
                if not _withheld_reason(r, ignore_at_my_club, data_dir, ignore_everywhere)
            )
            changed |= write_config(folder, ids if show else (), fm_user_dir)
        while True:
            finalized = _version(conn)
            if finalized != before and (
                metadata != _pack_metadata(conn, career_id)
                or pictures != tuple(_current_pictures(conn, career_id, published_only=True))
            ):
                break
            with transaction(conn):
                if _version(conn) != finalized:
                    continue  # Recheck outside the lock without rewriting the XML.
                # Generation one means the removal created the intent. If it joined older
                # work, only a full publish can acknowledge that work as well.
                if generation == 1:
                    publication.clear_worker_due(conn, career_id, generation)
                return changed
    raise PublishConflictError("Database changed repeatedly during picture removal")


def unpublish(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    unique_id: int,
    fm_user_dir: Path | None,
    *,
    active: bool | None = None,
    ignore_at_my_club: bool = False,
    data_dir: Path | None = None,
    ignore_everywhere: bool = False,
) -> bool:
    """Remove a player's published picture and mappings, retaining their master and history.

    Callers hold `publish_lock`. A missing FM folder raises FolderNotSetError before any
    change. Returns whether a PNG or mapping was removed. Inside a caller-owned transaction
    the removal is queued for the next publish and returns False until cleanup takes place.
    """
    folder = _removal_folder(fm_user_dir, career_key, unique_id, deferred=conn.in_transaction)
    assert fm_user_dir is not None
    if conn.in_transaction:
        _retire_picture(conn, career_id, unique_id)
        return False
    with transaction(conn):
        generation = _retire_picture(conn, career_id, unique_id)
    return _finish_removal(
        conn,
        career_id,
        folder,
        unique_id,
        fm_user_dir,
        generation,
        active=active,
        ignore_at_my_club=ignore_at_my_club,
        data_dir=data_dir,
        ignore_everywhere=ignore_everywhere,
    )
