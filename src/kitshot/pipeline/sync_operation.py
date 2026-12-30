"""Execute one sync with owned resources, then publish the active career's pack.

Copying and parsing come first, then ingestion and planning in one database transaction;
publication begins after its commit. The transaction records any publication still due.
The child may abandon a sync until the transaction enters its final commit. A crash
after that point leaves the pack eligible for publication again when Kitshot restarts.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from kitshot.core.settings_values import Paths, Settings
from kitshot.datasource import photos
from kitshot.datasource import snapshots as snapshots_io
from kitshot.datasource.base import DataSource, SaveBusyError, SaveReadError, UnsupportedSaveError
from kitshot.datasource.snapshots import SaveVersion, find_latest_save
from kitshot.persistence import db, photo_index, publication
from kitshot.persistence.settings import folder_not_set_message, load_paths, load_settings
from kitshot.pipeline.publish import PublishError, PublishReport, publish_active
from kitshot.pipeline.sync import (
    SyncReport,
    apply_photo_scan,
    record_failed_sync,
    run_sync,
    sync_of_save,
)
from kitshot.platform.fm_paths import UnsafeOutputPath, inspect_xbox_cloud, require_outside_fm
from kitshot.platform.locking import file_lock
from kitshot.runtime.contracts import (
    FAILED,
    SYNCED,
    UNREADABLE,
    LogFn,
    SyncOutcome,
    SyncRequest,
    SyncResult,
    no_log,
)
from kitshot.runtime.policy import BUSY_TIMEOUT_MS
from kitshot.runtime.report import describe_club_changes

UNSUPPORTED_ADVICE = (
    "Kitshot's save reader cannot read this game build yet. Existing pictures and the queue "
    "are unchanged, and nothing new is queued from this save. A later Kitshot update may add "
    "support for this build."
)


class NoSaveError(LookupError):
    """There is no save to read."""


class FolderNotSetError(NoSaveError):
    """FM27's user folder is neither set nor found, so there is no saves folder to look in."""

    def __init__(self) -> None:
        super().__init__(folder_not_set_message())


def no_save_message(paths: Paths) -> str:
    """Describe the searched folders and any read-only Xbox cloud evidence."""
    text = "No save found in " + ", ".join(str(d) for d in paths.searched_save_dirs)
    xbox = inspect_xbox_cloud(paths.fm_cloud_dir, fm_install_dir=paths.fm_install_dir)
    if xbox.save_names:
        text += (
            f". The Xbox app's cloud save ({', '.join(xbox.save_names)}) was found, which Kitshot"
            " cannot read: save the game in FM27 as Local, and Kitshot reads it by itself."
        )
    elif xbox.has_containers:
        text += (
            ". Xbox cloud containers detected. Save the game in FM27 as Local, "
            "and Kitshot reads it by itself."
        )
    elif xbox.package_found:
        text += (
            ". Xbox / PC Game Pass users should save the game in FM27 as Local "
            "if using cloud saves."
        )
    return text


class SaveUnreadableError(RuntimeError):
    """The save could not be copied or parsed; existing pictures and the queue are unchanged."""

    def __init__(self, save: Path, cause: Exception) -> None:
        super().__init__(f"Cannot read {save.name}: {cause}")
        self.save = save
        self.unsupported = isinstance(cause, UnsupportedSaveError)
        """The game or build is one the save reader cannot read (see UNSUPPORTED_ADVICE)."""
        self.busy = isinstance(cause, SaveBusyError)
        """The game was still writing the save; a later try should work."""


def refresh_photos(
    conn: sqlite3.Connection, settings: Settings, *, read_settings: Callable[[], Settings]
) -> None:
    """Apply changes to FM's portraits to the stored rosters, without opening a save."""
    if settings.paths.graphics_dir is None:
        return
    previous = photo_index.stored_state(conn) or {}
    result = photos.scan(settings.paths, previous)
    if result.state == previous:
        return
    with db.transaction(conn):
        current = read_settings()
        if current.paths != settings.paths or previous != (photo_index.stored_state(conn) or {}):
            return  # A folder change or a concurrent scan won. Check again on the next pass.
        changed = apply_photo_scan(conn, result, current)
        if changed and conn.execute("SELECT 1 FROM images WHERE is_current = 1 LIMIT 1").fetchone():
            publication.mark_pending(conn)


def sync_save(
    conn: sqlite3.Connection,
    settings: Settings,
    source: DataSource,
    save: Path | None = None,
    *,
    dry_run: bool = False,
    preview: int = 20,
    with_table: bool = False,
    trigger: str | None = None,
    read_settings: Callable[[], Settings] | None = None,
    before_commit: Callable[[], None] | None = None,
    on_committed: Callable[[], None] | None = None,
    checkpoint: bool = True,
) -> SyncReport:
    """Copy a save (default: the newest in FM27's games and cloud folders, `Paths.save_dirs`),
    parse the copy and sync it.

    A save already inside data/snapshots/ is read in place. After a successful external
    sync, older Kitshot-managed copies are pruned. A save that cannot be read is
    recorded as a failed sync (except in a dry run) and raises SaveUnreadableError. The
    recorded save time is the copy's, which keeps the source's time from when it was copied.
    Each sync also looks again at who FM27 shows a photo for (photos.py): its own photo list
    and the user's facepacks, read again only if they changed.

    A successful commit invokes `on_committed` before snapshot cleanup. A publishing caller
    can pass `checkpoint=False` to checkpoint once after its final database write.
    """
    snapshots = settings.paths.snapshots_dir
    if save is None:
        if settings.paths.games_dir is None:
            raise FolderNotSetError()
        save = find_latest_save(settings.paths.save_dirs)
        if save is None:
            raise NoSaveError(no_save_message(settings.paths))
    if not save.is_file():
        raise NoSaveError(f"No such save: {save}")
    # fmsave reopens the copy across passes. Another sync may replace or prune it only
    # after this sync has finished with the snapshot directory. The worker needs no lock here.
    lock = settings.paths.data_dir / "sync-snapshots.lock"
    fm_user_dir = settings.paths.fm_user_dir
    allow_links = fm_user_dir is not None
    require_outside_fm(fm_user_dir, lock)
    with file_lock(lock):
        manifest = settings.paths.data_dir / "snapshots-manifest.json"
        save_mtime: float | None = None
        try:
            snapshots_root, original_dir = snapshots_io.prepare_directory(snapshots, fm_user_dir)
            resolved_save = save.resolve()
            from_snapshots = resolved_save.is_relative_to(snapshots_root)
            if from_snapshots:
                snapshot_path = resolved_save
                if snapshot_path.stat().st_nlink > 1:
                    raise SaveReadError(f"cannot parse a hard-linked snapshot in place: {save}")
            elif any(parent.resolve() == snapshots_root for parent in save.absolute().parents):
                raise SaveReadError(f"snapshot links outside the snapshots folder: {save}")
            else:
                require_outside_fm(fm_user_dir, manifest)
                managed = snapshots_io.read_manifest(manifest)
                snapshot_path = snapshots_io.copy_snapshot(
                    resolved_save, snapshots, fm_user_dir=fm_user_dir, managed=managed
                )
                snapshots_io.check_directory(snapshots, original_dir, allow_links=allow_links)
                record = snapshots_io.ManagedSnapshot.of(snapshot_path, source=resolved_save)
                if managed.get(record.name) != record:
                    managed[record.name] = record
                    require_outside_fm(fm_user_dir, manifest)
                    # An unwritable manifest leaves this copy unmanaged on the next sync.
                    with suppress(PermissionError, IsADirectoryError):
                        snapshots_io.write_manifest(manifest, managed)
            snapshots_io.check_directory(snapshots, original_dir, allow_links=allow_links)
            save_mtime = snapshot_path.stat().st_mtime
            snapshot = source.load(snapshot_path)
            if not from_snapshots and snapshot_path.name != resolved_save.name:
                snapshot = replace(
                    snapshot, meta=replace(snapshot.meta, file_name=resolved_save.name)
                )
        except (UnsupportedSaveError, SaveReadError) as exc:
            if not dry_run:
                record_failed_sync(
                    conn,
                    save.name,
                    str(exc),
                    getattr(exc, "build", None),
                    # A save still being written is tried again; any other failure waits for the
                    # save to change.
                    save_mtime=None if isinstance(exc, SaveBusyError) else save_mtime,
                    unsupported=isinstance(exc, UnsupportedSaveError),
                    trigger=trigger,
                )
            raise SaveUnreadableError(save, exc) from exc

        def record_publication() -> None:
            # In the same transaction as the new active career and queue.
            publication.mark_pending(conn)
            if before_commit is not None:
                before_commit()

        report = run_sync(
            conn,
            snapshot,
            settings,
            save_file=save.name,
            save_mtime=save_mtime,
            dry_run=dry_run,
            preview=preview,
            with_table=with_table,
            trigger=trigger,
            read_settings=read_settings,
            before_commit=record_publication,
            checkpoint=False,
            photos=photos.scan(settings.paths, photo_index.stored_state(conn) or {}),
        )
        if not dry_run and on_committed is not None:
            on_committed()
        if not from_snapshots and not dry_run:
            # The configured directory could have been redirected during the long parse.
            with suppress(UnsafeOutputPath, OSError, SaveReadError):
                require_outside_fm(fm_user_dir, snapshots, manifest)
                snapshots_io.check_directory(snapshots, original_dir, allow_links=allow_links)
                snapshots_io.prune_snapshots(snapshots, keep=snapshot_path, managed=managed)
                snapshots_io.check_directory(snapshots, original_dir, allow_links=allow_links)
                retained = {}
                for name, record in managed.items():
                    with suppress(OSError):
                        if record.matches((snapshots_root / name).lstat()):
                            retained[name] = record
                if retained != managed:
                    require_outside_fm(fm_user_dir, manifest)
                    snapshots_io.write_manifest(manifest, retained)
        if not dry_run and checkpoint:
            db.checkpoint_wal(conn)
        return report


def sync_numbers(report: SyncReport) -> dict[str, int]:
    """What the sync did to the queue, by name (runtime.contracts.SYNC_NUMBERS): the pages word
    these (Phase 17e), while `describe_sync` keeps the English line for the log and the tray."""
    return {
        "queued": sum(report.enqueued.values()),
        "new_at_my_club": report.new_at_my_club,
        **report.club_changes,
        "new_staff": report.new_staff,
        "updated": report.updated,
        "cancelled": report.cancelled,
    }


def describe_sync(report: SyncReport) -> str:
    queued = sum(report.enqueued.values())
    text = (
        f"Synced {report.save_file} (in-game {report.game_date or 'unknown'}): "
        f"{queued} queued, {report.updated} updated, {report.cancelled} cancelled."
    )
    changes = describe_club_changes(report.club_changes)
    if changes:
        text += f" My club: {changes}."
    elif not report.club_changes and report.new_at_my_club:
        text += f" {report.new_at_my_club} new at my club, drawn first."
    if report.new_staff:
        text += f" {report.new_staff} new on my club's staff."
    return text


def unchanged_save_notice(conn: sqlite3.Connection, save_dirs: Iterable[Path]) -> str | None:
    """What to tell the user when the newest save is one that is already synced, else None.

    Kitshot reads the save file, not the running game: a signing or a new member of staff is
    in it only once FM27 has saved (spec section 6).
    """
    newest = find_latest_save(save_dirs)
    if newest is None:
        return None
    version = SaveVersion.of(newest)
    row = sync_of_save(conn, newest.name, version.mtime)
    if row is None or row["error"]:
        return None
    return (
        f"FM27 has not saved since {newest.name} was last synced (saved {version.saved_at()}), "
        "so this sync found nothing new. Kitshot reads the save file, not the running game: "
        "a signing or a new member of staff reaches it when FM27 saves. Save the game (or wait "
        "for its autosave), then press Sync now again."
    )


def describe_activation(report: PublishReport | None) -> str | None:
    """A line for the log when a sync changed what FM27 is shown, else None."""
    if report is None or not report.changed:
        return None
    parts = [f"FM27 pack {report.folder.name}: {report.mapped} picture(s) mapped"]
    if report.deactivated:
        parts.append(f"other careers' packs unmapped ({', '.join(report.deactivated)})")
    if report.withdrawn:
        parts.append(f"{report.withdrawn} Kitshot picture(s) withdrawn")
    return "; ".join(parts) + ". FM27 loads it at its next start or on Reload Skin."


def execute_sync(
    request: SyncRequest,
    source_factory: Callable[[], DataSource],
    *,
    log: LogFn = no_log,
    before_commit: Callable[[], None] = lambda: None,
    on_committed: Callable[[], None] = lambda: None,
    on_result: Callable[[SyncResult], None] = lambda result: None,
) -> SyncResult:
    """Run in this thread and log in execution order.

    `before_commit` protects the final commit from a simultaneous Quit. `on_committed`
    runs once SQLite has committed and before anything is
    logged or published. After closing the connection, deliver the final record even when a
    source or log callback raises out of execution. This lets an adapter release its claim
    without swallowing the exception or announcing normal completion.
    """
    defaults_path = Path(request.defaults_path) if request.defaults_path is not None else None
    save = Path(request.save_path) if request.save_path is not None else None
    trigger = request.trigger
    message = error = None
    unsupported = False
    outcome: SyncOutcome = FAILED
    warnings: list[str] = []
    notice = None
    numbers: dict[str, int] = {}
    conn = None
    try:
        # The parent names the DB independently of the defaults. Opening it creates the
        # parent directory, applies migrations and may create SQLite sidecar files.
        paths = load_paths(defaults_path)
        db_path = Path(request.db_path)
        db.check_database_path(db_path, paths.fm_user_dir)
        conn = db.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)
        settings = load_settings(conn, defaults_path)
        recovering = trigger == "publish recovery"
        if recovering:
            # The database already contains the sync, even if its save file is now gone.
            before_commit()
            on_committed()
        else:
            if save is None and trigger == "sync now":
                notice = unchanged_save_notice(conn, settings.paths.save_dirs)
            report = sync_save(
                conn,
                settings,
                source_factory(),
                save,
                preview=0,
                trigger=trigger,
                read_settings=lambda: load_settings(conn, defaults_path),
                before_commit=before_commit,
                on_committed=on_committed,
                checkpoint=False,
            )
            message = describe_sync(report)
            numbers = sync_numbers(report)
            warnings = list(report.warnings)
            log(message)
            if notice:
                log(notice)
        outcome = SYNCED
        try:
            if not recovering or publication.pending(conn):
                activation = publish_active(
                    conn, settings, read_settings=lambda: load_settings(conn, defaults_path)
                )
                line = describe_activation(activation)
                if line:
                    log(line)
            if recovering:
                message = "Recovered the active career's FM27 pack."
                log(message)
        except (PublishError, OSError) as exc:
            if recovering:
                outcome = FAILED
                error = f"publishing the active career's pack failed: {exc}"
            warnings.append(f"publishing the active career's pack failed: {exc}")
            log(f"Publishing failed: {exc}", "error")
    except SaveUnreadableError as exc:
        error = str(exc)
        outcome = FAILED if exc.busy else UNREADABLE
        unsupported = exc.unsupported
        log(error + (f" {UNSUPPORTED_ADVICE}" if unsupported else ""), "error")
    except NoSaveError as exc:
        error = str(exc)
        log(error, "warning")
    except Exception as exc:  # noqa: BLE001 - a background sync reports, never raises
        outcome = FAILED
        error = f"sync failed: {type(exc).__name__}: {exc}"
        log(error, "error")
    finally:
        if conn is not None:
            try:
                if not conn.in_transaction:
                    db.checkpoint_wal(conn)
            except sqlite3.Error:
                pass
            finally:
                conn.close()
        result = SyncResult(
            outcome=outcome,
            message=message,
            error=error,
            unsupported=unsupported,
            warnings=tuple(warnings),
            notice=notice if outcome == SYNCED else None,
            numbers=numbers if outcome == SYNCED else {},
        )
        on_result(result)
    return result
