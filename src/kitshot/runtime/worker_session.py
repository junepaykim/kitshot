"""Worker session lifecycle: lock acquisition, inline/remote companion selection, and cleanup."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.settings_values import Paths
from kitshot.persistence import db, masks
from kitshot.persistence.image_store import direct_encode_session
from kitshot.persistence.settings import load_paths, load_settings
from kitshot.runtime.contracts import LogFn
from kitshot.runtime.locks import WorkerBusy, gpu_lock, worker_lock

if TYPE_CHECKING:
    from kitshot.runtime.companion_rpc import RemoteCompanion


@contextmanager
def acquire_session_locks(data_dir: Path, *, has_companion: bool) -> Iterator[None]:
    """Hold worker.lock (when not owned by a supervisor) and gpu.lock in order."""
    # Only the session lock belongs to the supervisor. A renderer
    # stuck in native code must retain GPU ownership on parent death.
    with (
        nullcontext() if has_companion else worker_lock(data_dir),
        gpu_lock(data_dir),
    ):
        yield


def run_locked_session(
    conn: sqlite3.Connection,
    configured_db: Path,
    defaults_path: Path | None,
    *,
    has_external_companion: bool,
    owns_conn: bool,
    has_custom_mask_processor: bool,
    in_child_process: bool,
    log: LogFn,
    wake: Callable[[], None],
    on_drained: Callable[[dict], None] | None,
    set_companion: Callable[[RemoteCompanion | None], None],
    on_inline_recovery: Callable[[sqlite3.Connection], None],
    run_loop: Callable[[bool], None],
    unload_after_companion: Callable[[], None],
    paths: Paths | None = None,
) -> None:
    """Select external companion, owned companion, or inline recovery and run the loop."""
    if has_external_companion:
        run_loop(False)
    elif owns_conn and not has_custom_mask_processor and db.uses_database(conn, configured_db):
        from kitshot.runtime.companion_process import companion_client

        # The bounded shutdown settles cancelled claims and returns final completions.
        # A separate synchronous drain could stall before shutdown.
        with companion_client(
            configured_db,
            defaults_path,
            log=log,
            disconnected=wake,
            abandon=in_child_process,
            on_drained=on_drained,
        ) as cpu:
            set_companion(cpu)
            try:
                run_loop(True)
            finally:
                set_companion(None)
                unload_after_companion()
    else:
        if paths is None:
            paths = load_paths(defaults_path)
        with direct_encode_session(paths.data_dir, paths.fm_user_dir, conn):
            masks.recover(conn)
            on_inline_recovery(conn)
            run_loop(False)


def run_worker_session(
    conn: sqlite3.Connection,
    defaults_path: Path | None,
    *,
    stop: threading.Event,
    has_external_companion: bool,
    owns_conn: bool,
    has_custom_mask_processor: bool,
    in_child_process: bool,
    log: LogFn,
    wake: Callable[[], None],
    on_started: Callable[[], None],
    on_busy: Callable[[], None],
    on_drained: Callable[[dict], None] | None,
    set_companion: Callable[[RemoteCompanion | None], None],
    on_inline_recovery: Callable[[sqlite3.Connection], None],
    run_loop: Callable[[bool], None],
    unload_after_companion: Callable[[], None],
    unload_on_exit: Callable[[], None],
) -> None:
    """Retry lock acquisition until stopped, then run the locked worker session once."""
    while not stop.is_set():
        settings = load_settings(conn, defaults_path)
        try:
            with acquire_session_locks(
                settings.paths.data_dir, has_companion=has_external_companion
            ):
                on_started()
                try:
                    run_locked_session(
                        conn,
                        settings.paths.db_path,
                        defaults_path,
                        paths=settings.paths,
                        has_external_companion=has_external_companion,
                        owns_conn=owns_conn,
                        has_custom_mask_processor=has_custom_mask_processor,
                        in_child_process=in_child_process,
                        log=log,
                        wake=wake,
                        on_drained=on_drained,
                        set_companion=set_companion,
                        on_inline_recovery=on_inline_recovery,
                        run_loop=run_loop,
                        unload_after_companion=unload_after_companion,
                    )
                finally:
                    unload_on_exit()
            break
        except WorkerBusy:
            on_busy()
