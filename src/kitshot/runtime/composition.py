"""Shared runtime composition for `serve`, `tray` and `app`.

`build_runtime` constructs without starting; `Runtime.start` starts the watcher, the worker,
portrait cleanup and the update check. The update check is not a quit step (it only waits between checks):
`Runtime.stop_updates` ends it when Kitshot stops.
`Runtime.stop_steps` signals the worker immediately so it can abandon a picture being drawn.
Downloads, sync and the watcher then stop, and the worker is reaped. A committed sync gets
time to publish its pack. Each sync runs in a process of its own by default.
Tests can explicitly select in-thread execution by injecting an inline source.
`serve` runs uvicorn in the main thread and cleans up afterward. The desktop shell runs
`ServerThread` and stops it after the runtime steps.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.core.kit_values import KitError
from kitshot.core.settings_values import Settings
from kitshot.datasource.kits import validate_kit_config
from kitshot.setup import hardware, models
from kitshot.setup.portrait_plugin import PortraitPluginService

if TYPE_CHECKING:
    from fastapi import FastAPI

    from kitshot.datasource.base import DataSource
    from kitshot.runtime.dependencies import Gpu
    from kitshot.runtime.poller_service import PollerService
    from kitshot.runtime.retention_service import RetentionService
    from kitshot.runtime.sync_service import SyncService
    from kitshot.runtime.update_service import UpdateService
    from kitshot.runtime.worker_process import WorkerProxy
    from kitshot.web.app import AppContext

LOOPBACK = ("127.0.0.1", "localhost", "::1")
# Proactor accept can close the dashboard's listening socket on Windows (WinError 10014).
UVICORN_LOOP = "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto"
SERVER_START_SECONDS = 30.0
SERVER_STOP_SECONDS = 10.0
GRACEFUL_SHUTDOWN_SECONDS = 2
"""uvicorn waits this long for open responses, then ends them: a page's live event stream
(Phase 12d) never ends by itself."""

Browse = Callable[..., str | None]
"""A folder dialog: the folder to start in, and `title=` naming what is chosen."""
DEFAULT_BROWSE: Any = object()
"""`build_runtime`'s browse when none is given: the tkinter dialog where one can be shown."""


class CannotStart(Exception):
    """kitshot cannot start as configured (the message says why); exit code 2."""


@dataclass
class Runtime:
    app: FastAPI
    context: AppContext
    worker: WorkerProxy | None
    syncer: SyncService
    poller: PollerService | None
    download: models.ModelDownload | None
    host: str
    port: int
    retention: RetentionService
    updates: UpdateService | None = None

    @property
    def url(self) -> str:
        return f"http://{'[::1]' if self.host == '::1' else self.host}:{self.port}/"

    def start(self) -> None:
        """Start the save watcher, GPU worker, portrait cleanup and update check."""
        from contextlib import closing

        from kitshot.persistence import db
        from kitshot.persistence.settings import load_settings
        from kitshot.pipeline.reclassification import (
            reconcile_facepacks,
            reconcile_human_managers,
        )
        from kitshot.pipeline.sync_operation import refresh_photos

        with closing(db.connect(self.context.db_path)) as conn:
            settings = load_settings(conn, self.context.defaults_path)
            # Resolve newly installed packs before any old queued job can be claimed.
            refresh_photos(
                conn,
                settings,
                read_settings=lambda: load_settings(conn, self.context.defaults_path),
            )
            with db.transaction(conn):
                settings = load_settings(conn, self.context.defaults_path)
                reconcile_human_managers(conn, settings)
                reconcile_facepacks(conn, settings)
        if self.poller is not None:
            self.poller.start()
        else:
            self.syncer.recover_if_pending()
        if self.worker is not None:
            self.worker.start()
        if self.updates is not None:
            self.updates.start()
        self.retention.start()
        if self.context.portrait_plugin is not None:
            self.context.portrait_plugin.start()

    def stop_updates(self) -> None:
        """End the app update check. Also cover a failed or timed-out quit sequence."""
        if self.context.portrait_plugin is not None:
            self.context.portrait_plugin.stop()
        if self.updates is not None:
            self.updates.stop()

    def stop_steps(self) -> list[tuple[str, Callable[[], None]]]:
        """How the parts stop, in order (module docstring); the web server is not among them."""
        steps: list[tuple[str, Callable[[], None]]] = []
        if self.worker is not None:
            steps.append(("drawing", self.worker.request_stop))
        if self.download is not None:
            steps.append(("model download", self.download.stop))
        # Before the watcher: its thread may be waiting for that sync.
        steps.append(("sync", self.syncer.stop))
        if self.poller is not None:
            poller = self.poller
            steps.append(("save watcher", lambda: poller.stop(timeout=None)))
        if self.worker is not None:
            worker = self.worker
            steps.append(("worker", lambda: worker.stop(timeout=None)))
        steps.append(("portrait cleanup", self.retention.stop))
        if self.context.portrait_plugin is not None:
            steps.append(("portrait plugin", self.context.portrait_plugin.stop))
        return steps


def build_runtime(
    settings: Settings,
    gpu: Gpu,
    *,
    inline_source: Callable[[], DataSource] | None = None,
    config: Path | None = None,
    port: int | None = None,
    paused: bool = False,
    worker: bool = True,
    watch: bool = True,
    browse: Browse | None = DEFAULT_BROWSE,
    echo_stderr: bool = True,
) -> Runtime:
    """The parts of a running Kitshot, none started. Raises CannotStart when it cannot run
    as configured (an address beyond this PC, a broken kit table)."""
    from kitshot.persistence.settings import load_model_cache_dir
    from kitshot.platform import explorer
    from kitshot.runtime import sync_process
    from kitshot.runtime.contracts import no_log
    from kitshot.runtime.poller_service import PollerService
    from kitshot.runtime.retention_service import RetentionService
    from kitshot.runtime.sync_service import SyncService
    from kitshot.runtime.update_service import UpdateService
    from kitshot.runtime.worker_process import WorkerProxy, worker_command
    from kitshot.setup import folder_setup
    from kitshot.web.app import AppContext, create_app
    from kitshot.web.context import ModelStatusProvider

    host = settings.ui.host
    if host not in LOOPBACK:
        raise CannotStart(f"ui.host is {host!r}: Kitshot serves on this PC only (127.0.0.1).")
    try:
        validate_kit_config()
    except KitError as exc:
        raise CannotStart(f"kits: {exc}") from exc
    db_path = settings.paths.db_path
    retention = RetentionService(db_path, settings.paths.data_dir, settings.paths.fm_user_dir)

    def model_cache_dir() -> Path | None:
        """The model folder as set now (FEAT-015): it can change while Kitshot runs."""
        return load_model_cache_dir(config)

    proxy = None
    if worker:
        proxy = WorkerProxy(
            worker_command(gpu.program, config),
            db_path=db_path,
            start_paused=paused,
            echo_stderr=echo_stderr,
            on_portrait_commit=retention.wake,
            environment=lambda: models.worker_cache_env(model_cache_dir()),
        )
    syncer = SyncService(
        db_path,
        inline_source,
        command=sync_process.sync_command() if inline_source is None else None,
        defaults_path=config,
        on_done=proxy.wake if proxy else (lambda: None),
        on_committed=retention.wake,
        log=proxy.log if proxy else no_log,
        echo_stderr=echo_stderr,
    )
    poller = PollerService(db_path, syncer, defaults_path=config) if watch else None
    # The model files matter only to the real GPU worker: not with --no-worker or fakes.
    download = None
    model_status: Callable[[str], models.ModelsStatus] | None = None
    if proxy is not None and gpu.models_check() is not None:
        download = models.ModelDownload(
            on_done=proxy.wake, cache_dir=model_cache_dir, config=config
        )
        model_status = (
            ModelStatusProvider(model_cache_dir)
            if gpu.models_ready is None
            else lambda key: models.status(key, model_cache_dir=model_cache_dir())
        )
    if browse is DEFAULT_BROWSE:
        browse = folder_setup.browse if folder_setup.dialog_available() else None
    updates = UpdateService(settings.paths.data_dir, lambda: updates_enabled(db_path, config))
    context = AppContext(
        db_path,
        config,
        proxy,
        syncer,
        poller,
        models=model_status,
        download=download,
        model_cache=(
            lambda: models.HubCache(models.hub_cache_root(model_cache_dir=model_cache_dir()))
        )
        if download is not None
        else None,
        hardware=lambda: hardware.probe(gpu.program, config),
        browse=browse,
        open_folder=explorer.open_folder if explorer.available() else None,
        updates=updates,
        portrait_plugin=PortraitPluginService(settings.paths.data_dir),
    )
    return Runtime(
        create_app(context),
        context,
        proxy,
        syncer,
        poller,
        download,
        host,
        port or settings.ui.port,
        retention,
        updates,
    )


def updates_enabled(db_path: Path, config: Path | None) -> bool:
    """`updates.check` as saved now (it can change while Kitshot runs)."""
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings

    conn = db.connect(db_path)
    try:
        return load_settings(conn, defaults_path=config).updates.check
    finally:
        conn.close()


def pictures_notice_enabled(db_path: Path, config: Path | None) -> bool:
    """`notifications.new_pictures` as saved now (it can change while Kitshot runs)."""
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings

    conn = db.connect(db_path)
    try:
        return load_settings(conn, defaults_path=config).notifications.new_pictures
    finally:
        conn.close()


def port_answers(host: str, port: int, *, timeout: float = 0.5) -> bool:
    """Whether something already listens on host:port (another Kitshot, or another program)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((host, port))
        except OSError:
            return False
    return True


class ServerStartError(Exception):
    """The web server did not start (the message says why)."""


class ServerThread:
    """uvicorn in a thread of its own, stopped with `should_exit` (the desktop app's main
    thread belongs to the window or the tray)."""

    def __init__(self, app: FastAPI, host: str, port: int) -> None:
        import uvicorn

        self.app, self.host, self.port = app, host, port
        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=host,
                port=port,
                loop=UVICORN_LOOP,
                log_level="warning",
                timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
            )
        )
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="kitshot-server", daemon=True)

    def _run(self) -> None:
        try:
            self.server.run()
        except SystemExit as exc:  # uvicorn leaves this way when it cannot start
            self.error = f"the web server stopped (exit code {exc.code})"
        except BaseException as exc:  # noqa: BLE001 - reported by start()
            self.error = f"{type(exc).__name__}: {exc}"

    def start(self, timeout: float = SERVER_START_SECONDS) -> None:
        """Start the server and wait until it answers; raises ServerStartError."""
        self._thread.start()
        end = time.monotonic() + timeout
        while not self.server.started:
            if not self._thread.is_alive():
                why = self.error or "it stopped at once"
                raise ServerStartError(
                    f"the web server could not listen on {self.host}:{self.port}: {why}"
                )
            if time.monotonic() >= end:
                raise ServerStartError(f"the web server did not start within {timeout:.0f} s")
            time.sleep(0.05)

    def stop(self, timeout: float = SERVER_STOP_SECONDS) -> None:
        from kitshot.web.app import close_streams

        close_streams(self.app)  # an open page's live stream would hold the server
        self.server.should_exit = True
        self._thread.join(timeout)
        if self._thread.is_alive():  # an open connection holds it: close them
            self.server.force_exit = True
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()
