"""Desktop entry points: `kitshot app` with a window and tray, or `kitshot tray` alone.

Both share runtime.composition with `serve`, run the server in a thread and keep the tray
on the main thread. Closing the window hides it; Quit stops downloads, the save watcher,
the worker process (releasing the GPU), the server, then the tray and window.

Console-less starts (`kitshot-app.exe -m kitshot.desktop app`, or pythonw.exe) hold
data/app.lock, forward a second launch to the running app and route stdout/stderr to
data/logs/kitshot.log.
Startup failures show a message box naming the log. Top-level imports stay standard-library
only so missing dependencies can reach that error boundary. `Shell` supplies GUI adapters.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from kitshot.datasource.base import DataSource
    from kitshot.desktop.app_controller import AppController, Notice, StartupSwitch, View
    from kitshot.runtime.dependencies import Gpu

REFRESH_SECONDS = 1.0
"""How often the tray reads the state, answers a second start and shows notifications."""
QUIT_WAIT_SECONDS = 120.0
"""How long the shell waits for runtime, server and window cleanup on Quit."""
UPDATE_QUIT_DELAY = 1.5
"""After Update now has started `Start.bat --update`: time for the page saying so to load."""
APP_MUTEX = "kitshot-app"
"""A named mutex the app holds while it runs, so the installer and uninstaller can tell
(Inno Setup's AppMutex, installer/kitshot.iss)."""
WEBVIEW2_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"

logger = logging.getLogger("kitshot")


def __getattr__(name: str) -> Path:
    """Expose the installation paths without loading any Kitshot modules on shell import."""
    if name in {"PROJECT_ROOT", "FALLBACK_LOG"}:
        from kitshot.locations import PROJECT_ROOT

        return (
            PROJECT_ROOT
            if name == "PROJECT_ROOT"
            else PROJECT_ROOT / "data" / "logs" / "kitshot.log"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class TrayLike(Protocol):
    def run(self) -> None: ...
    def stop(self) -> None: ...
    def show(self, view: View) -> None: ...
    def notify(self, notice: Notice) -> None: ...


class WindowLike(Protocol):
    """The window, already started in a process of its own (app_window.WindowProcess)."""

    starts: int

    def show(self) -> None: ...
    def destroy(self) -> None: ...
    def browse(self, start: str | None) -> str | None: ...


MakeWindow = Callable[
    [str, bool, Callable[[], None], Callable[[str], None], str | None, str], WindowLike
]
"""(url, hidden, on_hide, on_unavailable, icon file, display theme)"""


def _make_tray(controller: AppController) -> TrayLike:
    from kitshot.desktop.tray import TrayIcon

    return TrayIcon(controller)


def _make_window(
    url: str,
    hidden: bool,
    on_hide: Callable[[], None],
    on_unavailable: Callable[[str], None],
    icon: str | None,
    theme: str,
) -> WindowLike:
    from functools import partial

    from kitshot.desktop.app_window import WindowProcess, window_command

    window = WindowProcess(
        url,
        hidden=hidden,
        on_hide=on_hide,
        on_unavailable=on_unavailable,
        command=partial(window_command, icon=icon, theme=theme),
    )
    window.start()
    return window


def _window_icon(data_dir: Path) -> str | None:
    """Kitshot's .ico for the window's title bar and taskbar button, on Windows."""
    if os.name != "nt":
        return None
    from kitshot.desktop.app_icon import write_ico

    try:
        return str(write_ico(data_dir / "app"))
    except OSError as exc:
        logger.warning("window: no icon of its own: %s", exc)
        return None


def _startup_switch(
    data_dir: Path, config: Path | None, *, os_name: str | None = None
) -> StartupSwitch | None:
    """Prepare the Windows launcher and, when its folder is known, the Startup shortcut."""
    if (os_name or os.name) != "nt":
        return None
    from kitshot.desktop import shortcuts

    try:
        app = shortcuts.this_app(data_dir, config)
    except OSError as exc:
        logger.warning("could not prepare the Windows launcher and startup shortcut: %s", exc)
        return None
    folder = shortcuts.windows_folders().get("startup")
    return shortcuts.StartupShortcut(folder, app) if folder else None


def _open_browser(url: str) -> None:
    import webbrowser

    webbrowser.open(url)


def _can_update_here(os_name: str = os.name, root: Path | None = None) -> bool:
    """Update now works on Windows, in a folder with Start.bat that is not a git checkout."""
    from kitshot.setup import update

    root = root if root is not None else sys.modules[__name__].PROJECT_ROOT
    return os_name == "nt" and (root / "Start.bat").is_file() and not update.is_checkout(root)


def _start_update() -> None:
    """`Start.bat --update` in a console of its own: it waits for Kitshot to quit."""
    from kitshot.platform import procs

    root = sys.modules[__name__].PROJECT_ROOT
    procs.start_console(str(root / "Start.bat"), "--update", cwd=str(root))


def hold_app_mutex(os_name: str = os.name) -> Callable[[], None]:
    """Hold APP_MUTEX on Windows and return a callback that closes its handle."""
    if os_name != "nt":
        return lambda: None
    import ctypes
    from ctypes import wintypes

    try:
        # A kernel32 of our own, so these prototypes (a HANDLE, not ctypes' default int)
        # change nothing for other users of ctypes.windll.kernel32.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.CreateMutexW(None, False, APP_MUTEX)
    except (OSError, AttributeError) as exc:
        logger.warning("the app mutex could not be created: %s", exc)
        return lambda: None
    if not handle:
        logger.warning("the app mutex could not be created")
        return lambda: None

    def release() -> None:
        kernel32.CloseHandle(handle)

    return release


def show_error(title: str, text: str) -> None:
    """A message box on Windows (a top-most error box: there is no console to read);
    elsewhere the text on stderr."""
    if os.name == "nt":
        import ctypes

        flags = 0x10 | 0x10000 | 0x40000  # MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST
        try:
            ctypes.windll.user32.MessageBoxW(None, text, title, flags)  # type: ignore[attr-defined]
            return
        except (OSError, AttributeError):
            pass
    if sys.stderr is not None:
        print(f"{title}: {text}", file=sys.stderr, flush=True)


@dataclass
class Shell:
    """The window, the tray and this PC's services that `run` uses; the tests give fakes."""

    make_tray: Callable[[AppController], TrayLike] = _make_tray
    make_window: MakeWindow = _make_window
    startup: Callable[[Path, Path | None], StartupSwitch | None] = _startup_switch
    open_browser: Callable[[str], object] = _open_browser
    show_error: Callable[[str, str], None] = show_error
    can_update: Callable[[], bool] = _can_update_here
    start_update: Callable[[], None] = _start_update


class LogStream(io.TextIOBase):
    """A text stream whose lines go to a logger: stdout and stderr when there is no console
    (pythonw.exe), so they reach the log file."""

    def __init__(self, log: logging.Logger, level: int) -> None:
        super().__init__()
        self._log = log
        self._level = level
        self._lock = threading.Lock()
        self._buffer = ""
        self._busy = threading.local()

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        if getattr(self._busy, "on", False):  # a handler writing back into us: drop it
            return len(text)
        self._busy.on = True
        try:
            with self._lock:
                self._buffer += text
                *lines, self._buffer = self._buffer.split("\n")
            for line in lines:
                if line.strip():
                    self._log.log(self._level, "%s", line.rstrip("\r"))
        finally:
            self._busy.on = False
        return len(text)

    def flush(self) -> None:
        with self._lock:
            rest, self._buffer = self._buffer, ""
        if rest.strip():
            self._log.log(self._level, "%s", rest.rstrip("\r"))


def has_console() -> bool:
    """Start.bat closes its console after launching pythonw.exe or kitshot-app.exe.
    Other launchers need both stdout and stderr to use the console."""
    from kitshot.desktop.app_exe import APP_EXE

    if PureWindowsPath(sys.executable or "").name.lower() in ("pythonw.exe", APP_EXE):
        return False
    return sys.stdout is not None and sys.stderr is not None


def output_to_log() -> None:
    """Send stdout and stderr to the "kitshot" logger (so to data/logs/kitshot.log)."""
    sys.stdout = LogStream(logging.getLogger("kitshot.stdout"), logging.INFO)
    sys.stderr = LogStream(logging.getLogger("kitshot.stderr"), logging.WARNING)


class Refresher:
    """Every second: the tray shows the controller's view, the new notifications, and a second
    start's request to open the window is answered."""

    def __init__(
        self,
        controller: AppController,
        tray: TrayLike,
        data_dir: Path,
        *,
        every: float | None = None,
    ) -> None:
        self.controller = controller
        self.tray = tray
        self.data_dir = data_dir
        self.every = REFRESH_SECONDS if every is None else every
        self._queued: list[Notice] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def announce(self, notice: Notice) -> None:
        """A notification of our own (no WebView2, the window hidden), shown at the next tick."""
        with self._lock:
            self._queued.append(notice)

    def tick(self) -> None:
        from kitshot.desktop.instance import take_open_request

        if take_open_request(self.data_dir):
            logger.info("a second start asked for the dashboard")
            self.controller.open()
        self.tray.show(self.controller.view())
        with self._lock:
            queued, self._queued = self._queued, []
        for notice in queued + self.controller.notices():
            logger.info("notice: %s: %s", notice.title, notice.message)
            self.tray.notify(notice)

    def _main(self) -> None:
        while not self._stop.wait(self.every):
            try:
                self.tick()
            except Exception as exc:
                logger.error("tray refresh failed", exc_info=exc)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._main, name="kitshot-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(5)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of `kitshot app` and `kitshot tray`."""
    parser.add_argument("--port", type=int, help="port (default: ui.port in the settings)")
    parser.add_argument("--paused", action="store_true", help="start with the worker paused")
    parser.add_argument(
        "--minimized", action="store_true", help="app: start in the tray, without the window"
    )


@dataclass
class Started:
    """What `run` started, for the tests to look at."""

    controller: AppController | None = None
    window: WindowLike | None = None
    tray: TrayLike | None = None
    url: str | None = None
    notices: list[Notice] = field(default_factory=list)
    install_update: Callable[[], None] | None = None
    """Update now's hook, as given to the web app (Windows, not a git checkout)."""


def run(
    mode: str,
    args: argparse.Namespace,
    *,
    source_factory: Callable[[], DataSource] | None = None,
    gpu: Gpu | None = None,
    shell: Shell | None = None,
    started: Started | None = None,
) -> int:
    """`kitshot app` (mode "app") or `kitshot tray` (mode "tray"), until Quit. Raises on a
    failure while starting (`main` shows it); returns 0 after Quit, and when another Kitshot
    app was asked to open its window instead."""
    from kitshot.platform.locking import LockBusy, installation_lock

    root = sys.modules[__name__].PROJECT_ROOT
    if (root / ".git").exists() or not (root / "Start.bat").is_file():
        return _run(mode, args, source_factory, gpu, shell, started)
    with ExitStack() as stack:
        try:
            stack.enter_context(installation_lock(root, app=True))
        except LockBusy as exc:
            raise RuntimeError(
                "Kitshot is updating. Start the app after the update finishes."
            ) from exc
        if (root / "data" / "update-recovery" / "pending.json").exists():
            raise RuntimeError(
                "An update was interrupted. Run Start.bat to repair the installation."
            )
        return _run(mode, args, source_factory, gpu, shell, started)


def _run(
    mode: str,
    args: argparse.Namespace,
    source_factory: Callable[[], DataSource] | None,
    gpu: Gpu | None,
    shell: Shell | None,
    started: Started | None,
) -> int:
    from kitshot.desktop import instance
    from kitshot.desktop.app_controller import AppController, Notice
    from kitshot.desktop.app_window import NO_WEBVIEW2
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_saved_settings, load_settings
    from kitshot.runtime.composition import (
        DEFAULT_BROWSE,
        CannotStart,
        ServerStartError,
        ServerThread,
        build_runtime,
        pictures_notice_enabled,
        port_answers,
    )
    from kitshot.runtime.dependencies import Gpu
    from kitshot.runtime.logging import log_to_file

    shell = shell or Shell()
    started = started if started is not None else Started()
    config: Path | None = args.config
    paths = load_settings(defaults_path=config).paths
    lock = instance.InstanceLock(paths.data_dir)
    if not lock.acquire():
        # Another Kitshot app runs: it opens its window. Nothing is written to its log file.
        instance.request_open(paths.data_dir)
        if instance.wait_taken(paths.data_dir):
            print("Kitshot is running already: its window was asked to open.", flush=True)
            return 0
        raise CannotStart(
            "Kitshot is running already, but it did not answer within"
            f" {instance.ANSWER_SECONDS:.0f} s. If it is still starting, wait a moment and"
            " try again; if it seems stuck, end it in Task Manager and start Kitshot again."
        )
    log_path = log_to_file(paths.data_dir)
    release_mutex = hold_app_mutex()
    console = has_console()
    if not console:
        output_to_log()
    logger.info("Kitshot %s starting (pid %d)", mode, os.getpid())
    rt = None
    window: WindowLike | None = None
    tray: TrayLike | None = None
    refresher: Refresher | None = None
    server: ServerThread | None = None
    controller: AppController | None = None
    tray_ready: Future[Refresher] = Future()
    try:
        conn = db.connect(paths.db_path)
        try:
            settings = load_settings(conn, defaults_path=config)
        finally:
            conn.close()
        want_window = mode == "app"
        notices: list[Notice] = []
        window_gone = threading.Event()
        window_lock = threading.Lock()
        opening: Future[None] | None = None

        def browse_in_window(start: str | None, title: str | None = None) -> str | None:
            from kitshot.setup import folder_setup

            if window is not None and not window_gone.is_set():
                return window.browse(start)  # pywebview's folder dialog takes no title
            if not folder_setup.dialog_available():
                return None
            return folder_setup.browse(start, title=title)

        rt = build_runtime(
            settings,
            gpu or Gpu(),
            inline_source=source_factory,
            config=config,
            port=args.port,
            paused=args.paused,
            browse=browse_in_window if want_window else DEFAULT_BROWSE,
            echo_stderr=console,
        )
        server = ServerThread(rt.app, rt.host, rt.port)
        try:
            server.start()
        except ServerStartError as exc:
            # A connect to an unused loopback port waits for its timeout on Windows.
            # Binding the server already checks the port; probe only to explain a failure.
            if port_answers(rt.host, rt.port):
                raise CannotStart(
                    f"Another program already answers at {rt.url} (kitshot serve, perhaps). Close"
                    " it and start Kitshot again."
                ) from exc
            raise

        def announce(notice: Notice, *, browser: bool = False) -> None:
            # The child may report a missing WebView2 or be closed while the parent is
            # still starting. Deliver each event once the tray is ready, even if the
            # child reported it synchronously inside make_window.
            def deliver(ready: Future[Refresher]) -> None:
                if ready.cancelled() or controller is None or controller.quitting:
                    return
                ready.result().announce(notice)
                if browser:
                    shell.open_browser(rt.url)

            tray_ready.add_done_callback(deliver)

        said_hidden = False

        def on_hide() -> None:
            nonlocal said_hidden
            if not said_hidden:
                said_hidden = True
                announce(
                    Notice(
                        "hidden",
                        "Kitshot is still running",
                        "It goes on drawing in the background. Open the dashboard or Quit from"
                        " the tray icon.",
                    )
                )

        def on_unavailable(reason: str) -> None:
            with window_lock:
                if window_gone.is_set() or (controller is not None and controller.quitting):
                    return
                window_gone.set()
            text = f"{reason}, so Kitshot has no window of its own: the dashboard opens in your"
            text += " browser."
            if reason == NO_WEBVIEW2:
                text += f" Install WebView2 from {WEBVIEW2_URL}."
            notice = Notice("setup", "Dashboard in the browser", text)
            notices.append(notice)
            announce(notice, browser=True)

        # The window, worker and sync processes may all run from this launcher.
        startup = shell.startup(paths.data_dir, config)

        def make_window(theme: str) -> WindowLike:
            return shell.make_window(
                rt.url,
                False,
                on_hide,
                on_unavailable,
                _window_icon(paths.data_dir),
                theme,
            )

        if want_window and not args.minimized:
            started.window = window = make_window(settings.display.theme)
        rt.start()
        print(f"Log: {log_path}", flush=True)
        print(f"Kitshot UI at {rt.url}  (Quit is in the tray icon's menu)", flush=True)
        logger.info("Kitshot %s: UI at %s", mode, rt.url)

        def open_dashboard() -> None:
            nonlocal window, opening
            with window_lock:
                if controller is None or controller.quitting or opening is not None:
                    return
                active = None if window_gone.is_set() else window
                create = want_window and window is None and not window_gone.is_set()
                if create:
                    opening = Future()
            if create:
                try:
                    theme = load_saved_settings(config).display.theme
                    if controller.quitting:
                        return
                    # The factory may call on_unavailable synchronously. Never hold
                    # the ownership lock while calling into the native host.
                    candidate = make_window(theme)
                    if controller.quitting:
                        candidate.destroy()
                        return
                    window = started.window = candidate
                    if window.starts == 0:
                        on_unavailable("the window process could not be started")
                except Exception as exc:
                    logger.error("could not open the dashboard window", exc_info=exc)
                    on_unavailable("the window could not be started (the log says why)")
                finally:
                    with window_lock:
                        assert opening is not None
                        opening.set_result(None)
                        opening = None
            elif active is not None:
                active.show()
            else:
                shell.open_browser(rt.url)

        def close_shell() -> None:
            # Quit bars any new Open. Keep the instance lock and tray until a
            # factory already in flight has handed back the host that Quit owns.
            with window_lock:
                pending_open = opening
            if pending_open is not None:
                pending_open.result()
            if refresher is not None:
                refresher.stop()
            if window is not None:
                window.destroy()
            if tray is not None:
                tray.stop()

        controller = AppController(
            worker=rt.worker,
            syncer=rt.syncer,
            poller=rt.poller,
            open_dashboard=open_dashboard,
            quit_steps=[*rt.stop_steps(), ("web server", server.stop)],
            on_quit_done=close_shell,
            startup=startup,
            updates=rt.updates,
            pictures_notice=lambda: pictures_notice_enabled(paths.db_path, config),
        )
        if shell.can_update():
            quitting_for_update = controller

            def install_update() -> None:
                shell.start_update()
                logger.info("Update now: Start.bat --update started; quitting")
                threading.Timer(UPDATE_QUIT_DELAY, quitting_for_update.quit).start()

            rt.context.install_update = install_update
            started.install_update = install_update
        tray = shell.make_tray(controller)
        refresher = Refresher(controller, tray, paths.data_dir)
        refresher.start()
        tray_ready.set_result(refresher)
        started.controller, started.tray, started.url = controller, tray, rt.url
        started.notices = notices
        # The tray has this process's main thread; the window runs in a process of its own.
        tray.run()
        # The loop also ends without Quit (Windows logging off): stop everything the same way.
        controller.quit()
        if not controller.wait_quit(QUIT_WAIT_SECONDS):
            logger.error("quitting did not finish within %.0f s", QUIT_WAIT_SECONDS)
        logger.info("Kitshot %s quit", mode)
        return 0
    except BaseException:
        tray_ready.cancel()
        # Started parts must not outlive a failure: the worker process holds the card.
        if controller is not None:
            controller.quit()
            controller.wait_quit(QUIT_WAIT_SECONDS)
        else:
            _stop_quietly(rt, server, window)
        raise
    finally:
        if refresher is not None:
            refresher.stop()
        if rt is not None:
            rt.stop_updates()
        release_mutex()
        lock.release()


def _stop_quietly(rt: Any, server: Any, window: WindowLike | None) -> None:
    steps = rt.stop_steps() if rt is not None else []
    if server is not None:
        steps.append(("web server", server.stop))
    if window is not None:
        steps.append(("window", window.destroy))
    for name, step in steps:
        try:
            step()
        except Exception as exc:
            logger.error("stopping the %s failed", name, exc_info=exc)


def _log_file() -> Path | None:
    for handler in logger.handlers:
        name = getattr(handler, "baseFilename", None)
        if name:
            return Path(name)
    return None


def report_crash(exc: BaseException, show: Callable[[str, str], None] = show_error) -> Path:
    """Write the failure to the log (or, before there is one, to FALLBACK_LOG) and show it in
    a message box with the log's path. Returns the path written to."""
    path = _log_file()
    if path is not None:
        logger.error("Kitshot could not start", exc_info=exc)
    else:
        text = "".join(traceback.format_exception(exc))
        path = sys.modules[__name__].FALLBACK_LOG
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ERROR Kitshot could not start\n")
                f.write(text)
        except OSError:
            import tempfile

            path = Path(tempfile.gettempdir()) / "kitshot-error.log"
            with path.open("a", encoding="utf-8") as f:
                f.write(text)
    show("Kitshot could not start", f"{explain(exc)}\n\nThe details are in:\n{path}")
    return path


def explain(exc: BaseException) -> str:
    """The failure in plain words where it is a known one."""
    from_runtime = type(exc).__name__ in ("CannotStart", "ServerStartError", "SettingsError")
    if from_runtime:
        return str(exc)
    if isinstance(exc, ModuleNotFoundError) and exc.name in ("pystray", "webview", "clr"):
        if os.name != "nt":
            return (
                f"Kitshot's window and tray icon need Windows ({exc.name} is installed there"
                " only). Here, run `kitshot serve` and open the dashboard in a browser."
            )
        return (
            f"{exc.name} is not installed. Start Kitshot with Start.bat, which installs what is"
            " missing (or run `uv sync --inexact` in Kitshot's folder)."
        )
    if isinstance(exc, ModuleNotFoundError):
        return (
            f"A part of Kitshot is missing ({exc.name}). Start Kitshot with Start.bat, which"
            " installs what is missing."
        )
    return f"{type(exc).__name__}: {exc}"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kitshot.desktop", description="Kitshot's window and tray icon"
    )
    parser.add_argument("--config", type=Path, help="defaults file (default: config/default.toml)")
    sub = parser.add_subparsers(dest="mode", required=True)
    add_arguments(sub.add_parser("app", help="the dashboard in a window, with a tray icon"))
    add_arguments(sub.add_parser("tray", help="the tray icon; the dashboard in the browser"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, shell: Shell | None = None) -> int:
    """`kitshot-app.exe -m kitshot.desktop app|tray` (or pythonw.exe): no console, and a
    message box if starting fails."""
    shell = shell or Shell()
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        if exc.code and not has_console():
            shell.show_error("Kitshot", f"Not a Kitshot command: {' '.join(argv or sys.argv[1:])}")
        return int(exc.code or 0)
    try:
        if has_console():
            from kitshot.platform.output import utf8_output

            utf8_output(sys.stdout, sys.stderr)
        return run(args.mode, args, shell=shell)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - a window-less program must say why it ended
        report_crash(exc, shell.show_error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
