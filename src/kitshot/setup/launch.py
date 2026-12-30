"""Start.bat's activation and setup decisions, exposed as `kitshot launch`.

`--open-running` runs before uv sync to avoid replacing files in use: exit 0 means the
running app accepted activation, 1 means no app, and 4 means an app did not answer.
Normal launch installs the optional native wheel, then offers the configured image models'
missing files after showing their combined size and obtaining consent. Fresh installations
with the default model choices defer this step to the dashboard's hardware recommendation,
including restarts while that choice is pending. Either step may fail without blocking
startup (exit 0); declining models leaves the dashboard's download option available.
Incomplete plans selecting compact model files also defer to the dashboard for terms review.

Unreadable settings produce a plain error (exit 2). Converting a copied WSL folder path
to Windows form requires confirmation and preserves the local file's other text.
Output is also written to `--log`, except download progress.

On Windows it last points the installer's shortcuts, which start Start.bat, at the app
itself (desktop.shortcuts.refresh); a failure there is only a warning.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import tomllib
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import TextIO

from kitshot.desktop import instance
from kitshot.platform import fm_paths, platform_info
from kitshot.platform.platform_info import Kind

LOG_LIMIT = 1_000_000
"""start.log is renamed to start.log.1 when it is larger than this."""
_PROGRESS = re.compile(r"^\s+\d+%")

OPENED, NOT_RUNNING, NO_ANSWER = 0, 1, 4


class Tee:
    """A text stream that writes to the console and appends to the log (progress lines to
    the console only)."""

    def __init__(self, console: TextIO | None, log: TextIO | None) -> None:
        self.console = console
        self.log = log
        self._line = ""

    def write(self, text: str) -> int:
        if self.console is not None:
            self.console.write(text)
        if self.log is not None:
            self._line += text
            *lines, self._line = self._line.split("\n")
            for line in lines:
                if not _PROGRESS.match(line):
                    self.log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
        return len(text)

    def flush(self) -> None:
        if self.console is not None:
            self.console.flush()
        if self.log is not None:
            self.log.flush()


def open_log(path: Path | None) -> TextIO | None:
    """Append to the log, after setting a large one aside; None if it cannot be written."""
    if path is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > LOG_LIMIT:
            path.replace(path.with_name(path.name + ".1"))
        return path.open("a", encoding="utf-8")
    except OSError:
        return None


def open_running(data_dir: Path, out: TextIO, *, timeout: float | None = None) -> int:
    """If the app runs, ask it to open its window (exit codes in the module docstring)."""
    if not instance.held_elsewhere(data_dir):
        return NOT_RUNNING
    instance.request_open(data_dir)
    if instance.wait_taken(data_dir, timeout):
        print("Kitshot is running already: its window opens.", file=out, flush=True)
        return OPENED
    print(
        "Kitshot is running already, but it did not answer. If it is still starting, wait a"
        " moment and start it again; if it seems stuck, end it in Task Manager.",
        file=out,
        flush=True,
    )
    return NO_ANSWER


def prepare(
    out: TextIO,
    *,
    native_step: Callable[[TextIO], int],
    models_step: Callable[[TextIO], int],
) -> int:
    """The steps after `uv sync`; 0, as the app can start without either (docstring)."""
    print("Kitshot: checking the Rust extension and the model files.", file=out, flush=True)
    if _step(native_step, out) != 0:
        print(
            "Warning: the prebuilt Rust extension is not installed; Kitshot runs the same"
            " without it, a little slower to publish.",
            file=out,
            flush=True,
        )
    result = _step(models_step, out)
    if result is None:
        print("Cannot inspect model cache. Check the model folder and retry.", file=out, flush=True)
    elif result != 0:
        print(
            "The models are not downloaded yet. The dashboard offers the download; until then"
            " no pictures are drawn.",
            file=out,
            flush=True,
        )
    return 0


def _step(step: Callable[[TextIO], int], out: TextIO) -> int | None:
    """Return the step's exit code, or None when it failed before reporting a result."""
    from kitshot.persistence.db import UnsupportedSchemaError
    from kitshot.persistence.db_backup import BackupError

    try:
        return step(out)
    except (BackupError, UnsupportedSchemaError):
        raise
    except Exception as exc:  # noqa: BLE001 - the app can start without this step
        print(f"Warning: {type(exc).__name__}: {exc}", file=out, flush=True)
        return None


def asker(out: TextIO, read: Callable[[], str] = input) -> Callable[[str], str]:
    """The model download's question, asked on the console and written to the log too."""

    def ask(question: str) -> str:
        out.write(question)
        out.flush()
        answer = read()
        if getattr(out, "log", None) is not None:
            out.log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} answer: {answer!r}\n")  # type: ignore[attr-defined]
        return answer

    return ask


def wsl_paths(local: Path, kind: Kind) -> dict[str, tuple[str, str]]:
    """On Windows, the local file's `[paths]` keys written as WSL sees them (`/mnt/c/...`),
    each with its Windows form. Empty elsewhere, and when the file is missing or unreadable."""
    if kind != "windows":
        return {}
    try:
        data = tomllib.loads(local.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    paths = data.get("paths")
    found: dict[str, tuple[str, str]] = {}
    for key, value in paths.items() if isinstance(paths, dict) else []:
        if isinstance(value, str) and (windows := fm_paths.windows_path_of_wsl(value)):
            found[key] = (value, windows)
    return found


def data_dir_of(
    config: Path | None,
    out: TextIO,
    *,
    kind: Kind,
    ask: Callable[[str], str],
    interactive: Callable[[], bool],
) -> Path | None:
    """The data folder from the settings; None, after saying why, when they cannot be read.
    A WSL path in the local file is offered in Windows's form first (module docstring)."""
    from kitshot.persistence.settings import SettingsError, load_settings, local_label, local_path
    from kitshot.setup import folder_setup

    try:
        return load_settings(defaults_path=config).paths.data_dir
    except SettingsError as exc:
        error = exc
    local = local_path(config)
    found = wsl_paths(local, kind)
    if found and interactive():
        print(f"{local_label(config)} names a folder as WSL sees it:", file=out)
        for key, (old, new) in found.items():
            print(f"  {key} = {old}\n  on Windows: {new}", file=out)
        answer = ask("Write it in Windows's form (it works on WSL too)? [Y/n] ")
        if answer.strip().lower() in ("", "y", "yes"):
            try:
                for key, (_, new) in found.items():
                    folder_setup.write_local_path(local, key, new)
                data_dir = load_settings(defaults_path=config).paths.data_dir
            except (folder_setup.LocalFileError, OSError, SettingsError) as exc:
                error = exc
            else:
                print(f"Written in {local_label(config)}.", file=out, flush=True)
                return data_dir
    print(f"Kitshot's settings cannot be read: {error}", file=out, flush=True)
    return None


def refresh_shortcuts(
    data_dir: Path, config: Path | None, out: TextIO, *, os_name: str | None = None
) -> None:
    """Point Kitshot shortcuts for Start.bat or pythonw.exe at the current app launcher."""
    import os

    if (os_name or os.name) != "nt":
        return
    from kitshot.desktop import shortcuts
    from kitshot.locations import PROJECT_ROOT

    try:
        folders = shortcuts.windows_folders()
        app = shortcuts.this_app(data_dir, config)
        links = shortcuts.app_shortcuts(
            folders, program=app.program, root=app.root, icon=app.icon, config=app.config
        )
        if folders.get("startup"):
            links.append(
                shortcuts.startup_shortcut(
                    folders["startup"],
                    program=app.program,
                    root=app.root,
                    icon=app.icon,
                    config=app.config,
                )
            )
        earlier = (
            str(PROJECT_ROOT / "Start.bat"),
            shortcuts.pythonw_beside(sys.executable),
        )
        replacing = [t for t in earlier if t.lower() != app.program.lower()]
        done = shortcuts.refresh(links, replacing)
    except Exception as exc:  # noqa: BLE001 - the shortcuts still start Start.bat
        print(f"Warning: the shortcuts were not updated: {exc}", file=out, flush=True)
        return
    for path in done:
        print(f"Shortcut    {path} now starts Kitshot directly", file=out, flush=True)


def cmd_launch(args: argparse.Namespace, out: TextIO) -> int:
    """`kitshot launch` (module docstring)."""
    from kitshot.persistence import db
    from kitshot.persistence.db_backup import BackupError
    from kitshot.persistence.settings import (
        load_model_cache_dir,
        load_saved_settings,
        load_settings,
        read_model_onboarding,
    )
    from kitshot.setup import model_catalog, models
    from kitshot.setup import operations as setup_operations

    log = open_log(args.log)
    tee = Tee(out, log)

    def interactive() -> bool:
        return sys.stdin is not None and sys.stdin.isatty()

    try:
        if args.open_running:
            # Settings it cannot read are the next step's to explain: only the log hears it.
            data_dir = data_dir_of(
                args.config,
                Tee(None, log),
                kind=platform_info.current(),
                ask=input,
                interactive=lambda: False,
            )
            return NOT_RUNNING if data_dir is None else open_running(data_dir, tee)
        data_dir = data_dir_of(
            args.config,
            tee,
            kind=platform_info.current(),
            ask=asker(tee),
            interactive=interactive,
        )
        if data_dir is None:
            return 2

        db.validate_schema(load_settings(defaults_path=args.config).paths.db_path)

        def models_step(o: TextIO) -> int:
            settings = load_settings(defaults_path=args.config)
            pending_new = True
            if settings.paths.db_path.is_file():
                with closing(db.connect(settings.paths.db_path)) as conn:
                    settings = load_settings(conn, args.config)
                    state = read_model_onboarding(conn)
                    pending_new = state.origin == "new" and state.pending
            style = settings.style
            folder = load_model_cache_dir(args.config)
            shown = models.resolve_download_plan(style, model_cache_dir=folder)
            if (
                pending_new
                and style.model == "realvis"
                and style.staff_model == style.journalist_model == "same"
                and "style.model" not in settings.overridden
            ):
                print("The dashboard will recommend a model and offer the download.", file=o)
                return 0
            pins = {
                f for key in style.active_models() for f in model_catalog.COMPACT_PINS.get(key, ())
            }
            terms_message = (
                "Review the compact model terms and confirm the download on the dashboard."
            )
            if pins.intersection(shown.snapshot.files):
                if shown.snapshot.ready:
                    print("All model files are here; nothing to download.", file=o)
                    return 0
                print(terms_message, file=o)
                return 3
            cache = models.HubCache(shown.snapshot.cache)
            env = models.cache_env(folder)
            env["HF_HUB_CACHE"] = str(cache.root)

            def confirm(question: str) -> str:
                answer = asker(o)(question)
                # The next scan compares missing files before transfer gets control.
                models.validate_worker_cache_dir(folder)
                return answer

            def transfer(
                snapshot: models.ModelsStatus | models.ConfiguredModelsStatus,
            ) -> models.DownloadStatus:
                current_style = load_saved_settings(args.config).style
                current_folder = load_model_cache_dir(args.config)
                plan = models.resolve_download_plan(current_style, model_cache_dir=current_folder)
                current_pins = {
                    f
                    for key in current_style.active_models()
                    for f in model_catalog.COMPACT_PINS.get(key, ())
                }
                if current_pins.intersection(plan.snapshot.files):
                    return models.DownloadStatus(error=terms_message)
                if (
                    current_folder != folder
                    or plan.token != shown.token
                    or snapshot.cache != plan.snapshot.cache
                    or snapshot.files != plan.snapshot.files
                    or snapshot.missing != plan.snapshot.missing
                ):
                    return models.DownloadStatus(
                        error="the model choices, files or cache changed; check the download again"
                    )
                if not plan.snapshot.enough_space:
                    return models.DownloadStatus(
                        error="not enough free space; check the download again"
                    )
                return models.wait_and_print(
                    models.ModelDownload(env=env, config=args.config), plan, o
                )

            return setup_operations.prepare_models(
                model=style if len(style.active_models()) > 1 else style.model,
                download=True,
                confirmed=False,
                report=partial(print, file=o),
                ask=confirm,
                interactive=interactive,
                run_download=transfer,
                cache=cache,
                folder_tip=True,
            )

        code = prepare(
            tee,
            native_step=lambda o: setup_operations.prepare_native(
                install=True, report=partial(print, file=o)
            ),
            models_step=models_step,
        )
        refresh_shortcuts(data_dir, args.config, tee)
        return code
    except (BackupError, db.UnsupportedSchemaError) as exc:
        print(str(exc), file=tee, flush=True)
        return 2
    finally:
        tee.flush()
        if log is not None:
            log.close()
