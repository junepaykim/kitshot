"""Resumable model download child process and parent controller.

Rendering stays offline; only `kitshot models --child` clears the offline flags. The child emits
JSON lines on stdout: plan, current file, byte progress and completion or error.

The caller must obtain consent in the UI or CLI (including `--yes`) before starting a download,
for the model it names. Finished files are skipped. After an interruption the Hub starts a fresh
temporary file for each missing file.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from kitshot.platform import procs
from kitshot.platform.pipes import JsonWriter, drain_lines
from kitshot.setup.model_catalog import ModelFile, files_for, gigabytes, missing, total_size

if TYPE_CHECKING:
    from kitshot.setup.models import HubCache

logger = logging.getLogger("kitshot")

CHILD_ENV_DROP = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
CHILD_ENV = {
    "PYTHONIOENCODING": "utf-8",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
PROGRESS_SECONDS = 1.0
CACHE_RECHECK_DELAYS = (0.5, 1.0, 2.0)


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """The download process's environment: online (the offline switches dropped), quiet."""
    env = dict(os.environ if base is None else base)
    for name in CHILD_ENV_DROP:
        env.pop(name, None)
    env.update(CHILD_ENV)
    return env


def hf_fetch(f: ModelFile, on_bytes: Callable[[int], None] | None = None) -> None:
    """Download one file; report its reconstructed byte count for both HTTP and Xet."""
    for name in CHILD_ENV_DROP:  # read when huggingface_hub is imported
        os.environ.pop(name, None)
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    class FileProgress(tqdm):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**{**kwargs, "disable": True})

        def update(self, n: int = 1) -> None:
            self.n += n
            if on_bytes is not None:
                on_bytes(self.n)

        # Xet supplies network transfer separately from reconstructed file bytes.
        def update_transfer(self, n: int) -> None:
            pass

        def set_transfer_postfix_str(self, postfix: str, refresh: bool = False) -> None:
            pass

    options: dict[str, Any] = {}
    if f.sha256:
        from kitshot.setup.models import HubCache, hub_cache_root

        cache = HubCache(hub_cache_root())
        # The child only fetches missing/invalid files. Repair an existing corrupted blob.
        if cache.pinned_path(f).is_file() and not cache.has(f):
            options["force_download"] = True
    hf_hub_download(f.repo, f.filename, revision=f.revision, tqdm_class=FileProgress, **options)


def _missing_after_download(cache: HubCache, files: Sequence[ModelFile]) -> list[ModelFile]:
    """Give the cache time to expose the downloaded files through each repo's current main."""
    left = missing(files, cache.has)
    for delay in CACHE_RECHECK_DELAYS:
        if not left:
            break
        time.sleep(delay)
        left = missing(files, cache.has)
    return left


def run_child(
    out: TextIO,
    *,
    files: Sequence[ModelFile],
    cache: HubCache | None = None,
    fetch: Callable[[ModelFile], None] | None = None,
    interval: float = PROGRESS_SECONDS,
) -> int:
    """`kitshot models --child --model KEY`: download what is missing of `files` (that model's
    list), one file at a time, telling the parent on `out`. Returns the exit code: 0 when every
    file is there, 1 otherwise."""
    if cache is None:
        from kitshot.setup.models import HubCache, hub_cache_root

        cache = HubCache(hub_cache_root())
    writer = JsonWriter()

    def send(message: dict[str, Any]) -> None:
        writer.send(out, message)

    todo = missing(files, cache.has)
    total = total_size(todo)
    send({"type": "plan", "files": len(todo), "bytes": total})
    finished = 0
    last_report = 0.0

    def report(file_bytes: int) -> None:
        nonlocal last_report
        now = time.monotonic()
        if now - last_report >= interval:
            send({"type": "progress", "done": finished + min(file_bytes, f.size)})
            last_report = now

    try:
        for i, f in enumerate(todo, start=1):
            send({"type": "file", "index": i, "name": f.label, "size": f.size})
            if fetch is None:
                hf_fetch(f, report)
            else:
                fetch(f)
            finished += f.size
            send({"type": "progress", "done": finished})

        left = _missing_after_download(cache, files)
        if left:
            retry_fetch = hf_fetch if fetch is None else fetch
            for f in left:
                if not cache.has(f):
                    logger.warning("Retrying missing model file %s", f.label)
                    retry_fetch(f)
            left = _missing_after_download(cache, files)
    except BaseException as exc:  # noqa: BLE001 - say why, then end
        message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        send({"type": "error", "message": message[:1000]})
        return 1
    if left:
        names = ", ".join(f.label for f in left[:3])
        send({"type": "error", "message": f"still missing after the download: {names}"})
        return 1
    send({"type": "done", "bytes": total})
    return 0


def child_command(program: Sequence[str] | None = None, config: Path | None = None) -> list[str]:
    """The command line that starts the download process: this Python, unless `program`, with
    the parent's defaults file, so the child reads the same model folder (FEAT-015).
    `ModelDownload.start` adds `--model KEY`."""
    return procs.cli_command(program, "models", "--child", config=config)


@dataclass
class DownloadStatus:
    running: bool = False
    model: str | None = None
    """The `style.model` key whose files are (or were last) being downloaded."""
    started: str | None = None
    done_bytes: int = 0
    total_bytes: int = 0
    files: int = 0
    index: int = 0
    current: str | None = None
    error: str | None = None
    finished: bool = False
    """The last download ended with every file there."""
    log: list[str] = field(default_factory=list)

    @property
    def percent(self) -> int:
        if self.finished:
            return 100
        if not self.total_bytes:
            return 0
        return min(100, int(100 * self.done_bytes / self.total_bytes))


class ModelDownload:
    """The parent's side of the download: starts `kitshot models --child --model KEY`, reads
    its messages, keeps the status for the dashboard. One download at a time."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        on_done: Callable[[], Any] = lambda: None,
        env: dict[str, str] | None = None,
        cache_dir: Callable[[], Path | None] | None = None,
        config: Path | None = None,
    ) -> None:
        """`config`: the defaults file the child is given when no `command` is (`--config`)."""
        self._command = list(command) if command else child_command(config=config)
        self._on_done = on_done
        self._env = env
        self._cache_dir = cache_dir
        """The model folder (FEAT-015), asked again for each download; None: the
        environment's Hugging Face cache."""
        self._lock = threading.Lock()
        self._status = DownloadStatus()
        self._child: subprocess.Popen[str] | None = None
        self._stopping = False
        self._thread: threading.Thread | None = None

    def status(self) -> DownloadStatus:
        with self._lock:
            s = self._status
            return DownloadStatus(**{**vars(s), "log": list(s.log)})

    def start(self, model: str) -> bool:
        """Start downloading the files of `model` (a `style.model` key, the one the user agreed
        to) in the background; False if a download is running already."""
        files_for(model)  # a model with no list is refused before anything starts
        with self._lock:
            if self._status.running:
                return False
            self._status = DownloadStatus(
                running=True, model=model, started=datetime.now().strftime("%H:%M:%S")
            )
            self._stopping = False
        command = [*self._command, "--model", model]
        self._thread = threading.Thread(
            target=self._run, args=(command,), name="kitshot-models", daemon=True
        )
        self._thread.start()
        return True

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def stop(self) -> None:
        """End a running download on Quit. Completed files are reused on retry."""
        with self._lock:
            self._stopping = True  # a child not started yet is ended as soon as it is
            child = self._child
        if child is not None and child.poll() is None:
            child.kill()

    def _update(self, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._status, key, value)

    def receive(self, message: dict[str, Any]) -> None:
        """One message from the download process."""
        match message.get("type"):
            case "plan":
                self._update(total_bytes=int(message["bytes"]), files=int(message["files"]))
            case "file":
                self._update(index=int(message["index"]), current=str(message["name"]))
                logger.info("models: downloading %s", message["name"])
            case "progress":
                self._update(done_bytes=int(message["done"]))
            case "done":
                self._update(finished=True, current=None, done_bytes=int(message["bytes"]))
            case "error":
                self._update(error=str(message["message"]))
            case _:
                logger.warning("models: unknown message %r", message)

    def _child_env(self) -> dict[str, str]:
        from kitshot.setup.models import cache_env

        folder = self._cache_dir() if self._cache_dir is not None else None
        return child_env(cache_env(folder, self._env))

    def _run(self, command: list[str]) -> None:
        try:
            child = procs.popen_json(
                command,
                detached=False,
                stdin=subprocess.DEVNULL,
                env=self._child_env(),
            )
        except Exception as exc:  # noqa: BLE001 - an unreadable folder setting too
            self._update(running=False, error=f"the download could not be started: {exc}")
            return
        with self._lock:
            self._child = child
            if self._stopping:
                child.kill()
        tail: list[str] = []

        def drain() -> None:
            assert child.stderr is not None

            def receive(line: str) -> None:
                tail[:] = [*tail[-19:], line]
                logger.info("models: %s", line)

            drain_lines(child.stderr, receive)

        reader = threading.Thread(target=drain, name="kitshot-models-stderr", daemon=True)
        reader.start()
        assert child.stdout is not None
        for raw in child.stdout:
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                logger.info("models: %s", raw.rstrip())
                continue
            if isinstance(message, dict):
                try:
                    self.receive(message)
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("models: bad message %r (%s)", raw[:200], exc)
        code = child.wait()
        reader.join(5)
        with self._lock:
            self._child = None
            s = self._status
            if code != 0 and not s.error:
                last = tail[-1] if tail else f"exit code {code}"
                s.error = f"the download stopped ({last})"
            s.running = False
            s.log = tail[-5:]
        self._on_done()


def wait_and_print(
    download: ModelDownload, model: str, out: TextIO, *, every: float = 2.0
) -> DownloadStatus:
    """`kitshot models --download`: start it for `model` and print its progress until it
    ends."""
    download.start(model)
    shown = None
    while True:
        s = download.status()
        line = (
            f"  {s.percent:3d}%  {gigabytes(s.done_bytes)} of {gigabytes(s.total_bytes)}"
            f"  file {s.index} of {s.files}: {s.current}"
            if s.current
            else None
        )
        if line and line != shown:
            print(line, file=out, flush=True)
            shown = line
        if not s.running:
            return s
        time.sleep(every)
