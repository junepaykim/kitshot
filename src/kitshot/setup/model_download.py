"""Resumable model download child process and parent controller.

Rendering stays offline; only `kitshot models --child` clears the offline flags. The child emits
JSON lines on stdout: plan, current file, byte progress and completion or error.

The UI or CLI obtains consent for a cache destination and a set of missing files. The child
reconstructs the catalog from the named model keys and verifies that plan before transfer.
After an interruption the Hub starts a fresh temporary file for each missing file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from kitshot.core.settings_values import CUTOUT_MODEL
from kitshot.platform import procs
from kitshot.platform.pipes import JsonWriter, drain_lines
from kitshot.setup.model_catalog import (
    ModelFile,
    files_for,
    gigabytes,
    missing,
    total_size,
    unique_files,
)

if TYPE_CHECKING:
    from kitshot.setup.models import ConfiguredModelsStatus, DownloadPlan, HubCache, ModelsStatus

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


class DownloadPlanChanged(ValueError):
    """The approved files or destination cannot be used for this transfer."""


def _validate_model_keys(model_keys: Sequence[str]) -> None:
    if not model_keys or len(set(model_keys)) != len(model_keys):
        raise ValueError("the download needs distinct model keys")
    if len(model_keys) > 1 and CUTOUT_MODEL in model_keys:
        raise ValueError("background removal files require a separate download")
    for key in model_keys:
        files_for(key)


def approved_files(
    model_keys: Sequence[str], cache: HubCache | None = None
) -> tuple[ModelFile, ...]:
    """Reconstruct an approved plan from catalog keys only."""
    _validate_model_keys(model_keys)
    from kitshot.setup.models import HubCache, hub_cache_root, selected_files

    cache = cache or HubCache(hub_cache_root())
    return unique_files(f for model in model_keys for f in selected_files(model, cache))


def manifest_id(
    root: Path, files: Sequence[ModelFile], *, required: Sequence[ModelFile] | None = None
) -> str:
    """Identify the destination and missing files, optionally binding the full required catalog."""
    payload = {"version": 1, "cache": str(root.absolute()), "files": [asdict(f) for f in files]}
    if required is not None:
        payload.update(version=2, required=[asdict(f) for f in required])
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_child(
    out: TextIO,
    *,
    files: Sequence[ModelFile],
    cache: HubCache | None = None,
    fetch: Callable[[ModelFile], None] | None = None,
    interval: float = PROGRESS_SECONDS,
    approved_manifest: str | None = None,
) -> int:
    """Download the catalog's missing files serially after verifying any approved plan."""
    if cache is None:
        from kitshot.setup.models import HubCache, hub_cache_root

        cache = HubCache(hub_cache_root())
    writer = JsonWriter()

    def send(message: dict[str, Any]) -> None:
        writer.send(out, message)

    files = unique_files(files)
    if approved_manifest is None:
        from kitshot.setup import model_catalog
        from kitshot.setup.models import selected_files

        # The older direct child entry point passes the static upstream list.
        # Refuse an unconfirmed transfer if that is no longer the selected variant.
        for model in model_catalog.COMPACT_PINS:
            if files == model_catalog.files_for(model) and files != selected_files(model, cache):
                send({"type": "error", "message": "confirm the compact model download first"})
                return 1
    todo = missing(files, cache.has)
    total = total_size(todo)
    cutout = files == files_for(CUTOUT_MODEL)
    if cutout and approved_manifest is None:
        send({"type": "error", "message": "confirm the background removal download first"})
        return 1
    compact = any(f.filename.endswith("/manifest.json") for f in files)
    if compact and approved_manifest is None:
        send({"type": "error", "message": "confirm the compact model download first"})
        return 1
    if approved_manifest is not None:
        from kitshot.setup.models import SPACE_MARGIN, free_space

        accepted = {manifest_id(cache.root, todo, required=files)}
        if not compact and not cutout:
            accepted.add(manifest_id(cache.root, todo))
        if approved_manifest not in accepted:
            send(
                {
                    "type": "error",
                    "message": "the model files or cache changed; check the download again",
                }
            )
            return 1
        free = free_space(cache.root)
        if todo and free is not None and free < total + SPACE_MARGIN:
            send(
                {
                    "type": "error",
                    "message": f"not enough free space for {gigabytes(total)} in {cache.root}",
                }
            )
            return 1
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
        # A Hub reference change can make a previously cached file disappear during a fetch.
        approved = set(todo)
        # The pinned cutout transfer needs fresh consent if its single fetch did not complete.
        retry = (
            [] if cutout and approved_manifest is not None else [f for f in left if f in approved]
        )
        if retry:
            retry_fetch = hf_fetch if fetch is None else fetch
            for f in retry:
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
    """The download child entry point. The controller supplies the keys and cache environment."""
    return procs.cli_command(program, "models", "--child", config=config)


@dataclass
class DownloadStatus:
    running: bool = False
    model: str | None = None
    """The key for a single-model transfer, including the optional cutout model."""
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
    model_keys: tuple[str, ...] = ()
    """The ordered keys for the active or most recent transfer."""

    @property
    def percent(self) -> int:
        if self.finished:
            return 100
        if not self.total_bytes:
            return 0
        return min(100, int(100 * self.done_bytes / self.total_bytes))


class ModelDownload:
    """Start one download child and keep aggregate progress for the dashboard."""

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
        self._operations = threading.Lock()
        self._status = DownloadStatus()
        self._child: subprocess.Popen[str] | None = None
        self._stopping = False
        self._thread: threading.Thread | None = None

    def status(self) -> DownloadStatus:
        with self._lock:
            s = self._status
            return DownloadStatus(**{**vars(s), "log": list(s.log)})

    @contextmanager
    def idle_guard(self) -> Iterator[bool]:
        """Exclude download starts while an idle cache operation is in progress."""
        with self._operations:
            with self._lock:
                idle = not self._status.running
            yield idle

    def start(self, model: str) -> bool:
        """Start a single-model transfer for legacy callers that obtain consent separately."""
        if model == CUTOUT_MODEL:
            raise DownloadPlanChanged("confirm the background removal download first")
        return self._start((model,))

    def start_approved(
        self, snapshot: ModelsStatus | ConfiguredModelsStatus | DownloadPlan
    ) -> bool:
        """Start the approved snapshot, or return False while a transfer is running.

        For a proposed style, pass the plan returned by validate_download_plan after consent.
        A changed cache raises DownloadPlanChanged. The child rechecks files and disk space.
        """
        from kitshot.setup.models import ConfiguredModelsStatus, DownloadPlan

        full_manifest = isinstance(snapshot, DownloadPlan)
        if isinstance(snapshot, DownloadPlan):
            snapshot = snapshot.snapshot
        keys = (
            snapshot.active_models
            if isinstance(snapshot, ConfiguredModelsStatus)
            else (snapshot.model,)
        )
        return self._start(keys, snapshot, full_manifest=full_manifest)

    def _start(
        self,
        keys: tuple[str, ...],
        snapshot: ModelsStatus | ConfiguredModelsStatus | None = None,
        *,
        full_manifest: bool = False,
    ) -> bool:
        from kitshot.setup.models import HubCache, hub_cache_root, status

        _validate_model_keys(keys)  # refuse invalid keys before starting a process
        with self.idle_guard() as idle:
            if not idle:
                return False
            try:
                env = self._child_env()
            except (OSError, ValueError) as exc:
                raise DownloadPlanChanged(
                    "the model cache could not be checked; check the download again"
                ) from exc
            command = list(self._command)
            if snapshot is not None:
                root = snapshot.cache.absolute()
                if hub_cache_root(env).absolute() != root:
                    raise DownloadPlanChanged("the model cache changed; check the download again")
                env["HF_HUB_CACHE"] = str(root)
                if keys == (CUTOUT_MODEL,):
                    current = status(CUTOUT_MODEL, HubCache(root))
                    if current.files != snapshot.files or current.missing != snapshot.missing:
                        raise DownloadPlanChanged(
                            "the cutout files changed; check the download again"
                        )
                    if not current.ready and not current.enough_space:
                        raise DownloadPlanChanged("not enough free space; check the download again")
                    full_manifest = True
                compact = any(f.filename.endswith("/manifest.json") for f in snapshot.files)
                manifest = manifest_id(
                    root,
                    snapshot.missing,
                    required=snapshot.files if full_manifest or compact else None,
                )
                command.extend(("--approved-manifest", manifest))
            else:
                command.append("--frozen-cache")
            model = keys[0] if len(keys) == 1 else None
            command.extend(("--model", model) if model is not None else ("--child-models", *keys))
            with self._lock:
                self._status = DownloadStatus(
                    running=True,
                    model=model,
                    model_keys=keys,
                    started=datetime.now().strftime("%H:%M:%S"),
                )
                self._stopping = False
                self._thread = threading.Thread(
                    target=self._run,
                    args=(command, env, snapshot is not None),
                    name="kitshot-models",
                    daemon=True,
                )
                self._thread.start()
        return True

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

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

    def _run(self, command: list[str], env: dict[str, str], require_done: bool) -> None:
        try:
            child = procs.popen_json(
                command,
                detached=False,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        except Exception as exc:  # noqa: BLE001 - report the child launch failure
            self._update(running=False, error=f"the download could not be started: {exc}")
            self._on_done()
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
            if code != 0:
                s.finished = False
                if not s.error:
                    last = tail[-1] if tail else f"exit code {code}"
                    s.error = f"the download stopped ({last})"
            elif require_done and not s.finished and not s.error:
                s.error = "the download exited without reporting completion"
            s.running = False
            s.log = tail[-5:]
        self._on_done()


def wait_and_print(
    download: ModelDownload,
    plan: str | ModelsStatus | ConfiguredModelsStatus | DownloadPlan,
    out: TextIO,
    *,
    every: float = 2.0,
) -> DownloadStatus:
    """Start the download and print aggregate progress until it ends."""
    try:
        started = download.start(plan) if isinstance(plan, str) else download.start_approved(plan)
    except DownloadPlanChanged as exc:
        return DownloadStatus(error=str(exc))
    if not started:
        return DownloadStatus(error="another model download is already running")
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
