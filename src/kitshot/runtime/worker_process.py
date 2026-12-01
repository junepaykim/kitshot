"""Supervise the GPU worker in a child process with a replaceable CUDA context.

After a fatal CUDA fault, restart the child: only a new process gets a fresh context.
Exiting releases GPU memory on Pause, Quit, FM27 startup and idle timeout. The pipe carries
one ASCII JSON object per line. Library stdout is redirected to stderr for parent logging.

Child stdout messages:

    {"type": "status", "status": {...}}       WorkerStatus without its log, after a change
    {"type": "line", "time": "HH:MM:SS", "text": "...", "level": "warning"}
                                               a Log page line; "level" only when not info
    {"type": "log", "level": 40, "text": "..."}   logger record, including traceback
    {"type": "generate-now-finished", "request_id": ID}   the scoped override expired
    {"type": "skip-result", "request_id": ID, "job": ID, "revision": REVISION, "applied": BOOL | null}
    {"type": "cpu-request", "session": ID, "id": N, "method": "...", "args": {...}}
    {"type": "exit", "reason": "...", "message": "..." | null, "job": {...} | null}

`exit` comes last; reasons are defined by runtime.contracts.ExitReason.

Commands from parent to child stdin:

    {"cmd": "pause" | "resume" | "wake" | "stop"}
    {"cmd": "generate-now", "career_id": ID, "request_id": ID}
    {"cmd": "skip", "job": ID, "revision": REVISION, "request_id": ID}
    {"cmd": "cpu-reply", "session": ID, "id": N, "result": ...}  or remote error fields

`pause`, `stop` and stdin EOF end the child at once during a GPU job, or let a publication
finish between jobs. A drawing interrupted by Pause is requeued for Resume. `skip`
(Phase 17m) queues job ID behind the rest of the queue if it is the one being drawn, says
`exit` with reason "skipped" and ends the child at once; the parent starts another, which draws
the next job. The queue remains in SQLite, shared with the parent and web app.

`WorkerProxy` implements runtime.contracts.WorkerControl, starts children unless paused and
holds worker.lock while active, and routes GPU requests to the persistent CPU companion.
Its independent CPU reader receives file completions, status and the final drain ack.
supervision.FailureHistory governs GPU backoff and job review.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sqlite3
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from queue import Queue
from typing import Any, TextIO
from uuid import uuid4

from kitshot.core.job_records import Job
from kitshot.core.kit_values import KitError, KitTable
from kitshot.core.settings_values import Settings
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, jobs, publication
from kitshot.pipeline.worker import WorkerBusy, worker_lock
from kitshot.platform import procs
from kitshot.platform.pipes import (  # noqa: F401 - also used from here by the tests and cli
    PIPE_POLL_SECONDS,
    JsonWriter,
    PipeLink,
    decode,
    encode,
    fd_lines,
    pipe_reader,
    protocol_streams,
)
from kitshot.platform.procs import describe_exit
from kitshot.render.renderer import Renderer, Tagger
from kitshot.runtime.companion_process import (
    DRAIN_TIMEOUT,
    SESSION_ENV,
    CompanionChild,
)
from kitshot.runtime.companion_rpc import (
    CompanionDisconnected,
    RemoteCompanion,
    Requests,
    exception_fields,
)
from kitshot.runtime.contracts import LOG_LEVELS, Exit, GenerateNow, LogLevel, LogLine, WorkerStatus
from kitshot.runtime.logging import LOG_LINES, PYTHON_LEVELS, stamp, utc_now
from kitshot.runtime.policy import BUSY_TIMEOUT_MS, SKIP_TIMEOUT
from kitshot.runtime.supervision import DEFAULT_POLICY, FailureHistory, RestartPolicy
from kitshot.runtime.worker_service import (
    PAUSED_EXIT,
    STOPPED_EXIT,
    WorkerService,
    current_queue_career,
)

STOP_TIMEOUT = 5.0
"""Quit waits this long for the worker process to end, then ends it. A process drawing a job
ends at once; one between jobs ends when a publication under way is done."""
RESPAWN_SECONDS = 1.0
"""The wait before a new worker process when the last one ended with nothing wrong (it freed
the GPU): a floor, so a child that keeps ending at once cannot spin."""
REAP_SECONDS = 10.0
"""How long a child whose output has closed (it is exiting) may take to end before it is
killed."""
COMPANION_RETRY_DELAYS = (1.0, 5.0, 30.0)
"""Seconds before each automatic retry after consecutive CPU companion failures."""
CHILD_ENV = {
    "PYTHONIOENCODING": "utf-8",
    "TQDM_DISABLE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
}
"""Keep progress bars out of the log file that receives the child's stderr."""

logger = logging.getLogger("kitshot")
child_logger = logging.getLogger("kitshot.child")
"""The parent writes the child's log records here, so they reach the same log file."""


def job_to_json(job: Job | None) -> dict[str, Any] | None:
    return None if job is None else dataclasses.asdict(job)


def job_from_json(data: dict[str, Any] | None) -> Job | None:
    if data is None:
        return None
    from kitshot.pipeline.draw_files import job_from_wire

    return job_from_wire(data)


_STATUS_FIELDS = (
    "state",
    "detail",
    "paused",
    "gpu_fault",
    "generate_now",
    "models_loaded",
    "done",
    "failed",
    "last_error",
)
_STATUS_EXTRAS = ("reason", "values", "since")
"""Phase 12c's reason code, its values and the time the state began; optional on reading."""


def status_to_json(status: WorkerStatus) -> dict[str, Any]:
    """The status without its log: log lines travel one by one."""
    data = {name: getattr(status, name) for name in (*_STATUS_FIELDS, *_STATUS_EXTRAS)}
    for name in ("cpu_stage", "cpu_pending", "cpu_pack_due", "cpu_last_error", "cpu_active_error"):
        if value := getattr(status, name):
            data[name] = value
    data["current"] = job_to_json(status.current)
    return data


def status_from_json(data: dict[str, Any]) -> WorkerStatus:
    return WorkerStatus(
        current=job_from_json(data.get("current")),
        log=(),
        reason=str(data.get("reason") or ""),
        values=dict(data.get("values") or {}),
        since=data.get("since"),
        cpu_stage=data.get("cpu_stage"),
        cpu_pending=int(data.get("cpu_pending", 0)),
        cpu_pack_due=bool(data.get("cpu_pack_due", False)),
        cpu_last_error=data.get("cpu_last_error"),
        cpu_active_error=data.get("cpu_active_error"),
        **{name: data[name] for name in _STATUS_FIELDS},
    )


def line_to_json(line: LogLine) -> dict[str, Any]:
    """A log line for the pipe; the level only when it is not "info"."""
    data: dict[str, Any] = {"type": "line", "time": line.time, "text": line.text}
    if line.level != "info":
        data["level"] = line.level
    return data


def line_from_json(data: dict[str, Any]) -> LogLine:
    level = data.get("level") or "info"
    return LogLine(
        str(data.get("time") or stamp()),
        str(data["text"]),
        level if level in LOG_LEVELS else "info",
    )


class ChildLink(PipeLink):
    """The child's runtime.contracts.Link implementation: messages to the parent."""

    def __init__(self, out: TextIO) -> None:
        super().__init__(out)
        self._last_status: dict[str, Any] | None = None

    def line(self, line: LogLine) -> None:
        self.send(line_to_json(line))

    def status(self, read: Callable[[], WorkerStatus]) -> None:
        # Read and send under one lock, so two threads cannot send in the wrong order.
        with self._lock:
            data = status_to_json(read())
            if data != self._last_status:
                self._last_status = data
                self.send({"type": "status", "status": data})

    def generate_now_finished(self, request_id: int) -> None:
        self.send({"type": "generate-now-finished", "request_id": request_id})

    def skip_result(self, request: str, job: int, revision: int, applied: bool | None) -> None:
        self.send(
            {
                "type": "skip-result",
                "request_id": request,
                "job": job,
                "revision": revision,
                "applied": applied,
            }
        )

    def exit(self, ex: Exit) -> None:
        self.send(
            {"type": "exit", "reason": ex.reason, "message": ex.message, "job": job_to_json(ex.job)}
        )


class _ForwardHandler(logging.Handler):
    """Sends the child's "kitshot" log records to the parent, tracebacks included."""

    def __init__(self, link: ChildLink) -> None:
        super().__init__(logging.INFO)
        self._link = link
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._link.send({"type": "log", "level": record.levelno, "text": self.format(record)})
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)


def _apply_skips(
    skips: Queue[dict[str, Any] | None],
    svc: WorkerService,
    exit_now: Callable[[int], Any],
    link: ChildLink | None,
) -> None:
    for message in iter(skips.get, None):
        job_id, revision = message.get("job"), message.get("revision")
        if not isinstance(job_id, int):
            continue
        acknowledge = None
        if link is not None and (request := message.get("request_id")):
            acknowledge = partial(link.skip_result, request, job_id, revision)
        try:
            skipped = svc.skip(job_id, exit_now, revision=revision, acknowledge=acknowledge)
        except Exception:
            logger.exception("Could not skip job %d", job_id)
            if acknowledge is not None:
                acknowledge(None)
        else:
            if not skipped:
                logger.info("worker process: job %d is not being drawn: no skip", job_id)


def _read_commands(
    commands: Iterable[str],
    svc: WorkerService,
    exit_now: Callable[[int], Any] = os._exit,
    link: ChildLink | None = None,
) -> None:
    # Keep Skip requests in arrival order while Pause and Quit can interrupt a stalled Skip.
    skips: Queue[dict[str, Any] | None] = Queue()
    threading.Thread(
        target=_apply_skips, args=(skips, svc, exit_now, link), name="kitshot-skips", daemon=True
    ).start()
    last_request_id = 0
    try:
        for raw in commands:
            message = decode(raw)
            match message.get("cmd") if message else None:
                case "pause":
                    svc.pause(exit_now)
                case "resume":
                    svc.resume()
                case "generate-now":
                    career_id, request_id = message.get("career_id"), message.get("request_id")
                    # Concurrent clicks can reach the pipe in the opposite order.
                    if (
                        type(career_id) is int
                        and type(request_id) is int
                        and request_id > last_request_id
                    ):
                        last_request_id = request_id
                        svc.generate_now(career_id, request_id)
                case "wake":
                    svc.wake()
                case "skip":
                    skips.put(message)
                case "stop":
                    break
                case _:
                    logger.warning("worker process: not a command: %r", raw[:200])
    except (OSError, ValueError):
        pass  # the pipe broke: the parent is gone
    finally:
        skips.put(None)
    svc.stop_now(exit_now)


def _route_replies(
    commands: Iterable[str], requests: Requests, controls: Queue[str | None], link: ChildLink
) -> None:
    # Deliver CPU replies even while another thread is handling a control command.
    try:
        for raw in commands:
            message = decode(raw)
            if message and message.get("cmd") == "cpu-reply":
                requests.receive(message)
            else:
                controls.put(raw)
    finally:
        link.send({"type": "input-closed"})
        requests.disconnect()
        controls.put(None)


def serve_child(
    settings: Settings,
    *,
    defaults_path: Path | None,
    renderer_factory: Callable[[str], Renderer],
    tagger_factory: Callable[[], Tagger],
    fm_check: Callable[[], bool | None],
    commands: Iterable[str],
    out: TextIO,
    generate_now: bool = False,
    kits: KitTable | None = None,
    models_ready: Callable[[str], bool] | None = None,
    exit_now: Callable[[int], Any] = os._exit,
) -> Exit:
    """`kitshot worker`: run the worker loop, talking to the parent, until it ends. Returns
    why it ended, as told to the parent. Pause and Quit while a job is drawn call `exit_now`."""
    link = ChildLink(out)
    handler = _ForwardHandler(link)
    saved = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        if kits is None:
            try:
                kits = load_kits(
                    data_dir=settings.paths.data_dir,
                    install_dir=settings.paths.fm_install_dir,
                )
            except KitError as exc:
                ex = Exit("crashed", f"kits: {exc}")
                link.exit(ex)
                return ex
        remote = None
        if session := os.environ.get(SESSION_ENV):
            requests = Requests(link.send, session)
            remote = RemoteCompanion(requests, settings.paths.data_dir)
            controls: Queue[str | None] = Queue()
            threading.Thread(
                target=_route_replies,
                args=(commands, requests, controls, link),
                name="kitshot-replies",
                daemon=True,
            ).start()
            commands = iter(controls.get, None)
        svc = WorkerService(
            settings.paths.db_path,
            renderer_factory=renderer_factory,
            tagger_factory=tagger_factory,
            defaults_path=defaults_path,
            kits=kits,
            fm_check=fm_check,
            generate_now=generate_now,
            link=link,
            companion=remote,
            models_ready=models_ready,
        )
        reader = threading.Thread(
            target=_read_commands,
            args=(commands, svc, exit_now, link),
            name="kitshot-commands",
            daemon=True,
        )
        reader.start()
        svc.run()
        ex = svc.exit or Exit("stopped")
        link.exit(ex)
        return ex
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved[0])
        logger.propagate = saved[1]


def worker_command(program: Sequence[str] | None = None, config: Path | None = None) -> list[str]:
    """The command line that starts `kitshot worker`: this Python, unless `program` says."""
    return procs.cli_command(program, "worker", config=config)


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


class WorkerProxy:
    """The GPU worker in a child process, with WorkerService's public methods."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        db_path: Path,
        start_paused: bool = False,
        policy: RestartPolicy | None = None,
        stop_timeout: float = STOP_TIMEOUT,
        companion_command: Sequence[str] | None = None,
        drain_timeout: float = DRAIN_TIMEOUT,
        clock: Callable[[], float] = time.monotonic,
        echo_stderr: bool = True,
    ) -> None:
        self._command = list(command)
        config = Path(command[command.index("--config") + 1]) if "--config" in command else None
        self._cpu_command = (
            list(companion_command)
            if companion_command is not None
            else procs.cli_command(None, "companion", config=config)
        )
        self._cpu: CompanionChild | None = None
        self._cpu_dead = threading.Event()
        self._cpu_revision = 0
        self._cpu_completed = 0
        self._cpu_done = self._cpu_failed = 0
        self._polled_done = self._polled_failed = 0
        self._unconfirmed: dict[str, tuple[int, int]] = {}
        self._cpu_stage: str | None = None
        self._cpu_pending = 0
        self._cpu_pack_due = False
        self._cpu_error: str | None = None
        self._cpu_active_error: str | None = None
        self._finalizer_error: str | None = None  # identifies this GPU session's error exit
        self._cpu_failures = 0
        self._session = ""
        self._skip_lock = threading.Lock()
        self._skip_requests: dict[tuple[str, int, int], Future[bool | None]] = {}
        self._drain_timeout = drain_timeout
        self.db_path = db_path
        self._failures = FailureHistory(policy if policy is not None else DEFAULT_POLICY)
        self.stop_timeout = stop_timeout
        self._clock = clock
        self._echo_stderr = echo_stderr
        self._lock = threading.Lock()
        self._writer = JsonWriter()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._stop_deadline = 0.0
        self._reap_requested = threading.Event()
        self._gpu_stop: threading.Thread | None = None
        self._thread: threading.Thread | None = None
        self._child: subprocess.Popen[str] | None = None
        self._child_status: WorkerStatus | None = None
        self._log: deque[LogLine] = deque(maxlen=LOG_LINES)
        self._stderr_tail: deque[str] = deque(maxlen=20)
        self._paused = start_paused
        self._state = "paused" if start_paused else "starting"
        self._detail = ""
        self._reason = self._state
        self._values: dict[str, Any] = {}
        self._since: str | None = utc_now()
        self._restart_at: float | None = None
        self._generate_now: GenerateNow | None = None
        self._last_request_id = 0
        self._done = 0
        self._failed = 0
        self._last_error: str | None = None
        self.starts = 0
        """Worker processes started so far."""

    def pause(self) -> None:
        with self._lock:
            self._paused = True
            self._restart_at = None
            if self._child is None and self._state not in ("error", "gpu-fault"):
                self._mark("paused", "", "paused")
        if not self._send("pause"):
            self.log("Paused.")
        self._wake.set()

    def resume(self) -> bool:
        """Go on drawing: the child goes on, or a new one starts."""
        with self._lock:
            self._paused = False
            self._last_error = None
            self._cpu_failures = 0
            self._restart_at = None
            self._starting_again()
        if not self._send("resume"):
            self.log("Resumed.")
        self._wake.set()
        return True

    def generate_now(self, career_id: int | None = None) -> bool:
        """Deliver this click to the running child, or keep it for the next child."""
        if career_id is None:
            career_id = current_queue_career(self.db_path)
            if career_id is None:
                return False
        with self._lock:
            self._last_request_id += 1
            request = GenerateNow(career_id, self._last_request_id)
            self._generate_now = request
            if self._pending_finalizer_error() or self._cpu_failures > len(COMPANION_RETRY_DELAYS):
                return True  # Deliver this request when Resume opens a fresh retry budget.
            child = self._child
            self._paused = False
            self._restart_at = None
            self._starting_again()
        if not self._send_to(child, "generate-now", **dataclasses.asdict(request)):
            self.log("Generate now: drawing the whole queue, every group, even if FM27 is running.")
        self._wake.set()
        return True

    def wake(self) -> None:
        """Look at the queue now rather than at the next poll."""
        self._send("wake")

    def skip(self, job_id: int, *, revision: int | None = None) -> bool | None:
        """Skip current (Phase 17m, D8): the child queues the job behind the rest and ends at
        once, and another starts (`_after`). False if that job is not the one drawn now; the
        child checks again, so a job that finished meanwhile is left alone. None means the
        result is unknown, including when the acknowledgement arrives after the timeout."""
        deadline = time.monotonic() + SKIP_TIMEOUT

        def time_left() -> float:
            return max(0.0, deadline - time.monotonic())

        if not self._lock.acquire(timeout=time_left()):
            return None
        try:
            child = self._child
            status = self._child_status if child is not None else None
            job = status.current if status else None
            if (
                job is None
                or job.id != job_id
                or (revision is not None and job.revision != revision)
            ):
                return False
            key = (uuid4().hex, job.id, job.revision)
            fields: dict[str, Any] = {"job": job.id, "revision": job.revision}
            result: Future[bool | None] | None = None
            if self._cpu is not None:
                fields["request_id"] = key[0]
                result = Future()
                with self._skip_lock:
                    self._skip_requests[key] = result
        finally:
            self._lock.release()

        delivered: Future[bool] = Future()

        def deliver() -> None:
            # A full stdin can stall both its writer and anyone waiting for the writer lock.
            if not self._writer.lock.acquire(timeout=time_left()):
                delivered.set_result(False)
                return
            try:
                delivered.set_result(self._send_to(child, "skip", **fields))
            finally:
                self._writer.lock.release()

        try:
            threading.Thread(target=deliver, name="kitshot-send-skip", daemon=True).start()
            if not delivered.result(timeout=time_left()):
                return None
            if result is None:  # Older endpoints report success by exiting as skipped.
                return True
            return result.result(timeout=time_left())
        except TimeoutError:
            return None
        finally:
            if result is not None:
                with self._skip_lock:
                    self._skip_requests.pop(key, None)

    def _starting_again(self) -> None:
        """Caller holds the lock: the user asked to draw. After the restarts were given up,
        the count of failures starts afresh."""
        if self._state == "gpu-fault":
            self._failures.clear()
        if self._child is None:
            self._mark("starting", "starting the worker process", "starting")

    def _pending_finalizer_error(self) -> str | None:
        """Caller holds the lock. Resume clears the pending error before the child may exit."""
        return self._finalizer_error if self._last_error == self._finalizer_error else None

    def status(self) -> WorkerStatus:
        with self._lock:
            child = self._child_status if self._child is not None else None
            pack_due = self._cpu_pack_due
            if child is not None:
                state, detail, current = child.state, child.detail, child.current
                models, done, failed = child.models_loaded, child.done, child.failed
                last_error = self._last_error or child.last_error
                if self._cpu is None:
                    # A child can own its publisher. Retain known companion intent across
                    # startup, before a replacement has connected to the supervisor.
                    pack_due = pack_due or child.cpu_pack_due
                reason, values, since = child.reason, child.values, child.since
            else:
                state, detail, current = self._state, self._detail_now(), None
                models, done, failed, last_error = False, 0, 0, self._last_error
                reason, values, since = self._reason, dict(self._values), self._since
                if self._state == "restarting" and self._restart_at is not None:
                    values["seconds"] = round(max(0.0, self._restart_at - self._clock()))
            return WorkerStatus(
                state=state,
                detail=detail,
                current=current,
                paused=self._paused,
                gpu_fault=False,  # a new process can always be started
                generate_now=self._generate_now is not None,
                generate_now_career_id=self._generate_now.career_id if self._generate_now else None,
                models_loaded=models,
                done=self._done + (self._cpu_done if self._cpu is not None else done),
                failed=self._failed + (self._cpu_failed if self._cpu is not None else failed),
                cpu_stage=self._cpu_stage,
                cpu_pending=self._cpu_pending,
                cpu_pack_due=pack_due,
                cpu_last_error=self._cpu_error,
                cpu_active_error=self._cpu_active_error,
                last_error=last_error,
                log=tuple(self._log),
                reason=reason,
                values=values,
                since=since,
            )

    def log(self, line: str, level: LogLevel = "info") -> None:
        """A line for the Log page and the log file; warnings and errors pass their level."""
        with self._lock:
            self._log.append(LogLine(stamp(), line, level))
        logger.log(PYTHON_LEVELS.get(level, logging.INFO), "%s", line)

    @property
    def child_pid(self) -> int | None:
        with self._lock:
            return self._child.pid if self._child is not None else None

    def _detail_now(self) -> str:
        if self._state == "restarting" and self._restart_at is not None:
            left = max(0.0, self._restart_at - self._clock())
            return f"{self._detail}; a new worker process starts in {left:.0f} s"
        return self._detail

    def _send(self, cmd: str, **fields: Any) -> bool:
        """Send a command to the child; False if there is none to send it to."""
        with self._lock:
            child = self._child
        return self._send_to(child, cmd, **fields)

    def _send_to(self, child: subprocess.Popen[str] | None, cmd: str, **fields: Any) -> bool:
        if child is None or child.stdin is None:
            return False
        try:
            self._writer.send(child.stdin, {"cmd": cmd, **fields})
        except (OSError, ValueError):
            return False
        return True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._main, name="kitshot-supervisor", daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        """Signal Quit before other services finish. Prevent the supervisor spawning another child."""
        with self._lock:
            if self._stop.is_set():
                return
            self._stop_deadline = time.monotonic() + self.stop_timeout
            self._stop.set()
            child = self._child
            current = self._child_status.current if self._child_status is not None else None
            if child is not None:
                sender = threading.Thread(
                    target=self._send_to,
                    args=(child, "stop"),
                    name="kitshot-send-stop",
                    daemon=True,
                )
                sender.start()
                self._gpu_stop = threading.Thread(
                    target=self._wait_for_stop,
                    args=(child, sender),
                    name="kitshot-gpu-stop-deadline",
                    daemon=True,
                )
                self._gpu_stop.start()
        self._wake.set()
        if child is not None and current is not None:
            self.log(f"Quit: {current.name} is drawn again at the next start.")

    def _stop_time_left(self) -> float:
        return max(0.0, self._stop_deadline - time.monotonic())

    def _wait_for_stop(self, child: subprocess.Popen[str], sender: threading.Thread) -> None:
        # Reap when stop() is called or the original Quit deadline expires. Give the
        # stop command time to flush within that same budget if the pipe is full.
        self._reap_requested.wait(self._stop_time_left())
        sender.join(self._stop_time_left())
        try:
            child.wait(timeout=self._stop_time_left())
        except subprocess.TimeoutExpired:
            child.kill()
            self.log(
                f"The worker process did not stop within {self.stop_timeout:g} s; ended it.",
                "warning",
            )

    def stop(self, timeout: float | None = None) -> None:
        """Request Quit and reap the child, allowing an in-flight publication time to finish."""
        self.request_stop()
        if self._gpu_stop is not None:
            self._reap_requested.set()
            self._gpu_stop.join()
        if self._thread is not None:
            self._thread.join(timeout)

    def _main(self) -> None:
        try:
            while not self._stop.is_set():
                with self._lock:
                    paused = self._paused
                if paused:
                    self._wake.wait()
                    self._wake.clear()
                    continue
                with ExitStack() as session:
                    try:
                        session.enter_context(worker_lock(self.db_path.parent))
                    except WorkerBusy:
                        with self._lock:
                            if self._paused:
                                continue
                            self._mark(
                                "waiting", "another Kitshot worker is running", "other_worker"
                            )
                        self._wake.wait(RESPAWN_SECONDS)
                        self._wake.clear()
                        continue
                    except OSError as exc:
                        error = f"Could not acquire worker.lock: {exc}"
                        with self._lock:
                            self._paused = True
                            self._last_error = error
                            self._mark("error", error, "paused_error", error=error)
                        self.log(error, "error")
                        continue
                    self._supervise()
        except Exception as exc:
            logger.error("worker supervisor crashed", exc_info=exc)
            with self._lock:
                self._paused = True
                self._last_error = f"the worker supervisor crashed: {type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._mark("stopped", "the worker has stopped", "stopped")

    def _supervise(self) -> None:
        """Hold worker.lock across GPU replacements and the final CPU drain."""
        try:
            while not self._stop.is_set():
                if self._cpu_dead.is_set():
                    self._companion_failure()
                with self._lock:
                    if self._paused:
                        return
                    wait = self._restart_at - self._clock() if self._restart_at is not None else 0.0
                if wait > 0:
                    self._wake.wait(wait)
                    self._wake.clear()
                    continue
                self._run_child()
        finally:
            self._close_cpu()
            with self._lock:
                if error := self._pending_finalizer_error():
                    self._restart_at = None
                    self._mark("error", error, "paused_error", error=error)

    def _drain_time_left(self, deadline: float | None) -> float:
        return self._drain_timeout if deadline is None else max(0.0, deadline - self._clock())

    def _close_cpu(self, deadline: float | None = None) -> None:
        cpu = self._cpu
        if cpu is None:
            self._cpu_dead.clear()
            return
        try:
            self._accept_poll(
                cpu.close(self._drain_time_left(deadline), abandon=self._stop.is_set()), report=True
            )
        except (OSError, TimeoutError, RuntimeError, subprocess.TimeoutExpired) as exc:
            message = f"CPU companion drain incomplete: {type(exc).__name__}: {exc}"
            self.log(message, "error")
            self._recover_cpu_state()
            with self._lock:
                self._cpu_error = message
                self._cpu_active_error = message
        finally:
            with self._lock:
                self._done += self._cpu_done
                self._failed += self._cpu_failed
                self._cpu_done = self._cpu_failed = self._cpu_pending = 0
                self._cpu_revision = 0
                self._cpu_completed = 0
                self._polled_done = self._polled_failed = 0
                self._unconfirmed.clear()
                self._cpu_stage = None
                self._cpu = None
            self._cpu_dead.clear()

    def _recover_cpu_state(self) -> None:
        # A finalizer can die after COMMIT and before reporting the outcome. Only the
        # unconfirmed masters (bounded by the tickets) could add to the last full poll.
        with self._lock:
            masters = tuple(self._unconfirmed.values())
            done, failed = self._polled_done, self._polled_failed
        pack_due = True  # Keep the notice pending until publication can be confirmed.
        try:
            # Cleanup has spent its drain budget. Read committed state without waiting for
            # another database owner or running startup migrations under worker.lock.
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as conn:
                pack_due = publication.worker_due(conn)
                for job_id, revision in masters:
                    row = conn.execute(
                        "SELECT status FROM jobs WHERE id=? AND revision=?", (job_id, revision)
                    ).fetchone()
                    if row is not None:
                        done += int(row[0] == "done")
                        failed += int(row[0] == "failed")
        except (OSError, sqlite3.Error):
            logger.warning("Could not reconcile interrupted companion state", exc_info=True)
        with self._lock:
            self._cpu_pack_due = pack_due
            self._cpu_done = max(self._cpu_done, done)
            self._cpu_failed = max(self._cpu_failed, failed)

    def _observe(self, state: dict) -> None:
        with self._lock:
            if state["revision"] < self._cpu_revision:
                return
            self._cpu_revision = state["revision"]
            self._cpu_stage = state["stage"]
            self._cpu_pending = state["pending"]
            self._cpu_pack_due = state.get("pack_due", False)
            self._cpu_error = state["error"] or self._cpu_error
            self._cpu_active_error = state.get("active_error")
            completed = state.get("completed", 0)
            if completed > self._cpu_completed:
                self._cpu_completed = completed
                self._cpu_failures = 0
            self._cpu_done = max(self._cpu_done, state["done"])
            self._cpu_failed = max(self._cpu_failed, state["failed"])

    def _accept_poll(self, state: dict, *, report: bool = False) -> None:
        self._observe(state)
        reported = {f"{o['job']['id']}:{o['job']['revision']}" for o in state["outcomes"]}
        with self._lock:
            if state["errors"]:
                # The GPU can exit after requesting this poll and before seeing its reply.
                # Retain the pause across replacement, even when the poll was relayed.
                item = state["errors"][0]
                self._finalizer_error = f"Job {item['job_id']}: {item['error']}"
                self._last_error = self._finalizer_error
                self._paused = True
            self._polled_done, self._polled_failed = state["done"], state["failed"]
            outstanding = set(state["ticket_ids"]) - reported
            self._unconfirmed = {
                key: job for key, job in self._unconfirmed.items() if key in outstanding
            }
        if report:
            for outcome in state["outcomes"]:
                self.log(f"{outcome['job']['name']}: {outcome['message']}")
            for item in state["errors"]:
                self.log(f"Job {item['job_id']}: {item['error']}", "error")
            for pack in state["published"]:
                self.log(f"Published {pack['written']} picture(s); {pack['mapped']} mapped.")
            if state["pending"] == 0 and any(
                p["written"] and p["active"] for p in state["published"]
            ):
                from kitshot.pipeline.publish import RELOAD_HINT

                self.log(RELOAD_HINT)

    def _lost_cpu(self) -> None:
        self._cpu_dead.set()
        with self._lock:
            gpu = self._child
        if gpu is not None and gpu.poll() is None:
            gpu.kill()
        self._wake.set()

    def _relay(self, message: dict) -> None:
        """Forward only the live GPU epoch. Candidate completions may arrive in any order."""
        with self._lock:
            child, session = self._child, self._session
            suspended = self._paused or self._stop.is_set()
        if message["session"] != session or child is None:
            return
        method = message["method"]
        if suspended and method in ("try_claim", "admit_mask"):
            self._send_to(child, "cpu-reply", session=session, id=message["id"], result=None)
            return
        if suspended and method == "start_mask":
            # Pause or Quit crossed the reply granting the GPU a mask reservation.
            method = "cancel_mask"
        if self._cpu is None:
            try:
                self._cpu = CompanionChild(
                    self._cpu_command,
                    self.db_path,
                    disconnected=self._lost_cpu,
                    state_changed=self._observe,
                    log=self.log,
                    echo_stderr=self._echo_stderr,
                )
            except OSError as exc:
                error = f"Could not start CPU companion: {exc}"
                self.log(error, "error")
                with self._lock:
                    self._cpu_error = self._cpu_active_error = error
                self._lost_cpu()
                return
        args = message["args"]
        if method == "master":
            job = args["record"]["job"]
            with self._lock:
                self._unconfirmed[args["claim"]] = (job["id"], job["revision"])
        try:
            future = self._cpu.requests.request(method, **args)
        except ConnectionError:
            # The request channel can close before the companion's EOF callback runs.
            self._lost_cpu()
            return

        def reply(f: Future) -> None:
            fields = {"session": session, "id": message["id"]}
            try:
                fields["result"] = f.result()
                if method == "poll":
                    self._accept_poll(fields["result"])
            except CompanionDisconnected:
                self._lost_cpu()
                return
            except Exception as exc:  # noqa: BLE001 - propagate the original CPU failure
                fields.update(exception_fields(exc))
            self._send_to(child, "cpu-reply", **fields)

        future.add_done_callback(reply)

    def _spawn(self) -> subprocess.Popen[str]:
        return procs.popen_json(
            self._command,
            detached=True,  # Ctrl+C belongs to the parent, which sends "stop".
            env={**os.environ, **CHILD_ENV, SESSION_ENV: self._session},
        )

    def _run_child(self) -> None:
        try:
            # Reserve the first write before exposing the child to Pause and other commands.
            with self._writer.lock:
                with self._lock:
                    # A companion that died between GPU processes had no child to terminate.
                    if self._stop.is_set() or self._paused or self._cpu_dead.is_set():
                        return
                    self._session = uuid4().hex
                    child = self._spawn()
                    request = self._generate_now
                    self._child, self._child_status = child, None
                    self._finalizer_error = None
                    self._restart_at = None
                    self._mark("starting", "starting the worker process", "starting")
                    self.starts += 1
                if request is not None:
                    self._send_to(child, "generate-now", **dataclasses.asdict(request))
        except OSError as exc:
            logger.exception("could not start the worker process")
            text = f"could not start the worker process: {exc}"
            self._failed_child(text, None, text, "spawn")
            return
        logger.info("worker process %d started: %s", child.pid, " ".join(child.args))
        reader = threading.Thread(
            target=procs.drain_to_log,
            args=(child, self._stderr_tail, child_logger.info, "stderr: "),
            kwargs={"echo": self._echo_stderr},
            name="kitshot-child-stderr",
            daemon=True,
        )
        reader.start()
        ended: dict[str, Any] | None = None
        assert child.stdout is not None
        for raw in child.stdout:
            message = decode(raw)
            if message is None:
                logger.warning("worker process: not a message: %r", raw[:200])
                continue
            try:
                if message.get("type") == "cpu-request":
                    self._relay(message)
                elif message.get("type") == "exit":
                    ended = message
                else:
                    self._receive(message)
            except Exception as exc:  # noqa: BLE001 - a bad message must not end the supervisor
                logger.warning("worker process: bad message %r (%s)", raw[:200], exc)
        code = self._reap(child)
        reader.join(5)
        procs.close_streams(child.stdin, child.stdout, child.stderr)
        with self._lock:
            last = self._child_status
            if last is not None and self._cpu is None:
                self._done += last.done
                self._failed += last.failed
            self._child, self._child_status = None, None
            with self._skip_lock:
                unanswered, self._skip_requests = self._skip_requests, {}
            if self._cpu is not None:
                self._mark("waiting", "Finishing background work.", "draining")
        for request in unanswered.values():
            request.set_result(None)
        logger.info("worker process %d ended (%s)", child.pid, describe_exit(code))
        if code == STOPPED_EXIT and not self._stop.is_set():
            # Input EOF also ends a session, including if only the GPU pipe closed.
            self.request_stop()
        reason = ended.get("reason") if ended else None
        if self._cpu_dead.is_set():
            self._companion_failure()
            if reason != "fault":
                return  # Losing the companion itself terminates an otherwise healthy GPU.
        elif self._cpu is not None and not self._stop.is_set():
            if code == PAUSED_EXIT or reason in ("paused", "error", "crashed"):
                # Requeue interrupted draws and drain accepted work under one shutdown deadline.
                self._close_cpu()
            else:
                deadline = self._clock() + self._drain_timeout
                try:
                    # On replacement only fence file ownership. A cutout can keep running.
                    self._cpu.requests.request("fence").result(self._drain_time_left(deadline))
                    poll = self._cpu.requests.request("poll")
                    self._accept_poll(poll.result(self._drain_time_left(deadline)), report=True)
                except (OSError, RuntimeError, TimeoutError, sqlite3.OperationalError):
                    self._companion_failure(deadline)
                    if reason not in (None, "fault"):
                        return  # A clean GPU exit needs only the companion's retry policy.
                    # The GPU faulted or crashed before the supervisor tried to fence it.
        self._after(ended, code, last.current if last else None)

    def _companion_failure(self, deadline: float | None = None) -> None:
        self._close_cpu(deadline)
        message = "CPU companion stopped unexpectedly."
        with self._lock:
            if self._stop.is_set():
                return
            self._cpu_failures += 1
            if self._paused:
                self._mark("paused", "", "paused")
            elif self._cpu_failures > len(COMPANION_RETRY_DELAYS):
                message += (
                    f" Drawing paused after {self._cpu_failures} consecutive CPU failures."
                    " The queue is kept. Press Resume to try again."
                )
                self._paused = True
                self._restart_at = None
                self._last_error = message
                self._mark("error", message, "paused_error", error=message)
            else:
                delay = COMPANION_RETRY_DELAYS[self._cpu_failures - 1]
                message += f" Restarting workers from committed state in {delay:g} s."
                self._restart_at = self._clock() + delay
                self._mark("starting", message, "starting")
        self.log(message, "error")

    def _receive(self, message: dict[str, Any]) -> None:
        match message.get("type"):
            case "status":
                status = status_from_json(message["status"])
                with self._lock:
                    if status.state == "stopped" and self._cpu is not None:
                        status = dataclasses.replace(
                            status,
                            state="waiting",
                            detail="Finishing background work.",
                            reason="draining",
                        )
                    self._child_status = status
            case "skip-result":
                key = (message["request_id"], message["job"], message["revision"])
                with self._skip_lock:
                    request = self._skip_requests.pop(key, None)
                if request is not None:
                    applied = message.get("applied")
                    request.set_result(applied if isinstance(applied, bool) else None)
            case "input-closed":
                self.request_stop()
            case "generate-now-finished":
                with self._lock:
                    if (
                        self._generate_now is not None
                        and self._generate_now.request_id == message.get("request_id")
                    ):
                        self._generate_now = None
            case "line":
                line = line_from_json(message)
                with self._lock:
                    self._log.append(line)
            case "log":
                child_logger.log(int(message["level"]), "%s", message["text"])
            case _:
                logger.warning("worker process: unknown message %r", message)

    def _reap(self, child: subprocess.Popen[str]) -> int:
        """The exit code; a child that keeps running after closing its output is ended."""
        return procs.wait_or_kill(child, timeout=REAP_SECONDS)

    def _after(self, ended: dict[str, Any] | None, code: int | None, current: Job | None) -> None:
        reason = ended.get("reason") if ended else None
        if code == PAUSED_EXIT:
            self.log("Paused.")
            reason = "paused"
        if self._stop.is_set():
            return
        message = ended.get("message") if ended else None
        job = current
        if ended and ended.get("job"):
            try:
                job = job_from_json(ended["job"])
            except (TypeError, ValueError) as exc:  # a child of another version
                logger.warning("worker process: unreadable job in %r (%s)", ended, exc)
        match reason:
            case "fault":
                self._failed_child(
                    message or "GPU fault", job, "the graphics driver reported an error", "gpu"
                )
            case "error" | "crashed":
                text = message or reason
                with self._lock:
                    if self._pending_finalizer_error():
                        return  # The last poll may have reported a different portrait's failure.
                    if text == self._finalizer_error and not self._paused:
                        # The matching poll already paused this session; Resume overtook its exit.
                        self._respawn_soon()
                        return
                    self._paused = True
                    self._last_error = text
                    self._mark("error", text, "paused_error", error=text)
            case "paused" | "freed" | "stopped" | "skipped":
                with self._lock:
                    if self._paused:
                        self._mark("paused", "", "paused")
                    else:
                        self._respawn_soon()
            case _:  # ended without saying why: a crash outside Python, or killed
                text = f"the worker process ended unexpectedly ({describe_exit(code)})"
                self.log(text[0].upper() + text[1:] + ".", "error")
                if self._stderr_tail:
                    logger.error("worker process's last output:\n%s", "\n".join(self._stderr_tail))
                self._failed_child(text, job, "the worker process ended unexpectedly", "crash")

    def _respawn_soon(self) -> None:
        """Caller holds the lock."""
        self._mark("starting", "starting the worker process", "starting")
        self._restart_at = self._clock() + RESPAWN_SECONDS

    def _mark(self, state: str, detail: str, reason: str, **values: Any) -> None:
        """Caller holds the lock: this process's own state while no child reports one."""
        if (state, reason) != (self._state, self._reason):
            self._since = utc_now()
        self._state, self._detail, self._reason, self._values = state, detail, reason, values

    def _failed_child(self, message: str, job: Job | None, what: str, cause: str) -> None:
        """A GPU fault or a crash: wait and start again, send the job to review, or give up.

        `message` is the error, `what` the plain words for the dashboard."""
        decision = self._failures.record(self._clock(), job.id if job else None)
        logger.error(
            "worker process failed (%d within %.0f min): %s%s",
            decision.recent,
            self._failures.policy.window / 60,
            message,
            f" while drawing {job.name} ({job.unique_id}, job {job.id})" if job else "",
        )
        reviewed = decision.review and job is not None and self._send_to_review(job, message)
        with self._lock:
            if self._pending_finalizer_error() or self._cpu_failures > len(COMPANION_RETRY_DELAYS):
                return  # The GPU failure counted; the companion still needs an explicit retry.
        if decision.restart_in is None:
            minutes = self._failures.policy.window / 60
            advice = (
                f"Drawing has stopped: the graphics card or its driver failed {decision.recent}"
                f" times within {minutes:.0f} minutes. The queue is kept. Resume tries again; if"
                " it keeps happening, close other programs that use the graphics card, or"
                " restart the PC."
            )
            with self._lock:
                self._paused = True
                self._restart_at = None
                self._last_error = message
                self._mark(
                    "gpu-fault",
                    advice,
                    "gave_up",
                    count=decision.recent,
                    minutes=round(minutes),
                    error=message,
                )
            self.log(
                f"Drawing stopped after {decision.recent} failures; Resume tries again.", "error"
            )
            return
        delay = decision.restart_in
        with self._lock:
            now = self._clock()
            if self._restart_at is not None:
                delay = max(delay, self._restart_at - now)
            self._restart_at = now + delay
            if job is None:
                detail = what
            elif reviewed:
                detail = f"{what}; {job.name} went to review"
            else:
                detail = f"{what}; {job.name} is back in the queue"
            self._mark(
                "restarting",
                detail,
                "restarting",
                cause=cause,
                name=job.name if job else "",
                review=bool(reviewed),
                error=message,
            )
        self.log(f"Starting a new worker process in {delay:.0f} s.", "warning")

    def _send_to_review(self, job: Job, message: str) -> bool:
        n = self._failures.policy.review_after
        error = f"the graphics driver failed {_times(n)} while drawing this picture: {message}"
        try:
            conn = db.connect(self.db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)
            try:
                sent = jobs.send_to_review(conn, job.id, error[:500])
            finally:
                conn.close()
        except Exception as exc:  # say so; the job is drawn again instead
            logger.error("could not send job %d to review", job.id, exc_info=exc)
            self.log(f"Could not send {job.name} to review: {type(exc).__name__}: {exc}", "error")
            return False
        if sent:
            self.log(
                f"{job.name} goes to review: the graphics driver failed {_times(n)}"
                " while drawing it.",
                "warning",
            )
        return sent
