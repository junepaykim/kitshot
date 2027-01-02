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

    {"cmd": "pause" | "resume" | "wake" | "stop" | "reload"}
    {"cmd": "generate-now", "career_id": ID, "request_id": ID}
    {"cmd": "skip", "job": ID, "revision": REVISION, "request_id": ID}
    {"cmd": "cpu-reply", "session": ID, "id": N, "result": ...}  or remote error fields

`pause`, `stop` and stdin EOF end the child at once during a GPU job, or let a publication
finish between jobs. `reload` (FEAT-015) ends it only between jobs, with reason "reloaded",
and the parent starts another with the environment as it is now. A drawing interrupted by Pause is requeued for Resume. `skip`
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
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from kitshot.core.job_records import Job
from kitshot.persistence import db, jobs, publication
from kitshot.platform import procs
from kitshot.platform.pipes import JsonWriter, decode
from kitshot.platform.procs import describe_exit
from kitshot.render.rocm_diagnostics import RocmSnapshot
from kitshot.runtime.companion_process import (
    DRAIN_TIMEOUT,
    SESSION_ENV,
    CompanionChild,
)
from kitshot.runtime.companion_rpc import (
    CompanionDisconnected,
    exception_fields,
)
from kitshot.runtime.contracts import GenerateNow, LogLevel, LogLine, WorkerStatus
from kitshot.runtime.locks import WorkerBusy, worker_lock
from kitshot.runtime.logging import LOG_LINES, PYTHON_LEVELS, stamp, utc_now
from kitshot.runtime.policy import BUSY_TIMEOUT_MS, SKIP_TIMEOUT
from kitshot.runtime.supervision import DEFAULT_POLICY, FailureHistory, RestartPolicy
from kitshot.runtime.worker_wire import (
    PAUSED_EXIT,
    STOPPED_EXIT,
    current_queue_career,
    job_from_json,
    line_from_json,
    outcome_log_from_wire,
    status_from_json,
)
from kitshot.setup.models import (
    CACHE_ENV_KEYS,
    LEGACY_HUB_KEY,
    WORKER_CACHE_FOLDER,
    CacheInspectionError,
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
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
"""Start inference offline with telemetry and progress bars disabled."""

logger = logging.getLogger("kitshot")
child_logger = logging.getLogger("kitshot.child")
"""The parent writes the child's log records here, so they reach the same log file."""


def worker_command(program: Sequence[str] | None = None, config: Path | None = None) -> list[str]:
    """The command line that starts `kitshot worker`: this Python, unless `program` says."""
    return procs.cli_command(program, "worker", config=config)


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


@dataclasses.dataclass
class _CpuMirror:
    """Mirrored state and counters for the active CPU companion. Caller holds WorkerProxy._lock."""

    revision: int = 0
    completed: int = 0
    done: int = 0
    failed: int = 0
    polled_done: int = 0
    polled_failed: int = 0
    unconfirmed: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    stage: str | None = None
    pending: int = 0
    pack_due: bool = False
    retire_ready: bool = False
    error: str | None = None
    active_error: str | None = None

    def observe(self, state: dict[str, Any]) -> bool:
        """Apply a companion state snapshot; return True when completed work advanced."""
        if state["revision"] < self.revision:
            return False
        self.revision = state["revision"]
        self.stage = state["stage"]
        self.pending = state["pending"]
        self.retire_ready = state.get("retire_ready", False)
        self.pack_due = state.get("pack_due", False)
        self.error = state["error"] or self.error
        self.active_error = state.get("active_error")
        advanced = False
        completed = state.get("completed", 0)
        if completed > self.completed:
            self.completed = completed
            advanced = True
        self.done = max(self.done, state["done"])
        self.failed = max(self.failed, state["failed"])
        return advanced

    def accept_poll(self, state: dict[str, Any], reported: set[str]) -> None:
        self.polled_done, self.polled_failed = state["done"], state["failed"]
        outstanding = set(state["ticket_ids"]) - reported
        self.unconfirmed = {key: job for key, job in self.unconfirmed.items() if key in outstanding}

    def track_master(self, claim: str, job_id: int, revision: int) -> None:
        self.unconfirmed[claim] = (job_id, revision)

    def record_error(self, message: str) -> None:
        self.error = message
        self.active_error = message

    def recovery_snapshot(self) -> tuple[tuple[tuple[int, int], ...], int, int]:
        return tuple(self.unconfirmed.values()), self.polled_done, self.polled_failed

    def apply_recovery(self, pack_due: bool, done: int, failed: int) -> None:
        self.pack_due = pack_due
        self.done = max(self.done, done)
        self.failed = max(self.failed, failed)

    def reset_session(self) -> tuple[int, int]:
        done, failed = self.done, self.failed
        self.done = self.failed = self.pending = 0
        self.revision = 0
        self.retire_ready = False
        self.completed = 0
        self.polled_done = self.polled_failed = 0
        self.unconfirmed.clear()
        self.stage = None
        return done, failed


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
        on_portrait_commit: Callable[[], None] = lambda: None,
        environment: Callable[[], Mapping[str, str]] | None = None,
    ) -> None:
        self._command = list(command)
        self._environment = environment
        """The environment each child starts from, asked at each start (the model folder's
        HF_* folders, FEAT-015); None: this process's own."""
        self._launch_env: Mapping[str, str] = dict(os.environ)
        self._recycle_cpu = threading.Event()
        """reload_environment asked for a new CPU companion: the supervisor closes the old one
        before the next GPU process starts."""
        config = Path(command[command.index("--config") + 1]) if "--config" in command else None
        self._cpu_command = (
            list(companion_command)
            if companion_command is not None
            else procs.cli_command(None, "companion", config=config)
        )
        self._cpu: CompanionChild | None = None
        self._gpu_uses_cpu = False
        self._cpu_dead = threading.Event()
        self._cpu_failure_deadline: float | None = None
        self._retired_poll: dict | None = None
        self._mirror = _CpuMirror()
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
        self._on_portrait_commit = on_portrait_commit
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
        self._last_rocm: RocmSnapshot | None = None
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
            pack_due = self._mirror.pack_due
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
                resident_model=child.resident_model if child else None,
                done=self._done
                + (self._mirror.done if self._gpu_uses_cpu or self._cpu is not None else done),
                failed=self._failed
                + (self._mirror.failed if self._gpu_uses_cpu or self._cpu is not None else failed),
                cpu_stage=self._mirror.stage,
                cpu_pending=self._mirror.pending,
                cpu_pack_due=pack_due,
                cpu_last_error=self._mirror.error,
                cpu_active_error=self._mirror.active_error,
                rocm=self._last_rocm,
                rocm_historical=self._last_rocm is not None
                and (child is None or child.rocm is None or child.rocm_historical),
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

    def _close_cpu(self, deadline: float | None = None) -> bool:
        cpu = self._cpu
        if cpu is None:
            self._cpu_dead.clear()
            return True
        try:
            self._accept_poll(
                cpu.close(self._drain_time_left(deadline), abandon=self._stop.is_set()), report=True
            )
        except (
            OSError,
            TimeoutError,
            RuntimeError,
            subprocess.TimeoutExpired,
            sqlite3.OperationalError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            message = f"CPU companion drain incomplete: {type(exc).__name__}: {exc}"
            self.log(message, "error")
            self._recover_cpu_state()
            with self._lock:
                self._mirror.record_error(message)
            return False
        finally:
            with self._lock:
                done, failed = self._mirror.reset_session()
                self._done += done
                self._failed += failed
                self._cpu = None
            self._cpu_dead.clear()
        return True

    def _recover_cpu_state(self) -> None:
        # A finalizer can die after COMMIT and before reporting the outcome. Only the
        # unconfirmed masters (bounded by the tickets) could add to the last full poll.
        with self._lock:
            masters, done, failed = self._mirror.recovery_snapshot()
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
            self._mirror.apply_recovery(pack_due, done, failed)

    def _observe(self, state: dict) -> None:
        with self._lock:
            before = self._mirror.done, self._mirror.failed, self._mirror.completed
            if self._mirror.observe(state):
                self._cpu_failures = 0
            changed = before != (self._mirror.done, self._mirror.failed, self._mirror.completed)
        if changed:
            self._on_portrait_commit()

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
            self._mirror.accept_poll(state, reported)
        if report:
            for outcome in state["outcomes"]:
                text, level = outcome_log_from_wire(outcome)
                self.log(text, level)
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
            check_idle = self._mirror.retire_ready and not suspended
        if message["session"] != session or child is None or self._cpu_dead.is_set():
            return
        method = message["method"]
        if suspended and method in ("try_claim", "admit_mask"):
            self._send_to(child, "cpu-reply", session=session, id=message["id"], result=None)
            return
        if suspended and method == "start_mask":
            # Pause or Quit crossed the reply granting the GPU a mask reservation.
            method = "cancel_mask"
        if self._cpu is None:
            if (
                suspended
                and self._retired_poll is not None
                and method in ("poll", "fence", "drain")
            ):
                result = self._retired_poll if method == "poll" else None
                self._send_to(child, "cpu-reply", session=session, id=message["id"], result=result)
                return
            self._retired_poll = None
            try:
                # Re-read configuration before the second child starts. Both children
                # must use the environment prepared for this GPU session.
                current_env = self._base_env()
                self._check_session_cache(current_env)
                self._cpu = CompanionChild(
                    self._cpu_command,
                    self.db_path,
                    disconnected=self._lost_cpu,
                    state_changed=self._observe,
                    log=self.log,
                    echo_stderr=self._echo_stderr,
                    env=current_env,
                )
            except CacheInspectionError as exc:
                self._configuration_error(str(exc))
                child.kill()
                return
            except OSError as exc:
                error = f"Could not start CPU companion: {exc}"
                self.log(error, "error")
                with self._lock:
                    self._mirror.record_error(error)
                self._lost_cpu()
                return
        cpu = self._cpu
        cpu_session = cpu.requests.session
        with self._lock:
            self._gpu_uses_cpu = True
        # This thread is the sole admission/relay owner. While it rechecks and
        # reaps, fresh GPU commands remain on the pipe for the next CPU session.
        check_idle = method == "poll" and check_idle and cpu.requests.idle()
        args = message["args"]
        if method == "master":
            job = args["record"]["job"]
            with self._lock:
                self._mirror.track_master(args["claim"], job["id"], job["revision"])
        try:
            future = cpu.requests.request(method, **args)
        except ConnectionError:
            # The request channel can close before the companion's EOF callback runs.
            self._lost_cpu()
            return

        def reply(f: Future, *, retirement_deadline: float | None = None) -> None:
            fields = {"session": session, "id": message["id"]}
            try:
                fields["result"] = f.result()
                if method == "poll":
                    self._accept_poll(fields["result"])
                    if retirement_deadline is not None:
                        if not self._close_cpu(retirement_deadline):
                            self._lost_cpu()
                            return
                        # A release subscription can precede the first poll of the
                        # replacement. Its cursor must already match the cold epoch.
                        self._retired_poll = {
                            **fields["result"],
                            "cpu_session": None,
                            "released": 0,
                            "retire_ready": False,
                        }
                        fields["result"] = self._retired_poll
                    else:
                        fields["result"] = {**fields["result"], "cpu_session": cpu_session}
            except CompanionDisconnected:
                self._lost_cpu()
                return
            except Exception as exc:  # noqa: BLE001 - propagate the original CPU failure
                fields.pop("result", None)
                fields.update(exception_fields(exc))
            self._send_to(child, "cpu-reply", **fields)

        if check_idle:
            deadline = self._clock() + self._drain_timeout
            try:
                state = future.result(self._drain_time_left(deadline))
            except TimeoutError:
                # Reap the GPU writer first. The failed CPU receives only the
                # remainder of this deadline when _run_child observes GPU EOF.
                self._cpu_failure_deadline = deadline
                self._lost_cpu()
                return
            except Exception:  # noqa: BLE001 - the normal reply path delivers the original result
                state = {}
            if isinstance(state, dict) and state.get("retire_ready") and cpu.requests.idle():
                # The poll holds no unreported events when retirement is safe.
                # Observe it before reset_session() rolls counts into the totals.
                reply(future, retirement_deadline=deadline)
                return
        future.add_done_callback(reply)

    def _base_env(self) -> Mapping[str, str]:
        if self._environment is None:
            return os.environ
        try:
            return self._environment()
        except Exception as exc:
            raise CacheInspectionError(f"Cannot read configured model folder: {exc}") from exc

    def _configuration_error(self, error: str) -> None:
        with self._lock:
            self._paused = True
            self._restart_at = None
            self._last_error = error
            self._mark("error", error, "model_cache_error", error=error)
        self.log(error, "error")

    def _check_session_cache(self, current_env: Mapping[str, str]) -> None:
        if self._environment is not None and any(
            current_env.get(key) != self._launch_env.get(key)
            for key in (*CACHE_ENV_KEYS, LEGACY_HUB_KEY, WORKER_CACHE_FOLDER, "XDG_CACHE_HOME")
        ):
            raise CacheInspectionError("Model folder changed during worker launch; retry.")

    def _spawn(self) -> subprocess.Popen[str]:
        current_env = dict(self._base_env())
        if self._cpu is not None:
            # GPU replacements can retain the CPU companion and its loaded cutout model.
            self._check_session_cache(current_env)
        self._launch_env = current_env
        return procs.popen_json(
            self._command,
            detached=True,  # Ctrl+C belongs to the parent, which sends "stop".
            env={**self._launch_env, **CHILD_ENV, SESSION_ENV: self._session},
        )

    def reload_environment(self) -> bool:
        """Start the worker and CPU companion processes again so they read the environment
        anew (the model folder changed, FEAT-015). A live worker process is asked to leave at
        its next point between jobs, never during one, and Resume or Generate now does not
        undo that; the companion is closed before the next process starts. True: asked."""
        with self._lock:
            child = self._child
            self._recycle_cpu.set()
            if child is None and self._restart_at is not None:
                self._restart_at = self._clock()  # a pending restart starts now
        if child is not None:
            self._send_to(child, "reload")
        self._wake.set()
        return True

    def _run_child(self) -> None:
        if self._recycle_cpu.is_set():
            self._recycle_cpu.clear()
            if self._cpu is not None:
                self._close_cpu()  # the next one starts with the new environment
        try:
            # Reserve the first write before exposing the child to Pause and other commands.
            with self._writer.lock:
                with self._lock:
                    # A companion that died between GPU processes had no child to terminate.
                    if self._stop.is_set() or self._paused or self._cpu_dead.is_set():
                        return
                    if self._recycle_cpu.is_set():
                        if self._cpu is not None:
                            return  # asked for after the check above: closed on the next pass
                        self._recycle_cpu.clear()  # the new process reads the new environment
                    self._gpu_uses_cpu = False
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
        except CacheInspectionError as exc:
            self._configuration_error(str(exc))
            return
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
            if last is not None and self._cpu is None and not self._gpu_uses_cpu:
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
                except (
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    sqlite3.OperationalError,
                    ValueError,
                    TypeError,
                    KeyError,
                ):
                    self._companion_failure(deadline)
                    if reason not in (None, "fault"):
                        return  # A clean GPU exit needs only the companion's retry policy.
                    # The GPU faulted or crashed before the supervisor tried to fence it.
        with self._lock:
            if self._reason == "model_cache_error":
                if not self._paused:
                    self._respawn_soon()  # Resume overtook the configuration-error exit.
                return
        self._after(ended, code, last.current if last else None)

    def _companion_failure(self, deadline: float | None = None) -> None:
        if self._cpu_failure_deadline is not None:
            deadline, self._cpu_failure_deadline = self._cpu_failure_deadline, None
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
                    # Keep the last observation across crashes, including when an automatic
                    # replacement is idle and has yet to select a device.
                    if status.rocm is not None:
                        self._last_rocm = status.rocm
                        if status.gpu_fault or status.state in ("gpu-fault", "stopped"):
                            status = dataclasses.replace(status, rocm_historical=True)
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
            case "configuration":
                self._configuration_error(message or "Cannot read model folder")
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
            case "paused" | "freed" | "stopped" | "skipped" | "reloaded":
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
