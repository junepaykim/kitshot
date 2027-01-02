"""Plain status and operation records, and the runtime control interfaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from kitshot.core.job_records import Job
from kitshot.core.records import CLUB_CHANGE_NUMBERS
from kitshot.render.rocm_diagnostics import RocmSnapshot

ExitReason = Literal[
    "stopped",
    "paused",
    "error",
    "freed",
    "fault",
    "crashed",
    "skipped",
    "reloaded",
    "configuration",
]
"""A requested stop, pause, job error, model unload, GPU fault, loop crash, Skip of the job
being drawn (Phase 17m), or a restart for a changed environment between jobs (FEAT-015)."""


@dataclass(frozen=True, slots=True)
class Exit:
    """Why a worker process's loop ended, for its parent (the same strings sent over the pipe)."""

    reason: ExitReason
    message: str | None = None
    job: Job | None = None
    """The job being drawn, for a job error or a GPU fault during one."""


LogLevel = Literal["info", "warning", "error"]
LOG_LEVELS: tuple[LogLevel, ...] = ("info", "warning", "error")
"""How much a worker log line matters (Phase 17i): the Log page colours warnings and errors and
can show only those."""


@dataclass(frozen=True, slots=True)
class LogLine:
    """One line of the worker's log: when (local time, HH:MM:SS), what, and its level."""

    time: str
    text: str
    level: LogLevel = "info"

    def __str__(self) -> str:
        return f"{self.time}  {self.text}"


class LogFn(Protocol):
    """Where a log line goes (the Log page, the log file, a terminal); warnings and errors pass
    their level."""

    def __call__(self, line: str, level: LogLevel = "info", /) -> None: ...


def print_line(line: str, level: LogLevel = "info", /) -> None:
    """A log line to the terminal, warnings and errors marked: `kitshot run` and the defaults."""
    print(line if level == "info" else f"{level.upper()}: {line}", flush=True)


def no_log(line: str, level: LogLevel = "info", /) -> None:
    """Drops the line."""


@dataclass(frozen=True, slots=True)
class GenerateNow:
    career_id: int
    request_id: int = 0
    """The supervisor numbers clicks so only the matching completion clears a request."""


class ZImageExecution(TypedDict):
    """Observed drawing-device policy, carried in WorkerStatus.values across the pipe."""

    tier: int | None
    device: int | None
    mode: Literal["normal", "reduced", "waiting"]
    reason: str
    eligible: bool


@dataclass(frozen=True, slots=True)
class WorkerStatus:
    """What the dashboard shows about the worker."""

    state: str
    """starting, idle, paused, waiting, setup (models missing), running, error, gpu-fault or
    stopped."""
    detail: str
    current: Job | None
    paused: bool
    gpu_fault: bool
    """The GPU cannot be used again in this process: only a restart draws again."""
    generate_now: bool
    models_loaded: bool
    done: int
    failed: int
    last_error: str | None
    log: tuple[LogLine, ...]
    """The last LOG_LINES lines, oldest first."""
    reason: str = ""
    """Why the worker is in this state, as a code the pages word in their language
    ("fm_running", "drawing", "queue_empty"...; WORKER_REASONS); empty when unknown. `detail`
    keeps the English line for the log and the tray."""
    values: dict[str, Any] = field(default_factory=dict)
    """The reason's values and optional `zimage` execution observation."""

    since: str | None = None
    """When this state and reason began (UTC, ISO 8601): for a job, when it started."""

    generate_now_career_id: int | None = None
    """Local dashboard context. The supervisor owns the target across child restarts."""

    cpu_stage: str | None = None
    cpu_pending: int = 0
    cpu_last_error: str | None = None
    """Most recent CPU error, including repaired failures, for the diagnostic report."""
    cpu_active_error: str | None = None
    """An unresolved CPU error to show on the dashboard."""
    cpu_pack_due: bool = False
    """A worker pack awaits publication or its last publication failure is unresolved."""

    rocm: RocmSnapshot | None = None
    """Most recent drawing worker observation, independent of the rolling log."""
    rocm_historical: bool = False
    """The observation belongs to a stopped or faulted worker."""

    resident_model: str | None = None
    """Loaded renderer key for queue ordering, independent of the status message."""

    @property
    def zimage(self) -> ZImageExecution | None:
        return self.values.get("zimage")


WORKER_REASONS = (
    "starting", "no_career", "queue_empty", "held", "paused", "paused_error", "models_missing", "model_cache_error", "card_blocked",
    "fm_running", "fm_unknown", "other_worker", "drawing", "cutout", "next_job", "job_error", "retrying",
    "crashed", "gpu_fault", "gpu_fault_child", "restarting", "gave_up", "draining", "stopped",
    "zimage_insufficient_free_memory", "zimage_recheck_memory",
)  # fmt: skip
"""Every WorkerStatus.reason: a page words each one (message catalog "worker.reason.<code>")."""
ERROR_REASONS = frozenset(
    {"model_cache_error", "paused_error", "job_error", "retrying", "crashed", "gpu_fault", "gpu_fault_child",
     "restarting", "gave_up"}
)  # fmt: skip
"""The reasons that come from an error: its text is in `values["error"]` (Phase 12e)."""


class Link(Protocol):
    """A worker process's line to its parent (worker_process.ChildLink)."""

    def line(self, line: LogLine) -> None:
        """A line for the Log page, time-stamped, with its level."""

    def status(self, read: Callable[[], WorkerStatus]) -> None:
        """The status changed: `read` gives it. The link reads and sends in one step, so
        two threads cannot send theirs in the wrong order."""

    def generate_now_finished(self, request_id: int) -> None:
        """The requested queue emptied or its career is no longer active."""

    def exit(self, ex: Exit) -> None:
        """Why the loop ends, said last (Skip says it before the process ends at once)."""


class WorkerControl(Protocol):
    """What the web app and "sync now" use: WorkerService in a thread, or
    worker_process.WorkerProxy for a worker process."""

    def pause(self) -> None: ...
    def resume(self) -> bool: ...
    def generate_now(self, career_id: int | None = None) -> bool: ...
    def skip(self, job_id: int, *, revision: int | None = None) -> bool | None:
        """Queue the current job behind the rest. False means the claim is gone.
        None means the worker could not confirm the outcome."""
        ...

    def wake(self) -> None: ...
    def status(self) -> WorkerStatus: ...
    def log(self, line: str, level: LogLevel = "info") -> None: ...


@dataclass
class SyncStatus:
    running: bool = False
    started: str | None = None
    trigger: str | None = None
    message: str | None = None
    error: str | None = None
    unsupported: bool = False
    """The last sync failed because the save reader cannot read the save's build."""
    warnings: list[str] = field(default_factory=list)
    notice: str | None = None
    """Sync now read a save that was already synced: FM27 has not saved since."""
    numbers: dict[str, int] = field(default_factory=dict)
    """What the last sync did to the queue, by SYNC_NUMBERS name; empty unless it synced."""


SYNC_NUMBERS = (
    "queued",
    *CLUB_CHANGE_NUMBERS,
    "new_at_my_club",
    "new_staff",
    "updated",
    "cancelled",
)
"""Counts for a completed sync, including the aggregate used by older sync results."""

SYNCED, UNREADABLE, FAILED = "synced", "unreadable", "failed"
"""How a sync ended. UNREADABLE is recorded in the database and not retried until the save
changes; FAILED (no save, a save still being written, an error) is worth trying again."""

SyncOutcome = Literal["synced", "unreadable", "failed"]


@dataclass(frozen=True, slots=True)
class SyncRequest:
    """Paths and trigger only; the executor creates its own connection and source."""

    db_path: str
    defaults_path: str | None = None
    save_path: str | None = None
    trigger: str = "sync now"


@dataclass(frozen=True, slots=True)
class SyncResult:
    outcome: SyncOutcome
    message: str | None = None
    error: str | None = None
    unsupported: bool = False
    warnings: tuple[str, ...] = ()
    notice: str | None = None
    numbers: dict[str, int] = field(default_factory=dict)
    """SYNC_NUMBERS -> count, for the pages to word; `message` keeps the English line for the
    log and the tray."""


class SyncControl(Protocol):
    """One claimed sync at a time, either in the caller's thread or in the background."""

    def recover_if_pending(self) -> None: ...
    def start(self) -> bool: ...
    def run(self, save: Path | None = None, trigger: str = "sync now") -> SyncOutcome | None: ...
    def status(self) -> SyncStatus: ...
    def join(self, timeout: float | None = None) -> None: ...


@dataclass(frozen=True, slots=True)
class PollerStatus:
    state: str
    """starting, not set (FM27's folder), no save, synced, settling, due, syncing, error or
    stopped."""
    detail: str
    """The English line, for the report and the log file."""
    checked: str | None
    """When the folder was last looked at (local time)."""
    reason: str = ""
    """What the state is about, as a code the Log page words (WATCHER_REASONS, Phase 17i);
    empty when unknown, and the page then shows `detail`."""
    values: dict[str, Any] = field(default_factory=dict)
    """The reason's values: the save's name, when it was saved, an error text."""


WATCHER_STATES = (
    "starting", "not set", "no save", "synced", "settling", "due", "syncing", "error", "stopped",
)  # fmt: skip
"""Every PollerStatus.state: the Log page shows each as a badge ("log.watcher_state.<state>",
spaces as underscores)."""
WATCHER_REASONS = (
    "starting", "not_set", "no_save", "synced", "settling", "reading", "publishing", "by_hand",
    "cannot_look", "unreadable", "unsupported", "sync_failed", "publish_failed", "failed",
    "stopped", "cloud_save", "cloud_save_unnamed",
)  # fmt: skip
"""Every PollerStatus.reason: the Log page words each one ("log.watcher.<reason>")."""
