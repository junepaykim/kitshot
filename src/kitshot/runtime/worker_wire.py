"""JSON wire serialization for GPU worker status, jobs, and log lines."""

from __future__ import annotations

import dataclasses
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from kitshot.core.job_records import Job
from kitshot.persistence import db
from kitshot.runtime.contracts import LOG_LEVELS, LogLine, WorkerStatus
from kitshot.runtime.logging import stamp
from kitshot.runtime.policy import BUSY_TIMEOUT_MS

STOPPED_EXIT = 4
"""A worker process's exit code when Quit ended it while it was drawing (`stop_now`)."""
SKIPPED_EXIT = 5
"""A worker process's exit code when Skip ended it while it was drawing (`skip`)."""
PAUSED_EXIT = 6
"""A worker process's exit code when Pause interrupted a drawing (`pause`)."""


def current_queue_career(db_path: Path, conn: sqlite3.Connection | None = None) -> int | None:
    """Bind a direct Generate now call to the active queue on the calling thread."""
    if conn is not None:  # explicitly supplied connection, e.g. an in-memory database
        return db.active_career_id(conn)
    with closing(db.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)) as own:
        return db.active_career_id(own)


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
