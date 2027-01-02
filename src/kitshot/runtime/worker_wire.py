"""JSON wire serialization for GPU worker status, jobs, and log lines."""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from kitshot.core.job_records import Job
from kitshot.persistence import db
from kitshot.render.rocm_diagnostics import snapshot_from_json
from kitshot.runtime.contracts import LOG_LEVELS, LogLevel, LogLine, WorkerStatus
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


def format_outcome_log(
    message: str,
    seconds: float | None,
    status: str = "done",
    *,
    name: str | None = None,
    unique_id: int | None = None,
) -> tuple[str, LogLevel]:
    """Format an outcome with the person's identity, or indent it under the inline draw header."""
    duration = f" ({seconds:.1f} s)" if seconds is not None else ""
    level: LogLevel = "info" if status == "done" else "warning"
    if name is None:
        return f"  {message}{duration}", level
    person = f"{name} ({unique_id})" if unique_id is not None else name
    return f"{person}: {message}{duration}", level


def outcome_log_from_wire(data: Mapping[str, Any]) -> tuple[str, LogLevel]:
    """Format a drained Companion outcome directly from its wire fields."""
    job = data["job"]
    return format_outcome_log(
        data["message"],
        data.get("seconds"),
        data.get("status", "done"),
        name=job["name"],
        unique_id=job.get("unique_id"),
    )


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
    if status.resident_model is not None:
        data["resident_model"] = status.resident_model
    if status.rocm is not None:
        data["rocm"] = dataclasses.asdict(status.rocm)
        if status.rocm_historical:
            data["rocm_historical"] = True
    data["current"] = job_to_json(status.current)
    return data


def status_from_json(data: dict[str, Any]) -> WorkerStatus:
    rocm = snapshot_from_json(data.get("rocm"))
    return WorkerStatus(
        rocm=rocm,
        rocm_historical=rocm is not None and data.get("rocm_historical") is True,
        current=job_from_json(data.get("current")),
        log=(),
        reason=str(data.get("reason") or ""),
        values=dict(data.get("values") or {}),
        since=data.get("since"),
        resident_model=data.get("resident_model"),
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
