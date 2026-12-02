"""Reconstruct committed companion results from the child protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kitshot.pipeline.draw_files import JobOutcome, job_from_wire
from kitshot.pipeline.publish import PublishReport
from kitshot.runtime.contracts import LogLevel
from kitshot.runtime.worker_wire import format_outcome_log


def decode_outcome(data: dict[str, Any]) -> JobOutcome:
    return JobOutcome(**{**data, "job": job_from_wire(data["job"])})


def outcome_log(outcome: JobOutcome, *, indented: bool = False) -> tuple[str, LogLevel]:
    """Identify the completed job unless its result follows its own start header."""
    return format_outcome_log(
        outcome.message,
        outcome.seconds,
        outcome.status,
        name=None if indented else outcome.job.name,
        unique_id=outcome.job.unique_id,
    )


def decode_report(data: dict[str, Any]) -> PublishReport:
    return PublishReport(
        **{
            **data,
            "folder": Path(data["folder"]),
            "missing": tuple(data["missing"]),
            "deactivated": tuple(data.get("deactivated", ())),
        }
    )
