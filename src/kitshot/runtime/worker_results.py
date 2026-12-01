"""Reconstruct committed companion results from the child protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kitshot.pipeline.draw_files import JobOutcome, job_from_wire
from kitshot.pipeline.publish import PublishReport


def decode_outcome(data: dict[str, Any]) -> JobOutcome:
    return JobOutcome(**{**data, "job": job_from_wire(data["job"])})


def decode_report(data: dict[str, Any]) -> PublishReport:
    return PublishReport(
        **{
            **data,
            "folder": Path(data["folder"]),
            "missing": tuple(data["missing"]),
            "deactivated": tuple(data.get("deactivated", ())),
        }
    )
