"""Shared state vocabulary for planning, persistence and job execution."""

from typing import Literal, get_args

type GroupName = Literal["a", "b", "c"]
type JobKind = Literal["initial", "kit", "age", "upgrade", "reroll", "redraw"]
type JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
type FinishedStatus = Literal["done", "failed"]

JOB_KINDS = get_args(JobKind.__value__)
ACTIVE_JOB_STATUSES = ("queued", "running")


PRIORITIZE_REASON = "requested: prioritize"


def display_job_kind(
    kind: str | None, manual: bool, *, reason: str | None = None, target_outfit: str | None = None
) -> str | None:
    """Season changes are the only automatically scheduled jobs of kind redraw."""
    return (
        "season_outfit"
        if kind == "redraw" and (not manual or (reason == PRIORITIZE_REASON and target_outfit))
        else kind
    )
