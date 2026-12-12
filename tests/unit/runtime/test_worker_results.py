"""Person attribution and levels for inline and Companion worker outcomes."""

from __future__ import annotations

from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest
from support.logs import Lines

from kitshot.core.job_records import Job
from kitshot.pipeline.draw_files import JobOutcome
from kitshot.pipeline.worker import RunSummary, Worker
from kitshot.runtime.batch_results import BatchResults
from kitshot.runtime.companion_rpc import RemoteCompanion
from kitshot.runtime.contracts import LogLevel
from kitshot.runtime.worker_results import decode_outcome, outcome_log
from kitshot.runtime.worker_wire import format_outcome_log, outcome_log_from_wire

JOB = Job(
    id=1,
    unique_id=101,
    kind="initial",
    group="a",
    target_club_id=None,
    target_band=None,
    name="Alex Lee",
    at_my_club=True,
    goalkeeper=False,
    height_cm=None,
    strength=None,
    age=None,
)
DONE = JobOutcome(JOB, "done", image_id=1, version=1, seconds=6.28, message="v1 W03")
FAILED = JobOutcome(
    replace(JOB, id=2, unique_id=102, name="Sam Park"),
    "failed",
    image_id=0,
    version=1,
    seconds=0.0,
    message="to review: blurry",
)


@pytest.mark.parametrize(
    ("outcome", "attributed", "inline", "level"),
    [
        (DONE, "Alex Lee (101): v1 W03 (6.3 s)", "  v1 W03 (6.3 s)", "info"),
        (
            FAILED,
            "Sam Park (102): to review: blurry (0.0 s)",
            "  to review: blurry (0.0 s)",
            "warning",
        ),
    ],
)
def test_typed_and_wire_logs_identify_each_person(
    outcome: JobOutcome, attributed: str, inline: str, level: LogLevel
) -> None:
    data = asdict(outcome)
    decoded = decode_outcome(data)
    assert decoded == outcome
    assert outcome_log(decoded) == (attributed, level)
    assert outcome_log_from_wire(data) == (attributed, level)
    assert outcome_log(decoded, indented=True) == (inline, level)


def test_log_without_optional_wire_fields() -> None:
    assert format_outcome_log("v1 W03", None) == ("  v1 W03", "info")
    assert outcome_log_from_wire({"job": {"name": "Alex Lee"}, "message": "v1 W03"}) == (
        "Alex Lee: v1 W03",
        "info",
    )


def test_same_name_outcomes_are_identified_by_unique_id() -> None:
    other = replace(DONE, job=replace(JOB, id=2, unique_id=102))
    assert [outcome_log(outcome) for outcome in (DONE, other)] == [
        ("Alex Lee (101): v1 W03 (6.3 s)", "info"),
        ("Alex Lee (102): v1 W03 (6.3 s)", "info"),
    ]


def test_batch_records_inline_outcomes_under_the_header() -> None:
    log = Lines()
    summary = RunSummary()
    done, failed = summary.done, summary.failed
    results = BatchResults(Mock(spec=Worker, log=log), None, publish=False, summary=summary)
    results.record(DONE)
    results.record(FAILED)
    assert results.summary is summary
    assert summary.done is done and done == [DONE]
    assert summary.failed is failed and failed == [FAILED]
    assert log == ["  v1 W03 (6.3 s)", "  to review: blurry (0.0 s)"]
    assert log.levels == ["info", "warning"]


def test_batch_collect_identifies_both_outcomes_in_one_poll() -> None:
    log = Lines()
    cpu = Mock(spec=RemoteCompanion)
    cpu.poll.return_value = {
        "error": None,
        "ticket_ids": [],
        "outcomes": [asdict(DONE), asdict(FAILED)],
        "published": [],
        "errors": [],
        "pending": 0,
    }
    summary = RunSummary()
    results = BatchResults(Mock(spec=Worker, log=log), cpu, publish=False, summary=summary)
    results.collect()
    assert results.summary is summary
    assert summary.done == [DONE] and summary.failed == [FAILED]
    assert log == ["Alex Lee (101): v1 W03 (6.3 s)", "Sam Park (102): to review: blurry (0.0 s)"]
    assert log.levels == ["info", "warning"]
