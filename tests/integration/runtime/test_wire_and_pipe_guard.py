# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Refactoring guards (Wave 0): the children's message links and the worker status on the
wire. The links write whole lines from any thread, re-enter their lock while reporting
status, and stop quietly once the parent stops reading."""

from __future__ import annotations

import dataclasses
import io
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from kitshot.core.job_records import Job
from kitshot.core.records import Personality
from kitshot.platform.pipes import decode
from kitshot.runtime import sync_process
from kitshot.runtime.contracts import LogLine, WorkerStatus
from kitshot.runtime.worker_child import ChildLink
from kitshot.runtime.worker_wire import status_from_json, status_to_json

LINKS: dict[str, Callable[[Any], Any]] = {"worker": ChildLink, "sync": sync_process._Link}

STATUS_KEYS = {
    "state", "detail", "current", "paused", "gpu_fault", "generate_now", "models_loaded",
    "done", "failed", "last_error", "reason", "values", "since",
}  # fmt: skip


class Slow(io.StringIO):
    """Writes one character at a time, letting other threads in between."""

    def write(self, s: str) -> int:
        for ch in s:
            super().write(ch)
            time.sleep(0)
        return len(s)


def _within(seconds: float, fn: Callable[[], None]) -> None:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"still blocked after {seconds} s"
    assert not errors, errors


def _status(**kw: Any) -> WorkerStatus:
    fields: dict[str, Any] = {
        "state": "running",
        "detail": "drawing",
        "current": None,
        "paused": False,
        "gpu_fault": False,
        "generate_now": True,
        "models_loaded": True,
        "done": 3,
        "failed": 1,
        "last_error": None,
        "log": (LogLine("12:00:00", "kept out of the status"),),
    }
    fields.update(kw)
    return WorkerStatus(**fields)


def _job() -> Job:
    return Job(
        7, 1002, "initial", "a", 100, None, "Name", True, False, 180, 12, 22,
        personality=Personality(10, 11, 12, 13, 14, 15, 16, 17), staff=True, staff_job="Coach",
    )  # fmt: skip


def test_status_reports_reenter_the_links_lock_without_blocking() -> None:
    out = io.StringIO()
    link = ChildLink(out)

    def read() -> WorkerStatus:
        link.line(LogLine("12:00:00", "logged while the status is read"))
        return _status()

    _within(1.0, lambda: link.status(read))
    sent = [decode(line) for line in out.getvalue().splitlines()]
    assert [m["type"] for m in sent if m] == ["line", "status"]


@pytest.mark.parametrize("kind", list(LINKS))
def test_links_write_whole_lines_from_many_threads(kind: str) -> None:
    out = Slow()
    link = LINKS[kind](out)
    threads = [
        threading.Thread(target=lambda n=n: [link.send({"n": n, "i": i}) for i in range(40)])
        for n in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    lines = out.getvalue().splitlines()
    assert len(lines) == 240 and all(decode(line) is not None for line in lines)


@pytest.mark.parametrize("kind", list(LINKS))
@pytest.mark.parametrize("error", [ValueError, BrokenPipeError, OSError])
def test_links_go_quiet_once_the_parent_stops_reading(kind: str, error: type) -> None:
    class Gone(io.StringIO):
        writes = 0

        def write(self, s: str) -> int:
            Gone.writes += 1
            raise error("parent gone")

    link = LINKS[kind](Gone())
    link.send({"type": "line", "text": "first"})
    assert link.broken
    link.send({"type": "line", "text": "second"})
    assert Gone.writes == 1


@pytest.mark.parametrize("kind", list(LINKS))
def test_a_closed_stream_marks_the_link_broken(kind: str) -> None:
    out = io.StringIO()
    out.close()
    link = LINKS[kind](out)
    link.send({"type": "line", "text": "x"})
    assert link.broken


def test_the_status_wire_keys_and_types() -> None:
    status = _status(
        current=_job(), reason="drawing", values={"name": "Name"}, since="2026-11-29T10:00:00+00:00"
    )
    data = status_to_json(status)
    assert set(data) == STATUS_KEYS  # the log travels line by line
    assert set(data["current"]) == {f.name for f in dataclasses.fields(Job)}
    assert data["current"]["personality"] == dataclasses.asdict(status.current.personality)  # type: ignore[union-attr]
    back = status_from_json({**data, "added_by_a_newer_child": 1})
    assert back == dataclasses.replace(status, log=())
    assert isinstance(back.current, Job) and isinstance(back.current.personality, Personality)


def test_a_status_without_the_optional_keys_reads_with_defaults() -> None:
    data = status_to_json(_status())
    for name in ("reason", "values", "since", "current"):
        del data[name]
    back = status_from_json(data)
    assert back.current is None and back.log == ()
    assert (back.reason, back.values, back.since) == ("", {}, None)
    del data["state"]
    with pytest.raises(KeyError):
        status_from_json(data)
