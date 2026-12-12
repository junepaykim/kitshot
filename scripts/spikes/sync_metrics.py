"""Measurement contract for the opt-in, serial sync benchmark (no production hooks).

Durations are monotonic nanoseconds. Child lifetime is parent launch to reaping; setup
and result hashing are reported separately and never enter sync_ns. A phase's exclusive
time omits directly nested phases. Absent phases and unavailable OS counters are null.
Memory is in bytes for this process only. OS peak working set is the lifetime high
water mark at the sampling instant, including memory allocated before sync began.
GC counts and elapsed times are per generation during the observed sync.
"""

from __future__ import annotations

import gc
import itertools
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERSION = 1
PHASES = (
    "sync",
    "lock_wait",
    "copy",
    "league_pass",
    "people_pass",
    "player_read",
    "fixture_read",
    "staff_read",
    "conversion",
    "photo_scan",
    "ingest_preparation",
    "writer_hold",
    "planning",
    "commit",
    "publication",
)
MEMORY = ("rss_bytes", "peak_working_set_bytes", "private_commit_bytes")
LIFETIME = ("launch_ns", "setup_ns", "sync_ns", "hash_ns", "exit_ns")
CASES = ("first", "repeat", "changed", "replay")


def process_memory(*, peak_private: bool = False) -> dict[str, int | None]:
    """Use native counters only. Linux VmHWM/VmRSS and Windows PROCESS_MEMORY_COUNTERS_EX."""
    result = dict.fromkeys(MEMORY)
    if peak_private:
        result["peak_private_commit_bytes"] = None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                name, _, value = line.partition(":")
                if name in {"VmRSS", "VmHWM"}:
                    size, units = value.split()
                    if units == "kB":
                        result[{"VmRSS": MEMORY[0], "VmHWM": MEMORY[1]}[name]] = int(size) * 1024
        except (OSError, ValueError):
            pass
    elif os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (key, ctypes.c_size_t)
                for key in (
                    "peak_ws",
                    "ws",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                    "private",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if query(current(), ctypes.byref(counters), counters.cb):
            if peak_private:
                result["peak_private_commit_bytes"] = counters.peak_pagefile
            result.update(
                zip(MEMORY, (counters.ws, counters.peak_ws, counters.private), strict=True)
            )
    return result


@dataclass
class _Interval:
    name: str
    start_ns: int
    nested_ns: int = 0


@dataclass
class Collector:
    clock: Callable[[], int] = time.perf_counter_ns
    memory: Callable[[], dict[str, int | None]] = process_memory
    events: list[dict[str, Any]] = field(default_factory=list)
    gc_stats: list[dict[str, int]] = field(
        default_factory=lambda: [{"count": 0, "elapsed_ns": 0} for _ in range(3)]
    )
    _stack: list[_Interval] = field(default_factory=list, init=False)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in PHASES or (not self._stack) != (name == "sync"):
            raise ValueError("invalid phase nesting")
        before = self.memory()
        frame = _Interval(name, self.clock())
        self._stack.append(frame)
        try:
            yield
        finally:
            end = self.clock()
            self._stack.pop()
            elapsed = end - frame.start_ns
            if self._stack:
                self._stack[-1].nested_ns += elapsed
            self.events.append(
                {
                    "name": name,
                    "start_ns": frame.start_ns,
                    "end_ns": end,
                    "inclusive_ns": elapsed,
                    "exclusive_ns": elapsed - frame.nested_ns,
                    "before": before,
                    "after": self.memory(),
                }
            )

    @contextmanager
    def observe_gc(self) -> Iterator[None]:
        started = {}

        def callback(event: str, info: dict[str, int]) -> None:
            gen = info["generation"]
            if event == "start":
                started[gen] = self.clock()
            elif gen in started:
                stats = self.gc_stats[gen]
                stats["elapsed_ns"] += self.clock() - started.pop(gen)
                stats["count"] += 1

        gc.callbacks.append(callback)
        try:
            yield
        finally:
            gc.callbacks.remove(callback)

    def metrics(self) -> dict[str, Any]:
        phases = dict.fromkeys(PHASES)
        for event in self.events:
            totals = phases[event["name"]]
            if totals is None:
                totals = phases[event["name"]] = {"calls": 0, "inclusive_ns": 0, "exclusive_ns": 0}
            totals["calls"] += 1
            for key in ("inclusive_ns", "exclusive_ns"):
                totals[key] += event[key]
        return {"phases": phases, "events": self.events, "gc": self.gc_stats}


def lifetime(
    launch: int, ready: int, sync_start: int, sync_end: int, hashed: int, exited: int
) -> dict[str, int]:
    """perf_counter_ns shares a clock across processes on supported Python 3.12+ hosts."""
    marks = (launch, ready, sync_start, sync_end, hashed, exited)
    if any(type(mark) is not int or mark < 0 for mark in marks) or marks != tuple(sorted(marks)):
        raise ValueError("invalid child timeline")
    return {
        **dict(zip(LIFETIME, (b - a for a, b in itertools.pairwise(marks)), strict=True)),
        "child_ns": exited - launch,
    }


def _uint(value: object) -> bool:
    return type(value) is int and value >= 0


def validate_sample(sample: dict[str, Any]) -> None:
    """Reject incomplete, crashed or inconsistent samples before performance comparisons."""
    if (
        sample.get("status") != "ok"
        or type(sample.get("exit_code")) is not int
        or sample["exit_code"] != 0
    ):
        raise ValueError("unsuccessful child")
    try:
        timing, metrics = sample["lifetime"], sample["metrics"]
        phases, events, stats = metrics["phases"], metrics["events"], metrics["gc"]
        if (
            not all(_uint(timing[k]) for k in (*LIFETIME, "child_ns"))
            or sum(timing[k] for k in LIFETIME) != timing["child_ns"]
            or set(phases) != set(PHASES)
            or not isinstance(events, list)
            or not events
            or len(stats) != 3
            or not all(_uint(row[k]) for row in stats for k in ("count", "elapsed_ns"))
        ):
            raise ValueError("incomplete sample metrics")
        # Events are emitted in postorder. Rebuild the nesting and totals from the intervals.
        pending = []
        computed = dict.fromkeys(PHASES)
        for event in events:
            name, start, end = event["name"], event["start_ns"], event["end_ns"]
            if name not in PHASES or not _uint(start) or not _uint(end) or end < start:
                raise ValueError("invalid phase event")
            for boundary in ("before", "after"):
                mem = event[boundary]
                if set(mem) != set(MEMORY) or not all(v is None or _uint(v) for v in mem.values()):
                    raise ValueError("invalid memory counters")
            nested = 0
            while pending and pending[-1][1] > start:
                left, right = pending.pop()
                if left < start or right > end:
                    raise ValueError("overlapping phase events")
                nested += right - left
            span = end - start
            if event["inclusive_ns"] != span or event["exclusive_ns"] != span - nested:
                raise ValueError("inconsistent phase durations")
            pending.append((start, end))
            totals = computed[name]
            if totals is None:
                totals = computed[name] = {"calls": 0, "inclusive_ns": 0, "exclusive_ns": 0}
            totals["calls"] += 1
            totals["inclusive_ns"] += span
            totals["exclusive_ns"] += span - nested
        if (
            computed != phases
            or events[-1]["name"] != "sync"
            or phases["sync"]["calls"] != 1
            or phases["sync"]["inclusive_ns"] != timing["sync_ns"]
            or any(
                left < events[-1]["start_ns"] or right > events[-1]["end_ns"]
                for left, right in pending
            )
        ):
            raise ValueError("inconsistent sync root")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("incomplete sample metrics") from exc


def validate_report(report: dict[str, Any]) -> None:
    """One run contains exactly one fresh child for each scenario in the declared case list."""
    import re

    if type(report.get("version")) is not int or report["version"] != VERSION:
        raise ValueError("incompatible report version")
    try:
        cases = report["cases"]
        samples = report["samples"]
        if (
            not isinstance(cases, list)
            or not cases
            or len(set(cases)) != len(cases)
            or any(case not in CASES for case in cases)
            or not isinstance(samples, list)
            or type(report["sample_count"]) is not int
            or len(samples) != len(cases)
            or len(samples) != report["sample_count"]
            or [s["case"] for s in samples] != cases
            or report["failures"] != []
        ):
            raise ValueError("incomplete benchmark run")
        for key in ("platform", "interpreter", "reader", "variant", "revision"):
            if not isinstance(report[key], str) or not report[key]:
                raise ValueError("incomplete run metadata")
        if report["extension"] is not None and not isinstance(report["extension"], str):
            raise ValueError("invalid extension metadata")
        for sample in samples:
            for key in ("input", "baseline"):
                if not re.fullmatch("[0-9a-f]{64}", sample[key]):
                    raise ValueError("invalid comparison identity")
            if not sample["counts"] or not all(_uint(v) for v in sample["counts"].values()):
                raise ValueError("invalid anonymized counts")
            validate_sample(sample)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete benchmark report") from exc
