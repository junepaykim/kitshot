#!/usr/bin/env python3
"""Explicit synthetic WebView2 profile. Run --self-test offline on any platform."""

import argparse
import json
import os
import platform
import re
import sqlite3
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]

from support.web_profile import episode_samples, native_windows, self_test, summarize, workloads


def matrix(opts, root):
    """One fresh process/profile per cold repetition. Keep only sanitized reports."""
    from kitshot.platform.procs import run_quiet

    scenarios = [w.key for w in workloads()] if opts.scenario is None else [opts.scenario]
    reports = []
    failures = []
    for scenario in scenarios:
        for run in range(opts.cold_runs):
            destination = root / f"{scenario}-{run}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--windows",
                "--single",
                "--scenario",
                scenario,
                "--repeats",
                str(opts.repeats),
                "--dwell",
                str(opts.dwell),
                "--revision",
                opts.revision,
                "--json",
                str(destination),
            ]
            try:
                child = run_quiet(
                    command,
                    timeout=300 + opts.repeats * (180 + opts.dwell * 5),
                    capture_output=True,
                    env={**os.environ, "TMPDIR": str(root), "TMP": str(root), "TEMP": str(root)},
                )
                if destination.exists():
                    reports.append(json.loads(destination.read_text(encoding="utf-8")))
                if child.returncode or not destination.exists():
                    failures.append(f"{scenario} cold run {run + 1} failed")
            except Exception as exc:  # noqa: BLE001 - no local paths or raw logs
                failures.append(f"{scenario} cold run {run + 1}: {type(exc).__name__}")
    summary = {}
    for scenario in scenarios:
        group = [r for r in reports if r.get("scenario") == scenario]
        samples = {}
        for report in group:
            for episode in report.get("episodes", []):
                name = episode["name"]
                if name.startswith("cold-"):
                    for metric, value in episode_samples(episode).items():
                        samples.setdefault(f"{name}/{metric}", []).append(value)
        summary[scenario] = {key: summarize(values) for key, values in samples.items()}
    return {
        "runs": reports,
        "cold_summary": summary,
        "failures": failures,
        "expected_runs": len(scenarios) * opts.cold_runs,
        "completed_runs": len(reports),
        "skip_count": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--windows", action="store_true")
    parser.add_argument("--scenario", choices=[w.key for w in workloads()])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dwell", type=float, default=4)
    parser.add_argument("--revision", default="unspecified")
    parser.add_argument("--json", type=Path, help="sanitized report destination")
    opts = parser.parse_args()
    if opts.repeats < 1 or opts.cold_runs < 1 or opts.dwell < 2:
        parser.error("positive repeats and at least two seconds dwell required")
    if opts.windows and os.name != "nt":
        parser.error("--windows requires native Windows")
    if opts.single and not opts.scenario:
        parser.error("single run requires a scenario")
    if opts.revision != "unspecified" and not re.fullmatch(r"[0-9a-fA-F]{7,64}", opts.revision):
        parser.error("revision must be a Git hexadecimal revision")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    started = time.perf_counter()
    temp = TemporaryDirectory(prefix="kitshot-profile-")
    root = Path(temp.name)
    try:
        if opts.self_test:
            result = {"self_test": "pass", "counts": self_test(root), "failures": []}
        elif opts.single:
            workload = next(w for w in workloads() if w.key == opts.scenario)
            try:
                result = native_windows(root, workload, opts.repeats, opts.dwell)
            except Exception as exc:  # noqa: BLE001 - sanitized failure report
                result = {"failures": [type(exc).__name__], "skip_count": 0}
            result["scenario"] = opts.scenario
        else:
            result = matrix(opts, root)
    finally:
        # WebView2 can release its isolated profile handles shortly after the
        # last native window exits. Retry only the directory we just created.
        for _ in range(20):
            try:
                temp.cleanup()
            except OSError:
                time.sleep(0.5)
            else:
                break
    if root.exists():
        result["failures"].append("disposable profile cleanup failed")
    result.update(
        {
            "report_version": 1,
            "revision": opts.revision,
            "total_duration_ms": (time.perf_counter() - started) * 1000,
            "platform": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "logical_processors": os.cpu_count(),
            "units": {"duration": "ms", "storage": "bytes", "counts": "count"},
            "asset_state": "source assets; synthetic masters; ready-cache markers with no model weights",
            "repeats": opts.repeats,
            "cold_runs": 1 if opts.single else opts.cold_runs,
            "dwell_seconds": opts.dwell,
            "cleanup": "failed" if root.exists() else "pass",
            "failure_count": len(result["failures"]),
        }
    )
    output = json.dumps(result, indent=2, allow_nan=False)
    if opts.json:
        opts.json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
