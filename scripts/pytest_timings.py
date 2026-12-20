"""Record pytest timings in CI and check reports against the expected shards.

Use 'run --output PATH -- [pytest args]' for the suite or a --collect-only manifest.
'merge' keeps the original shard reports and can compare them to a serial reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import pytest


SCHEMA = 1
PHASES = ("setup", "call", "teardown")
OUTCOMES = ("passed", "failed", "skipped", "xfailed", "xpassed", "xpassed_strict")
COMPONENT = r"[A-Za-z_][A-Za-z0-9_.-]*"
MODULE = rf"(?:{COMPONENT}/)*{COMPONENT}"
MEMBER = r"[A-Za-z_][A-Za-z0-9_]*"
DIGEST = r"[a-f0-9]{64}"
NODE = rf"{MODULE}(?:::{MEMBER})*(?:\[sha256:{DIGEST}\])?"
SHA = r"(?:[a-f0-9]{40}|[a-f0-9]{64})"
SHARD = r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
PLATFORMS = ("Linux", "Windows", "Darwin", "Other")


class Result(TypedDict):
    outcome: str
    reason_id: str | None


class Phase(Result):
    duration_seconds: float


class Report(TypedDict):
    schema: int
    mode: str
    platform: str
    sha: str | None
    run_id: int | None
    attempt: int
    shard: str
    elapsed_seconds: float
    exit_code: int | None
    complete: bool
    nodes: dict[str, dict[str, Phase]]
    collection: dict[str, Result]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def node_id(raw_id: str) -> str:
    # Pytest ids start with root-relative source names, then class/function names.
    # The optional parameter id can contain arbitrary data, as can custom item names.
    source, separator, name = raw_id.partition("::")
    source = source.replace("\\", "/")
    members, parameters, parameter_id = name.partition("[")
    if not re.fullmatch(MODULE, source):
        return f"node_{digest(raw_id)}"
    if not separator:
        return source
    if not all(re.fullmatch(MEMBER, member) for member in members.split("::")):
        return f"{source}::node_{digest(raw_id)}"
    suffix = f"[sha256:{digest(parameter_id)}]" if parameters else ""
    return f"{source}::{members}{suffix}"


def reason_id(reason: str, config: pytest.Config) -> str:
    # Read pytest's existing temp root without triggering creation. Its location
    # varies across runners, while the remainder of an OSError is comparable.
    factory = getattr(config, "_tmp_path_factory", None)
    basetemp = getattr(factory, "_basetemp", None)
    for root, replacement in ((basetemp, "<pytest-temp>"), (config.rootpath, "<checkout>")):
        if root is not None and root != root.parent:
            native = str(root)
            for form in {native, native.replace("\\", "\\\\"), root.as_posix()}:
                reason = reason.replace(form, replacement)
    return digest(reason)


def outcome(report: pytest.CollectReport | pytest.TestReport, config: pytest.Config) -> Result:
    expected_failure = getattr(report, "wasxfail", None)
    if expected_failure is not None:
        return {
            "outcome": "xfailed" if report.skipped else "xpassed",
            "reason_id": reason_id(expected_failure, config),
        }
    detail = report.longrepr
    if report.failed and isinstance(detail, str) and detail.startswith("[XPASS(strict)] "):
        return {
            "outcome": "xpassed_strict",
            "reason_id": reason_id(detail.removeprefix("[XPASS(strict)] "), config),
        }
    reason = str(detail[2] if isinstance(detail, tuple) else detail) if report.skipped else None
    return {
        "outcome": report.outcome,
        "reason_id": reason_id(reason, config) if reason is not None else None,
    }


def completed_test(phases: dict[str, Phase]) -> bool:
    return (
        "setup" in phases
        and "teardown" in phases
        and (phases["setup"]["outcome"] != "passed" or "call" in phases)
    )


class Timings:
    def __init__(self) -> None:
        self.mode = "test"
        self.collected = False
        self.duplicate = False
        self.nodes: dict[str, dict[str, Phase]] = {}
        self.collection: dict[str, Result] = {}

    def pytest_configure(self, config: pytest.Config) -> None:
        self.config = config
        if config.option.collectonly:
            self.mode = "collect"

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collected = True
        for item in session.items:
            key = node_id(item.nodeid)
            if key in self.nodes:
                self.duplicate = True
            self.nodes.setdefault(key, {})

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if not report.passed:
            key = node_id(report.nodeid)
            if key in self.collection:
                self.duplicate = True
            self.collection[key] = outcome(report, self.config)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        phases = self.nodes.setdefault(node_id(report.nodeid), {})
        if report.when in phases:
            self.duplicate = True
        phases[report.when] = {**outcome(report, self.config), "duration_seconds": report.duration}

    def report(self, args: argparse.Namespace, elapsed: float, exit_code: int | None) -> Report:
        final = self.collected and bool(self.nodes) and not self.duplicate and exit_code in (0, 1)
        final &= all(result["outcome"] == "skipped" for result in self.collection.values())
        if self.mode == "test":
            final &= all(completed_test(phases) for phases in self.nodes.values())
        system = platform.system()
        return {
            "schema": SCHEMA,
            "mode": self.mode,
            "platform": system if system in PLATFORMS else "Other",
            "sha": args.sha or checkout_sha(),
            "run_id": positive_env("GITHUB_RUN_ID"),
            "attempt": positive_env("GITHUB_RUN_ATTEMPT") or 1,
            "shard": args.shard,
            "elapsed_seconds": elapsed,
            "exit_code": exit_code,
            "complete": final,
            "nodes": self.nodes,
            "collection": self.collection,
        }


def positive_env(key: str) -> int | None:
    value = os.environ.get(key, "")
    return int(value) if re.fullmatch(r"[1-9][0-9]{0,19}", value) else None


def checkout_sha() -> str | None:
    try:
        output = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    sha = output.decode("ascii", errors="replace").strip()
    return sha if re.fullmatch(SHA, sha) else None


def write_json(path: Path, data: object) -> None:
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each run/attempt/shard has its own immutable artifact. Refuse to overwrite.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def run(args: argparse.Namespace, plugins: Sequence[object] = ()) -> int:
    import pytest

    timings = Timings()
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    started = time.perf_counter()
    exit_code = None
    try:
        exit_code = int(pytest.main(pytest_args, plugins=[timings, *plugins]))
        return exit_code
    except KeyboardInterrupt:
        exit_code = int(pytest.ExitCode.INTERRUPTED)
        return exit_code
    finally:
        elapsed = time.perf_counter() - started
        try:
            write_json(args.output, timings.report(args, elapsed, exit_code))
        except (OSError, ValueError):
            # A separate summary/upload step surfaces telemetry errors. Keep pytest's status.
            print("Could not write the pytest timing report.", file=sys.stderr)


def matches(value: object, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def seconds(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def integer(value: object, minimum: int) -> bool:
    return type(value) is int and minimum <= value < 10**20


def valid_result(result: object, *, phase: bool = False) -> bool:
    fields = ("outcome", "reason_id", "duration_seconds") if phase else ("outcome", "reason_id")
    return (
        isinstance(result, dict)
        and result.keys() == set(fields)
        and result["outcome"] in (OUTCOMES if phase else ("skipped", "failed"))
        and (result["reason_id"] is None or matches(result["reason_id"], DIGEST))
        and (not phase or seconds(result["duration_seconds"]))
    )


def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate timing report keys")
    return fields


def read_report(path: Path) -> Report:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not (
        isinstance(data, dict)
        and data.keys() == Report.__required_keys__
        and type(data["schema"]) is int
        and data["schema"] == SCHEMA
        and data["mode"] in ("test", "collect")
        and data["platform"] in PLATFORMS
        and (data["sha"] is None or matches(data["sha"], SHA))
        and (data["run_id"] is None or integer(data["run_id"], 1))
        and integer(data["attempt"], 1)
        and matches(data["shard"], SHARD)
        and seconds(data["elapsed_seconds"])
        and (data["exit_code"] is None or integer(data["exit_code"], 0))
        and type(data["complete"]) is bool
        and isinstance(data["nodes"], dict)
        and isinstance(data["collection"], dict)
    ):
        raise ValueError("Invalid timing report")
    if not all(
        matches(key, NODE)
        and isinstance(phases, dict)
        and all(
            phase in PHASES and valid_result(value, phase=True) for phase, value in phases.items()
        )
        for key, phases in data["nodes"].items()
    ) or not all(
        matches(key, NODE) and valid_result(value) for key, value in data["collection"].items()
    ):
        raise ValueError("Invalid node or phase data")
    if data["complete"] and (
        data["exit_code"] not in (0, 1)
        or any(entry["outcome"] != "skipped" for entry in data["collection"].values())
        or not data["nodes"]
        or (data["mode"] == "test" and not all(map(completed_test, data["nodes"].values())))
        or (data["mode"] == "collect" and (data["exit_code"] != 0 or any(data["nodes"].values())))
    ):
        raise ValueError("Inconsistent timing report")
    return data


def node_outcome(phases: dict[str, Phase]) -> str:
    if not completed_test(phases):
        return "incomplete"
    statuses = {phase: result["outcome"] for phase, result in phases.items()}
    if statuses["setup"] == "failed" or statuses["teardown"] == "failed":
        return "error"
    for status in ("failed", "xpassed_strict", "xfailed", "skipped", "xpassed"):
        if status in statuses.values():
            return status
    return "passed"


def format_summary(reports: list[Report]) -> list[str]:
    lines = ["## Pytest timings", ""]
    for report in reports:
        lines.append(
            f"- {report['platform']} · run {report['run_id'] or 'local'} · "
            f"attempt {report['attempt']} · shard {report['shard']} · "
            f"checkout {report['sha'] or 'unknown'} · "
            f"{'complete' if report['complete'] else 'partial'} · "
            f"pytest exit {report['exit_code']} · {report['elapsed_seconds']:.3f} s elapsed"
        )
    if not reports:
        return lines
    if len(reports) > 1:
        elapsed = [report["elapsed_seconds"] for report in reports]
        lines.extend(
            [
                "",
                f"Longest shard elapsed {max(elapsed):.3f} s. Sum of shard elapsed {sum(elapsed):.3f} s.",
            ]
        )
    nodes = [(key, phases) for report in reports for key, phases in report["nodes"].items()]
    collected_only = all(report["mode"] == "collect" for report in reports)
    collection_counts = Counter(
        result["outcome"] for report in reports for result in report["collection"].values()
    )
    lines.extend(
        [
            "",
            (
                f"{len(nodes)} collected node(s). Collection skips {collection_counts['skipped']}. "
                f"Collection errors {collection_counts['failed']}."
            ),
        ]
    )
    if collected_only:
        return lines
    counts = Counter(node_outcome(phases) for _, phases in nodes)
    totals = {
        phase: sum(phases[phase]["duration_seconds"] for _, phases in nodes if phase in phases)
        for phase in PHASES
    }
    lines.extend(
        [
            "Node outcomes — "
            + ", ".join(f"{status} {count}" for status, count in sorted(counts.items())),
            f"Summed test time {sum(totals.values()):.3f} s ("
            + ", ".join(f"{phase} {duration:.3f} s" for phase, duration in totals.items())
            + ").",
        ]
    )
    timings = [
        (sum(result["duration_seconds"] for result in phases.values()), key)
        for key, phases in nodes
        if phases
    ]
    module_totals: Counter[str] = Counter()
    for duration, key in timings:
        module_totals[key.split("::", 1)[0].split("[", 1)[0]] += duration
    for label, rows in (
        ("Slowest tests", timings),
        ("Slowest modules", [(duration, key) for key, duration in module_totals.items()]),
    ):
        if rows:
            lines.extend(["", f"### {label}", ""])
            lines.extend(
                f"- {duration:.3f} s · " + "`" + key + "`"
                for duration, key in sorted(rows, key=lambda row: (-row[0], row[1]))[:10]
            )
    return lines


def show_summary(lines: list[str], step_summary: bool) -> None:
    text = "\n".join(lines) + "\n"
    destination = os.environ.get("GITHUB_STEP_SUMMARY") if step_summary else None
    if destination:
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(text)
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))


def summary(args: argparse.Namespace) -> int:
    try:
        report = read_report(args.report)
    except (OSError, ValueError):
        show_summary(
            ["## Pytest timings", "", "The timing report is missing or invalid."], args.step_summary
        )
        return 1
    show_summary(format_summary([report]), args.step_summary)
    # The test step owns the pytest result, including complete runs with failing tests.
    return int(report["exit_code"] == 0 and not report["complete"])


def phase_results(phases: dict[str, Phase]) -> dict[str, tuple[str, str | None]]:
    return {phase: (entry["outcome"], entry["reason_id"]) for phase, entry in phases.items()}


def compare_reference(
    reference: Report, nodes: dict[str, dict[str, Phase]], collection: dict[str, Result]
) -> list[str]:
    issues = []
    missing, extra = (
        reference["nodes"].keys() - nodes.keys(),
        nodes.keys() - reference["nodes"].keys(),
    )
    if missing:
        issues.append(f"Shards are missing {len(missing)} node(s) from the serial reference.")
    if extra:
        issues.append(f"Shards include {len(extra)} node(s) outside the serial reference.")
    if collection != reference["collection"]:
        issues.append("Collection skips or errors differ from the serial reference.")
    if reference["mode"] == "test":
        changed = sum(
            phase_results(nodes[key]) != phase_results(reference["nodes"][key])
            for key in nodes.keys() & reference["nodes"].keys()
        )
        if changed:
            issues.append(f"{changed} node(s) have different phase outcomes or reasons.")
    return issues


def merge(args: argparse.Namespace) -> int:
    reports: list[Report] = []
    issues = []
    for index, path in enumerate(args.reports, 1):
        try:
            reports.append(read_report(path))
        except (OSError, ValueError):
            issues.append(f"Input report {index} is missing or invalid.")

    expected = set(args.expected_shard)
    counts = Counter(report["shard"] for report in reports)
    for shard in sorted(expected - counts.keys()):
        issues.append(f"Missing shard {shard}.")
    for shard in sorted(counts.keys() - expected):
        issues.append(f"Unexpected shard {shard}.")
    for shard, count in sorted(counts.items()):
        if count > 1:
            issues.append(f"Duplicate shard {shard}.")
    identities = {
        (report["platform"], report["sha"], report["run_id"], report["attempt"])
        for report in reports
    }
    if len(identities) > 1:
        issues.append("Reports have different platforms, checkouts, runs or attempts.")

    nodes: dict[str, dict[str, Phase]] = {}
    collection: dict[str, Result] = {}
    for report in reports:
        shard = report["shard"]
        if report["mode"] != "test" or not report["complete"]:
            issues.append(f"Shard {shard} is partial or did not run tests.")
        if report["exit_code"] != 0:
            issues.append(f"Shard {shard} did not pass pytest.")
        if nodes.keys() & report["nodes"].keys():
            issues.append(f"Shard {shard} includes duplicate test nodes.")
        if any(
            key in collection and collection[key] != result
            for key, result in report["collection"].items()
        ):
            issues.append(
                f"Shard {shard} includes different collection outcomes for the same collector."
            )
        nodes.update(report["nodes"])
        collection.update(report["collection"])

    if args.reference:
        try:
            reference = read_report(args.reference)
        except (OSError, ValueError):
            issues.append("The serial reference is missing or invalid.")
        else:
            if not reference["complete"]:
                issues.append("The serial reference is partial.")
            if {identity[:2] for identity in identities} != {
                (reference["platform"], reference["sha"])
            }:
                issues.append("Reports and serial reference have different platforms or checkouts.")
            issues.extend(compare_reference(reference, nodes, collection))

    try:
        write_json(
            args.output,
            {"schema": SCHEMA, "passed": not issues, "issues": issues, "reports": reports},
        )
    except (OSError, ValueError):
        issues.append("Could not write the merged pytest timing report.")
    lines = format_summary(reports) if len(identities) <= 1 else ["## Pytest timings"]
    if issues:
        lines.extend(["", "### Merge issues", "", *(f"- {issue}" for issue in issues)])
    show_summary(lines, args.step_summary)
    return int(bool(issues))


def checked(pattern: str) -> Callable[[str], str]:
    def validate(value: str) -> str:
        if not matches(value, pattern):
            raise argparse.ArgumentTypeError("Invalid timing identifier")
        return value

    return validate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    record = modes.add_parser("run", help="run pytest and save a timing report")
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--shard", type=checked(SHARD), default="full")
    record.add_argument("--sha", type=checked(SHA))
    record.add_argument("pytest_args", nargs=argparse.REMAINDER, help="pass pytest args after --")
    record.set_defaults(action=run)

    display = modes.add_parser("summary", help="show the slowest tests and modules")
    display.add_argument("report", type=Path)
    display.add_argument("--step-summary", action="store_true")
    display.set_defaults(action=summary)

    combine = modes.add_parser("merge", help="validate and combine shard reports")
    combine.add_argument("--output", type=Path, required=True)
    combine.add_argument("--expected-shard", type=checked(SHARD), action="append", required=True)
    combine.add_argument(
        "--reference", type=Path, help="serial timing report or collect-only manifest"
    )
    combine.add_argument("--step-summary", action="store_true")
    combine.add_argument("reports", type=Path, nargs="*")
    combine.set_defaults(action=merge)

    args = parser.parse_args()
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
