"""Run complete Windows test groups and verify the reports before accepting the suite."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from scripts import pytest_timings as timings

if TYPE_CHECKING:
    import pytest

# DEBT-030 Linux trial module totals (seconds): web 240, runtime 159, rest ~147.
# Keep whole modules together and assign every new module to exactly one group.
SHARDS = ("web", "runtime", "other")
ROLES = ("serial", "manifest", *SHARDS)
MODES = {
    "serial": ("serial",),
    "compare": ROLES,
    "parallel": ("manifest", *SHARDS),
}


def shard_for(module: str) -> str:
    for group in ("web", "runtime"):
        if module.startswith(f"tests/integration/{group}/"):
            return group
    return "other"


class SelectShard:
    def __init__(self, shard: str) -> None:
        self.shard = shard

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        selected, deselected = [], []
        for item in items:
            path = item.path
            module = (
                path.relative_to(config.rootpath).as_posix()
                if path.is_relative_to(config.rootpath)
                else ""
            )
            (selected if shard_for(module) == self.shard else deselected).append(item)
        items[:] = selected
        if deselected:
            config.hook.pytest_deselected(items=deselected)


def run(args: argparse.Namespace) -> int:
    args.shard = args.role
    args.sha = None  # Record the actual checkout on every role.
    args.pytest_args = ["-q"] if args.quiet else []
    if args.role == "manifest":
        args.pytest_args.append("--collect-only")
    plugins = [SelectShard(args.role)] if args.role in SHARDS else []
    return timings.run(args, plugins)


def expectations_sha256(
    nodes: dict[str, dict[str, timings.Phase]], collection: dict[str, timings.Result]
) -> str:
    """Fingerprint only non-pass outcomes so additional passing tests need no policy update."""
    causes = {
        key: {
            phase: (result["outcome"], result["reason_id"])
            for phase, result in phases.items()
            if result["outcome"] != "passed"
        }
        for key, phases in nodes.items()
        if any(result["outcome"] != "passed" for result in phases.values())
    }
    canonical = json.dumps(
        {"nodes": causes, "collection": collection}, sort_keys=True, separators=(",", ":")
    )
    return timings.digest(canonical)


def verify(
    reports: dict[str, timings.Report],
    mode: str,
    identity: tuple[str, str, int, int],
    expectations: str,
) -> tuple[list[str], str | None]:
    issues = []
    for role in MODES[mode]:
        if role not in reports:
            issues.append(f"Missing or invalid {role} report.")
            continue
        report = reports[role]
        if (report["platform"], report["sha"], report["run_id"], report["attempt"]) != identity:
            issues.append(
                f"The {role} report has different platform, checkout, run or attempt metadata."
            )
        expected_mode = "collect" if role == "manifest" else "test"
        if (
            report["shard"] != role
            or report["mode"] != expected_mode
            or not report["complete"]
            or report["exit_code"] != 0
        ):
            issues.append(f"The {role} report did not complete successfully.")

    if issues:
        return issues, None

    if mode == "serial":
        report = reports["serial"]
        return [], expectations_sha256(report["nodes"], report["collection"])

    manifest = reports["manifest"]
    nodes = {}
    seen: Counter[str] = Counter()
    for shard in SHARDS:
        report = reports[shard]
        nodes.update(report["nodes"])
        seen.update(report["nodes"].keys())
        if report["collection"] != manifest["collection"]:
            issues.append(f"Collection outcomes in {shard} differ from the manifest.")
        if any(
            shard_for(key.split("::", 1)[0]) != shard
            for key in report["nodes"]
            if key.startswith("tests/")
        ):
            issues.append(f"The {shard} report contains a test assigned to another shard.")
    duplicate_count = sum(count > 1 for count in seen.values())
    if duplicate_count:
        issues.append(f"{duplicate_count} test node(s) ran in multiple shards.")
    issues.extend(timings.compare_reference(manifest, nodes, manifest["collection"]))
    if mode == "compare":
        issues.extend(timings.compare_reference(reports["serial"], nodes, manifest["collection"]))

    fingerprint = expectations_sha256(nodes, manifest["collection"])
    if mode == "parallel":
        if not timings.matches(expectations, timings.DIGEST):
            issues.append("Standalone parallel mode requires a reviewed expectations fingerprint.")
        elif fingerprint != expectations:
            issues.append(
                "Parallel phase outcomes or reason IDs differ from the reviewed expectations."
            )

    return issues, fingerprint if not issues else None


def aggregate(args: argparse.Namespace) -> int:
    run_id = timings.positive_env("GITHUB_RUN_ID")
    attempt = timings.positive_env("GITHUB_RUN_ATTEMPT")
    reports = {}
    issues = []
    fingerprint = None
    if args.suites_result != "success":
        issues.append("One or more Windows suite jobs did not succeed.")
    if args.download_result != "success":
        issues.append("Could not download the Windows reports for this attempt.")
    if args.mode not in MODES:
        issues.append("The Windows suite mode is invalid.")
    elif run_id is None or attempt is None:
        issues.append("GitHub run ID or attempt is missing.")
    else:
        for role in MODES[args.mode]:
            artifact = f"windows-pytest-attempt-{attempt}-{role}"
            try:
                reports[role] = timings.read_report(args.reports / artifact / "pytest-timings.json")
            except (OSError, ValueError):
                continue
        validation_issues, fingerprint = verify(
            reports, args.mode, ("Windows", args.commit, run_id, attempt), args.expectations
        )
        issues.extend(validation_issues)

    evidence = {
        "schema": 1,
        "passed": not issues,
        "mode": args.mode if args.mode in MODES else "invalid",
        "platform": "Windows",
        "sha": args.commit,
        "run_id": run_id,
        "attempt": attempt,
        "expectations_sha256": fingerprint if not issues else None,
        "reports": {
            role: {
                "complete": report["complete"],
                "exit_code": report["exit_code"],
                "nodes": len(report["nodes"]),
            }
            for role, report in reports.items()
        },
        "issues": issues,
    }
    timings.write_json(args.output, evidence)
    lines = ["## Windows test gate", "", f"Mode **{evidence['mode']}**"]
    if issues:
        lines.extend(["", *(f"- {issue}" for issue in issues)])
    else:
        lines.extend(["", f"Expectations SHA-256: {fingerprint}", ""])
        displayed = (
            [reports["serial"]] if args.mode == "serial" else [reports[shard] for shard in SHARDS]
        )
        lines.extend(timings.format_summary(displayed))
    timings.show_summary(lines, args.step_summary)
    return int(bool(issues))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    suite = commands.add_parser("run")
    suite.add_argument("--role", choices=ROLES, required=True)
    suite.add_argument("--output", type=Path, required=True)
    suite.add_argument("--quiet", action="store_true")
    suite.set_defaults(action=run)

    gate = commands.add_parser("aggregate")
    gate.add_argument("--mode", required=True)
    gate.add_argument("--commit", required=True, type=timings.checked(timings.SHA))
    gate.add_argument("--expectations", default="")
    gate.add_argument("--suites-result", required=True)
    gate.add_argument("--download-result", required=True)
    gate.add_argument("--reports", required=True, type=Path)
    gate.add_argument("--output", required=True, type=Path)
    gate.add_argument("--step-summary", action="store_true")
    gate.set_defaults(action=aggregate)

    args = parser.parse_args()
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
