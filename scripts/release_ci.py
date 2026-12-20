"""Decide whether the latest trusted main CI attempt can cover a release checkout."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scripts import verify_release, windows_shards

CI = ".github/workflows/ci.yml"
CONFIG = (CI, ".github/workflows/windows-tests.yml", ".python-version")
LINUX = "test (ubuntu-latest)"
WINDOWS = "test (windows-latest)"
AGGREGATE = "Windows test evidence / Aggregate Windows tests"
SHA = r"[0-9a-f]{40}"
DIGEST = r"[0-9a-f]{64}"
FAILED = {"failure", "timed_out"}
MAX_API_BYTES = 5 * 1024 * 1024
MAX_GATE_BYTES = 64 * 1024
Fetch = Callable[[str], bytes]


@dataclass(frozen=True)
class Decision:
    result: str
    reason: str
    run_id: int = 0
    attempt: int = 0


def positive(value: object) -> bool:
    return type(value) is int and value > 0


def suite_name(role: str) -> str:
    return f"Windows test evidence / Windows suite ({role})"


class HttpsRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Non-HTTPS GitHub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_api(endpoint: str) -> bytes:
    request = Request(
        f"https://api.github.com/{endpoint}",
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
    )
    # urllib copies only ordinary headers on redirect. The artifact host gets its signed URL.
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with build_opener(HttpsRedirect).open(request, timeout=20) as response:
        data = response.read(MAX_API_BYTES + 1)
    if len(data) > MAX_API_BYTES:
        raise ValueError("GitHub evidence exceeds size limit")
    return data


def items(fetch: Fetch, endpoint: str, key: str) -> list[dict]:
    data = json.loads(fetch(endpoint))
    values = data[key]
    if not isinstance(values, list) or data["total_count"] != len(values):
        raise ValueError("Incomplete GitHub response")
    return values


def newest_run(fetch: Fetch, actions: str, workflow: int, repo_id: int, commit: str) -> dict | None:
    params = urlencode({"branch": "main", "event": "push", "head_sha": commit, "per_page": 100})
    endpoint = f"{actions}/workflows/{workflow}/runs?{params}"
    trusted = [
        run
        for run in items(fetch, endpoint, "workflow_runs")
        if run["event"] == "push"
        and run["head_branch"] == "main"
        and run["head_sha"] == commit
        and run["path"] in {CI, f"{CI}@main", f"{CI}@refs/heads/main"}
        and run["workflow_id"] == workflow
        and run["head_repository"]["id"] == repo_id
        and run["repository"]["id"] == repo_id
        and positive(run["id"])
        and positive(run["run_number"])
    ]
    return max(trusted, key=lambda run: run["run_number"], default=None)


def completed(record: dict) -> bool:
    return record.get("status") == "completed" and record.get("conclusion") == "success"


def failed(record: dict) -> bool:
    return record.get("status") == "completed" and record.get("conclusion") in FAILED


def required_jobs(mode: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    jobs = {
        LINUX: ("ubuntu-latest", ("Install", "Lint", "Tests")),
        WINDOWS: ("ubuntu-latest", ("Require complete Windows test evidence",)),
        AGGREGATE: (
            "ubuntu-latest",
            ("Verify every required Windows report", "Upload Windows gate"),
        ),
    }
    lint_role = "manifest" if mode == "parallel" else "serial"
    for role in windows_shards.MODES[mode]:
        lint = ("Lint",) if role == lint_role else ()
        jobs[suite_name(role)] = (
            "windows-latest",
            ("Install locked Windows test dependencies", *lint, "Run pytest"),
        )
    return jobs


def job_state(job: dict, platform: str, required_steps: tuple[str, ...]) -> str:
    if failed(job):
        return "failed"
    step_list = job["steps"]
    steps = {step["name"]: step for step in step_list}
    if any(failed(steps.get(name, {})) for name in required_steps):
        return "failed"
    if (
        not completed(job)
        or job["labels"] != [platform]
        or len(steps) != len(step_list)
        or any(not completed(steps.get(name, {})) for name in required_steps)
    ):
        return "incomplete"
    return "success"


def gate_data(
    fetch: Fetch, actions: str, run_id: int, attempt: int, repo_id: int, sha: str
) -> dict:
    name = f"windows-test-gate-attempt-{attempt}"
    endpoint = f"{actions}/runs/{run_id}/artifacts?{urlencode({'name': name, 'per_page': 100})}"
    (artifact,) = items(fetch, endpoint, "artifacts")
    if (
        artifact["name"] != name
        or artifact["expired"] is not False
        or not positive(artifact["id"])
        or not positive(artifact["size_in_bytes"])
        or artifact["size_in_bytes"] > MAX_GATE_BYTES
        or artifact["workflow_run"]
        != {
            "id": run_id,
            "repository_id": repo_id,
            "head_repository_id": repo_id,
            "head_branch": "main",
            "head_sha": sha,
        }
    ):
        raise ValueError("Invalid Windows gate artifact provenance")
    data = fetch(f"{actions}/artifacts/{artifact['id']}/zip")
    if artifact["digest"] != f"sha256:{hashlib.sha256(data).hexdigest()}":
        raise ValueError("Windows gate artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        (entry,) = archive.infolist()
        if entry.filename != "gate.json" or entry.file_size > MAX_GATE_BYTES:
            raise ValueError("Expected one bounded Windows gate.json")
        return json.loads(archive.read(entry))


def gate_identity(gate: dict, commit: str, run: int, attempt: int) -> bool:
    return (
        type(gate["schema"]) is int
        and gate["schema"] == 1
        and gate["platform"] == "Windows"
        and gate["sha"] == commit
        and type(gate["run_id"]) is int
        and gate["run_id"] == run
        and type(gate["attempt"]) is int
        and gate["attempt"] == attempt
    )


def complete_gate(gate: dict, mode: str, expectations: str) -> bool:
    reports = gate["reports"]
    fingerprint = gate["expectations_sha256"]
    return (
        gate["passed"] is True
        and gate["issues"] == []
        and gate["mode"] == mode
        and isinstance(fingerprint, str)
        and re.fullmatch(DIGEST, fingerprint) is not None
        and (mode != "parallel" or fingerprint == expectations)
        and set(reports) == set(windows_shards.MODES[mode])
        and all(
            report["complete"] is True
            and type(report["exit_code"]) is int
            and report["exit_code"] == 0
            and positive(report["nodes"])
            for report in reports.values()
        )
        and (
            mode == "serial"
            or sum(reports[role]["nodes"] for role in windows_shards.SHARDS)
            == reports["manifest"]["nodes"]
        )
        and (mode != "compare" or reports["serial"]["nodes"] == reports["manifest"]["nodes"])
    )


def decide(
    fetch: Fetch,
    repo: str,
    repo_id: int,
    commit: str,
    mode: str,
    expectations: str,
    source: Path,
    workflow: Path,
) -> Decision:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not positive(repo_id):
        raise ValueError("Invalid repository")
    if not re.fullmatch(SHA, commit) or mode not in windows_shards.MODES:
        raise ValueError("Invalid release commit or Windows test mode")
    run_id = attempt = 0
    actions = f"repos/{repo}/actions"
    try:
        workflow_info = json.loads(fetch(f"{actions}/workflows/ci.yml"))
        workflow_id = workflow_info["id"]
        if workflow_info["path"] != CI or not positive(workflow_id):
            return Decision("fallback", "CI workflow identity did not match")
        run = newest_run(fetch, actions, workflow_id, repo_id, commit)
        if run is None:
            return Decision("fallback", "No main push CI run for this commit")
        run_id, attempt = run["id"], run["run_attempt"]
        if not positive(attempt):
            return Decision("fallback", "CI attempt is unknown", run_id)
        if failed(run):
            return Decision("block", "Latest main CI run failed", run_id, attempt)
        jobs = items(fetch, f"{actions}/runs/{run_id}/attempts/{attempt}/jobs?per_page=100", "jobs")
        by_name = {job["name"]: job for job in jobs}
        if len(by_name) != len(jobs) or any(
            job["run_id"] != run_id
            or job["head_sha"] != commit
            or job.get("run_attempt") != attempt
            for job in jobs
        ):
            return Decision(
                "fallback", "CI jobs do not identify one exact attempt", run_id, attempt
            )
        required = required_jobs(mode)
        # A failed required suite remains relevant when the configured shard mode changes.
        all_required = required_jobs("compare") | required
        states = {
            name: job_state(by_name[name], *settings)
            for name, settings in all_required.items()
            if name in by_name
        }
        if "failed" in states.values():
            return Decision("block", "A required CI job or step failed", run_id, attempt)
        if not completed(run) or any(states.get(name) != "success" for name in required):
            return Decision("fallback", "Latest main CI attempt is incomplete", run_id, attempt)
        if all_required.keys() & by_name.keys() != required.keys():
            return Decision(
                "fallback", "CI used a different Windows suite selection", run_id, attempt
            )
        # The run and its checkout are bound to the same immutable SHA, including uv.lock and
        # pyproject.toml. Match the CI and called Windows workflow definitions to the trusted
        # release checkout to cover runner, pinned Python/uv, offline flags and selection.
        if any((source / path).read_bytes() != (workflow / path).read_bytes() for path in CONFIG):
            return Decision("fallback", "CI test configuration differs", run_id, attempt)
        gate = gate_data(fetch, actions, run_id, attempt, repo_id, commit)
        if gate_identity(gate, commit, run_id, attempt) and gate["passed"] is False:
            return Decision("block", "The Windows test gate reported failure", run_id, attempt)
        if not gate_identity(gate, commit, run_id, attempt) or not complete_gate(
            gate, mode, expectations
        ):
            return Decision("fallback", "Windows test gate does not match", run_id, attempt)
        latest = newest_run(fetch, actions, workflow_id, repo_id, commit)
        if latest is not None and failed(latest):
            return Decision(
                "block", "Latest main CI run failed", latest["id"], latest["run_attempt"]
            )
        if latest is None or (
            latest["id"],
            latest["run_attempt"],
            latest.get("status"),
            latest.get("conclusion"),
        ) != (run_id, attempt, "completed", "success"):
            return Decision("fallback", "CI evidence was superseded", run_id, attempt)
        return Decision("reuse", "Verified main CI and Windows test gate", run_id, attempt)
    except (
        OSError,
        HTTPException,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
    ):
        return Decision(
            "fallback", "Missing, malformed or unavailable CI evidence", run_id, attempt
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--expectations", default="")
    parser.add_argument("--approval", choices=("reuse", "fallback"))
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    decision = decide(
        fetch_api,
        repo,
        int(os.environ["GITHUB_REPOSITORY_ID"]),
        args.commit,
        args.mode,
        args.expectations,
        args.source,
        Path.cwd(),
    )
    if args.tag:
        if not re.fullmatch(rf"v{verify_release.VERSION}", args.tag):
            parser.error("Invalid release tag")
        verify_release.assert_tag_commit(args.tag, args.commit, repo)
    summary = f"{decision.result.upper()} for {args.commit} ({args.mode}): {decision.reason}"
    if decision.run_id:
        summary += f". https://github.com/{repo}/actions/runs/{decision.run_id}/attempts/{decision.attempt}"
    print(summary)
    if destination := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(f"{summary}\n")
    if decision.result == "block":
        return 1
    if args.approval:
        if args.approval == "reuse" and (decision.result, decision.run_id, decision.attempt) != (
            "reuse",
            args.run_id,
            args.attempt,
        ):
            print(
                "CI approval changed after checkout. Run Release again to run the required tests."
            )
            return 1
    elif destination := os.environ.get("GITHUB_OUTPUT"):
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(
                f"decision={decision.result}\nrun-id={decision.run_id}\nattempt={decision.attempt}\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
