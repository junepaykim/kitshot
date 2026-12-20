"""Exercise release CI provenance, fallback and publication decisions without GitHub."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request

import pytest
from support.paths import ROOT

COMMIT, OTHER = "a" * 40, "b" * 40
REPO, REPO_ID = "owner/kitshot", 73
RUN, ATTEMPT, WORKFLOW, ARTIFACT = 4321, 2, 12, 913
EXPECTATIONS = "c" * 64
TAG = "v1.2.3"
ACTIONS = f"repos/{REPO}/actions"


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import release_ci

    return release_ci


class Evidence:
    def __init__(self, verifier, root: Path, mode: str):
        self.verify = verifier
        self.mode = mode
        self.workflow = root / "workflow"
        self.source = root / "source"
        for directory in (self.workflow, self.source):
            for file in verifier.CONFIG:
                path = directory / file
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / file, path)
        self.run = {
            "id": RUN,
            "run_number": 8,
            "run_attempt": ATTEMPT,
            "event": "push",
            "head_branch": "main",
            "head_sha": COMMIT,
            "path": f"{verifier.CI}@main",
            "workflow_id": WORKFLOW,
            "head_repository": {"id": REPO_ID},
            "repository": {"id": REPO_ID},
            "status": "completed",
            "conclusion": "success",
        }
        roles = {
            "serial": ("serial",),
            "parallel": ("manifest", "web", "runtime", "other"),
            "compare": ("serial", "manifest", "web", "runtime", "other"),
        }[mode]
        job_steps = {
            "test (ubuntu-latest)": ("ubuntu-latest", ("Install", "Lint", "Tests")),
            "test (windows-latest)": ("ubuntu-latest", ("Require complete Windows test evidence",)),
            "Windows test evidence / Aggregate Windows tests": (
                "ubuntu-latest",
                ("Verify every required Windows report", "Upload Windows gate"),
            ),
        }
        for role in roles:
            lint = ("Lint",) if role == ("manifest" if mode == "parallel" else "serial") else ()
            job_steps[f"Windows test evidence / Windows suite ({role})"] = (
                "windows-latest",
                ("Install locked Windows test dependencies", *lint, "Run pytest"),
            )
        self.jobs = [
            {
                "name": name,
                "run_id": RUN,
                "run_attempt": ATTEMPT,
                "head_sha": COMMIT,
                "labels": [platform],
                "status": "completed",
                "conclusion": "success",
                "steps": [
                    {"name": step, "status": "completed", "conclusion": "success"} for step in steps
                ],
            }
            for name, (platform, steps) in job_steps.items()
        ]
        self.gate = {
            "schema": 1,
            "passed": True,
            "mode": mode,
            "platform": "Windows",
            "sha": COMMIT,
            "run_id": RUN,
            "attempt": ATTEMPT,
            "issues": [],
            "expectations_sha256": EXPECTATIONS,
            "reports": {
                role: {
                    "complete": True,
                    "exit_code": 0,
                    "nodes": 30 if role in {"manifest", "serial"} else 10,
                }
                for role in roles
            },
        }
        self.meta = {
            "id": ARTIFACT,
            "name": f"windows-test-gate-attempt-{ATTEMPT}",
            "expired": False,
            "workflow_run": {
                "id": RUN,
                "repository_id": REPO_ID,
                "head_repository_id": REPO_ID,
                "head_branch": "main",
                "head_sha": COMMIT,
            },
        }
        self.endpoints = []
        self.gate_zip = None
        self.extra_member = None
        self.invalid_zip = False
        self.second_run = None
        self.unavailable = None

    def fetch(self, endpoint):
        self.endpoints.append(endpoint)
        if self.unavailable and self.unavailable in endpoint:
            raise OSError("synthetic GitHub outage")
        if endpoint == f"{ACTIONS}/workflows/ci.yml":
            data = {"id": WORKFLOW, "path": self.verify.CI}
        elif (
            endpoint
            == f"{ACTIONS}/workflows/{WORKFLOW}/runs?branch=main&event=push&head_sha={COMMIT}&per_page=100"
        ):
            run = (
                self.second_run
                if self.endpoints.count(endpoint) > 1 and self.second_run
                else self.run
            )
            data = {"total_count": 1, "workflow_runs": [run]}
        elif endpoint == f"{ACTIONS}/runs/{RUN}/attempts/{ATTEMPT}/jobs?per_page=100":
            data = {"total_count": len(self.jobs), "jobs": self.jobs}
        elif (
            endpoint
            == f"{ACTIONS}/runs/{RUN}/artifacts?name=windows-test-gate-attempt-{ATTEMPT}&per_page=100"
        ):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as archive:
                archive.writestr("gate.json", json.dumps(self.gate))
                if self.extra_member:
                    archive.writestr(self.extra_member, "other payload")
            self.gate_zip = b"truncated header" if self.invalid_zip else stream.getvalue()
            artifact = {
                "size_in_bytes": len(self.gate_zip),
                "digest": f"sha256:{hashlib.sha256(self.gate_zip).hexdigest()}",
                **self.meta,
            }
            data = {"total_count": 1, "artifacts": [artifact]}
        elif endpoint == f"{ACTIONS}/artifacts/{ARTIFACT}/zip":
            return self.gate_zip
        else:
            pytest.fail(f"Unexpected API route: {endpoint}")
        return json.dumps(data).encode("utf-8")

    def decision(self, expectations=EXPECTATIONS):
        return self.verify.decide(
            self.fetch, REPO, REPO_ID, COMMIT, self.mode, expectations, self.source, self.workflow
        )

    def job(self, name):
        return next(job for job in self.jobs if job["name"] == name)


@pytest.fixture
def evidence(verifier, tmp_path, request):
    return Evidence(verifier, tmp_path, getattr(request, "param", "serial"))


@pytest.mark.parametrize("evidence", ["serial", "compare", "parallel"], indirect=True)
def test_exact_main_push_reuses_completed_linux_and_windows_attempt(evidence):
    decision = evidence.decision()
    assert (decision.result, decision.run_id, decision.attempt) == ("reuse", RUN, ATTEMPT)
    assert any(f"/attempts/{ATTEMPT}/jobs" in path for path in evidence.endpoints)
    assert any(f"windows-test-gate-attempt-{ATTEMPT}" in path for path in evidence.endpoints)
    assert evidence.endpoints[-1] == evidence.endpoints[1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("event", "pull_request"),
        ("head_branch", "other"),
        ("head_sha", OTHER),
        ("path", ".github/workflows/other.yml"),
        ("workflow_id", 99),
        ("repository", {"id": 39}),
        ("head_repository", {"id": 39}),
        ("run_attempt", 0),
        ("status", "in_progress"),
        ("conclusion", "skipped"),
    ],
)
def test_untrusted_or_incomplete_run_cannot_be_reused(evidence, field, value):
    evidence.run[field] = value
    assert evidence.decision().result == "fallback"
    assert not any("/artifacts" in endpoint for endpoint in evidence.endpoints)


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("test (ubuntu-latest)", "labels", ["windows-latest"]),
        ("test (ubuntu-latest)", "conclusion", "skipped"),
        ("test (ubuntu-latest)", "steps", []),
        ("test (ubuntu-latest)", "run_attempt", 1),
        ("test (windows-latest)", "head_sha", OTHER),
        ("Windows test evidence / Windows suite (serial)", "labels", ["self-hosted"]),
        ("Windows test evidence / Aggregate Windows tests", "conclusion", "neutral"),
    ],
)
def test_wrong_incomplete_or_superseded_jobs_cannot_be_reused(evidence, name, field, value):
    evidence.job(name)[field] = value
    assert evidence.decision().result == "fallback"
    assert not any("/artifacts" in endpoint for endpoint in evidence.endpoints)


@pytest.mark.parametrize(
    ("name", "step"),
    [
        ("test (ubuntu-latest)", "Lint"),
        ("test (ubuntu-latest)", "Tests"),
        ("Windows test evidence / Windows suite (serial)", "Run pytest"),
        ("Windows test evidence / Aggregate Windows tests", "Verify every required Windows report"),
    ],
)
def test_failed_required_step_blocks_even_on_inconsistent_success(evidence, name, step):
    record = next(item for item in evidence.job(name)["steps"] if item["name"] == step)
    record["conclusion"] = "failure"
    assert evidence.decision().result == "block"
    assert not any("/artifacts" in endpoint for endpoint in evidence.endpoints)


def test_confirmed_failed_main_run_blocks_even_if_jobs_api_is_unavailable(evidence):
    evidence.run["conclusion"] = "failure"
    evidence.unavailable = "/jobs"
    assert evidence.decision().result == "block"


@pytest.mark.parametrize(
    "changed",
    [
        ".github/workflows/ci.yml",
        ".github/workflows/windows-tests.yml",
        ".python-version",
    ],
)
def test_different_test_configuration_falls_back(evidence, changed):
    path = evidence.source / changed
    path.write_bytes(path.read_bytes() + b"\nchanged\n")
    assert evidence.decision().result == "fallback"
    assert not any("/artifacts" in endpoint for endpoint in evidence.endpoints)


@pytest.mark.parametrize("endpoint", ["/workflows/ci.yml", "/jobs", "/artifacts?", "/zip"])
def test_unknown_or_api_errors_use_full_fallback(evidence, endpoint):
    evidence.unavailable = endpoint
    assert evidence.decision().result == "fallback"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attempt", 1),
        ("sha", OTHER),
        ("run_id", RUN - 1),
        ("mode", "compare"),
        ("platform", "Linux"),
        ("schema", True),
        ("reports", {}),
        ("reports", {"serial": {"complete": False, "exit_code": 0, "nodes": 10}}),
        ("reports", {"serial": {"complete": True, "exit_code": 1, "nodes": 10}}),
    ],
)
def test_unmatched_or_incomplete_gate_falls_back(evidence, field, value):
    evidence.gate[field] = value
    assert evidence.decision().result == "fallback"


def test_failed_gate_with_matching_provenance_blocks(evidence):
    evidence.gate.update(passed=False, issues=["Required Windows tests failed"])
    assert evidence.decision().result == "block"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "windows-test-gate-attempt-1"),
        ("expired", True),
        ("workflow_run", {"id": RUN - 1}),
        ("digest", "sha256:" + "0" * 64),
    ],
)
def test_untrusted_artifact_cannot_provide_reuse_approval(evidence, field, value):
    evidence.meta[field] = value
    assert evidence.decision().result == "fallback"


def test_zip_with_unexpected_path_is_not_extracted_or_accepted(evidence):
    evidence.extra_member = "../surprise"
    assert evidence.decision().result == "fallback"
    assert {path.name for path in evidence.source.iterdir()} == {".github", ".python-version"}


def test_truncated_api_response_uses_fallback(evidence):
    def fetch(endpoint):
        if "/jobs?" in endpoint:
            raise IncompleteRead(b'{"jobs":')
        return evidence.fetch(endpoint)

    decision = evidence.verify.decide(
        fetch,
        REPO,
        REPO_ID,
        COMMIT,
        evidence.mode,
        EXPECTATIONS,
        evidence.source,
        evidence.workflow,
    )
    assert decision.result == "fallback"


def test_invalid_artifact_zip_uses_fallback(evidence):
    evidence.invalid_zip = True
    assert evidence.decision().result == "fallback"


@pytest.mark.parametrize("evidence", ["parallel", "compare"], indirect=True)
def test_shard_counts_cover_the_manifest_exactly(evidence):
    evidence.gate["reports"]["manifest"]["nodes"] -= 1
    assert evidence.decision().result == "fallback"


@pytest.mark.parametrize("evidence", ["compare"], indirect=True)
def test_compare_counts_cover_the_serial_suite(evidence):
    evidence.gate["reports"]["serial"]["nodes"] += 1
    assert evidence.decision().result == "fallback"


@pytest.mark.parametrize("evidence", ["parallel"], indirect=True)
def test_parallel_requires_the_configured_fingerprint_and_all_shards(evidence):
    assert evidence.decision(expectations="d" * 64).result == "fallback"
    evidence.endpoints.clear()
    del evidence.gate["reports"]["other"]
    assert evidence.decision().result == "fallback"


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"run_attempt": ATTEMPT + 1, "status": "in_progress", "conclusion": None}, "fallback"),
        ({"id": RUN + 1, "run_number": 9, "status": "completed", "conclusion": "failure"}, "block"),
    ],
)
def test_newer_attempt_or_run_replaces_approval(evidence, changes, expected):
    evidence.second_run = {**evidence.run, **changes}
    assert evidence.decision().result == expected


@pytest.mark.parametrize(
    ("decision", "approval", "outcome"),
    [
        ("reuse", None, 0),
        ("fallback", None, 0),
        ("block", None, 1),
        ("reuse", "reuse", 0),
        ("fallback", "reuse", 1),
        ("block", "reuse", 1),
        ("new approval", "reuse", 1),
        ("fallback", "fallback", 0),
        ("block", "fallback", 1),
    ],
)
def test_cli_decision_and_prepublication_recheck(
    tmp_path, monkeypatch, verifier, decision, approval, outcome
):
    outputs = tmp_path / "output"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", str(REPO_ID))
    result, attempt = ("reuse", ATTEMPT + 1) if decision == "new approval" else (decision, ATTEMPT)
    monkeypatch.setattr(
        verifier, "decide", lambda *_: verifier.Decision(result, "Fixture", RUN, attempt)
    )
    args = ["release_ci", "--source", ".", "--mode", "serial", "--commit", COMMIT]
    if approval:
        args.extend(["--approval", approval, "--run-id", str(RUN), "--attempt", str(ATTEMPT)])
    monkeypatch.setattr(sys, "argv", args)
    assert verifier.main() == outcome
    assert f"{result.upper()} for {COMMIT}" in summary.read_text(encoding="utf-8")
    if not approval and not outcome:
        assert outputs.read_text(encoding="utf-8").splitlines() == [
            f"decision={result}",
            f"run-id={RUN}",
            f"attempt={ATTEMPT}",
        ]
    else:
        assert not outputs.exists()


def test_altered_tag_fails_before_emitting_checkout_approval(verifier, monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", str(REPO_ID))
    monkeypatch.setattr(
        verifier, "decide", lambda *_: verifier.Decision("reuse", "Fixture", RUN, ATTEMPT)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["release_ci", "--source", ".", "--mode", "serial", "--commit", COMMIT, "--tag", TAG],
    )

    def changed_tag(tag, commit, repository):
        assert (tag, commit, repository) == (TAG, COMMIT, REPO)
        raise ValueError("Tag moved")

    monkeypatch.setattr(verifier.verify_release, "assert_tag_commit", changed_tag)
    with pytest.raises(ValueError, match="Tag moved"):
        verifier.main()
    assert not output.exists()


def test_api_token_is_limited_to_github_api_request(verifier, monkeypatch):
    token = "synthetic API token"
    monkeypatch.setenv("GH_TOKEN", token)

    class Response(io.BytesIO):
        def open(self, request, *, timeout):
            assert timeout > 0
            assert request.full_url == "https://api.github.com/repos/example/zip"
            assert request.unredirected_hdrs["Authorization"] == f"Bearer {token}"
            redirected = verifier.HttpsRedirect().redirect_request(
                request, None, 302, "", {}, "https://storage.example/artifact"
            )
            assert not redirected.has_header("Authorization")
            return self

    monkeypatch.setattr(verifier, "build_opener", lambda _: Response(b"example"))
    assert verifier.fetch_api("repos/example/zip") == b"example"
    with pytest.raises(ValueError, match="Non-HTTPS"):
        verifier.HttpsRedirect().redirect_request(
            Request("https://api.github.com/repos/example/zip"),
            None,
            302,
            "",
            {},
            "http://other.test/",
        )


def test_release_paths_use_read_only_evidence_before_packaging_and_publication():
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    source = workflow.split("\n  source:\n")[1].split("\n  windows_tests:\n")[0]
    assert '"$GITHUB_EVENT_NAME" == push && "$GITHUB_REF" == refs/tags/*' in source
    assert (
        'ref="refs/tags/$tag"' in source
        and "git -C release-source rev-parse --verify HEAD" in source
    )
    assert (
        source.index("github.workflow_sha")
        < source.index("path: release-source")
        < source.index("python -m scripts.release_ci")
    )
    fallback = workflow.split("\n  windows_tests:\n")[1].split("\n  installer:\n")[0]
    assert "if: needs.source.outputs.decision == 'fallback'" in fallback
    assert "uses: ./.github/workflows/windows-tests.yml" in fallback
    installer = workflow.split("\n  installer:\n")[1].split("\n  approval:\n")[0]
    assert "needs.source.result == 'success'" in installer
    assert "'reuse' && needs.windows_tests.result == 'skipped'" in installer
    assert "'fallback' && needs.windows_tests.result == 'success'" in installer
    assert (
        installer.index("python installer/stage.py")
        < installer.index("-m scripts.verify_release inputs")
        < installer.index("-m scripts.verify_release package")
    )
    approval = workflow.split("\n  approval:\n")[1].split("\n  release:\n")[0]
    assert "needs: [source, installer]" in approval and '--approval "$DECISION"' in approval
    publication = workflow.split("\n  release:\n")[1]
    assert (
        "!cancelled() && needs.source.result == 'success' && needs.installer.result == 'success'"
        in approval
    )
    assert "needs.source.outputs.tag != ''" in approval
    assert (
        "!cancelled() && needs.approval.result == 'success' && needs.installer.result == 'success'"
        in publication
    )
    assert "needs.installer.outputs.tag != ''" in publication
    assert 'python-version: "3.12"' in publication
    for job in (source, approval):
        assert "actions: read" in job and "contents: read" in job and "contents: write" not in job


def test_reusable_fallback_and_ci_have_locked_toolchain_and_full_offline_suites():
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    windows = (ROOT / ".github/workflows/windows-tests.yml").read_text(encoding="utf-8")
    assert "uv sync --locked --python 3.12.10 --no-group gpu\n" in ci
    assert "uv sync --locked --python 3.12.10 --no-group gpu --no-group native\n" in windows
    for workflow in (ci, windows):
        assert 'version: "0.10.0"' in workflow
        assert 'HF_HUB_OFFLINE: "1"' in workflow and 'TRANSFORMERS_OFFLINE: "1"' in workflow
    assert "env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE" in ci
    assert (
        "Remove-Item Env:KITSHOT_TEST_GPU" in windows
        and "Remove-Item Env:KITSHOT_TEST_SAVE" in windows
    )
