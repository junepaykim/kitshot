from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from support.paths import ROOT

SHA = "a" * 40
SHARDS = ("web", "runtime", "other")
ROLES = ("serial", "manifest", *SHARDS)


def invoke(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "scripts.windows_shards", *args],
        cwd=cwd,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "PYTEST_ADDOPTS": "",
            "PYTEST_PLUGINS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "GITHUB_RUN_ID": "100",
            "GITHUB_RUN_ATTEMPT": "2",
        },
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def write_test(root: Path, relative: str, code: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")


def artifact_report(root: Path, role: str) -> Path:
    return root / f"windows-pytest-attempt-2-{role}" / "pytest-timings.json"


def read_report(root: Path, role: str) -> dict:
    return json.loads(artifact_report(root, role).read_text(encoding="utf-8"))


def run_suite(suite: Path, reports: Path, role: str) -> dict:
    output = artifact_report(reports, role)
    completed = invoke(suite, "run", "--role", role, "--output", str(output), "--quiet")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = read_report(reports, role)
    # Use the real pytest ledger; simulate only the hosted Windows provenance.
    report.update(platform="Windows", sha=SHA)
    output.write_text(json.dumps(report), encoding="utf-8")
    return report


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    suite = tmp_path_factory.mktemp("shard-fixtures")
    reports = tmp_path_factory.mktemp("shard-reports")
    write_test(suite, "pytest.ini", "[pytest]\ntestpaths = tests\n")
    write_test(
        suite,
        "conftest.py",
        """
import socket
import sqlite3
import subprocess
import sys

import pytest

@pytest.fixture
def isolated(tmp_path):
    db = tmp_path / "fixtures.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("create table fixture(value integer)")
        connection.execute("insert into fixture values(42)")
    helper = (
        "import socket; "
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); "
        "print(s.getsockname()[1], flush=True); "
        "conn, _ = s.accept(); conn.close(); s.close()"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", helper], text=True, stdout=subprocess.PIPE,
    )
    try:
        port = int(child.stdout.readline())
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
        assert child.wait(timeout=5) == 0
        yield db
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)
""",
    )
    write_test(
        suite,
        "tests/integration/web/test_web.py",
        """
import sqlite3
import pytest

@pytest.mark.parametrize("number", [1, 2], ids=["private/person-1", "private/person-2"])
def test_page(isolated, number):
    with sqlite3.connect(isolated) as db:
        assert db.execute("select value from fixture").fetchone() == (42,)
    assert number in (1, 2)

def test_skip(tmp_path, isolated):
    path = tmp_path / "target"
    pytest.skip(f"Could not link {path}: {PermissionError(13, 'Denied', str(path))}")
""",
    )
    write_test(
        suite,
        "tests/integration/runtime/test_runtime.py",
        """
import pytest

@pytest.mark.xfail(reason="Known synthetic failure")
def test_xfail(isolated):
    assert False

def test_worker(isolated):
    assert isolated.is_file()
""",
    )
    write_test(
        suite,
        "tests/integration/runtime/test_opt_in.py",
        'import pytest\npytest.skip("synthetic optional dependency", allow_module_level=True)\n',
    )
    write_test(
        suite,
        "tests/unit/test_base.py",
        "def test_unit(isolated):\n    assert isolated.is_file()\n",
    )
    write_test(
        suite,
        "tests/integration/web/test_new.py",
        "def test_new_module(isolated):\n    assert isolated.is_file()\n",
    )
    with ThreadPoolExecutor(max_workers=len(ROLES)) as pool:
        list(pool.map(lambda role: run_suite(suite, reports, role), ROLES))
    return suite, reports


@pytest.fixture
def reports(fixtures: tuple[Path, Path], tmp_path: Path) -> Path:
    return shutil.copytree(fixtures[1], tmp_path / "reports")


def gate(
    tmp_path: Path,
    reports: Path,
    *,
    mode: str = "compare",
    expectations: str = "",
    suites_result: str = "success",
    download_result: str = "success",
    output: str = "gate.json",
) -> tuple[subprocess.CompletedProcess[str], dict]:
    dest = tmp_path / output
    completed = invoke(
        tmp_path,
        "aggregate",
        "--mode",
        mode,
        "--commit",
        SHA,
        "--expectations",
        expectations,
        "--suites-result",
        suites_result,
        "--download-result",
        download_result,
        "--reports",
        str(reports),
        "--output",
        str(dest),
    )
    assert dest.is_file(), completed.stdout + completed.stderr
    return completed, json.loads(dest.read_text(encoding="utf-8"))


def test_shards_cover_every_node_and_match_isolated_serial_outcomes(
    reports: Path, tmp_path: Path
) -> None:
    manifest = read_report(reports, "manifest")
    assert manifest["mode"] == "collect"
    assert len(manifest["nodes"]) == 7
    assigned = [set(read_report(reports, shard)["nodes"]) for shard in SHARDS]
    assert [len(nodes) for nodes in assigned] == [4, 2, 1]
    assert set.union(*assigned) == set(manifest["nodes"])
    assert sum(map(len, assigned)) == len(set.union(*assigned))
    assert all(len(key.split("sha256:")[1]) == 65 for key in assigned[0] if "::test_page" in key)
    assert "tests/integration/web/test_new.py::test_new_module" in assigned[0]
    assert len(manifest["collection"]) == 1
    result, evidence = gate(tmp_path, reports)
    assert result.returncode == 0, result.stdout + result.stderr
    assert evidence["passed"]
    assert evidence["reports"]["serial"]["nodes"] == 7
    assert evidence["reports"]["manifest"]["nodes"] == 7
    assert "Longest shard elapsed" in result.stdout
    assert "private/person" not in result.stdout


def test_runtime_outcomes_and_reasons_are_reviewed_before_standalone_parallel(
    reports: Path, tmp_path: Path
) -> None:
    _, comparison = gate(tmp_path, reports)
    approved = comparison["expectations_sha256"]
    assert approved and len(approved) == 64
    # Standalone mode consumes only the manifest, shards and approved fingerprint.
    artifact_report(reports, "serial").unlink()
    result, evidence = gate(
        tmp_path, reports, mode="parallel", expectations=approved, output="parallel.json"
    )
    assert result.returncode == 0 and evidence["passed"]
    result, evidence = gate(tmp_path, reports, mode="parallel", output="missing-policy.json")
    assert result.returncode == 1 and not evidence["passed"]
    assert "requires a reviewed expectations fingerprint" in result.stdout

    report = read_report(reports, "other")
    report["nodes"]["tests/unit/test_base.py::test_unit"]["call"].update(
        outcome="skipped", reason_id="f" * 64
    )
    artifact_report(reports, "other").write_text(json.dumps(report), encoding="utf-8")
    result, evidence = gate(
        tmp_path, reports, mode="parallel", expectations=approved, output="unexpected-skip.json"
    )
    assert result.returncode == 1 and not evidence["passed"]
    assert "differ from the reviewed expectations" in result.stdout
    assert evidence["expectations_sha256"] is None


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing", "Missing or invalid runtime report"),
        ("failed", "The runtime report did not complete successfully"),
        ("cancelled", "One or more Windows suite jobs did not succeed"),
        ("download", "Could not download the Windows reports"),
        ("collection", "The manifest report did not complete successfully"),
        ("duplicate", "test node(s) ran in multiple shards"),
        ("attempt", "different platform, checkout, run or attempt"),
        ("coverage", "node(s) from the serial reference"),
        ("skip_reason", "have different phase outcomes or reasons"),
    ],
)
def test_window_gate_blocks_incomplete_or_inconsistent_results(
    fault: str, message: str, reports: Path, tmp_path: Path
) -> None:
    role = "manifest" if fault == "collection" else "runtime"
    report = read_report(reports, role)
    if fault == "failed":
        report["exit_code"] = 1
    if fault == "collection":
        report.update(complete=False, exit_code=2)
        report["collection"]["tests/integration/test_import.py"] = {
            "outcome": "failed",
            "reason_id": None,
        }
    if fault == "duplicate":
        report["nodes"].update(read_report(reports, "web")["nodes"])
    if fault == "attempt":
        report["attempt"] = 1
    if fault == "coverage":
        del report["nodes"]["tests/integration/runtime/test_runtime.py::test_worker"]
    if fault == "skip_reason":
        report["nodes"]["tests/integration/runtime/test_runtime.py::test_xfail"]["call"][
            "reason_id"
        ] = "0" * 64
    path = artifact_report(reports, role)
    if fault == "missing":
        path.unlink()
    else:
        path.write_text(json.dumps(report), encoding="utf-8")
    result, evidence = gate(
        tmp_path,
        reports,
        suites_result="cancelled" if fault == "cancelled" else "success",
        download_result="failure" if fault == "download" else "success",
    )
    assert result.returncode == 1 and not evidence["passed"]
    assert message in result.stdout


def test_serial_is_a_complete_independent_fallback(reports: Path, tmp_path: Path) -> None:
    for role in ROLES[1:]:
        artifact_report(reports, role).unlink()
    result, evidence = gate(tmp_path, reports, mode="serial")
    assert result.returncode == 0, result.stdout + result.stderr
    assert evidence["reports"] == {"serial": {"complete": True, "exit_code": 0, "nodes": 7}}


def test_workflows_require_windows_evidence_and_keep_linux_native() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    windows = (ROOT / ".github/workflows/windows-tests.yml").read_text(encoding="utf-8")
    assert "name: test (ubuntu-latest)" in ci and "name: test (windows-latest)" in ci
    assert "uv sync --locked --python 3.12.10 --no-group gpu\n" in ci
    assert "needs: windows_tests" in ci and "needs.windows_tests.result" in ci
    installer = release.split("\n  installer:\n", 1)[1].split("\n  approval:\n", 1)[0]
    installer_needs = next(line for line in installer.splitlines() if line.startswith("    needs:"))
    assert "source" in installer_needs and "windows_tests" in installer_needs
    assert release.count("needs.source.outputs.commit") >= 2
    for workflow in (ci, release):
        assert "uses: ./.github/workflows/windows-tests.yml" in workflow
        assert "vars.KITSHOT_WINDOWS_TEST_MODE || 'serial'" in workflow
    assert "fail-fast: false" in windows
    assert "uv sync --locked --python 3.12.10 --no-group gpu --no-group native" in windows
    assert "uv sync --locked --no-group gpu --no-group native" in installer
    pytest_step = windows.split("\n      - name: Run pytest\n", 1)[1].split("\n      - name:", 1)[0]
    for variable in ("KITSHOT_TEST_GPU", "KITSHOT_TEST_SAVE"):
        assert pytest_step.index(f"Remove-Item Env:{variable}") < pytest_step.index(
            "python -m scripts.windows_shards run"
        )
    assert "needs.suites.result" in windows
    assert "steps.reports.outcome" in windows


def test_native_dependency_marker_includes_linux_and_excludes_windows() -> None:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    assert "native" in project["tool"]["uv"]["default-groups"]
    (dependency,) = project["dependency-groups"]["native"]
    requirement = Requirement(dependency)
    assert requirement.name == "kitshot-native"
    assert requirement.marker is not None
    assert requirement.marker.evaluate({"sys_platform": "linux", "platform_system": "Linux"})
    assert not requirement.marker.evaluate({"sys_platform": "win32", "platform_system": "Windows"})
