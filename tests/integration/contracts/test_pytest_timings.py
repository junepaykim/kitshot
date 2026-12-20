from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest
from support.paths import ROOT

SCRIPT = ROOT / "scripts" / "pytest_timings.py"
SHA = "a" * 40
PRIVATE = "employee-portrait-save: C:/Users/Private/Documents/secret.fmf"


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    return tmp_path


def make_test(suite: Path, filename: str, text: str) -> None:
    (suite / filename).write_text(text, encoding="utf-8")


def invoke(suite: Path, *args: str, attempt: int = 3, raw_pytest: bool = False):
    cmd = ["-m", "pytest"] if raw_pytest else [str(SCRIPT)]
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_PLUGINS": "",
        "GITHUB_RUN_ID": "101",
        "GITHUB_RUN_ATTEMPT": str(attempt),
    }
    return subprocess.run(
        [sys.executable, *cmd, *args],
        cwd=suite,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )


def run(
    suite: Path, output: str, *args: str, shard: str = "full", attempt: int = 3
) -> tuple[subprocess.CompletedProcess[str], dict]:
    completed = invoke(
        suite,
        "run",
        "--output",
        output,
        "--sha",
        SHA,
        "--shard",
        shard,
        "--",
        *args,
        attempt=attempt,
    )
    assert (suite / output).is_file(), completed.stderr
    return completed, json.loads((suite / output).read_text(encoding="utf-8"))


def test_outcomes_phase_totals_and_safe_summary(suite: Path) -> None:
    make_test(
        suite,
        "test_cases.py",
        f"""
import pytest

@pytest.mark.parametrize("value", [0, 1], ids=[{PRIVATE!r}, "other-private-portrait"])
def test_pass(value):
    assert value in (0, 1)

def test_skipped():
    pytest.skip({PRIVATE!r})

def test_failed():
    assert False, {PRIVATE!r}

@pytest.fixture
def setup_error():
    raise RuntimeError({PRIVATE!r})

def test_setup_error(setup_error):
    pytest.fail("the call phase should never run")
""",
    )
    make_test(
        suite,
        "conftest.py",
        """
import pytest

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    report.duration = {"setup": 1, "call": 2, "teardown": 3}[report.when]
    return report
""",
    )
    completed, report = run(suite, "report.json", "-q")
    assert completed.returncode == report["exit_code"] == 1
    assert report["complete"]
    assert report["mode"] == "test"
    assert (report["platform"], report["sha"], report["run_id"], report["attempt"]) == (
        platform.system(),
        SHA,
        101,
        3,
    )
    assert len(report["nodes"]) == 5
    ids = [key for key in report["nodes"] if "::test_pass" in key]
    assert len(ids) == len(set(ids)) == 2
    assert all(key.startswith("test_cases.py::test_pass[sha256:") for key in ids)
    assert report["nodes"]["test_cases.py::test_setup_error"]["setup"]["outcome"] == "failed"
    assert "call" not in report["nodes"]["test_cases.py::test_setup_error"]
    assert report["nodes"]["test_cases.py::test_failed"]["call"]["outcome"] == "failed"
    assert report["nodes"]["test_cases.py::test_skipped"]["call"]["reason_id"]
    assert report["elapsed_seconds"] > 0
    assert report["elapsed_seconds"] != 28
    for value in (PRIVATE, str(suite), "other-private-portrait", "the call phase should never run"):
        assert value not in (suite / "report.json").read_text(encoding="utf-8")

    summary = invoke(suite, "summary", "report.json")
    assert summary.returncode == 0, summary.stderr
    assert "5 collected node(s)" in summary.stdout
    assert "error 1, failed 1, passed 2, skipped 1" in summary.stdout
    assert (
        "Summed test time 28.000 s (setup 5.000 s, call 8.000 s, teardown 15.000 s)"
        in summary.stdout
    )
    assert f"{report['elapsed_seconds']:.3f} s elapsed" in summary.stdout
    assert "### Slowest tests" in summary.stdout
    assert "### Slowest modules" in summary.stdout
    assert "28.000 s · " in summary.stdout
    assert PRIVATE not in summary.stdout


@pytest.fixture
def shard_reports(suite: Path) -> None:
    make_test(
        suite,
        "test_a.py",
        f"""
import pytest

@pytest.mark.parametrize("value", [1, 2], ids=[{PRIVATE!r}, "second"])
def test_ok(value):
    assert value != 0

def test_skip(tmp_path):
    path = tmp_path / "sample.fmf"
    exc = PermissionError(13, "Permission denied", str(path))
    pytest.skip(f"cannot create {{path}}: {{exc}}")
""",
    )
    make_test(
        suite,
        "test_b.py",
        f"""
import pytest

@pytest.mark.xfail(reason={PRIVATE!r})
def test_xfail():
    assert False

@pytest.mark.xfail(reason={PRIVATE!r})
def test_xpass():
    pass
""",
    )
    make_test(
        suite,
        "test_collection_skip.py",
        f"import pytest\npytest.skip({PRIVATE!r}, allow_module_level=True)\n",
    )
    completed, _ = run(
        suite,
        "a.json",
        "-q",
        "--basetemp=.temporary-shard-a",
        "test_a.py",
        "test_collection_skip.py",
        shard="a",
    )
    assert completed.returncode == 0
    assert run(suite, "b.json", "-q", "test_b.py", shard="b")[0].returncode == 0


def combine(suite: Path, output: str, *reports: str, reference: str = "serial.json"):
    return invoke(
        suite,
        "merge",
        "--output",
        output,
        "--expected-shard",
        "a",
        "--expected-shard",
        "b",
        "--reference",
        reference,
        *reports,
    )


def test_merge_matches_manifest_and_serial_results(suite: Path, shard_reports: None) -> None:
    completed, serial = run(suite, "serial.json", "-q", "--basetemp=.temporary-serial")
    assert completed.returncode == 0
    assert list(serial["collection"]) == ["test_collection_skip.py"]
    assert serial["collection"]["test_collection_skip.py"]["outcome"] == "skipped"
    completed, manifest = run(suite, "manifest.json", "--collect-only", "-q", attempt=2)
    assert completed.returncode == 0
    assert manifest["mode"] == "collect" and manifest["complete"]
    assert manifest["attempt"] == 2
    assert len(manifest["nodes"]) == 5 and not any(manifest["nodes"].values())
    for reference in ("serial.json", "manifest.json"):
        target = f"merged-{reference}"
        merged = combine(suite, target, "b.json", "a.json", reference=reference)
        assert merged.returncode == 0, merged.stdout + merged.stderr
        result = json.loads((suite / target).read_text(encoding="utf-8"))
        assert result["passed"]
        assert [report["shard"] for report in result["reports"]] == ["b", "a"]
        assert len({key for report in result["reports"] for key in report["nodes"]}) == 5
        assert "Longest shard elapsed" in merged.stdout
        assert "passed 2, skipped 1, xfailed 1, xpassed 1" in merged.stdout
        assert "Collection skips 1" in merged.stdout
        assert PRIVATE not in merged.stdout
        assert PRIVATE not in (suite / target).read_text(encoding="utf-8")
        original = (suite / target).read_bytes()
        assert combine(suite, target, "a.json", "b.json").returncode == 1
        assert (suite / target).read_bytes() == original


def test_merge_flags_missing_duplicate_partial_and_changed_results(
    suite: Path, shard_reports: None
) -> None:
    assert run(suite, "serial.json", "-q")[0].returncode == 0
    missing = combine(suite, "missing.json", "a.json", "absent-b.json")
    assert missing.returncode == 1
    assert "Missing shard b" in missing.stdout
    assert "2 node(s)" in missing.stdout
    duplicate = combine(suite, "duplicates.json", "a.json", "b.json", "a.json")
    assert duplicate.returncode == 1
    assert "Duplicate shard a" in duplicate.stdout
    assert "includes duplicate test nodes" in duplicate.stdout
    duplicate_report = json.loads((suite / "duplicates.json").read_text(encoding="utf-8"))
    assert len(duplicate_report["reports"]) == 3

    b_path = suite / "b.json"
    report = json.loads(b_path.read_text(encoding="utf-8"))
    report["complete"], report["exit_code"], report["attempt"] = False, 2, 4
    report["platform"] = "Windows" if report["platform"] != "Windows" else "Linux"
    (suite / "partial.json").write_text(json.dumps(report), encoding="utf-8")
    partial = combine(suite, "partial-merged.json", "a.json", "partial.json")
    assert partial.returncode == 1
    assert "Shard b is partial" in partial.stdout
    assert "Shard b did not pass pytest" in partial.stdout
    assert "different platforms, checkouts, runs or attempts" in partial.stdout
    assert "Summed test time" not in partial.stdout

    report = json.loads(b_path.read_text(encoding="utf-8"))
    report["nodes"]["test_b.py::test_xfail"]["call"]["reason_id"] = "0" * 64
    (suite / "changed.json").write_text(json.dumps(report), encoding="utf-8")
    changed = combine(suite, "changed-merged.json", "a.json", "changed.json")
    assert changed.returncode == 1
    assert "1 node(s) have different phase outcomes or reasons" in changed.stdout

    del report["nodes"]["test_b.py::test_xfail"]
    report["nodes"]["test_b.py::test_extra"] = report["nodes"]["test_b.py::test_xpass"]
    (suite / "gap.json").write_text(json.dumps(report), encoding="utf-8")
    gap = combine(suite, "gap-merged.json", "a.json", "gap.json")
    assert gap.returncode == 1
    assert "1 node(s)" in gap.stdout
    assert "outside the serial reference" in gap.stdout


@pytest.mark.parametrize("fails", [False, True])
def test_wrapper_preserves_pytest_status_collection_and_outcomes(suite: Path, fails: bool) -> None:
    make_test(
        suite,
        "test_behavior.py",
        f"""
import pytest

@pytest.mark.parametrize("value", [1, 2])
def test_two(value):
    assert value > 0

@pytest.mark.skip(reason={PRIVATE!r})
def test_skip():
    pass

def test_behavior():
    assert {not fails}
""",
    )
    make_test(
        suite,
        "conftest.py",
        """
import json
from pathlib import Path

def pytest_collection_finish(session):
    Path("collected.json").write_text(json.dumps([item.nodeid for item in session.items]))

def pytest_runtest_logreport(report):
    with Path("events.jsonl").open("a") as stream:
        stream.write(json.dumps([report.nodeid, report.when, report.outcome]) + "\\n")
""",
    )
    baseline = invoke(suite, "-q", raw_pytest=True)
    expected = []
    for name in ("collected.json", "events.jsonl"):
        path = suite / name
        expected.append(path.read_bytes())
        path.unlink()
    completed, report = run(suite, "report.json", "-q")
    assert baseline.returncode == completed.returncode == report["exit_code"] == int(fails)
    assert report["complete"]
    assert len(report["nodes"]) == 4
    assert [(suite / name).read_bytes() for name in ("collected.json", "events.jsonl")] == expected

    original = (suite / "report.json").read_bytes()
    repeated, _ = run(suite, "report.json", "-q")
    assert repeated.returncode == baseline.returncode
    assert "Could not write" in repeated.stderr
    assert (suite / "report.json").read_bytes() == original


@pytest.mark.parametrize(
    ("body", "options", "exit_code", "collection_errors", "collection_skips"),
    [
        ("raise KeyboardInterrupt", (), 2, 0, 0),
        ("assert False", ("-x",), 1, 0, 0),
        ("invalid syntax!", (), 2, 1, 0),
        ("pytest.skip(PRIVATE, allow_module_level=True)", (), 5, 0, 1),
    ],
)
def test_incomplete_runs_report_partial_results(
    suite: Path,
    body: str,
    options: tuple[str, ...],
    exit_code: int,
    collection_errors: int,
    collection_skips: int,
) -> None:
    if collection_errors or collection_skips:
        make_test(suite, "test_stops.py", f"import pytest\nPRIVATE = {PRIVATE!r}\n{body}\n")
    else:
        make_test(
            suite,
            "test_stops.py",
            f"\ndef test_stop():\n    {body}\n\ndef test_unrun():\n    pass\n",
        )
    completed, report = run(suite, "partial.json", "-q", *options)
    assert completed.returncode == report["exit_code"] == exit_code
    assert not report["complete"]
    if not collection_errors and not collection_skips:
        assert len(report["nodes"]) == 2
        assert report["nodes"]["test_stops.py::test_unrun"] == {}
    summary = invoke(suite, "summary", "partial.json")
    assert summary.returncode == 0
    assert "partial" in summary.stdout
    assert f"Collection skips {collection_skips}" in summary.stdout
    assert f"Collection errors {collection_errors}" in summary.stdout
    assert PRIVATE not in summary.stdout
    assert PRIVATE not in (suite / "partial.json").read_text(encoding="utf-8")


def test_summary_rejects_unsafe_identifiers_and_duplicate_report_keys(suite: Path) -> None:
    make_test(suite, "test_ok.py", "def test_ok(): pass\n")
    completed, _ = run(suite, "report.json", "-q")
    assert completed.returncode == 0
    original = (suite / "report.json").read_text(encoding="utf-8")
    for malformed in (
        original.replace('"test_ok.py::test_ok":', f"{json.dumps(PRIVATE)}:"),
        original.replace('"schema":1', '"schema":1,"schema":1'),
    ):
        (suite / "invalid.json").write_text(malformed, encoding="utf-8")
        summary = invoke(suite, "summary", "invalid.json")
        assert summary.returncode == 1
        assert "missing or invalid" in summary.stdout
        assert PRIVATE not in summary.stdout
