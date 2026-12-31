"""Runner self-tests, with real Chromium when its interpreter is explicitly selected."""

from __future__ import annotations

import os
import re
import socket
import sys
from pathlib import Path

import pytest
from support import web_browser
from support.paths import ROOT

from kitshot.platform.procs import run_quiet

RUNNER = ROOT / "scripts/check_web_browser.py"


def invoke(*args: str, python: str | None = None):
    env = dict(os.environ)
    if python is not None:
        env["KITSHOT_PLAYWRIGHT_PYTHON"] = python
    return run_quiet(
        [sys.executable, str(RUNNER), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def verify_cleanup(output: str) -> list[tuple[int, Path]]:
    """The reported per-case roots are removed and the actual listening ports released."""
    resources = [
        (int(port), Path(directory))
        for port, directory in re.findall(r"loopback http://127\.0\.0\.1:(\d+) in (.+)", output)
    ]
    assert resources, output
    for port, directory in resources:
        assert not directory.exists(), directory
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    return resources


def test_missing_browser_interpreter_is_fatal(tmp_path: Path) -> None:
    result = invoke("--case", "settings-smoke-en", python=str(tmp_path / "missing-python"))
    assert result.returncode == 1
    assert "FAIL settings-smoke-en: browser interpreter not found" in result.stderr


def test_no_cases_is_fatal(monkeypatch, capsys) -> None:
    monkeypatch.setattr(web_browser, "discover", lambda **_: {})
    assert web_browser.main(["--all"]) == 1
    assert "no browser cases selected" in capsys.readouterr().err


def test_unknown_case_is_fatal() -> None:
    result = invoke("--case", "does-not-exist")
    assert result.returncode == 1
    assert "FAIL does-not-exist: unknown browser case" in result.stderr


@pytest.fixture
def prepared_browser() -> None:
    if not os.environ.get("KITSHOT_PLAYWRIGHT_PYTHON"):
        pytest.skip("Select the prepared browser with KITSHOT_PLAYWRIGHT_PYTHON")


def test_missing_chromium_is_fatal(prepared_browser, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "empty-cache"))
    result = invoke("--case", "settings-smoke-en")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL settings-smoke-en:" in result.stderr
    assert "Executable doesn't exist" in result.stderr
    assert len(verify_cleanup(result.stdout)) == 1


def test_two_real_runs_are_isolated(prepared_browser) -> None:
    roots = []
    for _ in range(2):
        result = invoke("--all")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "PASS settings-smoke-en" in result.stdout
        assert "PASS settings-smoke-ko" in result.stdout
        assert "PASS runner-controls" in result.stdout
        resources = verify_cleanup(result.stdout)
        assert len(resources) == len(web_browser.discover())
        roots.extend(directory for _, directory in resources)
    assert len(set(roots)) == len(roots)


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        ("script-exception", "injected script exception"),
        ("wrong-dom", "invalid"),
        ("failed-request", "HTTP 404:"),
        ("transport-failure", "request failed: GET"),
        ("external-request", "external request denied: https://invalid.example/blocked"),
    ],
)
def test_real_browser_failures_are_fatal_and_cleaned_up(prepared_browser, case, diagnostic) -> None:
    result = invoke("--faults", "--case", case)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"FAIL {case}:" in result.stderr
    assert f"Browser case {case} failed" in result.stderr
    assert diagnostic in result.stderr
    assert len(verify_cleanup(result.stdout)) == 1
