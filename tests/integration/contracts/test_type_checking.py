"""The mandatory type gate detects regressions in both checked paths."""

import os
import shutil
import sys
import tomllib

from support.paths import ROOT

from kitshot.platform.procs import run_quiet

CHECK_PATHS = ("src/kitshot/core", "src/kitshot/runtime/contracts.py")
CHECK_COMMAND = "uv run --no-sync ty check " + " ".join(CHECK_PATHS)


def test_type_gate_is_required_in_local_and_ubuntu_verification():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert "ty==1.5.0" in manifest["dependency-groups"]["dev"]
    assert all(not dep.startswith("ty==") for dep in manifest["project"]["dependencies"])
    assert [p["version"] for p in lock["package"] if p["name"] == "ty"] == ["1.5.0"]
    assert not manifest.get("tool", {}).get("ty", {}).get("src", {}).get("exclude")
    assert CHECK_COMMAND in (ROOT / "AGENTS.md").read_text(encoding="utf-8")

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    ubuntu_job = workflow.split("\n  test:\n", 1)[1].split("\n  windows_tests:", 1)[0]
    assert "branches: [main]" in workflow and "\n  pull_request:" in workflow
    assert "runs-on: ubuntu-latest" in ubuntu_job
    assert "continue-on-error" not in ubuntu_job
    lint = ubuntu_job.split("      - name: Lint\n", 1)[1].split("      - name:", 1)[0]
    # The checker is the final command in an unconditional run step, so its exit
    # status propagates even on a shell without errexit.
    assert lint.splitlines() == [
        "        run: |",
        "          uv run --no-sync ruff check .",
        "          uv run --no-sync ruff format --check .",
        f"          {CHECK_COMMAND}",
    ]


def test_type_gate_rejects_new_core_and_contract_errors(tmp_path):
    for path in (
        *CHECK_PATHS,
        "src/kitshot/render/rocm_diagnostics.py",
        "src/kitshot/runtime/__init__.py",
        "src/kitshot/render/__init__.py",
        "src/kitshot/__init__.py",
        "pyproject.toml",
    ):
        source = ROOT / path
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(source, target)

    def check():
        return run_quiet(
            [sys.executable, "-m", "ty", "check", *CHECK_PATHS],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(tmp_path / "src")},
            capture_output=True,
            text=True,
            timeout=60,
        )

    # A newly added module in a nested core package is part of the recursive gate.
    probe = tmp_path / CHECK_PATHS[0] / "type_probe" / "__init__.py"
    probe.parent.mkdir()
    correct = (
        'from kitshot.core.traits import eyes_drawn_round\n\neyes_drawn_round("sharp", 7, 0.2)\n'
    )
    probe.write_text(correct.replace("0.2", '"wrong"'), encoding="utf-8")
    result = check()
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "error[invalid-argument-type]" in output
    assert "eyes_drawn_round" in output and "type_probe" in output

    probe.write_text(correct, encoding="utf-8")
    contracts = tmp_path / CHECK_PATHS[1]
    original = contracts.read_text(encoding="utf-8")
    contracts.write_text(original + '\nprobe_value: int = "wrong"\n', encoding="utf-8")
    result = check()
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "error[invalid-assignment]" in output
    assert "contracts.py" in output and "probe_value" in output
    assert "error[invalid-argument-type]" not in output

    contracts.write_text(original + "\nprobe_value: int = 7\n", encoding="utf-8")
    result = check()
    assert result.returncode == 0, result.stdout + result.stderr
