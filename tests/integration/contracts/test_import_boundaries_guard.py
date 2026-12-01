# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Pin the pipeline's runtime dependencies and check what the parent imports at startup."""

from __future__ import annotations

import ast
import os
import sys
from importlib.util import resolve_name
from pathlib import Path

from support.paths import ROOT

from kitshot.platform import procs

# One entry per imported name, including type-only and function-local imports.
PIPELINE_RUNTIME_IMPORTS = {
    "masking.py": ["kitshot.runtime.contracts.LogFn"],
    "sync_operation.py": [
        "kitshot.runtime.contracts.FAILED",
        "kitshot.runtime.contracts.LogFn",
        "kitshot.runtime.contracts.SYNCED",
        "kitshot.runtime.contracts.SyncOutcome",
        "kitshot.runtime.contracts.SyncRequest",
        "kitshot.runtime.contracts.SyncResult",
        "kitshot.runtime.contracts.UNREADABLE",
        "kitshot.runtime.contracts.no_log",
        "kitshot.runtime.policy.BUSY_TIMEOUT_MS",
        "kitshot.runtime.report.describe_club_changes",
    ],
    "worker.py": [
        "kitshot.runtime.batch_results.BatchResults",
        "kitshot.runtime.companion.claim_key",
        "kitshot.runtime.companion_process.companion_client",
        "kitshot.runtime.companion_rpc.RemoteCompanion",
        "kitshot.runtime.contracts.LogFn",
        "kitshot.runtime.contracts.print_line",
        "kitshot.runtime.locks.fm_running",
        "kitshot.runtime.locks.gpu_lock",
        "kitshot.runtime.locks.worker_lock",
    ],
}

# Set to True at W2-R4 once worker_process can import the locks without pipeline.worker.
ENFORCE_W2_PARENT_ISOLATION = True


def runtime_imports(tree: ast.Module) -> list[str]:
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), "kitshot.pipeline")
            names = [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        imports.extend(name for name in names if name.split(".")[:2] == ["kitshot", "runtime"])
    return sorted(imports)


def test_pipeline_runtime_imports_match_allowlist() -> None:
    actual = {}
    for path in (ROOT / "src" / "kitshot" / "pipeline").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if imports := runtime_imports(tree):
            actual[path.name] = imports
    assert actual == PIPELINE_RUNTIME_IMPORTS


def test_scanner_resolves_pipeline_imports_in_nested_scopes() -> None:
    tree = ast.parse("""
from .. import runtime as rt
if TYPE_CHECKING:
    from ..runtime import policy
def lazy():
    import os, kitshot.runtime.companion as companion
    from ..runtime.contracts import LogFn as Log, no_log
""")
    assert runtime_imports(tree) == [
        "kitshot.runtime",
        "kitshot.runtime.companion",
        "kitshot.runtime.contracts.LogFn",
        "kitshot.runtime.contracts.no_log",
        "kitshot.runtime.policy",
    ]


def test_parent_process_isolation(tmp_path: Path) -> None:
    script = "import sys\nimport kitshot.runtime.worker_process\nprint(*sys.modules)"
    result = procs.run_quiet(
        [sys.executable, "-S", "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.split())
    assert "kitshot.runtime.worker_process" in loaded
    assert not loaded.intersection({"torch", "PIL", "fastapi"})
    if ENFORCE_W2_PARENT_ISOLATION:
        assert not loaded.intersection({"kitshot.pipeline.worker", "kitshot.runtime.companion"})
