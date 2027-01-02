# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Pin the pipeline's runtime dependencies and check what the parent imports at startup."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

from support.paths import ROOT
from support.processes import run_python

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
    result = run_python(tmp_path, "-S", "-c", script)
    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.split())
    assert "kitshot.runtime.worker_process" in loaded
    assert not loaded.intersection({"torch", "PIL", "fastapi"})
    if ENFORCE_W2_PARENT_ISOLATION:
        assert not loaded.intersection({"kitshot.pipeline.worker", "kitshot.runtime.companion"})


def test_web_read_models_are_imported_from_their_owners() -> None:
    package = "kitshot.web.queries"
    directory = ROOT / "src" / "kitshot" / "web" / "queries"
    assert not directory.with_suffix(".py").exists()
    initializers = ast.parse((directory / "__init__.py").read_text(encoding="utf-8"))
    assert initializers.body == [] or (
        len(initializers.body) == 1 and ast.get_docstring(initializers) is not None
    )

    # Inventory the contracts migrated from the former single module. A caller
    # must name the feature module, including tests and standalone diagnostics.
    owned = {
        "queue": {"queue_page", "queue_counts", "quick_search"},
        "dashboard": {
            "DashboardRosterCache",
            "counts",
            "queue",
            "TIMING_PICTURES",
            "drawn_times",
            "queued_count",
            "queued_by_group",
            "recent_pictures",
            "first_picture_at",
        },
        "gallery": {"GALLERY_PER_PAGE", "gallery_page"},
        "kits": {
            "KIT_SOURCES",
            "KIT_EDITOR_PATTERNS",
            "old_kit_ranks",
            "club_kits_with_source",
            "managed_club_kit",
            "kit_editor",
        },
        "manager": {"manager_cards"},
        "players": {"player_detail", "SHOT_FIELDS"},
        "portraits": {
            "portrait_gender",
            "current_picture_id",
            "current_image_sql",
            "NO_CUSTOM_PORTRAIT_SQL",
        },
        "review": {"review_count", "review_entries", "review_unseen_count", "review_items"},
        "sync": {"careers", "last_sync", "club_change_counts"},
    }
    owners = {name: module for module, names in owned.items() for name in names}
    violations = []
    for root in (ROOT / "src", ROOT / "tests", ROOT / "scripts"):
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            bindings = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    base = node.module
                    if node.level and root == ROOT / "src":
                        parent = ".".join(path.parent.relative_to(root).parts)
                        base = resolve_name("." * node.level + (base or ""), parent)
                    if base is None:
                        continue
                    imports = [f"{base}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for alias, name in zip(node.names, imports, strict=True):
                    if name != package and not name.startswith(package + "."):
                        continue
                    suffix = name.removeprefix(package).lstrip(".").split(".")
                    if suffix[0] not in owned or (
                        len(suffix) > 1 and suffix[1] not in owned[suffix[0]]
                    ):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
                    elif len(suffix) == 1:
                        bindings[alias.asname or alias.name] = suffix[0]
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    module = bindings.get(node.value.id)
                    if module and node.attr in owners and owners[node.attr] != module:
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}: {module}.{node.attr}"
                        )
    assert not violations, "Read models must be imported from their owners:\n" + "\n".join(
        violations
    )
