# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Package boundaries and the public imports used by launchers and the web app."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.platform import procs


def run_python(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    source = ROOT / "src"
    return procs.run_quiet(
        [sys.executable, "-S", *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_package_initializers_and_startup_need_only_the_standard_library(tmp_path: Path) -> None:
    result = run_python(
        tmp_path,
        "-c",
        """
import importlib
import importlib.abc
import sys

class NoAdapters(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {
            'sqlite3', 'PIL', 'fastapi', 'fmsave', 'kitshot_native', 'torch',
            'diffusers', 'transformers', 'timm', 'huggingface_hub', 'webview', 'pystray',
            'kitshot.persistence.settings', 'kitshot.runtime.composition',
        }
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError('startup loaded adapter: ' + fullname)

sys.meta_path.insert(0, NoAdapters())
for name in ('core', 'datasource', 'persistence', 'pipeline', 'render', 'runtime',
             'desktop', 'setup', 'platform'):
    importlib.import_module('kitshot.' + name)

from kitshot.desktop import shell
from kitshot.setup import venv_check
assert callable(shell.main)
assert callable(venv_check.main)
""",
    )
    assert result.returncode == 0, result.stderr


def test_package_version_tracks_the_checkout_and_installed_distribution(tmp_path: Path) -> None:
    import tomllib

    expected = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    result = run_python(tmp_path, "-c", "from kitshot import __version__; print(__version__)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected

    # A regular wheel includes distribution metadata and no source-tree pyproject.toml.
    metadata = tmp_path / "kitshot-2.0.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: kitshot\nVersion: 2.0.1\n", encoding="utf-8")
    result = run_python(
        tmp_path,
        "-c",
        "from pathlib import Path\n"
        "from kitshot import locations\n"
        "locations.PROJECT_ROOT = Path.cwd()\n"
        "from kitshot import __version__\n"
        "print(__version__)",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2.0.1"


@pytest.mark.parametrize("module", ["kitshot.cli", "kitshot.desktop", "kitshot.app_window"])
def test_published_module_help_without_installed_dependencies(tmp_path: Path, module: str) -> None:
    result = run_python(tmp_path, "-m", module, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert not list(tmp_path.iterdir())


def test_environment_check_wrapper_preserves_its_exit_and_output(tmp_path: Path) -> None:
    package = tmp_path / "example-1.0.dist-info"
    package.mkdir()
    result = run_python(
        tmp_path,
        "-c",
        """
import runpy
from pathlib import Path
from kitshot.setup import venv_check

venv_check.site_dirs = lambda: [Path.cwd()]
runpy.run_module('kitshot.venv_check', run_name='__main__')
""",
    )
    assert result.returncode == 5, result.stderr
    assert result.stdout.strip() == "--reinstall-package example"
    assert result.stderr.strip() == "half-installed: example"
    assert list(tmp_path.iterdir()) == [package]
    assert not list(package.iterdir())


def test_app_context_reexport_preserves_positional_constructor() -> None:
    from kitshot.web.app import AppContext
    from kitshot.web.context import AppContext as CanonicalContext

    assert AppContext is CanonicalContext
    names = (
        "db_path",
        "defaults_path",
        "worker",
        "syncer",
        "poller",
        "models",
        "download",
        "hardware",
        "browse",
        "platform",
        # Phase 13, appended so the positions above are unchanged.
        "updates",
        "install_update",
        # Phase 17i, appended likewise.
        "open_folder",
        # Settings' Storage card (2026-11-29), appended likewise.
        "model_cache",
    )
    parameters = inspect.signature(AppContext).parameters
    assert tuple(parameters) == (*names, "portrait_plugin")
    assert all(parameters[n].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for n in names)
    assert parameters["portrait_plugin"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["portrait_plugin"].default is None
    assert parameters["db_path"].default is inspect.Parameter.empty
    assert all(parameters[name].default is None for name in names[1:])
    values = (Path("temporary.sqlite"), *(object() for _ in names[1:]))
    positional = AppContext(*values)
    assert all(
        getattr(positional, name) is value for name, value in zip(names, values, strict=True)
    )
    minimal = AppContext(values[0])
    assert all(getattr(minimal, name) is None for name in (*names[1:], "portrait_plugin"))
    service = object()
    assert AppContext(*values, portrait_plugin=service).portrait_plugin is service


WEB = ROOT / "src" / "kitshot" / "web"
# Root packages lead to their domain implementations. Only locations and package
# metadata live in root modules that the web app may use directly.
WEB_ROOT_IMPORTS = {path.parent.name for path in WEB.parent.glob("*/__init__.py")} | {
    "locations",
    "__init__",
}


def web_import_violations(path: Path, source: str) -> list[str]:
    """Walk nested and type-only imports and resolve them in the module's own package."""
    package = ".".join(path.parent.relative_to(ROOT / "src").parts)
    violations = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = resolve_name("." * node.level + base, package)
            names = [base]
            for alias in node.names:
                if base == "kitshot" and alias.name == "__version__":
                    continue  # Package metadata supplied by kitshot.__getattr__.
                names.append(f"{base}.{alias.name}")
        else:
            continue
        for name in names:
            parts = name.split(".")
            if len(parts) < 2 or parts[0] != "kitshot":
                continue
            forbidden = parts[1] not in WEB_ROOT_IMPORTS
            if path != WEB / "app.py":
                forbidden |= parts[1:3] == ["web", "app"]
                if "routes" not in path.relative_to(WEB).parts:
                    forbidden |= parts[1:3] == ["web", "routes"]
            if forbidden:
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: imports {name}")
    return violations


def test_web_imports_canonical_modules_and_keeps_composition_out_of_handlers() -> None:
    violations = [
        violation
        for path in sorted(WEB.rglob("*.py"))
        for violation in web_import_violations(path, path.read_text(encoding="utf-8"))
    ]
    assert not violations, "Web imports must follow the dependency boundaries:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    ("file", "source", "forbidden"),
    [
        ("routes/example.py", "import kitshot.cli as launcher", "kitshot.cli"),
        ("routes/example.py", "from ... import app_window", "kitshot.app_window"),
        (
            "example.py",
            "if TYPE_CHECKING:\n    from kitshot import future_facade",
            "kitshot.future_facade",
        ),
        ("routes/example.py", "def lazy():\n    from ..app import create_app", "kitshot.web.app"),
        ("example.py", "from . import routes", "kitshot.web.routes"),
    ],
)
def test_web_boundary_rejects_forbidden_imports(file: str, source: str, forbidden: str) -> None:
    violations = web_import_violations(WEB / file, source)
    assert any(message.endswith("imports " + forbidden) for message in violations)


def test_web_boundary_allows_package_metadata_locations_and_domain_imports() -> None:
    source = """
from kitshot import __version__, locations
from kitshot.locations import PROJECT_ROOT
from kitshot.persistence import db
"""
    assert web_import_violations(WEB / "routes" / "example.py", source) == []


def test_windows_gpu_setups_resolve_their_own_torch_and_device_packages():
    import tomllib

    from kitshot.setup.gpu_backend import TARGETS

    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)
    with (ROOT / "uv.lock").open("rb") as file:
        packages = tomllib.load(file)["package"]
    uv = project["tool"]["uv"]
    groups = project["dependency-groups"]
    amd_groups = {group for group, _ in TARGETS.values()}
    assert len(amd_groups) == 5
    assert amd_groups == {group for group in groups if group.startswith("amd-gfx")}
    assert uv["default-groups"] == ["dev", "gpu", "native", "desktop"]
    assert groups["gpu"] == ["torch>=2.6", {"include-group": "gpu-libraries"}]
    assert any(
        {item["group"] for item in conflict} == {"gpu", *amd_groups} for conflict in uv["conflicts"]
    )
    win32 = "sys_platform == 'win32'"
    assert {"index": "pytorch-cu132", "marker": win32, "group": "gpu"} in uv["sources"]["torch"]
    locked = next(pkg["dev-dependencies"] for pkg in packages if pkg["name"] == "kitshot")
    gpu_torch = [dep for dep in locked["gpu"] if dep["name"] == "torch"]
    assert {dep["version"] for dep in gpu_torch} == {"2.15.0", "2.15.0+cu132"}
    cuda = next(dep for dep in gpu_torch if dep["version"].endswith("+cu132"))
    assert (
        win32 in cuda["marker"]
        and cuda["source"]["registry"] == "https://download.pytorch.org/whl/cu132"
    )
    for arch, (group, _) in TARGETS.items():
        assert {"include-group": "gpu-libraries"} in groups[group]
        assert {"include-group": "amd-rocm"} in groups[group]
        family = "gfx12-0" if arch.startswith("gfx12") else "gfx110x"
        required = {
            f"torch[device-{arch}]": "2.15.0+rocm10.2.0",
            f"torchvision[device-{arch}]": "0.29.2+rocm10.2.0",
            f"amd-torch-device-{arch}": "2.15.0+rocm10.2.0",
            f"amd-torch-device-{family}": "2.15.0+rocm10.2.0",
            f"amd-torchvision-device-{arch}": "0.29.2+rocm10.2.0",
            f"rocm-sdk-device-{arch}": "10.2.0",
        }
        for name, version in required.items():
            assert f"{name}=={version}; {win32}" in groups[group]
            assert any(dep["name"] == name.partition("[")[0] for dep in locked[group])
    for package in packages:
        if package["name"].startswith(("rocm", "amd-")) or "+rocm" in package["version"]:
            assert package["source"]["registry"].startswith("https://stable.repo.amd.com/")
