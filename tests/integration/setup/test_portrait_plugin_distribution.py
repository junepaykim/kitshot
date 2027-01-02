"""Installer, tagged-source update and wheel use the same opt-in resource pair."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import pytest
from support.paths import ROOT
from support.portrait_distribution import assert_loaded, qualified_source, sample, write_pair
from support.portrait_plugin import FmFixture, files_under, pin_synthetic_loader

from kitshot.platform.portrait_plugin_windows import version_strings
from kitshot.platform.procs import run_quiet
from kitshot.setup import update
from kitshot.setup.portrait_plugin import PortraitPluginService
from kitshot.setup.portrait_plugin_payload import (
    DESTINATION,
    DLL_NAME,
    PROBE_LOADER,
    PROBE_LOADER_SHA,
    RESOURCE_DIR,
    probe_revision,
    read_payload,
    read_qualified_payload,
    supports_unpinned_loader,
)

APP_PATH = Path("src/kitshot/data") / RESOURCE_DIR
RECORD = Path("installer/plugin/manager-portrait/distribution.json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "another.plugin"),
        ("destination", "../another.dll"),
        ("tested", []),
        ("tested", [{"os": "windows", "arch": "arm64"}]),
        ("version", "dev"),
        ("version", "1.1.0"),  # the probe requires the full pinned loader identity
        ("version", "1.1.1"),
        ("byte_length", 1),
        ("sha256", "0" * 64),
    ],
)
def test_invalid_metadata(tmp_path: Path, field: str, value: object) -> None:
    folder = write_pair(tmp_path)
    _, manifest = sample()
    manifest[field] = value
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_payload(folder)


def test_wrong_architecture_even_with_matching_digest(tmp_path: Path) -> None:
    folder = write_pair(tmp_path)
    data, manifest = sample()
    changed = bytearray(data)
    struct.pack_into("<H", changed, 0x84, 0x14C)
    (folder / DLL_NAME).write_bytes(changed)
    manifest["sha256"] = hashlib.sha256(changed).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_payload(folder)


def test_staged_update_and_wheel_resources(tmp_path: Path) -> None:
    source, stage, installed = (tmp_path / name for name in ("source", "stage", "installed"))
    source_pair = qualified_source(source, "1.2.0")
    pkg = read_payload(source_pair)
    decision = json.loads((source / RECORD).read_bytes())
    (source / RECORD.parent / "Probe.cs").write_text("development only")
    (source / "Start.bat").write_text("@echo off")
    for rel in ("pyproject.toml", "README.md", "LICENSE", "native/pyproject.toml"):
        (source / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / rel, source / rel)
    tag = "v" + update.project_version((source / "pyproject.toml").read_text("utf-8"))
    game_dll = tmp_path / "FM" / DESTINATION
    game_dll.parent.mkdir(parents=True)
    game_dll.write_bytes(b"separately installed older mod")
    other = game_dll.with_name("OtherMod.dll")
    other.write_bytes(b"another mod")
    loader = tmp_path / "FM/BepInEx/core/BepInEx.Core.dll"
    loader.parent.mkdir()
    loader.write_bytes(b"existing loader")
    before = files_under(tmp_path / "FM")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        for file in source.rglob("*"):
            if file.is_file():
                zip_file.write(file, "kitshot/" + file.relative_to(source).as_posix())

    staging = runpy.run_path(str(ROOT / "installer/stage.py"))
    assert staging["main"](["--archive", str(archive), "--out", str(stage), "--tag", tag]) == 0
    assert_loaded(stage / "src", "1.2.0")
    assert files_under(tmp_path / "FM") == before
    files = update.unpack_payload(archive, tmp_path / "unpacked")
    old = read_payload(write_pair(installed))
    assert old.version == "1.0.0" and old.sha256 != pkg.sha256
    update.apply_payload(installed, tmp_path / "unpacked", files, tmp_path / "backup")
    assert read_payload(installed / APP_PATH) == pkg
    assert_loaded(installed / "src", "1.2.0")
    assert files_under(tmp_path / "FM") == before
    assert not (installed / "installer").exists()
    assert game_dll.read_bytes() == b"separately installed older mod"
    assert other.read_bytes() == b"another mod"

    # Use the real project build configuration with the backend cached by uv sync.
    # Build only the synthetic project. No network, install, .NET or game dependencies.
    wheels = tmp_path / "wheels"
    run_quiet(
        [
            "uv",
            "build",
            "--offline",
            "--no-python-downloads",
            "--wheel",
            "--python",
            sys.executable,
            "--out-dir",
            str(wheels),
        ],
        cwd=source,
        check=True,
        timeout=60,
    )
    (wheel,) = wheels.glob("*.whl")
    with zipfile.ZipFile(wheel) as package:
        package.extractall(tmp_path / "extracted")
    assert_loaded(tmp_path / "extracted", "1.2.0")
    check = runpy.run_path(str(ROOT / "installer/check_manager_portrait.py"))["check"]
    check(source, stage, wheel, source_pair / DLL_NAME, archive)
    # A sound installer and wheel must not mask a stale source update.
    stale = tmp_path / "stale.zip"
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(stale, "w") as changed:
        for name in original.namelist():
            data = original.read(name)
            if name.endswith("/manifest.json"):
                data += b" "
            changed.writestr(name, data)
    with pytest.raises(ValueError, match="differ from tagged source"):
        check(source, stage, wheel, source_pair / DLL_NAME, stale)
    (source / RECORD).write_text(json.dumps({**decision, "tested": []}))
    with pytest.raises(ValueError, match="support matrix"):
        check(source, stage, wheel, source_pair / DLL_NAME, archive)
    (source / RECORD).write_text(json.dumps(decision))
    with pytest.raises(ValueError, match="rebuilt"):
        check(source, stage, wheel, other, archive)
    with pytest.raises(ValueError, match="independent plugin rebuild"):
        check(source, stage, wheel, None, archive)
    (stage / APP_PATH / DLL_NAME).write_bytes(pkg.data[:-1] + b"!")
    with pytest.raises(ValueError, match="invalid manager portrait DLL"):
        check(source, stage, wheel, source_pair / DLL_NAME, archive)
    (stage / APP_PATH / DLL_NAME).unlink()
    with pytest.raises(ValueError):
        check(source, stage, wheel, source_pair / DLL_NAME, archive)
    (source / RECORD).write_text('{"qualified_version":null}')
    with pytest.raises(ValueError, match="unqualified"):
        check(source, stage, wheel, None, archive)


def test_app_update_leaves_owned_plugin_for_explicit_update(tmp_path, monkeypatch):
    pin_synthetic_loader(monkeypatch)
    fm = FmFixture.create(tmp_path)
    fm.set_loader()
    installed = tmp_path / "installed"
    old = read_payload(write_pair(installed, "1.1.0"))
    (installed / "pyproject.toml").write_text('[project]\nversion = "1.2.0"\n')
    app = PortraitPluginService(
        installed / "data",
        detector=fm.detector(),
        load_bundle=lambda: read_payload(installed / APP_PATH),
        process_state=lambda: "closed",
        local_app_data=tmp_path / "local",
    )
    app.confirm(app.preview("install", configured_root=fm.root).id, auto_update=False)
    assert fm.target.read_bytes() == old.data
    before = files_under(fm.root)

    source = tmp_path / "source"
    new = read_payload(qualified_source(source, "1.2.0"))
    archive = tmp_path / "tagged.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("tagged/Start.bat", "@echo off")
        package.writestr("tagged/pyproject.toml", '[project]\nversion = "1.2.1"\n')
        for name, data in files_under(source).items():
            package.writestr("tagged/" + name, data)

    fresh = tmp_path / "fresh"
    stage = runpy.run_path(str(ROOT / "installer/stage.py"))["main"]
    assert stage(["--archive", str(archive), "--out", str(fresh), "--tag", "v1.2.1"]) == 0
    assert read_payload(fresh / APP_PATH) == new
    assert files_under(fm.root) == before

    def fetch(_url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, path)

    steps = update.Updater(
        root=installed,
        fetch=lambda _: [{"tag_name": "v1.2.1"}],
        fetch_archive=fetch,
        running=lambda _: False,
    )
    output = io.StringIO()
    assert update.run_update(output, app.data_dir, steps=steps) == update.UPDATED, output.getvalue()
    assert update.installed_version(installed) == "1.2.1"
    assert read_payload(installed / APP_PATH) == new
    assert files_under(fm.root) == before
    fm.set_loader(version="6.0.0", data=b"alternate loader assembly")
    before = files_under(fm.root)
    assert app.status().actions == ("update", "uninstall")
    assert "loader_untested" not in app.status().reasons
    preview = app.preview("update")
    assert preview.current_sha256 == old.sha256 and preview.offered_sha256 == new.sha256
    assert files_under(fm.root) == before
    assert app.confirm(preview.id).installed_version == new.version
    assert files_under(fm.root) == {**before, DESTINATION: new.data}


def test_unqualified_release_still_ships_the_app_and_rejects_stray_dlls(tmp_path: Path) -> None:
    source, stage, wheel = (tmp_path / name for name in ("source", "stage", "app.whl"))
    (source / RECORD).parent.mkdir(parents=True)
    (source / RECORD).write_text('{"qualified_version":null}')
    stage.mkdir()
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as tagged:
        tagged.writestr("app/Start.bat", "")
        tagged.writestr("app/pyproject.toml", "")
    with zipfile.ZipFile(wheel, "w") as package:
        package.writestr("kitshot/__init__.py", "")
    check = runpy.run_path(str(ROOT / "installer/check_manager_portrait.py"))["check"]
    check(source, stage, wheel, None, archive)
    (stage / DLL_NAME).write_bytes(b"candidate")
    with pytest.raises(ValueError, match="unexpected DLL"):
        check(source, stage, wheel, None, archive)
    (stage / DLL_NAME).unlink()
    (stage / "personal-refresh.json").write_text("{}")
    with pytest.raises(ValueError, match="private files"):
        check(source, stage, wheel, None, archive)
    (stage / "personal-refresh.json").unlink()
    with zipfile.ZipFile(wheel, "a") as package:
        package.writestr("kitshot/data/misplaced/0Harmony.dll", b"loader")
    with pytest.raises(ValueError, match="unexpected DLL"):
        check(source, stage, wheel, None, archive)


@pytest.mark.parametrize(
    ("version", "loader", "valid"),
    [
        ("1.0.0", "6.0.0", False),
        ("1.0.0", "6.0.0-be.794+abc", True),
        ("1.1.9", "6.0.0-be.794+abc", False),
        ("1.1.9", PROBE_LOADER, True),
        ("1.2.0", "6.0.0", True),
        ("1.2.0", "6.0.0-be.794+abc", True),
        ("1.2.0", "6.0.0-be.700", True),
        ("1.10.0", "6.1.2-rc.1+build.2", True),
        ("2.0.0", "6.2.0+build-abc", True),
        ("1.2.0", "5.4.0", False),
        ("1.2.0", "6.0.0-", False),
        ("1.2.0", "6.0.0+abc..def", False),
    ],
)
def test_manifest_loader_contract(tmp_path, version, loader, valid):
    folder = write_pair(tmp_path, version, loader_version=loader)
    if valid:
        assert read_payload(folder).tested[0].loader_version == loader
    else:
        with pytest.raises(ValueError):
            read_payload(folder)


def test_probe_loader_contract_matches_runtime_and_build_inputs() -> None:
    plugin = ROOT / RECORD.parent
    evidence = (plugin / "ProbeEvidence.cs").read_text(encoding="utf-8")
    build = (plugin / "build.ps1").read_text(encoding="utf-8")
    source = (plugin / "Plugin.cs").read_text(encoding="utf-8")
    payload = read_qualified_payload(ROOT)
    assert payload is not None and payload.version == "1.2.0"
    assert f'const string Version = "{payload.version}";' in source
    assert f"'BepInEx/core/BepInEx.Unity.IL2CPP.dll' = '{PROBE_LOADER_SHA.upper()}'" in build
    assert probe_revision("1.0.1") == 0
    assert probe_revision("1.1.0") == probe_revision("1.1.1") == probe_revision("1.2.0") == 1
    assert not supports_unpinned_loader("1.1.9")
    assert supports_unpinned_loader(payload.version)
    assert f"const int Revision = {probe_revision(payload.version)};" in evidence


@pytest.mark.parametrize("version", ["1.1.0", "1.1.1"])
def test_probe_install_with_validated_payload(tmp_path, monkeypatch, version):
    """On Windows KITSHOT_TEST_PINNED_LOADER supplies a read-only vendor DLL for this test."""
    folder = write_pair(tmp_path / "release", version)
    fm = FmFixture.create(tmp_path)
    fm.set_build("27.2.1+2536568")
    fm.set_loader()
    loader = fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll"
    app = PortraitPluginService(
        tmp_path / "app",
        detector=fm.detector(),
        load_bundle=lambda: read_payload(folder),
        process_state=lambda: "closed",
        local_app_data=tmp_path / "local",
    )
    # Metadata alone cannot authorize even a fully validated payload.
    assert app.status().actions == () and "loader_untested" in app.status().reasons
    if source := os.getenv("KITSHOT_TEST_PINNED_LOADER"):
        assert os.name == "nt"
        data = Path(source).read_bytes()
        assert hashlib.sha256(data).hexdigest() == PROBE_LOADER_SHA
        loader.write_bytes(data)
        fm.metadata[loader] = version_strings(loader)
        assert fm.metadata[loader]["ProductVersion"] == PROBE_LOADER
    else:
        pin_synthetic_loader(monkeypatch)
    before = files_under(fm.root)
    assert app.status().actions == ("install",)
    assert app.preview("install").offered_version == version
    assert files_under(fm.root) == before
    loader.write_bytes(loader.read_bytes() + b"changed")
    assert app.status().actions == () and "loader_untested" in app.status().reasons


@pytest.mark.parametrize("fault", ["absent", "tampered", "downgrade", "identity", "decision"])
def test_invalid_tagged_replacement_preserves_previous_bundle(tmp_path, fault):
    from kitshot.setup.portrait_plugin_payload import QUALIFICATION_PATH

    root = tmp_path / "standard"
    write_pair(root, "1.1.0")
    (root / "pyproject.toml").write_text('[project]\nversion = "1.2.0"\n')
    source = tmp_path / "tagged"
    folder = qualified_source(source, "1.0.0" if fault == "downgrade" else "1.1.1")
    if fault == "absent":
        shutil.rmtree(folder)
        (source / QUALIFICATION_PATH).write_text('{"qualified_version":null}')
    elif fault == "tampered":
        (folder / DLL_NAME).write_bytes(b"changed")
    elif fault == "identity":
        write_pair(source, "1.1.0")
    elif fault == "decision":
        (source / QUALIFICATION_PATH).unlink()
    before = files_under(root / "src")

    def fetch(_url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as package:
            package.writestr("tagged/Start.bat", "@echo off")
            package.writestr("tagged/pyproject.toml", '[project]\nversion = "1.2.1"\n')
            for name, data in files_under(source).items():
                package.writestr("tagged/" + name, data)

    output = io.StringIO()
    steps = update.Updater(
        root=root,
        fetch=lambda _: [{"tag_name": "v1.2.1"}],
        fetch_archive=fetch,
        running=lambda _: False,
    )
    assert update.run_update(output, root / "data", steps=steps) == update.FAILED
    assert "Invalid manager portrait plugin" in output.getvalue()
    assert files_under(root / "src") == before
    assert update.installed_version(root) == "1.2.0"
