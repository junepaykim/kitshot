"""Installer, tagged-source update and wheel use the same opt-in resource pair."""

from __future__ import annotations

import hashlib
import json
import runpy
import struct
import zipfile
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.setup import update
from kitshot.setup.portrait_plugin_payload import (
    DESTINATION,
    DLL_NAME,
    PLUGIN_ID,
    RESOURCE_DIR,
    read_payload,
)

APP_PATH = Path("src/kitshot/data") / RESOURCE_DIR
RECORD = Path("installer/plugin/manager-portrait/distribution.json")


def sample() -> tuple[bytes, dict]:
    # PE fields the reader checks. Synthetic bytes are confined to distribution fixtures.
    data = bytearray(512)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 0, 0, 0, 240, 0x2022)
    struct.pack_into("<H", data, 0x98, 0x20B)
    struct.pack_into("<I", data, 0x98 + 108, 16)
    struct.pack_into("<II", data, 0x98 + 112 + 14 * 8, 0x2000, 72)
    return bytes(data), {
        "id": PLUGIN_ID,
        "version": "1.0.0",
        "destination": DESTINATION,
        "byte_length": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "tested": [
            {
                "os": "windows",
                "arch": "x64",
                "storefront": "steam",
                "fm_build": "27.2.0.2531741",
                "loader_version": "6.0.0-be.793",
            }
        ],
    }


def write_pair(root: Path) -> Path:
    folder = root / APP_PATH
    folder.mkdir(parents=True)
    data, manifest = sample()
    (folder / DLL_NAME).write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "another.plugin"),
        ("destination", "../another.dll"),
        ("tested", []),
        ("tested", [{"os": "windows", "arch": "arm64"}]),
        ("version", "dev"),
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
    source_pair = write_pair(source)
    pkg = read_payload(source_pair)
    (source / RECORD).parent.mkdir(parents=True)
    _, manifest = sample()
    decision = {
        "qualified_version": pkg.version,
        "sha256": pkg.sha256,
        "tested": manifest["tested"],
    }
    (source / RECORD).write_text(json.dumps(decision))
    (source / RECORD.parent / "Probe.cs").write_text("development only")
    (source / "Start.bat").write_text("@echo off")
    (source / "pyproject.toml").write_text('[project]\nname="kitshot"\nversion="1.0.0"')
    game_dll = tmp_path / "FM" / DESTINATION
    game_dll.parent.mkdir(parents=True)
    game_dll.write_bytes(b"separately installed older mod")
    other = game_dll.with_name("OtherMod.dll")
    other.write_bytes(b"another mod")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        for file in source.rglob("*"):
            if file.is_file():
                zip_file.write(file, "kitshot/" + file.relative_to(source).as_posix())

    staging = runpy.run_path(str(ROOT / "installer/stage.py"))
    assert staging["main"](["--archive", str(archive), "--out", str(stage), "--tag", "v1.0.0"]) == 0
    files = update.unpack_payload(archive, tmp_path / "unpacked")
    installed.mkdir()
    update.apply_payload(installed, tmp_path / "unpacked", files, tmp_path / "backup")
    assert read_payload(installed / APP_PATH) == pkg
    assert not (installed / "installer").exists()
    assert game_dll.read_bytes() == b"separately installed older mod"
    assert other.read_bytes() == b"another mod"

    # The release workflow supplies a wheel built by Hatch. Use an in-memory-format fixture
    # here so default offline CI needs neither a build frontend nor the plugin SDK.
    wheel = tmp_path / "app.whl"
    with zipfile.ZipFile(wheel, "w") as zip_file:
        for file in source_pair.iterdir():
            zip_file.write(file, file.relative_to(source / "src").as_posix())
    check = runpy.run_path(str(ROOT / "installer/check_manager_portrait.py"))["check"]
    check(source, stage, wheel, source_pair / DLL_NAME)
    (source / RECORD).write_text(json.dumps({**decision, "tested": []}))
    with pytest.raises(ValueError, match="support matrix"):
        check(source, stage, wheel, source_pair / DLL_NAME)
    (source / RECORD).write_text(json.dumps(decision))
    with pytest.raises(ValueError, match="rebuilt"):
        check(source, stage, wheel, other)
    (stage / APP_PATH / DLL_NAME).unlink()
    with pytest.raises(ValueError):
        check(source, stage, wheel, source_pair / DLL_NAME)
    (source / RECORD).write_text('{"qualified_version":null}')
    with pytest.raises(ValueError, match="unqualified"):
        check(source, stage, wheel, None)


def test_unqualified_release_still_ships_the_app_and_rejects_stray_dlls(tmp_path: Path) -> None:
    source, stage, wheel = (tmp_path / name for name in ("source", "stage", "app.whl"))
    (source / RECORD).parent.mkdir(parents=True)
    (source / RECORD).write_text('{"qualified_version":null}')
    stage.mkdir()
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("kitshot/__init__.py", "")
    check = runpy.run_path(str(ROOT / "installer/check_manager_portrait.py"))["check"]
    check(source, stage, wheel, None)
    (stage / DLL_NAME).write_bytes(b"candidate")
    with pytest.raises(ValueError, match="unexpected DLL"):
        check(source, stage, wheel, None)
    (stage / DLL_NAME).unlink()
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("kitshot/data/misplaced/0Harmony.dll", b"loader")
    with pytest.raises(ValueError, match="unexpected DLL"):
        check(source, stage, wheel, None)
