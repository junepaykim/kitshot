"""The same synthetic release and previous DLL for packaging and refresh tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

from kitshot.platform.procs import run_quiet
from kitshot.setup.portrait_plugin_payload import (
    DESTINATION,
    DLL_NAME,
    PLUGIN_ID,
    PROBE_LOADER,
    QUALIFICATION_PATH,
    RESOURCE_PATH,
    probe_revision,
)
from support.paths import ROOT


def sample(version: str = "1.0.0", *, loader_version: str | None = None) -> tuple[bytes, dict]:
    # PE fields the reader checks. Synthetic bytes are confined to distribution fixtures.
    data = bytearray(512)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 0, 0, 0, 240, 0x2022)
    struct.pack_into("<H", data, 0x98, 0x20B)
    struct.pack_into("<I", data, 0x98 + 108, 16)
    struct.pack_into("<II", data, 0x98 + 112 + 14 * 8, 0x2000, 72)
    data.extend(version.encode("ascii"))
    return bytes(data), {
        "id": PLUGIN_ID,
        "version": version,
        "destination": DESTINATION,
        "byte_length": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "tested": [
            {
                "os": "windows",
                "arch": "x64",
                "storefront": "steam",
                "fm_build": "27.2.0.2531741",
                "loader_version": loader_version
                if loader_version is not None
                else (PROBE_LOADER if probe_revision(version) else "6.0.0-be.793"),
            }
        ],
    }


def write_pair(root: Path, version: str = "1.0.0", *, loader_version: str | None = None) -> Path:
    folder = root / RESOURCE_PATH
    folder.mkdir(parents=True, exist_ok=True)
    data, manifest = sample(version, loader_version=loader_version)
    (folder / DLL_NAME).write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def qualified_source(root: Path, version: str = "1.1.0") -> Path:
    for path in (
        "src/kitshot/__init__.py",
        "src/kitshot/setup/__init__.py",
        "src/kitshot/setup/portrait_plugin_payload.py",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, root / path)
    folder = write_pair(root, version)
    _, manifest = sample(version)
    record = root / QUALIFICATION_PATH
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {
                "qualified_version": version,
                "sha256": manifest["sha256"],
                "tested": manifest["tested"],
            }
        )
    )
    return folder


def assert_loaded(source: Path, version: str = "1.1.0") -> None:
    """Exercise the actual resource lookup in a fresh interpreter with no ambient Kitshot."""
    data, manifest = sample(version)
    run_quiet(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from kitshot.setup.portrait_plugin_payload import load_payload; "
                "payload = load_payload(); "
                "assert (payload.version, payload.sha256) == tuple(sys.argv[2:]); "
                "assert payload.data == sys.stdin.buffer.read()"
            ),
            str(source),
            version,
            manifest["sha256"],
        ],
        input=data,
        check=True,
        timeout=20,
    )
