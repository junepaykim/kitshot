"""Read the optional, release-qualified manager portrait resource pair without loading code."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable

PLUGIN_ID = "kitshot.managerportrait"
DLL_NAME = "Kitshot.ManagerPortrait.dll"
DESTINATION = f"BepInEx/plugins/{DLL_NAME}"
MANIFEST_NAME = "manifest.json"
RESOURCE_DIR = "manager_portrait"


@dataclass(frozen=True)
class SupportedEnvironment:
    fm_build: str
    storefront: str
    arch: str
    loader_version: str


@dataclass(frozen=True)
class PortraitPluginPayload:
    version: str
    sha256: str
    data: bytes
    tested: tuple[SupportedEnvironment, ...]


def _managed_x64_dll(data: bytes) -> bool:
    """Require AMD64, PE32+, DLL characteristics and a CLR header directory."""
    try:
        offset = struct.unpack_from("<I", data, 0x3C)[0]
        machine, _, _, _, _, size, flags = struct.unpack_from("<HHIIIHH", data, offset + 4)
        optional = offset + 24
        magic = struct.unpack_from("<H", data, optional)[0]
        count = struct.unpack_from("<I", data, optional + 108)[0]
        clr_rva, clr_size = struct.unpack_from("<II", data, optional + 112 + 14 * 8)
    except struct.error:
        return False
    return (
        data.startswith(b"MZ")
        and data[offset : offset + 4] == b"PE\0\0"
        and machine == 0x8664
        and bool(flags & 0x2000)
        and size >= 112 + 15 * 8
        and len(data) >= optional + size
        and magic == 0x20B
        and count >= 15
        and clr_rva != 0
        and clr_size >= 72
    )


def _supported(row: object) -> SupportedEnvironment:
    if not isinstance(row, dict) or row.get("os") != "windows":
        raise ValueError("invalid plugin platform")
    if row.get("storefront") != "steam" or row.get("arch") != "x64":
        raise ValueError("invalid plugin platform")
    build, loader = row["fm_build"], row["loader_version"]
    if not re.fullmatch(r"27\.\d+\.\d+\.\d+", build) or not re.fullmatch(
        r"6\.\d+\.\d+-be\.\d+(?:\+[0-9a-f]+)?", loader
    ):
        raise ValueError("invalid FM or IL2CPP loader version")
    return SupportedEnvironment(build, row["storefront"], row["arch"], loader)


def read_payload(directory: Traversable) -> PortraitPluginPayload:
    """Verify the entire resource directory. A partial or unqualified bundle is unusable."""
    if {p.name for p in directory.iterdir()} != {DLL_NAME, MANIFEST_NAME}:
        raise ValueError("expected exactly the manager portrait DLL and manifest")
    info = json.loads(directory.joinpath(MANIFEST_NAME).read_text(encoding="utf-8"))
    if (
        not isinstance(info, dict)
        or info.get("id") != PLUGIN_ID
        or info.get("destination") != DESTINATION
    ):
        raise ValueError("invalid plugin identity or destination")
    version = info["version"]
    if not re.fullmatch(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)", version):
        raise ValueError("invalid plugin version")
    if not isinstance(info["tested"], list) or not info["tested"]:
        raise ValueError("no tested FM/loader combination")
    tested = tuple(_supported(row) for row in info["tested"])
    data = directory.joinpath(DLL_NAME).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if (
        type(info["byte_length"]) is not int
        or info["byte_length"] != len(data)
        or info["sha256"] != digest
        or not _managed_x64_dll(data)
    ):
        raise ValueError("invalid manager portrait DLL")
    return PortraitPluginPayload(version, digest, data, tested)


def load_payload() -> PortraitPluginPayload | None:
    """An absent or damaged optional resource cannot prevent Kitshot from starting."""
    try:
        return read_payload(resources.files("kitshot.data").joinpath(RESOURCE_DIR))
    except (ImportError, OSError, ValueError, TypeError, KeyError, RecursionError):
        return None
