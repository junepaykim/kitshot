"""Synthetic FM27 and loader evidence for optional plug-in tests."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path

from kitshot.platform.portrait_plugin import (
    AFFECTED_BUILD,
    GAME_PLUGIN,
    PLUGIN_PATH,
    PortraitPluginDetector,
)
from kitshot.setup import portrait_plugin_payload
from kitshot.setup.portrait_plugin_payload import (
    PROBE_LOADER,
    PortraitPluginPayload,
    SupportedEnvironment,
)

LOADER_VERSION = PROBE_LOADER
SYNTHETIC_ASSEMBLY = b"offline loader fixture"


def pin_synthetic_loader(monkeypatch) -> None:
    """Exercise the digest check using a small test assembly instead of a vendor binary."""
    monkeypatch.setattr(
        portrait_plugin_payload, "PROBE_LOADER_SHA", hashlib.sha256(SYNTHETIC_ASSEMBLY).hexdigest()
    )


def bundle(
    version: str = "1.0.0",
    data: bytes = b"synthetic Kitshot DLL",
    *,
    loader_version: str = LOADER_VERSION,
) -> PortraitPluginPayload:
    return PortraitPluginPayload(
        version,
        hashlib.sha256(data).hexdigest(),
        data,
        (SupportedEnvironment(AFFECTED_BUILD, "steam", "x64", loader_version),),
    )


def write(path: Path, data: str | bytes = b"fixture") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    return path


def pe(path: Path, machine: int = 0x8664) -> Path:
    header = bytearray(128)
    header[:2] = b"MZ"
    struct.pack_into("<I", header, 60, 64)
    header[64:68] = b"PE\0\0"
    struct.pack_into("<H", header, 68, machine)
    struct.pack_into("<H", header, 88, 0x20B)
    return write(path, bytes(header))


@dataclass
class FmFixture:
    root: Path
    metadata: dict[Path, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def create(cls, tmp_path: Path, title: str = "Football Manager 27") -> FmFixture:
        apps = tmp_path / "Steam Library" / "steamapps"
        root = apps / "common" / title
        for name in ("fm.exe", "UnityPlayer.dll", "GameAssembly.dll", GAME_PLUGIN):
            pe(root / name)
        write(root / "fm_Data" / "il2cpp_data" / "Metadata" / "global-metadata.dat")
        result = cls(root)
        result.set_build("27.2.0+2531741")
        write(
            result.manifest,
            f'"AppState" {{ "appid" "4530370" "name" "Football Manager 27" "installdir" "{title}" }}',
        )
        return result

    @property
    def manifest(self) -> Path:
        return self.root.parent.parent / "appmanifest_4530370.acf"

    @property
    def target(self) -> Path:
        return self.root / PLUGIN_PATH

    def set_build(self, version: str, product: str = "Football Manager 27") -> None:
        self.metadata[self.root / GAME_PLUGIN] = {"ProductName": product, "ProductVersion": version}

    def set_loader(
        self,
        *,
        enabled: bool = True,
        proxy: str = "winhttp.dll",
        version: str = LOADER_VERSION,
        data: bytes = SYNTHETIC_ASSEMBLY,
    ) -> None:
        p = pe(self.root / proxy)
        self.metadata[p] = {
            "ProductName": "NeighTools",
            "FileDescription": ".NET code preloader for Unity",
            "ProductVersion": "4.6.0",
        }
        write(self.root / ".doorstop_version", "4.6.0")
        write(
            self.root / "doorstop_config.ini",
            f"""[General]
enabled = {str(enabled).lower()}
target_assembly = BepInEx\\core\\BepInEx.Unity.IL2CPP.dll

[Il2Cpp]
coreclr_path = dotnet\\coreclr.dll
corlib_dir = dotnet
""",
        )
        pe(self.root / "dotnet" / "coreclr.dll")
        write(self.root / "dotnet" / "System.Private.CoreLib.dll")
        core = self.root / "BepInEx" / "core"
        for name in ("BepInEx.Unity.IL2CPP", "BepInEx.Core", "BepInEx.Preloader.Core"):
            path = write(core / (name + ".dll"), data)
            self.metadata[path] = {"ProductName": name, "ProductVersion": version}
        for name in (
            "BepInEx.Unity.Common.dll",
            "0Harmony.dll",
            "Il2CppInterop.Runtime.dll",
            "Il2CppInterop.HarmonySupport.dll",
        ):
            write(core / name)
        write(self.target.with_name("Unrelated.dll"), b"still another mod")

    def detector(self) -> PortraitPluginDetector:
        return PortraitPluginDetector(
            discover=lambda: self.root,
            host=lambda: "windows",
            x64=lambda: True,
            metadata=lambda path: self.metadata.get(path, {}),
        )


def files_under(path: Path) -> dict[str, bytes]:
    return {
        file.relative_to(path).as_posix(): file.read_bytes()
        for file in path.rglob("*")
        if file.is_file()
    }
