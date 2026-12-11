"""Read-only FM27 and BepInEx evidence for the optional manager portrait plug-in."""

from __future__ import annotations

import os
import re
import stat
import struct
from collections.abc import Callable
from configparser import ConfigParser
from configparser import Error as ConfigError
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from kitshot.platform import fm_paths, platform_info
from kitshot.platform.portrait_plugin_windows import (
    MetadataConflict,
    local_drive,
    native_x64,
    ntfs_volume,
    version_strings,
)

AFFECTED_BUILD = "27.2.0.2531741"
GAME_PLUGIN = Path("fm_Data", "Plugins", "x86_64", "game_plugin.dll")
PLUGIN_PATH = Path("BepInEx", "plugins", "Kitshot.ManagerPortrait.dll")
PLUGIN_ID = "kitshot.managerportrait"

LoaderState = Literal["absent", "ready", "disabled", "partial", "incompatible", "indeterminate"]
RootSource = Literal["manual", "configured", "auto"]
FileId = tuple[int, int]

_METADATA_LIMIT = 512 * 1024
_X64 = 0x8664
_REPARSE = 0x400
_BUILD = re.compile(r"(27\.[0-9]+\.[0-9]+)[+.](\d+)")
_LOADER_VERSION = re.compile(r"(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)(?:\+[0-9A-Za-z.-]+)?")
_BOOTSTRAPS = (
    "version.dll",
    "winhttp.dll",
    "winmm.dll",
    "dinput8.dll",
    "d3d9.dll",
    "d3d11.dll",
    "dxgi.dll",
    "dsound.dll",
    "opengl32.dll",
    "xinput1_3.dll",
    "xinput1_4.dll",
)
_WINDOWS_DEVICE = re.compile(
    r"(?i)(?:con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[1-9¹²³])(?:\.|$)"
)
_OTHER_LOADERS = ("MelonLoader", "Mods", "doorstop_libs", "UnityModManager")
_CORE = ("BepInEx.Unity.IL2CPP", "BepInEx.Core", "BepInEx.Preloader.Core")
_MONO = Path("BepInEx", "core", "BepInEx.Unity.Mono.dll")
_DOORSTOP = Path("doorstop_config.ini")
_DOORSTOP_MARKER = Path(".doorstop_version")
_TARGET_ASSEMBLY = Path("BepInEx", "core", "BepInEx.Unity.IL2CPP.dll")
_CORECLR = Path("dotnet", "coreclr.dll")
_METADATA = Path("fm_Data", "il2cpp_data", "Metadata", "global-metadata.dat")
_RUNTIME_FILES = (
    "BepInEx/core/BepInEx.Unity.Common.dll",
    "BepInEx/core/0Harmony.dll",
    "BepInEx/core/Il2CppInterop.Runtime.dll",
    "BepInEx/core/Il2CppInterop.HarmonySupport.dll",
    "dotnet/System.Private.CoreLib.dll",
)


class UnsafePath(OSError):
    """A path is a link/reparse point, the wrong type, aliased or outside its allowed root."""


@dataclass(frozen=True)
class GameObservation:
    root: Path | None
    source: RootSource
    root_id: FileId | None = None
    build: str | None = None
    storefront: str | None = None
    arch: str | None = None
    loader: LoaderState = "indeterminate"
    loader_version: str | None = None
    reasons: tuple[str, ...] = ()


def file_id(info: os.stat_result) -> FileId:
    if not info.st_ino:
        raise UnsafePath("File identity unavailable")
    return info.st_dev, info.st_ino


def checked_stat(
    path: Path, *, directory: bool = False, single_link: bool = False
) -> os.stat_result:
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        getattr(info, "st_file_attributes", 0) & _REPARSE
        or not expected(info.st_mode)
        or (single_link and info.st_nlink != 1)
    ):
        raise UnsafePath(str(path))
    return info


def validate_path(path: Path) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise UnsafePath(str(path))
    if os.name != "nt":
        return
    if not re.fullmatch(r"[A-Za-z]:\\", path.anchor):
        raise UnsafePath(str(path))
    if any(
        part.endswith((".", " "))
        or _WINDOWS_DEVICE.match(part)
        or any(ch in part for ch in '<>:"|?*')
        or any(ord(ch) < 32 for ch in part)
        for part in path.parts[1:]
    ) or not local_drive(path.anchor):
        raise UnsafePath(str(path))


def check_directories(path: Path, *, allow_missing: bool = False) -> Path:
    """Check existing ancestors before each child and return the deepest verified directory."""
    validate_path(path)
    for directory in (*reversed(path.parents), path):
        try:
            checked_stat(directory, directory=True)
        except FileNotFoundError:
            if not allow_missing or directory == directory.parent:
                raise
            return directory.parent
    return path


def read_small(path: Path, limit: int = _METADATA_LIMIT) -> bytes:
    check_directories(path.parent)
    checked_stat(path)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds expected metadata size")
    return data


def pe_machine(path: Path) -> int:
    """Read the PE COFF machine and recognize structurally valid image headers."""
    check_directories(path.parent)
    info = checked_stat(path)
    with path.open("rb") as stream:
        dos = stream.read(64)
        if len(dos) != 64 or dos[:2] != b"MZ":
            raise ValueError("DOS header missing")
        offset = struct.unpack_from("<I", dos, 60)[0]
        if not 64 <= offset <= min(info.st_size, 1024 * 1024) - 26:
            raise ValueError("PE header offset invalid")
        stream.seek(offset)
        coff = stream.read(26)
    if len(coff) != 26 or coff[:4] != b"PE\0\0" or coff[24:26] not in (b"\x0b\x01", b"\x0b\x02"):
        raise ValueError("PE image header invalid")
    return struct.unpack_from("<H", coff, 4)[0]


def _regular(path: Path) -> bool:
    try:
        check_directories(path.parent)
        return checked_stat(path).st_size > 0
    except FileNotFoundError:
        return False


def _exists(path: Path, *, directory: bool = False) -> bool:
    try:
        check_directories(path.parent)
        checked_stat(path, directory=directory)
    except FileNotFoundError:
        return False
    return True


def steam_manifest(root: Path) -> str | None:
    """Authenticate the detected app against this Steam library's app manifest."""
    if root.parent.name.casefold() != "common" or root.parent.parent.name.casefold() != "steamapps":
        return None
    path = root.parent.parent / f"appmanifest_{fm_paths.STEAM_APP_ID}.acf"
    try:
        text = read_small(path).decode("utf-8-sig")
    except FileNotFoundError:
        return None
    fields = {
        name: re.findall(rf'"{name}"\s+"([^"\r\n]+)"', text, re.IGNORECASE)
        for name in ("appid", "installdir", "name")
    }
    if any(len(values) > 1 for values in fields.values()):
        raise MetadataConflict("Steam manifest fields are ambiguous")
    if (
        fields["appid"] == [fm_paths.STEAM_APP_ID]
        and len(fields["name"]) == 1
        and fm_paths.is_fm27_title(fields["name"][0])
        and [value.casefold() for value in fields["installdir"]] == [root.name.casefold()]
    ):
        return "steam"
    if all(fields.values()):
        raise MetadataConflict("Steam manifest does not match FM27 and this library")
    return None


def _doorstop_config(path: Path) -> ConfigParser:
    parser = ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
    parser.read_string(read_small(path).decode("utf-8-sig"))
    return parser


def _config_path(value: str) -> str:
    return value.strip().replace("\\", "/").casefold()


def _loader(
    root: Path,
    strings: Callable[[Path], dict[str, str]],
    machine: Callable[[Path], int],
) -> tuple[LoaderState, str | None]:
    try:
        proxies = [root / name for name in _BOOTSTRAPS if _exists(root / name)]
        foreign = any(_exists(root / name, directory=True) for name in _OTHER_LOADERS)
        bepinex = _exists(root / "BepInEx", directory=True)
        config_found = _exists(root / _DOORSTOP)
        marker_found = _exists(root / _DOORSTOP_MARKER)
        if not any((proxies, foreign, bepinex, config_found, marker_found)):
            return "absent", None
        if foreign or len(proxies) > 1:
            return "indeterminate", None
        if _exists(root / _MONO):
            return "incompatible", None
        if not proxies:
            return "partial", None
        proxy = proxies[0]
        bootstrap = strings(proxy)
        if (
            proxy.name not in ("winhttp.dll", "version.dll")
            or bootstrap.get("ProductName") != "NeighTools"
            or bootstrap.get("FileDescription") != ".NET code preloader for Unity"
        ):
            return "indeterminate", None
        if machine(proxy) != _X64:
            return "incompatible", None
        if not config_found or not marker_found:
            return "partial", None
        marker = read_small(root / _DOORSTOP_MARKER).decode("utf-8-sig").strip()
        if not re.fullmatch(r"\d+\.\d+\.\d+", marker):
            return "indeterminate", None
        if marker != bootstrap.get("ProductVersion"):
            return "indeterminate", None
        ini = _doorstop_config(root / _DOORSTOP)
        if not ini.has_option("General", "enabled") or not ini.has_option(
            "General", "target_assembly"
        ):
            return "partial", None
        target = _config_path(ini["General"]["target_assembly"])
        if not ini.getboolean("General", "enabled"):
            return "disabled", None
        if target.endswith("bepinex.unity.mono.dll"):
            return "incompatible", None
        if target != _TARGET_ASSEMBLY.as_posix().casefold():
            return "indeterminate", None
        if not ini.has_section("Il2Cpp"):
            return "partial", None
        if (
            _config_path(ini["Il2Cpp"].get("coreclr_path", "")) != _CORECLR.as_posix()
            or _config_path(ini["Il2Cpp"].get("corlib_dir", "")) != "dotnet"
        ):
            return "indeterminate", None
        if not _exists(root / "BepInEx" / "plugins", directory=True):
            return "partial", None
        core = [root / "BepInEx" / "core" / f"{name}.dll" for name in _CORE]
        if not all(
            _regular(path) for path in [root / _CORECLR, *core, *(root / p for p in _RUNTIME_FILES)]
        ):
            return "partial", None
        if machine(root / _CORECLR) != _X64:
            return "incompatible", None
        loader_versions = []
        for path, expected in zip(core, _CORE, strict=True):
            values = strings(path)
            version = _LOADER_VERSION.fullmatch(values.get("ProductVersion", ""))
            if values.get("ProductName") != expected:
                return "incompatible", None
            if version is None:
                return "indeterminate", None
            loader_versions.append((version[1], version[0]))
        if len(set(loader_versions)) != 1:
            return "indeterminate", None
        return "ready", loader_versions[0][1]
    except (OSError, ValueError, ConfigError):
        return "indeterminate", None


def _discover_native() -> Path | None:
    return fm_paths.detect_install_dir() if platform_info.current() == "windows" else None


class PortraitPluginDetector:
    """Re-read disk evidence every time, including when install discovery caches the root."""

    def __init__(
        self,
        *,
        discover: Callable[[], Path | None] = _discover_native,
        host: Callable[[], platform_info.Kind] = platform_info.current,
        x64: Callable[[], bool] = native_x64,
        metadata: Callable[[Path], dict[str, str]] = version_strings,
        machine: Callable[[Path], int] = pe_machine,
        storefront: Callable[[Path], str | None] = steam_manifest,
    ) -> None:
        self.discover = discover
        self.host = host
        self.x64 = x64
        self.metadata = metadata
        self.machine = machine
        self.storefront = storefront

    def inspect(
        self,
        manual_root: str | Path | None = None,
        configured_root: Path | None = None,
    ) -> GameObservation:
        host = self.host()
        selected = str(manual_root).strip() if manual_root is not None else ""
        source: RootSource = "manual" if selected else "configured" if configured_root else "auto"
        reasons: list[str] = []
        if host != "windows" or not self.x64():
            reasons.append("unsupported_platform")
        root = None
        try:
            root = (
                fm_paths.native_path(selected, host)
                if selected
                else configured_root or self.discover()
            )
            if root is None:
                return GameObservation(None, source, reasons=(*reasons, "root_missing"))
            root = Path(root)
            check_directories(root)
            canonical = root.resolve(strict=True)
            if canonical != root:
                raise UnsafePath(str(root))
            identity = file_id(checked_stat(root, directory=True))
        except FileNotFoundError:
            return GameObservation(root, source, reasons=(*reasons, "root_missing"))
        except (OSError, ValueError):
            return GameObservation(None, source, reasons=(*reasons, "unsafe_path"))

        if os.name == "nt" and not ntfs_volume(root.anchor):
            reasons.append("unsupported_filesystem")

        arch = None
        try:
            binaries = ("fm.exe", "UnityPlayer.dll", "GameAssembly.dll")
            if not _regular(root / _METADATA):
                raise FileNotFoundError
            machines = tuple(self.machine(root / name) for name in binaries)
            if machines == (_X64,) * len(binaries):
                arch = "x64"
            else:
                reasons.append("game_arch_unsupported")
        except (FileNotFoundError, ValueError):
            reasons.append("game_layout_invalid")
        except OSError:
            reasons.append("game_metadata_unreadable")

        build = None
        try:
            path = root / GAME_PLUGIN
            check_directories(path.parent)
            checked_stat(path)
            values = self.metadata(path)
            if values.get("ProductName") != "Football Manager 27":
                if "ProductName" not in values:
                    raise FileNotFoundError
                reasons.append("game_metadata_conflict")
            else:
                match = _BUILD.fullmatch(values.get("ProductVersion", ""))
                if match is None:
                    reasons.append("game_metadata_missing")
                else:
                    build = f"{match[1]}.{match[2]}"
                if self.machine(path) != _X64:
                    arch = None
                    reasons.append("game_arch_unsupported")
        except FileNotFoundError:
            reasons.append("game_metadata_missing")
        except (ValueError, OSError) as exc:
            reasons.append(
                "game_metadata_conflict"
                if isinstance(exc, MetadataConflict)
                else "game_metadata_unreadable"
            )

        storefront = None
        try:
            storefront = self.storefront(root)
        except MetadataConflict:
            reasons.append("game_metadata_conflict")
        except (OSError, ValueError):
            reasons.append("game_metadata_unreadable")
        if storefront != "steam":
            reasons.append("storefront_unverified")
        loader, loader_version = _loader(root, self.metadata, self.machine)
        return GameObservation(
            root,
            source,
            identity,
            build,
            storefront,
            arch,
            loader,
            loader_version,
            tuple(dict.fromkeys(reasons)),
        )
