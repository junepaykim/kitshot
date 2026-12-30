"""Where FM27's folders are on this PC, when config/local.toml does not say.

Two folders are looked for:

- the **user folder**, `<Documents>/Sports Interactive/Football Manager 27`, which holds the
  saves (`games/`) and the graphics. Documents is the folder Windows names as the user's
  Known Folder "Documents" (which follows OneDrive and a Documents folder moved elsewhere),
  then `%OneDrive%\\Documents`, then `%USERPROFILE%\\Documents`. From WSL the same folders
  under `/mnt/<drive>/`; if none holds FM27's folder, every Windows user's under
  `/mnt/c/Users/` is tried. The first with a `games` folder wins; if several hold saves, the
  one with the newest save.
- the **cloud folder**, `<Local AppData>/Sports Interactive/Football Manager 27`, only read:
  with cloud saves on, the Steam store keeps the saves in its `cloud/games/` and the Epic store
  in its `epic_cloud/games/` (FEAT-023). Local AppData is `%LOCALAPPDATA%`, then
  `%USERPROFILE%\\AppData\\Local`; from WSL every Windows user's under `/mnt/c/Users/` when
  neither holds FM27's. The Xbox app (PC Game Pass) keeps its cloud saves in containers of its
  own instead, which are not read: `xbox_save_names` only says they are there.
- the **install folder**, read only for the list of photos FM27 ships (photos.py): Steam's
  libraries (every one in `libraryfolders.vdf`, not only C:), then Epic's install manifests,
  then the Xbox app's (PC Game Pass): the package folder Windows registered for FM27
  (`PackageRootFolder`), then each drive's library folder that its `.GamingRoot` names
  (`F:\\게임` as well as `XboxGames`), then each drive's `XboxGames` (BUG-019). Not finding it
  is not fatal: no one then counts as without a photo.

The candidates and the choice between them are pure: they take the platform's kind, what
Windows says about the user's folders (`WindowsInfo`) and a `Disk` to look at, so the tests
can describe any PC. `detect` asks this one, through `system_info` and `RealDisk`.

Windows-style paths in config/local.toml are accepted on WSL (`native_path`).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Protocol

from kitshot.core.settings_values import CLOUD_SAVE_FOLDERS
from kitshot.platform import platform_info
from kitshot.platform.platform_info import Kind

FM_SUBPATH = ("Sports Interactive", "Football Manager 27")
"""FM27's user folder inside Documents."""
STEAM_APP_ID = "4530370"
"""Football Manager 27's Steam app ID, confirmed from its appmanifest on this PC.

See the FM27 folder discovery notes in
docs/research/windows-and-runtime.md#native-windows-runtime-phase-8-2026-11-13--2026-11-14.
"""
INSTALL_NAME = "Football Manager 27"
"""The install folder's name in Steam's `steamapps/common`."""
INSTALL_MARKER = "fm_Data"
"""A folder that every FM27 install has beside fm.exe (Unity's data folder)."""
WSL_MOUNT_ROOT = "/mnt"

_FM27_TITLE = re.compile(r"\bfootball manager (?:20)?27\b", re.IGNORECASE)
_NOT_THE_GAME = re.compile(r"\b(?:editor|touch|console|demo|beta)\b", re.IGNORECASE)
_WINDOWS_ACCOUNTS = frozenset({"all users", "default", "default user", "public", "defaultapppool"})
_SAVE_BACKUP_PREFIX = "last save overwrite backup"
_XBOX_PACKAGE = re.compile(
    r"(?:(?:sports[._ ]*interactive|sega)[._ ]*)?"
    r"(?:football[._ ]*manager|fm)[._ ]*(?:20)?27",
    re.IGNORECASE,
)
"""Known FM27 package identities, without the version or publisher suffix."""
_PACKAGE_FULL_NAME = re.compile(
    r"([A-Za-z0-9.-]+)_[0-9]+(?:\.[0-9]+){3}_"
    r"(?:x86|x64|arm|arm64|neutral|x86a64)_(?:[A-Za-z0-9.-]*|~)_([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_XBOX_INDEX = "containers.index"
_XBOX_INDEX_LIMIT = 4 * 1024 * 1024
_UTF16_SAVE_NAME = re.compile(
    r'([^\x00-\x1f"*/:<>?\\|\ufffd]{1,200}?\.fm)(?![0-9A-Za-z_])', re.IGNORECASE
)
"""A save's name among the bytes of a `containers.index`, decoded as UTF-16."""


_DRIVE_PATH = re.compile(r"^([A-Za-z]):(?:[\\/](.*))?$")
_WSL_DRIVE_PATH = re.compile(r"^/mnt/([A-Za-z])(?:/(.*))?$")


class PathStyleError(ValueError):
    """A path written for another system: a WSL path on Windows, a Windows path on Linux."""


def is_windows_drive_path(text: str) -> bool:
    """`C:\\Users\\me` or `C:/Users/me`."""
    return _DRIVE_PATH.match(text.strip()) is not None


def wsl_path(windows_path: str, mount_root: str = WSL_MOUNT_ROOT) -> str | None:
    """`C:\\Users\\me` as WSL sees it, `/mnt/c/Users/me`; None for anything but a drive path
    (a network path such as `\\\\server\\share` has no place under /mnt)."""
    m = _DRIVE_PATH.match(windows_path.strip())
    if m is None:
        return None
    drive, rest = m.groups()
    parts = [p for p in re.split(r"[\\/]+", rest or "") if p]
    return "/".join([mount_root.rstrip("/"), drive.lower(), *parts])


def windows_path_of_wsl(posix_path: str) -> str | None:
    """`/mnt/c/Users/me` as Windows writes it, `C:\\Users\\me`; None if it is not on a drive."""
    m = _WSL_DRIVE_PATH.match(posix_path.strip())
    if m is None:
        return None
    drive, rest = m.groups()
    return f"{drive.upper()}:\\" + "\\".join(p for p in (rest or "").split("/") if p)


def native_path(text: str, kind: Kind, mount_root: str = WSL_MOUNT_ROOT) -> str:
    """A path from config/local.toml (or the defaults) as this system needs it.

    On WSL a Windows path (`C:\\Users\\me\\...`) becomes `/mnt/c/Users/me/...`. On Windows a
    WSL path (`/mnt/c/...`) is refused, and on Linux a Windows path, each with the form that
    would work. Anything else, relative paths included, is returned as it is.
    """
    text = text.strip()
    if kind == "wsl" and is_windows_drive_path(text):
        converted = wsl_path(text, mount_root)
        assert converted is not None
        return converted
    if kind == "windows" and (windows := windows_path_of_wsl(text)) is not None:
        raise PathStyleError(
            f"'{text}' is a path as WSL sees it; on Windows write it as '{windows}'"
            " (in single quotes in a .toml file, so the backslashes stay as they are)"
        )
    if kind == "linux" and is_windows_drive_path(text):
        raise PathStyleError(
            f"'{text}' is a Windows path, and this is Linux: write the folder as this system"
            " sees it"
        )
    return text


class UnsafeOutputPath(ValueError):
    """A non-pack output would write into FM27's user folder, or cannot be checked."""


def _comparison_path(path: PurePath) -> PurePath:
    """Compare native and extended Windows names alike, including drive mounts on WSL."""
    if isinstance(path, PureWindowsPath):
        name = str(path)
        if name[:4] in ("\\\\?\\", "\\\\.\\"):
            tail = name[4:]
            if tail[:4].upper() == "UNC\\":
                return PureWindowsPath("\\\\" + tail[4:])
            return PureWindowsPath(tail)
        return path
    if platform_info.current() == "wsl" and (windows := windows_path_of_wsl(str(path))):
        return PureWindowsPath(windows)
    return path


def _mkdir_candidates(path: Path) -> Iterable[Path]:
    yield path
    if ".." in path.parts:
        # mkdir(parents=True) can create an intermediate folder even before a '..'.
        for part in (path, *path.parents):
            if part.name == ".." and not part.parent.is_dir():
                yield part.parent


def require_outside_fm(fm_user_dir: Path | None, *paths: Path) -> None:
    """Keep ordinary outputs outside FM's user tree, including links and missing targets."""
    if fm_user_dir is None:
        return
    try:
        roots = {
            _comparison_path(Path(os.path.abspath(fm_user_dir))),
            _comparison_path(fm_user_dir.resolve()),
        }
        for path in paths:
            for candidate in _mkdir_candidates(path):
                named = _comparison_path(Path(os.path.abspath(candidate)))
                resolved = _comparison_path(candidate.resolve())
                if any(p.is_relative_to(root) for root in roots for p in (named, resolved)):
                    raise UnsafeOutputPath(
                        f"{path} must be outside FM27's user folder ({fm_user_dir})"
                    )
    except (OSError, RuntimeError) as exc:  # resolve can fail on a link loop
        raise UnsafeOutputPath(f"cannot check output against FM27's user folder: {exc}") from exc


@dataclass(frozen=True, slots=True)
class WindowsInfo:
    """What Windows says about the user's folders. Paths are as Windows writes them."""

    documents: str | None = None
    """The Known Folder "Documents" (SHGetKnownFolderPath), wherever it was moved."""
    env: Mapping[str, str] = field(default_factory=dict)
    """USERPROFILE, LOCALAPPDATA, OneDrive, OneDriveConsumer, OneDriveCommercial,
    ProgramFiles, ProgramFiles(x86) and ProgramData, as far as they are set."""
    steam_path: str | None = None
    """Steam's folder from the registry (HKCU\\Software\\Valve\\Steam, SteamPath)."""
    drives: tuple[str, ...] = ()
    """Drive roots such as `C:\\`, for the Xbox app's library folders."""
    packages: tuple[tuple[str, str], ...] = ()
    """Installed app packages that may be FM27, as (package full name, PackageRootFolder),
    from the AppModel registry (`XBOX_PACKAGES_KEY`); the Xbox app installs Game Pass games
    as such packages."""


def _env(info: WindowsInfo, name: str) -> str | None:
    for key, value in info.env.items():
        if key.lower() == name.lower() and value.strip():
            return value.strip()
    return None


XBOX_PACKAGES_KEY = (
    r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion"
    r"\AppModel\Repository\Packages"
)
"""Under HKEY_CURRENT_USER: one key per installed app package (its full name), whose
`PackageRootFolder` is where the package is. For a PC Game Pass game that is the game's
`Content` folder, wherever the user put the Xbox app's library."""

POWERSHELL_QUERY = (
    "$ErrorActionPreference='SilentlyContinue';"
    "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
    "'documents='+[Environment]::GetFolderPath('MyDocuments');"
    "foreach($n in 'USERPROFILE','LOCALAPPDATA','OneDrive','OneDriveConsumer','OneDriveCommercial',"
    "'ProgramFiles','ProgramFiles(x86)','ProgramData'){"
    "'env:'+$n+'='+[Environment]::GetEnvironmentVariable($n)};"
    "'steam='+(Get-ItemProperty 'HKCU:\\Software\\Valve\\Steam').SteamPath;"
    "foreach($k in Get-ChildItem 'HKCU:\\" + XBOX_PACKAGES_KEY + "'){"
    "$r=$k.GetValue('PackageRootFolder');"
    "if($r -and ($k.PSChildName+'|'+$r) -match 'football[._ ]*manager|fm[._ ]*(20)?27'){"
    "'package='+$k.PSChildName+'|'+$r}}"
)
"""Asked of Windows's PowerShell from WSL: one `key=value` line each, in UTF-8 whatever the
console's code page, so a user name in Korean arrives intact."""


def parse_powershell_info(text: str, drives: Sequence[str] = ()) -> WindowsInfo:
    """`POWERSHELL_QUERY`'s output as a WindowsInfo; empty values are left out."""
    documents = steam = None
    env: dict[str, str] = {}
    packages: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        key, sep, value = line.partition("=")
        if not sep or not value.strip():
            continue
        value = value.strip()
        if key == "documents":
            documents = value
        elif key == "steam":
            steam = value
        elif key.startswith("env:"):
            env[key.removeprefix("env:")] = value
        elif key == "package":
            name, bar, root = value.partition("|")
            if bar and name.strip() and root.strip():
                packages.append((name.strip(), root.strip()))
    return WindowsInfo(documents, env, steam, tuple(drives), tuple(packages))


class Disk(Protocol):
    """The questions the search asks of the disk; `RealDisk` answers them for this PC."""

    def is_dir(self, path: PurePath) -> bool: ...

    def read_text(self, path: PurePath) -> str | None:
        """The file's text, or None if it cannot be read."""
        ...

    def read_bytes(self, path: PurePath, limit: int) -> bytes | None:
        """At most `limit` bytes of the file, or None if it cannot be read."""
        ...

    def list_dir(self, path: PurePath) -> list[str]:
        """The names in a folder, or [] if it cannot be listed."""
        ...

    def newest_save(self, games: PurePath) -> float | None:
        """The modification time of the newest save in a games folder; None if none."""
        ...


class RealDisk:
    def is_dir(self, path: PurePath) -> bool:
        try:
            return Path(path).is_dir()
        except OSError:
            return False

    def read_text(self, path: PurePath) -> str | None:
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def read_bytes(self, path: PurePath, limit: int) -> bytes | None:
        try:
            with Path(path).open("rb") as stream:
                return stream.read(limit)
        except OSError:
            return None

    def list_dir(self, path: PurePath) -> list[str]:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []

    def newest_save(self, games: PurePath) -> float | None:
        newest = None
        try:
            with os.scandir(games) as entries:
                for e in entries:
                    name = e.name.lower()
                    if not name.endswith(".fm") or name.startswith(_SAVE_BACKUP_PREFIX):
                        continue
                    try:
                        if e.is_file():
                            mtime = e.stat().st_mtime
                            newest = mtime if newest is None else max(newest, mtime)
                    except OSError:
                        continue
        except OSError:
            return None
        return newest


def _native(kind: Kind, windows_path: str | None) -> PurePath | None:
    """A path Windows gave, as this system reaches it (None if it cannot)."""
    if not windows_path:
        return None
    if kind == "windows":
        return PureWindowsPath(windows_path)
    if kind == "wsl":
        converted = wsl_path(windows_path)
        return PurePosixPath(converted) if converted else None
    return None


def _unique(paths: Iterable[PurePath | None]) -> list[PurePath]:
    """Without repeats, ignoring case (Windows's drives ignore it, from WSL too)."""
    seen: set[str] = set()
    out: list[PurePath] = []
    for p in paths:
        if p is None:
            continue
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def documents_folders(info: WindowsInfo) -> list[str]:
    """The folders that may be the user's Documents, best first, as Windows writes them."""
    found = [info.documents]
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial", "USERPROFILE"):
        root = _env(info, name)
        if root:
            found.append(str(PureWindowsPath(root, "Documents")))
    seen: set[str] = set()
    out = []
    for f in found:
        if f and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out


def user_dir_candidates(kind: Kind, info: WindowsInfo) -> list[PurePath]:
    """FM27's user folder in each Documents folder Windows names, best first."""
    if kind == "linux":
        return []
    return _unique(
        (d.joinpath(*FM_SUBPATH) if d else None)
        for d in (_native(kind, f) for f in documents_folders(info))
    )


def wsl_scan_candidates(disk: Disk, mount_root: str = WSL_MOUNT_ROOT) -> list[PurePath]:
    """From WSL, when Windows could not be asked or named no folder with FM27's: every
    Windows user's Documents under C:, at home and in OneDrive (`OneDrive`, `OneDrive - <org>`).
    """
    users = PurePosixPath(mount_root, "c", "Users")
    out: list[PurePath] = []
    for name in disk.list_dir(users):
        if name.lower() in _WINDOWS_ACCOUNTS:
            continue
        home = users / name
        if not disk.is_dir(home):
            continue
        docs = [home / "Documents"]
        docs += [
            home / d / "Documents"
            for d in disk.list_dir(home)
            if d == "OneDrive" or d.startswith("OneDrive - ")
        ]
        out += [d.joinpath(*FM_SUBPATH) for d in docs]
    return _unique(out)


def choose_user_dir(candidates: Sequence[PurePath], disk: Disk) -> PurePath | None:
    """The first candidate with a games folder; if several hold saves, the one with the
    newest save (the first of them if two are as new)."""
    with_games: list[tuple[PurePath, float | None]] = []
    for c in candidates:
        if disk.is_dir(c / "games"):
            with_games.append((c, disk.newest_save(c / "games")))
    with_saves = [(c, t) for c, t in with_games if t is not None]
    if with_saves:
        best = max(t for _, t in with_saves)
        return next(c for c, t in with_saves if t == best)
    return with_games[0][0] if with_games else None


def find_user_dir(kind: Kind, info: WindowsInfo, disk: Disk) -> PurePath | None:
    """FM27's user folder on this PC, or None if it is in none of the usual places."""
    found = choose_user_dir(user_dir_candidates(kind, info), disk)
    if found is None and kind == "wsl":
        found = choose_user_dir(wsl_scan_candidates(disk), disk)
    return found


def local_app_data_folders(info: WindowsInfo) -> list[str]:
    """The folders that may be the user's Local AppData, best first, as Windows writes them."""
    found = [_env(info, "LOCALAPPDATA")]
    home = _env(info, "USERPROFILE")
    if home:
        found.append(str(PureWindowsPath(home, "AppData", "Local")))
    seen: set[str] = set()
    out = []
    for f in found:
        if f and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out


def cloud_dir_candidates(kind: Kind, info: WindowsInfo) -> list[PurePath]:
    """FM27's folder in each Local AppData folder Windows names, best first."""
    if kind == "linux":
        return []
    return _unique(
        (d.joinpath(*FM_SUBPATH) if d else None)
        for d in (_native(kind, f) for f in local_app_data_folders(info))
    )


def wsl_scan_cloud_candidates(disk: Disk, mount_root: str = WSL_MOUNT_ROOT) -> list[PurePath]:
    """From WSL, when Windows named no Local AppData with FM27's folder: every Windows user's."""
    users = PurePosixPath(mount_root, "c", "Users")
    return _unique(
        users / name / "AppData" / "Local" / PurePosixPath(*FM_SUBPATH)
        for name in disk.list_dir(users)
        if name.lower() not in _WINDOWS_ACCOUNTS
    )


def choose_cloud_dir(candidates: Sequence[PurePath], disk: Disk) -> PurePath | None:
    """The candidate with the newest cloud save (the first of them if two are as new); else
    the first that exists; else the first whose Local AppData exists, where the Xbox app's
    containers may still be (`xbox_save_names`); else None."""
    newest: tuple[PurePath, float] | None = None
    for c in candidates:
        for name in CLOUD_SAVE_FOLDERS:
            t = disk.newest_save(c / name / "games")
            if t is not None and (newest is None or t > newest[1]):
                newest = (c, t)
    if newest is not None:
        return newest[0]
    existing = next((c for c in candidates if disk.is_dir(c)), None)
    if existing is not None:
        return existing
    return next((c for c in candidates if disk.is_dir(c.parent.parent)), None)


def find_cloud_dir(kind: Kind, info: WindowsInfo, disk: Disk) -> PurePath | None:
    """FM27's folder in Local AppData, or None if no Local AppData was found."""
    found = choose_cloud_dir(cloud_dir_candidates(kind, info), disk)
    if kind == "wsl" and (found is None or not disk.is_dir(found)):
        scanned = choose_cloud_dir(wsl_scan_cloud_candidates(disk), disk)
        if scanned is not None and (found is None or disk.is_dir(scanned)):
            found = scanned
    return found


def _utf16_save_names(data: bytes) -> list[str]:
    """Save names (`*.fm`) written as UTF-16 anywhere in `data`, as the Xbox app writes the
    names of a game's containers in its `containers.index`."""
    names: list[str] = []
    for start in (0, 1):
        chunk = data[start:]
        text = chunk[: len(chunk) - len(chunk) % 2].decode("utf-16-le", errors="replace")
        names += [m.strip() for m in _UTF16_SAVE_NAME.findall(text)]
    return [n for n in names if n and not n.lower().startswith(_SAVE_BACKUP_PREFIX)]


def package_family_name(package_full_name: str) -> str | None:
    """The AppModel package's Local AppData folder name, without version or architecture."""
    match = _PACKAGE_FULL_NAME.fullmatch(package_full_name)
    if match is None:
        return None
    name, publisher = match.groups()
    return f"{name}_{publisher}"


@dataclass(frozen=True, slots=True)
class XboxCloudStatus:
    package_found: bool
    has_containers: bool
    save_names: tuple[str, ...]


def _xbox_install_matches(install: Path, kind: Kind, info: WindowsInfo, disk: RealDisk) -> bool:
    """Recognize a configured Xbox install by its library or WindowsApps location."""
    game = install.parent if install.name.casefold() == "content" else install
    library = game.parent
    if _XBOX_PACKAGE.fullmatch(game.name):
        if library.name.casefold() == "xboxgames":
            return True
        if any(
            _comparison_path(library) == _comparison_path(folder)
            for folder in xbox_library_folders(kind, info, disk)
        ):
            return True
    return (
        library.name.casefold() == "windowsapps"
        and package_family_name(game.name) is not None
        and is_fm27_package(game.name, "")
    )


def _inspect_wgs(wgs: Path, disk: RealDisk) -> tuple[bool, set[str]]:
    """Inspect container metadata and directory entries, without opening save blobs."""
    active = False
    names: set[str] = set()
    for user in disk.list_dir(wgs):
        if user.casefold() == "t":
            continue
        folder = wgs / user
        for entry in disk.list_dir(folder):
            if entry.casefold() == "t":
                continue
            path = folder / entry
            try:
                if path.is_dir():
                    active |= any(child.casefold() != "t" for child in disk.list_dir(path))
                elif path.is_file():
                    active |= path.stat().st_size > 0
                    if entry.casefold() == _XBOX_INDEX:
                        data = disk.read_bytes(path, _XBOX_INDEX_LIMIT)
                        if data:
                            names.update(_utf16_save_names(data))
                            active = True
            except OSError:
                continue
    return active, names


def inspect_xbox_cloud(
    cloud_dir: Path | None,
    *,
    packages: Sequence[tuple[str, str]] | None = None,
    fm_install_dir: Path | None = None,
) -> XboxCloudStatus:
    """Report FM27's Xbox package and WGS metadata through read-only inspection.

    Explicit packages supply AppModel registrations for synthetic or offline inspection.
    Otherwise reuse the Windows information cached by folder discovery.
    """
    kind = platform_info.current()
    disk = RealDisk()
    if packages is None:
        with _cache_lock:
            if kind not in _info_cache:
                _info_cache[kind] = system_info(kind, disk)
            info = _info_cache[kind]
    else:
        info = WindowsInfo(packages=tuple(packages))
    registered = [(name, root) for name, root in info.packages if is_fm27_package(name, root)]
    families = {
        family.casefold()
        for name, _ in registered
        if (family := package_family_name(name)) is not None
    }
    package_found = bool(registered) or (
        fm_install_dir is not None and _xbox_install_matches(fm_install_dir, kind, info, disk)
    )
    active = False
    names: set[str] = set()
    if (
        cloud_dir is not None
        and len(cloud_dir.parts) >= 3
        and cloud_dir.parent.name.casefold() == FM_SUBPATH[0].casefold()
    ):
        package_dir = cloud_dir.parent.parent / "Packages"
        for package in disk.list_dir(package_dir):
            identity, separator, publisher = package.rpartition("_")
            if package.casefold() not in families and not (
                separator
                and publisher
                and not _NOT_THE_GAME.fullmatch(publisher)
                and _XBOX_PACKAGE.fullmatch(identity)
            ):
                continue
            location = package_dir / package
            if not disk.is_dir(location):
                continue
            package_found = True
            found, save_names = _inspect_wgs(location / "SystemAppData" / "wgs", disk)
            active |= found
            names.update(save_names)
    return XboxCloudStatus(
        package_found, active, tuple(sorted(names, key=lambda n: (n.casefold(), n)))
    )


def xbox_save_names(cloud_dir: Path) -> list[str]:
    """The names of FM27's Xbox saves, sorted; [] when none can be named."""
    return list(inspect_xbox_cloud(cloud_dir).save_names)


_VDF_PATH = re.compile(r'"path"\s+"((?:[^"\\]|\\.)*)"', re.IGNORECASE)
_ACF_INSTALLDIR = re.compile(r'"installdir"\s+"((?:[^"\\]|\\.)*)"', re.IGNORECASE)


def _vdf_unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def steam_library_paths(vdf_text: str) -> list[str]:
    """Every library folder that Steam's `steamapps/libraryfolders.vdf` lists, in order."""
    return [_vdf_unescape(m) for m in _VDF_PATH.findall(vdf_text)]


def steam_install_dir_name(acf_text: str) -> str | None:
    """The `installdir` of a Steam app manifest (`appmanifest_<id>.acf`)."""
    m = _ACF_INSTALLDIR.search(acf_text)
    return _vdf_unescape(m.group(1)) if m else None


def is_fm27_title(name: str) -> bool:
    """Whether a store's title names FM27 itself, not its editor or another edition."""
    return bool(_FM27_TITLE.search(name)) and not _NOT_THE_GAME.search(name)


def steam_roots(info: WindowsInfo) -> list[str]:
    """Where Steam itself may be, as Windows writes it: the registry's answer first."""
    roots = [info.steam_path]
    for name in ("ProgramFiles(x86)", "ProgramFiles"):
        base = _env(info, name)
        if base:
            roots.append(str(PureWindowsPath(base, "Steam")))
    roots += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    roots = [r.replace("/", "\\") for r in roots if r]
    # The registry keeps Steam's folder in lower case ("c:/program files (x86)/steam"): the
    # same folder from the environment, if there is one, is spelled as Explorer shows it.
    spelled: dict[str, str] = {}
    for r in [*roots[1:], *roots[:1]]:
        spelled.setdefault(r.lower(), r)
    return [spelled[r.lower()] for r in roots]


def steam_candidates(kind: Kind, info: WindowsInfo, disk: Disk) -> list[PurePath]:
    """FM27 in each Steam library: the one whose manifest names the app first, then the
    default folder name in each library."""
    libraries: list[PurePath] = []
    for root in _unique(_native(kind, r) for r in steam_roots(info)):
        libraries.append(root)
        vdf = disk.read_text(root / "steamapps" / "libraryfolders.vdf")
        if vdf:
            libraries += [p for p in (_native(kind, lib) for lib in steam_library_paths(vdf)) if p]
    libraries = _unique(libraries)
    listed: list[PurePath] = []
    guessed: list[PurePath] = []
    for lib in libraries:
        apps = lib / "steamapps"
        acf = disk.read_text(apps / f"appmanifest_{STEAM_APP_ID}.acf")
        name = steam_install_dir_name(acf) if acf else None
        if name:
            listed.append(apps / "common" / name)
        guessed.append(apps / "common" / INSTALL_NAME)
    return _unique([*listed, *guessed])


def epic_candidates(kind: Kind, info: WindowsInfo, disk: Disk) -> list[PurePath]:
    """FM27's folder from the Epic Games Launcher's install manifests (`*.item`, JSON with
    DisplayName and InstallLocation). Not seen with FM27 yet.
    See the FM27 folder discovery notes in
    docs/research/windows-and-runtime.md#native-windows-runtime-phase-8-2026-11-13--2026-11-14.
    """
    program_data = _native(kind, _env(info, "ProgramData") or r"C:\ProgramData")
    if program_data is None:
        return []
    folder = program_data / "Epic" / "EpicGamesLauncher" / "Data" / "Manifests"
    out: list[PurePath | None] = []
    for name in disk.list_dir(folder):
        if not name.lower().endswith(".item"):
            continue
        text = disk.read_text(folder / name)
        try:
            item = json.loads(text) if text else None
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        title = item.get("DisplayName")
        location = item.get("InstallLocation")
        if isinstance(title, str) and isinstance(location, str) and is_fm27_title(title):
            out.append(_native(kind, location))
    return _unique(out)


GAMING_ROOT = ".GamingRoot"
"""The Xbox app's file at a drive's root that names its library folder on that drive."""
_GAMING_ROOT_MAGIC = b"RGBX"
_GAMING_ROOT_LIMIT = 64 * 1024
_NOT_IN_A_FOLDER_NAME = re.compile(r'[\x00-\x1f<>:"|?*\ufffd]')
_CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z0-9])")


def parse_gaming_root(data: bytes | None) -> list[str]:
    """The library folders a drive's `.GamingRoot` names, relative to that drive, as Windows
    writes them (`XboxGames`, `게임`); [] when the file is missing or is not one.

    The file is `RGBX`, a 32-bit number, then each folder in UTF-16LE ending with a NUL. A
    folder may come with leading or trailing backslashes, or with its drive."""
    if not data or len(data) < 8 or data[:4] != _GAMING_ROOT_MAGIC:
        return []
    body = data[8:]
    text = body[: len(body) - len(body) % 2].decode("utf-16-le", errors="replace")
    out: list[str] = []
    for raw in text.split("\x00"):
        folder = raw.strip().replace("/", "\\")
        drive = _DRIVE_PATH.match(folder)
        if drive:
            folder = drive.group(2) or ""
        folder = folder.strip("\\ ")
        if not folder or _NOT_IN_A_FOLDER_NAME.search(folder):
            continue
        parts = PureWindowsPath(folder).parts
        if any(p in (".", "..") for p in parts):
            continue
        folder = "\\".join(parts)
        if folder.lower() not in (f.lower() for f in out):
            out.append(folder)
    return out


def is_fm27_package(name: str, root: str) -> bool:
    """Whether an app package (full name, PackageRootFolder) is FM27: by its folder's title
    (`…\\Football Manager 27\\Content`, as seen on a Game Pass install) or by its name
    (`SportsInteractive.FootballManager27_…`, as the earlier editions' are named)."""
    identity = name.split("_", 1)[0]
    if _NOT_THE_GAME.search(_CAMEL_CASE.sub(" ", identity).replace(".", " ")):
        return False
    folder = PureWindowsPath(root)
    if folder.name.casefold() == "content":
        folder = folder.parent
    # Keep registered title and dotted publisher matches from install discovery.
    return bool(
        _XBOX_PACKAGE.fullmatch(identity)
        or any(is_fm27_title(_CAMEL_CASE.sub(" ", piece)) for piece in identity.split("."))
        or any(is_fm27_title(part) for part in folder.parts)
        or _XBOX_PACKAGE.fullmatch(folder.name)
    )


def xbox_package_candidates(kind: Kind, info: WindowsInfo) -> list[PurePath]:
    """FM27's folder from the package Windows registered for it (`WindowsInfo.packages`):
    its `PackageRootFolder`, which is the game's `Content`, or the `Content` inside it."""
    out: list[PurePath | None] = []
    for name, root in info.packages:
        if not is_fm27_package(name, root):
            continue
        folder = _native(kind, root)
        if folder is None:
            continue
        out += [folder] if folder.name.lower() == "content" else [folder / "Content", folder]
    return _unique(out)


def xbox_library_folders(kind: Kind, info: WindowsInfo, disk: Disk) -> list[PurePath]:
    """The Xbox app's library folders: on each drive the one its `.GamingRoot` names, then
    each drive's `XboxGames` (the app's default, kept when `.GamingRoot` is gone)."""
    roots = [r for r in (_native(kind, d) for d in info.drives) if r is not None]
    named = [
        root.joinpath(*PureWindowsPath(folder).parts)
        for root in roots
        for folder in parse_gaming_root(disk.read_bytes(root / GAMING_ROOT, _GAMING_ROOT_LIMIT))
    ]
    return _unique([*named, *(root / "XboxGames" for root in roots)])


def xbox_candidates(kind: Kind, info: WindowsInfo, disk: Disk) -> list[PurePath]:
    """FM27's folder as the Xbox app installs PC Game Pass games: the registered package's
    folder first, then `<library>\\<title>` in each library folder, with the game in
    `Content` (as seen with FM27: `F:\\게임\\Football Manager 27\\Content`) or, as reported for
    FM26, directly in it."""
    out: list[PurePath | None] = list(xbox_package_candidates(kind, info))
    for library in xbox_library_folders(kind, info, disk):
        for name in disk.list_dir(library):
            if is_fm27_title(name):
                out += [library / name / "Content", library / name]
    return _unique(out)


def install_dir_candidates(kind: Kind, info: WindowsInfo, disk: Disk) -> list[PurePath]:
    """Every place FM27 may be installed, Steam's first."""
    if kind == "linux":
        return []
    return _unique(
        [
            *steam_candidates(kind, info, disk),
            *epic_candidates(kind, info, disk),
            *xbox_candidates(kind, info, disk),
        ]
    )


def find_install_dir(kind: Kind, info: WindowsInfo, disk: Disk) -> PurePath | None:
    """The first candidate that holds an FM27 install, or None."""
    for c in install_dir_candidates(kind, info, disk):
        if disk.is_dir(c / INSTALL_MARKER):
            return c
    return None


DOCUMENTS_FOLDER_ID = "FDD39AD0-238F-46AF-ADB4-6C85480369C7"
"""FOLDERID_Documents."""


def _known_documents() -> str | None:
    """Windows's Known Folder "Documents" (SHGetKnownFolderPath), on Windows only."""
    return known_folder(DOCUMENTS_FOLDER_ID)


def known_folder(folder_id_text: str) -> str | None:
    """A Windows Known Folder by its FOLDERID (SHGetKnownFolderPath), wherever it was moved
    (OneDrive included); on Windows only."""
    import ctypes
    import uuid
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    folder_id = GUID.from_buffer_copy(uuid.UUID(folder_id_text).bytes_le)
    shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
    ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
    shell32.SHGetKnownFolderPath.argtypes = [
        ctypes.POINTER(GUID),
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_wchar_p),
    ]
    shell32.SHGetKnownFolderPath.restype = ctypes.HRESULT
    path = ctypes.c_wchar_p()
    try:
        shell32.SHGetKnownFolderPath(ctypes.byref(folder_id), 0, None, ctypes.byref(path))
    except OSError:  # a failing HRESULT
        return None
    try:
        return path.value
    finally:
        ole32.CoTaskMemFree(path)


def _steam_path_from_registry() -> str | None:
    import winreg  # type: ignore[import-not-found,unused-ignore]

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:  # type: ignore[attr-defined,unused-ignore]
            value, _ = winreg.QueryValueEx(key, "SteamPath")  # type: ignore[attr-defined,unused-ignore]
    except OSError:
        return None
    return value if isinstance(value, str) and value else None


def _packages_from_registry() -> tuple[tuple[str, str], ...]:
    """The installed app packages that are FM27, as (full name, PackageRootFolder)."""
    import winreg  # type: ignore[import-not-found,unused-ignore]

    found: list[tuple[str, str]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, XBOX_PACKAGES_KEY) as key:  # type: ignore[attr-defined,unused-ignore]
            count = winreg.QueryInfoKey(key)[0]  # type: ignore[attr-defined,unused-ignore]
            for i in range(count):
                try:
                    name = winreg.EnumKey(key, i)  # type: ignore[attr-defined,unused-ignore]
                    with winreg.OpenKey(key, name) as package:  # type: ignore[attr-defined,unused-ignore]
                        root, _ = winreg.QueryValueEx(package, "PackageRootFolder")  # type: ignore[attr-defined,unused-ignore]
                except OSError:
                    continue
                if isinstance(root, str) and root and is_fm27_package(name, root):
                    found.append((name, root))
    except OSError:
        return ()
    return tuple(found)


def _info_from_windows() -> WindowsInfo:
    names = (
        "USERPROFILE",
        "LOCALAPPDATA",
        "OneDrive",
        "OneDriveConsumer",
        "OneDriveCommercial",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
    )
    env = {n: os.environ[n] for n in names if os.environ.get(n)}
    try:
        documents = _known_documents()
    except (OSError, AttributeError):
        documents = None
    drives = tuple(getattr(os, "listdrives", list)())
    return WindowsInfo(
        documents, env, _steam_path_from_registry(), drives, _packages_from_registry()
    )


def _info_from_wsl(disk: Disk) -> WindowsInfo:
    from kitshot.platform.procs import run_quiet, windows_tool

    drives = tuple(
        f"{d.upper()}:\\"
        for d in disk.list_dir(PurePosixPath(WSL_MOUNT_ROOT))
        if len(d) == 1 and d.isalpha()
    )
    tool = windows_tool(r"WindowsPowerShell\v1.0\powershell.exe", "wsl", os.environ)
    if tool is None:
        return WindowsInfo(drives=drives)
    cwd = PurePosixPath(WSL_MOUNT_ROOT, "c")  # a Windows folder: no "UNC paths" warning
    try:
        out = run_quiet(
            [tool, "-NoProfile", "-NonInteractive", "-Command", POWERSHELL_QUERY],
            timeout=20,
            capture_output=True,
            check=False,
            cwd=str(cwd) if disk.is_dir(cwd) else None,
        )
    except (OSError, ValueError):
        return WindowsInfo(drives=drives)
    if out.returncode != 0:
        return WindowsInfo(drives=drives)
    return parse_powershell_info(out.stdout.decode("utf-8", errors="replace"), drives)


def system_info(kind: Kind, disk: Disk) -> WindowsInfo:
    """What Windows says about this PC's folders; nothing on plain Linux."""
    if kind == "windows":
        return _info_from_windows()
    if kind == "wsl":
        return _info_from_wsl(disk)
    return WindowsInfo()


RETRY_SECONDS = 60.0
"""A folder that was not found is looked for again after this long (FM27 may have been
installed meanwhile); one that was found is kept for the process's life."""

_cache_lock = threading.Lock()
_cache: dict[str, tuple[Path | None, float]] = {}
_info_cache: dict[str, WindowsInfo] = {}


def _detect(
    key: str,
    find: Callable[[Kind, WindowsInfo, Disk], PurePath | None],
    clock: Callable[[], float],
) -> Path | None:
    with _cache_lock:
        hit = _cache.get(key)
        now = clock()
        if hit is not None and (hit[0] is not None or now - hit[1] < RETRY_SECONDS):
            return hit[0]
        kind = platform_info.current()
        disk = RealDisk()
        if kind not in _info_cache:
            _info_cache[kind] = system_info(kind, disk)
        found = find(kind, _info_cache[kind], disk)
        path = Path(str(found)) if found is not None else None
        _cache[key] = (path, now)
        return path


def detect_user_dir(clock: Callable[[], float] = time.monotonic) -> Path | None:
    """This PC's FM27 user folder, or None. Windows is asked once per process; the disk is
    looked at again only while the folder is missing (`RETRY_SECONDS`)."""
    return _detect("user", find_user_dir, clock)


def detect_cloud_dir(clock: Callable[[], float] = time.monotonic) -> Path | None:
    """This PC's FM27 folder in Local AppData (cloud saves), or None; cached as
    `detect_user_dir`."""
    return _detect("cloud", find_cloud_dir, clock)


def detect_install_dir(clock: Callable[[], float] = time.monotonic) -> Path | None:
    """This PC's FM27 install folder, or None; cached as `detect_user_dir`."""
    return _detect("install", find_install_dir, clock)


def forget() -> None:
    """Look again at the next detection (after the user set a folder, and in tests)."""
    with _cache_lock:
        _cache.clear()
        _info_cache.clear()
