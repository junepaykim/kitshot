"""Validate FM27's user folder, save its local override and offer a native folder dialog.

Accept an existing folder with `games/`, or `Football Manager 27` inside `Sports
Interactive`. Correct saves, games/graphics subfolders and recognized parent folders to
that folder. Validation uses an injectable Disk; refusals explain what is missing.
FM27's cloud saves folder in Local AppData is refused: it is found and read by itself
(FEAT-023), and the pictures belong in the Documents folder.

Write only `[paths] fm_user_dir` atomically, preserving the local file's other text.
The browser's Browse action runs Tk in a child so it never uses server threads; it is
unavailable on WSL, without a display or without Tk. The desktop window has its own dialog.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Protocol

from kitshot.core.settings_values import CLOUD_SAVE_FOLDERS
from kitshot.platform import fm_paths, platform_info, procs
from kitshot.platform.platform_info import Kind

FM_FOLDER = fm_paths.FM_SUBPATH[1]
"""`Football Manager 27`."""
SI_FOLDER = fm_paths.FM_SUBPATH[0]
"""`Sports Interactive`."""
SAVE_SUFFIX = ".fm"
INSIDE_FM = ("games", "graphics")
"""FM27's own sub-folders: picking one means the folder above."""
WHERE_IT_USUALLY_IS = {
    "windows": r"Documents\Sports Interactive\Football Manager 27",
    "wsl": r"Documents\Sports Interactive\Football Manager 27",
    "linux": "Documents/Sports Interactive/Football Manager 27",
}
DIALOG_SECONDS = 600.0
"""How long the folder dialog may stay open before it is closed unanswered."""


class Disk(Protocol):
    def is_dir(self, path: PurePath) -> bool: ...

    def is_file(self, path: PurePath) -> bool: ...


class FolderDisk(Disk, Protocol):
    """What the model folder's check also asks (FEAT-015)."""

    def can_write(self, path: PurePath) -> bool: ...

    def names(self, path: PurePath) -> list[str]: ...


class RealDisk:
    def is_dir(self, path: PurePath) -> bool:
        try:
            return Path(path).is_dir()
        except OSError:
            return False

    def is_file(self, path: PurePath) -> bool:
        try:
            return Path(path).is_file()
        except OSError:
            return False

    def can_write(self, path: PurePath) -> bool:
        """Whether a file can be made in the folder: tried, as Windows's read-only flag on a
        folder says nothing about it."""
        try:
            with tempfile.TemporaryFile(dir=Path(path), prefix=".kitshot-check-"):
                return True
        except OSError:
            return False

    def names(self, path: PurePath) -> list[str]:
        try:
            return os.listdir(Path(path))
        except OSError:
            return []


@dataclass(frozen=True, slots=True)
class FolderCheck:
    """The answer to "is this FM27's folder?"."""

    folder: PurePath | None
    """FM27's folder, corrected from what was given; None if refused."""
    message: str
    """Why it was refused, or what was corrected; empty when taken as given."""

    @property
    def ok(self) -> bool:
        return self.folder is not None


def _refused(message: str) -> FolderCheck:
    return FolderCheck(None, message)


def _path_class(kind: Kind) -> type[PurePath]:
    return PureWindowsPath if kind == "windows" else PurePosixPath


def _clean(text: str) -> str:
    """The path as typed or pasted: spaces and quotes around it gone (Windows's "Copy as path"
    adds double quotes)."""
    text = text.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def _named(path: PurePath, name: str) -> bool:
    return path.name.casefold() == name.casefold()


def _is_cloud_folder(path: PurePath, disk: Disk) -> bool:
    """FM27's folder in Local AppData, or its `cloud`/`epic_cloud` folder (FEAT-023): the
    first holds a cloud folder and no `games/`."""
    if any(_named(path, name) for name in CLOUD_SAVE_FOLDERS) and _named(path.parent, FM_FOLDER):
        return True
    return (
        _named(path, FM_FOLDER)
        and not disk.is_dir(path / "games")
        and any(disk.is_dir(path / name) for name in CLOUD_SAVE_FOLDERS)
    )


def _in_cloud_folder(path: PurePath, disk: Disk) -> bool:
    return any(_is_cloud_folder(p, disk) for p in (path, *list(path.parents)[:3]))


def _cloud_refusal(path: PurePath, kind: Kind) -> FolderCheck:
    return _refused(
        f"{path} is in FM27's cloud saves folder, which Kitshot finds and reads by itself."
        f" Pick FM27's folder that holds its graphics folder, usually {WHERE_IT_USUALLY_IS[kind]}."
    )


def _is_fm_folder(path: PurePath, disk: Disk) -> bool:
    if _is_cloud_folder(path, disk):
        return False
    return disk.is_dir(path / "games") or (
        _named(path, FM_FOLDER) and _named(path.parent, SI_FOLDER) and disk.is_dir(path)
    )


def check_folder(text: str, kind: Kind, disk: Disk) -> FolderCheck:
    """Whether `text` names FM27's user folder on this system, corrected where it is plainly
    meant (see the module's docstring). Pure: the disk is asked through `disk`."""
    given = _clean(text)
    if not given:
        return _refused(
            "Enter FM27's folder: the one that holds its games and graphics folders, usually"
            f" {WHERE_IT_USUALLY_IS[kind]}."
        )
    try:
        native = fm_paths.native_path(given, kind)
    except fm_paths.PathStyleError as exc:
        return _refused(str(exc)[0].upper() + str(exc)[1:] + ".")
    path = _path_class(kind)(native)
    if not path.is_absolute():
        start = "a drive, as C:\\" if kind != "linux" else "/"
        return _refused(f"{given} is not a full path: it starts with {start}…")
    if _in_cloud_folder(path, disk):
        return _cloud_refusal(path, kind)
    if disk.is_file(path):
        if path.suffix.lower() != SAVE_SUFFIX:
            return _refused(
                f"{path} is a file, not a folder. Pick FM27's folder, or one of its saves."
            )
        games = next((p for p in path.parents if _named(p, "games")), None)
        if games is None:
            return _refused(f"{path} is a save, but not in FM27's games folder.")
        found = games.parent
        if not _is_fm_folder(found, disk):
            return _refused(f"{path} is a save, but {found} is not FM27's folder.")
        return FolderCheck(found, f"That is a save; FM27's folder is {found}.")
    if not disk.is_dir(path):
        return _refused(f"{path} does not exist on this PC, or is not a folder.")
    if _is_fm_folder(path, disk):
        return FolderCheck(path, "")
    for inside in INSIDE_FM:
        if _named(path, inside) and _is_fm_folder(path.parent, disk):
            return FolderCheck(
                path.parent, f"That is FM27's {inside} folder; FM27's folder is {path.parent}."
            )
    for below in (path / FM_FOLDER, path / SI_FOLDER / FM_FOLDER):
        if _is_fm_folder(below, disk):
            return FolderCheck(below, f"FM27's folder is inside that one: {below}.")
    return _refused(
        f"{path} has no games folder, and it is not the folder named {FM_FOLDER} inside"
        f" {SI_FOLDER}. FM27's folder holds its games and graphics folders; usually it is"
        f" {WHERE_IT_USUALLY_IS[kind]}."
    )


HUB_FOLDER = "hub"
"""Hugging Face's Hub folder inside HF_HOME; picking it means the folder above."""
REPO_PREFIX = "models--"


@dataclass(frozen=True, slots=True)
class ModelFolderCheck:
    """The answer to "can the model files go in this folder?" (FEAT-015)."""

    folder: PurePath | None
    """The folder to use as HF_HOME, corrected from what was given; None if refused."""
    problem: str
    """Why it was refused, as a code the page words (`msg.model_folder.<problem>`); or "hub"
    when a Hub folder was corrected to the folder above; empty when taken as given."""
    values: Mapping[str, str]
    """The folder (and the given text) for the message."""

    @property
    def ok(self) -> bool:
        return self.folder is not None


def _model_refused(problem: str, **values: str) -> ModelFolderCheck:
    return ModelFolderCheck(None, problem, values)


def inside_fm(path: PurePath, fm_user_dir: PurePath | None, kind: Kind) -> bool:
    """Whether `path` is FM27's user folder or inside it: by name, and on this system also with
    links and missing folders resolved (fm_paths.require_outside_fm)."""
    if fm_user_dir is None:
        return False
    cls = _path_class(kind)
    if cls(path).is_relative_to(cls(str(fm_user_dir))):
        return True
    if cls is not type(PurePath()):  # a path of another system: names alone
        return False
    try:
        fm_paths.require_outside_fm(Path(fm_user_dir), Path(path))
    except fm_paths.UnsafeOutputPath:
        return True
    return False


def check_model_folder(
    text: str, kind: Kind, disk: FolderDisk, *, fm_user_dir: PurePath | None = None
) -> ModelFolderCheck:
    """Whether the model files can go in the folder `text` (FEAT-015): a full path, not a file,
    outside FM27's user folder (hard rules 1 and 2), on a drive that is there and in a folder
    that can be written, or one that can be made in the nearest folder above that exists. A Hub
    folder (`hub` holding `models--*` folders) is corrected to the folder above. Pure: the disk
    is asked through `disk`."""
    given = _clean(text)
    if not given:
        return _model_refused("empty")
    try:
        native = fm_paths.native_path(given, kind)
    except fm_paths.PathStyleError as exc:
        return _model_refused("path_style", folder=given, error=str(exc))
    path = _path_class(kind)(native)
    if not path.is_absolute():
        return _model_refused("not_full", folder=given)
    problem = ""
    if (
        _named(path, HUB_FOLDER)
        and disk.is_dir(path)
        and any(n.startswith(REPO_PREFIX) and disk.is_dir(path / n) for n in disk.names(path))
    ):
        path, problem = path.parent, "hub"
    if disk.is_file(path):
        return _model_refused("file", folder=str(path))
    if inside_fm(path, fm_user_dir, kind):
        return _model_refused("inside_fm", folder=str(path), fm=str(fm_user_dir))
    root = _drive_root(path, kind)
    for folder in (path, *path.parents):
        if root is not None and not folder.is_relative_to(root):
            break  # never above the drive: on WSL /mnt is there with no drive F: in it
        if disk.is_file(folder):
            return _model_refused("file", folder=str(folder))
        if disk.is_dir(folder):
            if not disk.can_write(folder):
                return _model_refused("not_writable", folder=str(folder))
            return ModelFolderCheck(path, problem, {"folder": str(path)})
    return _model_refused("no_drive", folder=str(path))


def _drive_root(path: PurePath, kind: Kind) -> PurePath | None:
    """The drive `path` is on: `D:\\` on Windows, `/mnt/d` for a Windows drive on WSL; None
    for any other path."""
    if kind == "windows":
        return _path_class(kind)(path.anchor) if path.anchor else None
    if kind == "wsl" and fm_paths.windows_path_of_wsl(str(path)) is not None:
        return PurePosixPath(*path.parts[:3])
    return None


LOCAL_HEADER = (
    "# This PC's own folders. Not in git (.gitignore): it holds the Windows user name.\n"
    "# Laid over [paths] in config/default.toml; only [paths] keys are allowed here.\n"
    "# Kitshot's first-run setup and its Settings page write fm_user_dir and model_cache_dir\n"
    "# here.\n"
)
_TABLE = re.compile(r"^\s*\[\s*([^\]]*?)\s*\]\s*(?:#.*)?$")


class LocalFileError(ValueError):
    """The local file cannot be read or changed safely; it is left as it was."""


def toml_string(value: str) -> str:
    """`value` as a TOML string: in single quotes, which keep backslashes as they are, unless
    it holds a single quote or a control character; then a basic string with escapes."""
    if "'" not in value and not any(ord(c) < 32 or ord(c) == 127 for c in value):
        return f"'{value}'"
    return json.dumps(value, ensure_ascii=False)  # a JSON string is a valid TOML basic string


def with_path_key(text: str, key: str, value: str) -> str:
    """The local file's text with `[paths] <key>` set to `value`; every other line kept.

    Pure. The key's line is replaced where it is, else added at the end of the `[paths]` table,
    which is added at the end of the file if there is none. The result is read back to check
    that it holds exactly that value: LocalFileError otherwise, or if `text` itself is not
    valid TOML (a file the user wrote by hand is never overwritten with a guess).
    """
    if text.strip():
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise LocalFileError(f"it is not valid TOML ({exc}); fix or delete it first") from exc
    line = f"{key} = {toml_string(value)}"
    lines = text.splitlines()
    key_line = re.compile(rf"^\s*{re.escape(key)}\s*=")
    table = None
    last_in_paths = None
    replaced = False
    for i, current in enumerate(lines):
        header = _TABLE.match(current)
        if header is not None:
            table = header.group(1)
            if table == "paths":
                last_in_paths = i
            continue
        if table == "paths":
            if key_line.match(current):
                lines[i] = line
                replaced = True
                break
            if current.strip() and not current.lstrip().startswith("#"):
                last_in_paths = i
    if not replaced:
        if last_in_paths is not None:
            lines.insert(last_in_paths + 1, line)
        else:
            if lines and lines[-1].strip():
                lines.append("")
            lines += ["[paths]", line]
    result = "\n".join(lines) + "\n"
    try:
        read = tomllib.loads(result)
    except tomllib.TOMLDecodeError as exc:
        raise LocalFileError(f"the change would not be valid TOML ({exc})") from exc
    if read.get("paths", {}).get(key) != value:
        raise LocalFileError(f"[paths] {key} could not be set there by Kitshot; edit it by hand")
    return result


def write_local_path(path: Path, key: str, value: str) -> None:
    """Set `[paths] <key>` in the local file at `path` (made if missing), atomically: a new
    file in the same folder, then replaced in one step, so a crash leaves the old one whole."""
    try:
        text = path.read_text(encoding="utf-8") if path.exists() else LOCAL_HEADER
    except OSError as exc:
        raise LocalFileError(f"it cannot be read: {exc}") from exc
    result = with_path_key(text, key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(result)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def value_to_write(folder: PurePath, kind: Kind) -> str:
    """How the folder is written in the local file: on WSL a folder on a Windows drive in
    Windows's form, so the same file works when Kitshot runs on Windows itself."""
    text = str(folder)
    if kind == "wsl" and (windows := fm_paths.windows_path_of_wsl(text)) is not None:
        return windows
    return text


def dialog_available(
    kind: Kind | None = None,
    env: Mapping[str, str] | None = None,
    has_tk: bool | None = None,
) -> bool:
    """Whether Browse can open a folder dialog here: tkinter is there and so is a display.
    Never on WSL, whose Linux side has no display of its own."""
    kind = kind or platform_info.current()
    env = os.environ if env is None else env
    if has_tk is None:
        has_tk = find_spec("tkinter") is not None
    if not has_tk or kind == "wsl":
        return False
    return kind == "windows" or bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


FM_DIALOG_TITLE = "FM27's folder (it holds games and graphics)"
_DIALOG = r"""
import json, sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
chosen = filedialog.askdirectory(
    parent=root, title=sys.argv[2], initialdir=sys.argv[1] or None, mustexist=True,
)
root.destroy()
print(json.dumps({"path": chosen or None}))
"""


def browse(
    initial: str | None = None,
    *,
    title: str | None = None,
    timeout: float = DIALOG_SECONDS,
) -> str | None:
    """Open the folder dialog on this PC and wait for it: the folder chosen, or None if it was
    cancelled or could not be shown. `title` names what is chosen (FM27's folder by default).
    The server calls this from a worker thread."""
    try:
        done = procs.run_quiet(
            [sys.executable, "-c", _DIALOG, initial or "", title or FM_DIALOG_TITLE],
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    for line in reversed(done.stdout.splitlines()):
        try:
            answer = json.loads(line)
        except json.JSONDecodeError:
            continue
        chosen = answer.get("path") if isinstance(answer, dict) else None
        return str(chosen) if chosen else None
    return None
