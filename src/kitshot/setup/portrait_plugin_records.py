"""Kitshot-side ownership and recovery records for one canonical FM installation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from kitshot.platform.portrait_plugin import (
    PLUGIN_ID,
    PLUGIN_PATH,
    FileId,
    UnsafePath,
    check_directories,
    read_small,
    validate_path,
)
from kitshot.platform.portrait_plugin_files import MAX_DLL_BYTES, FileEvidence, mutation_file
from kitshot.platform.portrait_plugin_windows import ntfs_volume, replace_local_record

ACTIONS = ("install", "update", "uninstall")
VERSION = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)")
TOKEN = re.compile(r"[a-f0-9]{32}")


@dataclass(frozen=True)
class DllIdentity:
    version: str
    size: int
    sha256: str

    def matches(self, evidence: FileEvidence | None) -> bool:
        return (
            evidence is not None and self.size == evidence.size and self.sha256 == evidence.sha256
        )


@dataclass(frozen=True)
class Receipt:
    root: str
    root_id: FileId
    dll: DllIdentity
    file_id: FileId
    owner: str = ""

    def owns(self, evidence: FileEvidence | None) -> bool:
        return (
            evidence is not None and self.file_id == evidence.file_id and self.dll.matches(evidence)
        )


@dataclass(frozen=True)
class Journal:
    root: str
    root_id: FileId
    directory_id: FileId | None
    action: str
    token: str
    previous: Receipt | None
    offered: DllIdentity | None
    staged_id: FileId | None = None
    discarding: bool = False
    owner: str = ""
    automatic: str = ""

    @property
    def target(self) -> Path:
        return Path(self.root) / PLUGIN_PATH

    @property
    def staging(self) -> Path | None:
        if self.offered is None:
            return None
        return self.target.with_name(f".Kitshot.ManagerPortrait.{self.token}.stage.tmp")

    @property
    def rollback(self) -> Path | None:
        if self.action != "update":
            return None
        return self.target.with_name(f".Kitshot.ManagerPortrait.{self.token}.old.tmp")

    @property
    def expected_receipt(self) -> Receipt | None:
        if self.offered is None or self.staged_id is None:
            return None
        return Receipt(self.root, self.root_id, self.offered, self.staged_id, self.owner)


@dataclass(frozen=True)
class Consent:
    root: str
    root_id: FileId
    directory_id: FileId
    owner: str
    token: str
    enabled: bool
    trial: DllIdentity | None = None
    previous: DllIdentity | None = None
    quarantine: tuple[tuple[str, str], ...] = ()
    trial_combination: str = ""

    def without_trial(self) -> Consent:
        return replace(self, trial=None, previous=None, trial_combination="")


@dataclass(frozen=True)
class RecordPaths:
    receipt: Path
    journal: Path
    lock: Path

    @property
    def consent(self) -> Path:
        return self.receipt.with_name("automatic.json")

    @property
    def backup(self) -> Path:
        return self.receipt.with_name("previous.bin")

    def clear_backup(self, previous: DllIdentity | None) -> None:
        """Under the mutation lock, never delete a changed or redirected copy."""
        if previous:
            try:
                with mutation_file(self.backup) as saved:
                    if previous.matches(saved.evidence()):
                        saved.remove()
            except OSError:
                # A locked or inaccessible backup no longer conveys rollback authority.
                pass

    @classmethod
    def for_root(cls, data_dir: Path, root: Path) -> RecordPaths:
        folder = data_dir / "manager-portrait-plugin"
        validate_path(folder)
        if os.name == "nt" and not ntfs_volume(folder.anchor):
            raise UnsafePath(str(folder))
        if folder.is_relative_to(root):
            raise UnsafePath(str(folder))
        key = hashlib.sha256(os.fsencode(os.path.normcase(str(root)))).hexdigest()
        home = folder / key
        ancestor = check_directories(home, allow_missing=True)
        if ancestor.resolve(strict=True) != ancestor:
            raise UnsafePath(str(ancestor))
        return cls(home / "receipt.json", home / "journal.json", home / "mutation.lock")


def _id(value: Any) -> FileId:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(item) is not int or item < 0 for item in value)
        or value[1] == 0
    ):
        raise ValueError("Invalid file identity")
    return value[0], value[1]


def _dll(value: Any) -> DllIdentity:
    version, size, digest = value["version"], value["size"], value["sha256"]
    if (
        not VERSION.fullmatch(version)
        or type(size) is not int
        or not 0 < size <= MAX_DLL_BYTES
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError("Invalid DLL identity")
    return DllIdentity(version, size, digest)


def _owner(value: dict) -> str:
    owner = value.get("owner", "")
    if owner != "" and not re.fullmatch(r"[0-9a-f]{64}", owner):
        raise ValueError("Invalid Kitshot installation")
    return owner


def _receipt(value: Any, root: Path, root_id: FileId) -> Receipt:
    if Path(value["root"]) != root or _id(value["root_id"]) != root_id:
        raise ValueError("Ownership record belongs to a different FM installation")
    return Receipt(str(root), root_id, _dll(value["dll"]), _id(value["file_id"]), _owner(value))


def _unique(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate local record field")
    return values


def _read(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(read_small(path).decode("utf-8"), object_pairs_hook=_unique)
    except FileNotFoundError:
        return None
    if (
        not isinstance(value, dict)
        or type(value.get("schema")) is not int
        or value.get("schema") != 1
        or value.get("plugin") != PLUGIN_ID
    ):
        raise ValueError("Invalid Kitshot plug-in record")
    return value


def read_receipt(path: Path, root: Path, root_id: FileId) -> Receipt | None:
    value = _read(path)
    return _receipt(value, root, root_id) if value is not None else None


def read_journal(path: Path, root: Path, root_id: FileId) -> Journal | None:
    value = _read(path)
    if value is None:
        return None
    if Path(value["root"]) != root or _id(value["root_id"]) != root_id:
        raise ValueError("Journal belongs to a different FM installation")
    action, token = value["action"], value["token"]
    directory = _id(value["directory_id"]) if value["directory_id"] is not None else None
    previous = _receipt(value["previous"], root, root_id) if value["previous"] is not None else None
    offered = _dll(value["offered"]) if value["offered"] is not None else None
    staged_id = _id(value["staged_id"]) if value["staged_id"] is not None else None
    discarding = value.get("discarding", False)
    automatic = value.get("automatic", "")
    if (
        action not in ACTIONS
        or not TOKEN.fullmatch(token)
        or (action != "install") != (previous is not None)
        or (action != "uninstall") != (offered is not None)
        or (offered is not None and directory is None)
        or (staged_id is not None and offered is None)
        or (automatic != "" and (action != "update" or not TOKEN.fullmatch(automatic)))
        or type(discarding) is not bool
        or (discarding and action != "update")
    ):
        raise ValueError("Invalid FM plug-in journal")
    return Journal(
        str(root),
        root_id,
        directory,
        action,
        token,
        previous,
        offered,
        staged_id,
        discarding,
        _owner(value),
        automatic,
    )


def read_consent(path: Path) -> Consent | None:
    value = _read(path)
    if value is None:
        return None
    root, token, enabled = value["root"], value["token"], value["enabled"]
    owner = _owner(value)
    if (
        not owner
        or not isinstance(root, str)
        or not TOKEN.fullmatch(token)
        or type(enabled) is not bool
    ):
        raise ValueError("Invalid update consent")
    validate_path(Path(root))
    trial = _dll(value["trial"]) if value["trial"] is not None else None
    previous = _dll(value["previous"]) if value["previous"] is not None else None
    quarantine = value["quarantine"]
    combination = value.get("trial_combination", "")
    if (
        (trial is None) != (previous is None)
        or (combination != "" and (not trial or not re.fullmatch(r"[0-9a-f]{64}", combination)))
        or not isinstance(quarantine, list)
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in pair)
            for pair in quarantine
        )
    ):
        raise ValueError("Invalid update history")
    return Consent(
        root,
        _id(value["root_id"]),
        _id(value["directory_id"]),
        owner,
        token,
        enabled,
        trial,
        previous,
        tuple((dll, key) for dll, key in quarantine),
        combination,
    )


def write_record(path: Path, record: Receipt | Journal | Consent) -> None:
    """Durably write the temporary contents before replacing the local record."""
    data = json.dumps({"schema": 1, "plugin": PLUGIN_ID, **asdict(record)}, sort_keys=True)
    write_local(path, data.encode("utf-8"))


def write_local(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=".portrait-plugin-", delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if os.name == "nt":
                replace_local_record(staging, path)
            else:
                os.replace(staging, path)
        finally:
            stream.close()
            staging.unlink(missing_ok=True)
