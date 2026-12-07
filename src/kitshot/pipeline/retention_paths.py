"""Exact, version-scoped file ownership for the retention claim and its detached sweep."""

from __future__ import annotations

import errno
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from kitshot.persistence import image_checks, masks
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import LockBusy
from kitshot.platform.retention_locks import is_redirect, private_path, private_root

_NUMBER = r"(?:0|[1-9][0-9]{0,18})"
_ATTEMPT = rf"a{_NUMBER}c{_NUMBER}"
_CANDIDATE = rf"a(?P<attempt>{_NUMBER})c(?P<index>{_NUMBER})-(?P<seed>{_NUMBER})\.webp"
_MASTER = rf"(?:-pick-{_ATTEMPT}|-rejected)?\.png"
_IMAGE_NAME = re.compile(
    rf"masters/(?P<career>[A-Za-z0-9_-]+)/(?P<uid>{_NUMBER})/v(?P<version>[0-9]{{3,19}})"
    rf"(?P<suffix>{_MASTER}|-reference\.webp|-candidates(?:/{_CANDIDATE})?)"
)
_MASK_NAME = re.compile(rf"masks/{re.escape(masks.MODEL)}/(?P<digest>[0-9a-f]{{64}})\.png")


class InvalidOwnership(ValueError):
    """The stored evidence cannot establish exclusive ownership of a private file."""


def archive_names(career: str, owner: int, image_id: int, token: str) -> tuple[str, str]:
    if (
        not isinstance(career, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", career)
        or PureWindowsPath(career).is_reserved()
        or type(owner) is not int
        or type(image_id) is not int
        or not (0 < owner < 2**63 and 0 < image_id < 2**63)
        or not isinstance(token, str)
        or not re.fullmatch(r"[0-9a-f]{32}", token)
    ):
        raise InvalidOwnership("Invalid private archive identity")
    folder = f"archives/{career}/{owner}"
    stem = f"{image_id}-{token}"
    return f"{folder}/{stem}.webp", f"{folder}/.{stem}.part"


def archive_file(data_dir: Path, relative: str, career: str, owner: int, image_id: int) -> Path:
    """Resolve only this row's immutable WebP, including on an archived HTTP read."""
    match = isinstance(relative, str) and re.search(r"-([0-9a-f]{32})\.webp\Z", relative)
    if not match or relative != archive_names(career, owner, image_id, match[1])[0]:
        raise InvalidOwnership("Archive path does not match its portrait")
    root = private_root(data_dir)
    return private_path(root, root / relative)


def _name(value: object) -> str:
    """Accept the historical Windows separator, but never normalize away traversal."""
    if isinstance(value, str):
        relative = value.replace("\\", "/")
        if _MASK_NAME.fullmatch(relative):
            return relative
        match = _IMAGE_NAME.fullmatch(relative)
        if (
            match
            and match["version"] == f"{int(match['version']):03d}"
            and 0 < int(match["version"]) < 2**63
            and int(match["uid"]) < 2**63
            and not PureWindowsPath(match["career"]).is_reserved()
        ):
            return relative
    raise InvalidOwnership(f"Invalid private portrait path: {value!r}")


def _master_namespace(value: object, career: str, version: int) -> str:
    match = _IMAGE_NAME.fullmatch(_name(value))
    if not (
        match
        and match["career"] == career
        and int(match["version"]) == version
        and re.fullmatch(_MASTER, match["suffix"])
    ):
        raise InvalidOwnership("Selected master does not belong to this portrait version")
    return f"masters/{career}/{match['uid']}/v{version:03d}"


def _claimed_elsewhere(conn: sqlite3.Connection, namespace: str, image_id: int) -> bool:
    # Both the '-' of a pick and the '.' of the automatic master sort before '/'.
    # The next decimal digit sorts after '/', so v001 never covers v0010.
    prefix = namespace.lower()
    normalized = "lower(replace(master_path,char(92),'/'))"
    if conn.execute(
        f"SELECT 1 FROM images WHERE storage_state='full' AND {normalized}>=? AND {normalized}<?"
        " AND id!=? LIMIT 1",
        (prefix + "-", prefix + "/", image_id),
    ).fetchone():
        return True
    auto = "CASE WHEN json_valid(check_result) THEN json_extract(check_result,'$.auto.master') END"
    if conn.execute(
        f"SELECT 1 FROM images WHERE storage_state='full' AND {auto} IS NOT NULL"
        f" AND lower(replace({auto},char(92),'/'))=? AND id!=? LIMIT 1",
        (prefix + ".png", image_id),
    ).fetchone():
        return True
    # A rekeyed person's logical UID can differ from an old physical folder.
    # Fence a live writer/reserved retry targeting that exact physical version too.
    folder, version = PurePosixPath(namespace).parts[-2:]
    if conn.execute(
        "SELECT 1 FROM jobs WHERE career_id=(SELECT career_id FROM images WHERE id=?)"
        " AND unique_id=? AND status IN ('running','queued')"
        " AND (reserved_portrait_version=? OR (reserved_portrait_version IS NULL AND status='running'))"
        " LIMIT 1",
        (image_id, int(folder), int(version[1:])),
    ).fetchone():
        raise LockBusy("A portrait job can still write this physical version")
    return False


def _record(raw: str | None) -> dict[str, Any]:
    data = image_checks.json_record(raw)
    if data is None:
        raise InvalidOwnership("Unreadable portrait ownership metadata")
    return data


def _candidate_files(master: str, version: int, namespace: str, record: object) -> tuple[str, str]:
    if not isinstance(record, dict):
        raise InvalidOwnership("Invalid portrait candidate")
    # Earlier records can identify a candidate by filename alone. When both forms
    # exist they must agree, just as they do when picking that candidate manually.
    fields = record
    if "path" in fields:
        source = _name(fields["path"])
        match = re.fullmatch(_CANDIDATE, PurePosixPath(source).name)
        if match is None:
            raise InvalidOwnership("Invalid portrait candidate filename")
        fields = {**{key: int(value) for key, value in match.groupdict().items()}, **fields}
    else:
        attempt, index, seed = (fields.get(key) for key in ("attempt", "index", "seed"))
        if not all(type(n) is int and n >= 0 for n in (attempt, index, seed)):
            raise InvalidOwnership("Missing portrait candidate identity")
        fields = {**fields, "path": f"{namespace}-candidates/a{attempt}c{index}-{seed}.webp"}
    source = image_checks.source_path(master, version, fields)
    if source is None:
        raise InvalidOwnership("Candidate does not belong to this portrait version")
    return _name(source), _name(f"{namespace}-pick-a{fields['attempt']}c{fields['index']}.png")


def owned_paths(conn: sqlite3.Connection, image_id: int, *, archive: bool = False) -> list[str]:
    """Build a SQL-only claim before inspecting the filesystem. Published paths are FM's."""
    row = conn.execute(
        "SELECT c.key,i.version,i.master_path,i.check_result,i.render FROM images i"
        " JOIN careers c ON c.id=i.career_id WHERE i.id=? AND i.storage_state='full'",
        (image_id,),
    ).fetchone()
    if row is None:
        raise InvalidOwnership("Missing full portrait")
    career, version, master, check_result, render = row
    namespace = _master_namespace(master, career, version)
    if _claimed_elsewhere(conn, namespace, image_id):
        raise InvalidOwnership("Ambiguous physical portrait folder and version")
    check = _record(check_result)
    candidate_dir = namespace + "-candidates"
    paths = {_name(master)}
    if "-pick-" in PurePosixPath(_name(master)).name:
        # Older selected records can omit the automatic choice. Its exact filename
        # still belongs to this validated, unambiguous version namespace.
        paths.add(namespace + ".png")
    if "auto" in check:
        auto = check["auto"]
        if not isinstance(auto, dict) or _name(auto.get("master")) != namespace + ".png":
            raise InvalidOwnership("Invalid automatic master ownership")
        paths.add(namespace + ".png")

    candidates = check.get("candidates", [])
    if not isinstance(candidates, list):
        raise InvalidOwnership("Invalid portrait candidate records")
    for candidate in candidates:
        paths.update(_candidate_files(master, version, namespace, candidate))

    metadata = _record(render)
    reference = metadata.get("reference")
    if reference is not None:
        if not isinstance(reference, dict):
            raise InvalidOwnership("Invalid portrait reference metadata")
        if reference.get("crop") is not None:
            crop = _name(reference["crop"])
            if crop != namespace + "-reference.webp":
                raise InvalidOwnership("Reference crop does not belong to this portrait version")
            paths.add(crop)
        # reference.master records the source of the crop, which has its own lifetime.

    recipe = metadata.get("selected_appearance")
    if archive and isinstance(recipe, dict) and recipe.get("master_path") == master:
        # Cancelling a requeued mask can leave its published recipe as the last owner.
        # A successful archive verifies this source and matte before detaching either.
        matte = recipe.get("mask_path")
        match = _MASK_NAME.fullmatch(matte.replace("\\", "/")) if isinstance(matte, str) else None
        if match and match["digest"] == recipe.get("source_sha256"):
            paths.add(match[0])

    for mask in conn.execute(
        "SELECT master_path,mask_path,model,source_sha256 FROM image_masks"
        " WHERE image_id=? AND mask_path IS NOT NULL",
        (image_id,),
    ):
        source, matte, model, digest = mask
        if (
            _master_namespace(source, career, version) != namespace
            or model != masks.MODEL
            or _name(matte) != f"masks/{model}/{digest}.png"
        ):
            raise InvalidOwnership("Invalid shared mask ownership")
        paths.add(_name(matte))
    return [*sorted(paths), candidate_dir]


def _check_type(info: os.stat_result, path: Path, *, directory: bool) -> None:
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or is_redirect(info):
        raise InvalidOwnership(f"Unexpected file type or redirect in private portrait path: {path}")


@contextmanager
def _file_parent(
    data_dir: Path, relative: str, fm_user_dir: Path | None
) -> Iterator[tuple[Path, int | None]]:
    """Reject path redirections and, on POSIX, pin the checked parent through unlink."""
    root = data_dir.absolute()
    require_outside_fm(fm_user_dir, root)
    parts = PurePosixPath(_name(relative)).parts
    with ExitStack() as handles:
        parent = root
        fd = None
        for part in (None, *parts[:-1]):
            if part is not None:
                parent /= part
            _check_type(parent.lstat(), parent, directory=True)
            if os.name == "posix":
                fd = os.open(
                    parent if fd is None else part,
                    os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY,
                    dir_fd=fd,
                )
                handles.callback(os.close, fd)
        yield parent / parts[-1], fd


def _identity(path: Path, parent_fd: int | None) -> list[int]:
    info = (
        path.lstat()
        if parent_fd is None
        else os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
    )
    directory = path.name.endswith("-candidates")
    _check_type(info, path, directory=directory)
    if not info.st_ino:
        raise InvalidOwnership(f"Cannot establish file identity: {path}")
    if directory:
        # Unlinking the recorded children changes directory size and timestamps.
        return [info.st_dev, info.st_ino, 0, 0, 0]
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def identify_paths(
    data_dir: Path, paths: Sequence[str], *, fm_user_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Snapshot immutable file identities outside the claim's SQL transaction."""
    identified = []
    for name in paths:
        try:
            with _file_parent(data_dir, name, fm_user_dir) as (path, fd):
                identified.append({"path": name, "identity": _identity(path, fd)})
        except FileNotFoundError:
            continue
    return identified


def sweep_path(
    conn: sqlite3.Connection,
    data_dir: Path,
    image_id: int,
    token: str,
    entry: dict[str, Any],
    *,
    fm_user_dir: Path | None = None,
) -> int:
    """Release one detached file under the caller's OS slot. Skips a replacement inode.

    Returns the bytes this call actually unlinked: 0 for a directory, a skipped or shared
    file and one already gone (a replayed sweep never counts a file twice)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("identity"), list):
        raise InvalidOwnership("Malformed detached portrait identity")
    if len(entry["identity"]) != 5 or any(type(value) is not int for value in entry["identity"]):
        raise InvalidOwnership("Malformed detached portrait identity")
    relative = _name(entry.get("path"))
    matte = _MASK_NAME.fullmatch(relative) is not None
    require_outside_fm(fm_user_dir, data_dir)
    lock = masks.output_lock(data_dir, blocking=False) if matte else nullcontext()
    with lock:
        row = conn.execute(
            "SELECT q.manifest,c.key,i.version FROM portrait_cleanup q"
            " JOIN images i ON i.id=q.image_id JOIN careers c ON c.id=i.career_id"
            " WHERE q.image_id=? AND q.token=? AND q.phase='sweeping' AND i.master_path IS NULL"
            " AND ((q.action='delete_version' AND i.storage_state='purged') OR"
            " (q.action='archive_version' AND i.storage_state='archived'"
            " AND i.archive_path=json_extract(q.manifest,'$.archive_path')))",
            (image_id, token),
        ).fetchone()
        if row is None:
            raise InvalidOwnership("Stale portrait sweep")
        manifest = _record(row["manifest"])
        if (
            not isinstance(manifest.get("paths"), list)
            or not isinstance(manifest.get("remaining"), list)
            or relative not in manifest["paths"]
            or entry not in manifest["remaining"]
        ):
            raise InvalidOwnership("File is absent from the detached portrait manifest")
        namespace = _master_namespace(manifest.get("master_path"), row["key"], row["version"])
        if matte:
            if masks.is_referenced(conn, relative):
                return 0
        else:
            match = _IMAGE_NAME.fullmatch(relative)
            if match is None or relative != namespace + match["suffix"]:
                raise InvalidOwnership("Detached path does not belong to the claimed version")
            if _claimed_elsewhere(conn, namespace, image_id):
                return 0
        if conn.execute(
            "SELECT 1 FROM images WHERE archive_path IS NOT NULL"
            " AND lower(replace(archive_path,char(92),'/'))=? LIMIT 1",
            (relative.lower(),),
        ).fetchone():
            return 0
        try:
            with _file_parent(data_dir, relative, fm_user_dir) as (path, fd):
                if _identity(path, fd) != entry.get("identity"):
                    return 0
                if path.name.endswith("-candidates"):
                    try:
                        if fd is None:
                            path.rmdir()
                        else:
                            os.rmdir(path.name, dir_fd=fd)
                    except OSError as exc:
                        # Foreign files in the exact version directory remain untouched.
                        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                            raise
                    return 0
                if fd is None:
                    path.unlink()
                else:
                    os.unlink(path.name, dir_fd=fd)
                # The verified identity carries the size of exactly this inode.
                return entry["identity"][2]
        except FileNotFoundError:
            return 0
