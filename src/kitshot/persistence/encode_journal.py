"""Outstanding portrait writes only. The worker and manual locks fence startup recovery."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

from kitshot.core.settings_values import Paths
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.retention_locks import private_path, private_root

_DATABASE = "encode-journal.sqlite3"
_GENERATED = re.compile(
    r"(masters/[^/]+/[0-9]+/v[0-9]{3,})(?:\.png|-rejected\.png|-reference\.webp|"
    r"-candidates/a[0-9]+c[0-9]+-[0-9]+\.webp)"
)
_CANDIDATE = re.compile(r"a[0-9]+c[0-9]+-[0-9]+\.webp")
_PART = re.compile(r"\.kitshot-encode-[a-f0-9]{32}\.part")
_PICK = re.compile(r"masters/[^/]+/[0-9]+/v[0-9]{3,}-pick-a[0-9]+c[0-9]+\.png")
_MASK = re.compile(r"masks/[^/]+/[0-9a-f]{64}\.png")


@dataclass
class _Writer:
    root: Path
    kind: str
    batch: str
    image_id: int | None = None
    registered: bool = False


_writer = ContextVar[_Writer | None]("portrait_writer", default=None)


@contextmanager
def generated_output(data_dir: Path) -> Iterator[None]:
    token = _writer.set(_Writer(private_root(data_dir), "draw", ""))
    try:
        yield
    finally:
        _writer.reset(token)


@contextmanager
def output_session(
    data_dir: Path, kind: str, image_id: int | None = None
) -> Iterator[Callable[[], None]]:
    root = private_root(data_dir)
    batch = uuid4().hex
    writer = _Writer(root, kind, batch, image_id)
    token = _writer.set(writer)

    def committed() -> None:
        if writer.registered:
            try:
                forget_batch(root, batch)
            except (OSError, sqlite3.Error) as exc:
                # Selection or mask ownership already committed in the application DB.
                logging.getLogger(__name__).warning("Encode acknowledgement will retry: %s", exc)

    try:
        yield committed
    finally:
        _writer.reset(token)


def manual_image(image_id: int) -> None:
    writer = _writer.get()
    if writer is not None and writer.kind == "manual":
        writer.image_id = image_id


@contextmanager
def _journal(root: Path) -> Iterator[sqlite3.Connection]:
    root.mkdir(parents=True, exist_ok=True)
    path = private_path(root, root / _DATABASE)
    for suffix in ("-journal", "-wal", "-shm"):
        private_path(root, path.with_name(path.name + suffix))
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS writes (id INTEGER PRIMARY KEY, part TEXT NOT NULL, dest TEXT NOT NULL,"
            " kind TEXT NOT NULL, batch TEXT NOT NULL, image_id INTEGER, identity TEXT)"
        )
        yield conn


def pending(root: Path) -> bool:
    staging = private_path(root, root / "encode-staging")
    if staging.is_dir() and next(staging.iterdir(), None) is not None:
        return True
    if not private_path(root, root / _DATABASE).exists():
        return False
    with _journal(root) as conn:
        return conn.execute("SELECT 1 FROM writes LIMIT 1").fetchone() is not None


def _named(root: Path, name: str) -> Path:
    parts = PurePosixPath(name).parts
    if (
        not parts
        or parts[0] not in ("masters", "masks")
        or name != "/".join(parts)
        or any(
            p in (".", "..") or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
            for p in parts
        )
        or any(c in name for c in ("\\", ":", "\x00"))
    ):
        raise ValueError(f"Invalid encode journal path: {name}")
    return private_path(root, root.joinpath(*parts))


def _batch(name: str) -> str:
    match = _GENERATED.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected portrait version output: {name}")
    return match[1]


def _stage(root: Path, batch: str) -> Path:
    token = hashlib.sha256(batch.encode()).hexdigest()
    return private_path(root, root / "encode-staging" / token)


def candidate_staging_path(data_dir: Path, name: str) -> Path:
    """Candidate threads write only inside the claim's staging directory."""
    root = private_root(data_dir)
    dest = PurePosixPath(name)
    if not _CANDIDATE.fullmatch(dest.name):
        raise ValueError(f"Invalid candidate: {name}")
    return private_path(root, _stage(root, _batch(name)) / dest.name)


def _clear_stage(root: Path, folder: Path) -> None:
    private_path(root, folder)
    if not folder.is_dir():
        return
    for file in folder.iterdir():
        if not (_CANDIDATE.fullmatch(file.name) or _PART.fullmatch(file.name)):
            raise ValueError(f"Invalid entry in encode staging: {file}")
        private_path(root, file).unlink()
    folder.rmdir()


def promote_candidates(data_dir: Path, master: str, check: dict) -> None:
    """Journal all destination identities together before installing the settled candidates."""
    root = private_root(data_dir)
    batch = _batch(master)
    stage = _stage(root, batch)
    moves = []
    registrations = []
    for candidate in check.get("candidates", []):
        name = candidate.get("path")
        if not name:
            continue
        dest = _named(root, name)
        if _batch(name) != batch or not _CANDIDATE.fullmatch(dest.name):
            raise ValueError(f"Candidate does not belong to version: {name}")
        source = private_path(root, stage / dest.name)
        identity = _identity(source)
        registrations.append(
            (source.relative_to(root).as_posix(), name, "candidate", batch, identity)
        )
        moves.append((source, dest))
    if moves:
        with _journal(root) as journal:
            journal.execute("BEGIN")
            journal.executemany(
                "INSERT INTO writes(part,dest,kind,batch,identity) VALUES(?,?,?,?,?)",
                registrations,
            )
            journal.commit()
        for source, dest in moves:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, dest)
    # Any other files are outputs of an earlier interrupted attempt of the same claim.
    _clear_stage(root, stage)


def register(path: Path, part: Path) -> Path | None:
    writer = _writer.get()
    if writer is None:
        return None
    root = writer.root
    dest = path.absolute().relative_to(root).as_posix()
    tmp = part.absolute().relative_to(root).as_posix()
    _named(root, dest)
    _named(root, tmp)
    kind = writer.kind
    batch = _batch(dest) if kind == "draw" else writer.batch
    if kind == "mask" and not _MASK.fullmatch(dest):
        raise ValueError(f"Invalid mask output: {dest}")
    # A caller using the generic manual context has not authorized recovery of a final.
    if kind == "manual" and (writer.image_id is None or not _PICK.fullmatch(dest)):
        kind = "partial"
    with _journal(root) as conn:
        conn.execute(
            "INSERT INTO writes(part,dest,kind,batch,image_id) VALUES(?,?,?,?,?)",
            (tmp, dest, kind, batch, writer.image_id),
        )
    writer.registered = True
    return root


def _identity(path: Path) -> str:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_ino:
        raise ValueError(f"Cannot establish portrait file identity: {path}")
    return json.dumps([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])


def installing(root: Path, tmp: Path, dest: Path) -> None:
    # Never reclaim a pre-existing final. A new final can be recognized even if killed
    # immediately after replace(), before this encoder runs another instruction.
    with _journal(root) as conn:
        if (
            dest.exists()
            and not conn.execute(
                "SELECT 1 FROM writes WHERE dest=? AND (kind='mask' OR identity=?) LIMIT 1",
                (dest.absolute().relative_to(root).as_posix(), _identity(dest)),
            ).fetchone()
        ):
            return
        conn.execute(
            "UPDATE writes SET identity=? WHERE part=? AND kind!='partial'",
            (_identity(tmp), tmp.absolute().relative_to(root).as_posix()),
        )


def forget_part(root: Path, tmp: Path) -> None:
    with _journal(root) as conn:
        conn.execute(
            "DELETE FROM writes WHERE part=?", (tmp.absolute().relative_to(root).as_posix(),)
        )


def forget_batch(data_dir: Path, batch: str) -> None:
    root = private_root(data_dir)
    if private_path(root, root / _DATABASE).exists():
        with _journal(root) as conn:
            conn.execute("DELETE FROM writes WHERE batch=?", (batch,))


def bind_draw(data_dir: Path, master: str, image_id: int, candidates: dict, render: dict) -> str:
    """Record the future row ID before its transaction can commit, including after UID repair."""
    batch = _batch(master)
    names = [master, *(item["path"] for item in candidates.get("candidates", []) if "path" in item)]
    crop = (render.get("reference") or {}).get("crop")
    if crop:
        names.append(crop)
    # A retry of this same version may have fewer candidates or no longer use a crop.
    with _journal(private_root(data_dir)) as conn:
        conn.execute(
            "UPDATE writes SET image_id=CASE WHEN dest IN (SELECT value FROM json_each(?))"
            " THEN ? END WHERE batch=?",
            (json.dumps(names), image_id, batch),
        )
    return batch


def finish_draw(
    data_dir: Path,
    database: sqlite3.Connection,
    batch: str,
    image_id: int,
    fm_user_dir: Callable[[], Path | None],
) -> None:
    """The image has committed. Reap any outputs left by a superseded attempt."""
    try:
        with _journal(private_root(data_dir)) as conn:
            conn.execute("DELETE FROM writes WHERE batch=? AND image_id=?", (batch, image_id))
            leftover = conn.execute(
                "SELECT 1 FROM writes WHERE batch=? LIMIT 1", (batch,)
            ).fetchone()
        if leftover:
            recover(data_dir, fm_user_dir(), database, batch=batch)
    except (OSError, sqlite3.Error) as exc:
        # Committed job ownership is final. Startup retries the outstanding records.
        logging.getLogger(__name__).warning("Portrait encode journal will retry cleanup: %s", exc)


def _attached(conn: sqlite3.Connection | None, row: sqlite3.Row) -> bool:
    if row["kind"] == "mask":
        from kitshot.persistence.masks import is_referenced

        return conn is None or is_referenced(conn, row["dest"])
    if row["image_id"] is None:
        return False
    if conn is None:
        return True
    img = conn.execute(
        "SELECT master_path,version,check_result FROM images WHERE id=?", (row["image_id"],)
    ).fetchone()
    if img is None or not img[0]:
        return False
    if row["kind"] == "manual":
        if img[0].replace("\\", "/") == row["dest"]:
            return True
        from kitshot.persistence.image_checks import json_record

        check = json_record(img[2]) or {}
        return any(
            isinstance(candidate, dict) and candidate.get("materialized_pick") == row["dest"]
            for candidate in check.get("candidates", [])
        )
    master = PurePosixPath(img[0].replace("\\", "/"))
    return (master.parent / f"v{img[1]:03d}").as_posix() == row["batch"]


def _outstanding(journal: sqlite3.Connection, batch: str | None) -> Iterator[sqlite3.Row]:
    # Release the read statement before waiting for a mask writer. Its acknowledgement
    # needs to write this same journal before releasing the mask lock.
    extra = "AND batch=?" if batch else ""
    after = 0
    while True:
        params = (after, batch) if batch else (after,)
        rows = journal.execute(
            f"SELECT * FROM writes WHERE id>? {extra} ORDER BY id LIMIT 64", params
        ).fetchall()
        if not rows:
            return
        yield from rows
        after = rows[-1]["id"]


def recover(
    data_dir: Path,
    fm: Path | None,
    database: sqlite3.Connection | Path | None = None,
    *,
    batch: str | None = None,
) -> None:
    root = private_root(data_dir)
    require_outside_fm(fm, root / _DATABASE)
    if batch is None:
        staging = private_path(root, root / "encode-staging")
        require_outside_fm(fm, staging)
        if staging.is_dir():
            for folder in staging.iterdir():
                if not re.fullmatch(r"[a-f0-9]{64}", folder.name):
                    raise ValueError(f"Invalid encode staging directory: {folder}")
                require_outside_fm(fm, folder)
                _clear_stage(root, folder)
    if not private_path(root, root / _DATABASE).exists():
        return
    from kitshot.persistence.masks import output_lock

    # Production uses this database. Inline callers can supply their own connection.
    primary = (
        database
        if isinstance(database, Path)
        else private_path(root, Paths(fm, root, None).db_path)
    )
    require_outside_fm(fm, primary)
    supplied = database if isinstance(database, sqlite3.Connection) else None
    open_db = supplied is None and primary.exists()
    reader = (
        closing(sqlite3.connect(primary.absolute().as_uri() + "?mode=ro", uri=True))
        if open_db
        else nullcontext(supplied)
    )
    with reader as conn, _journal(root) as journal:
        for row in _outstanding(journal, batch):
            dest = _named(root, row["dest"])
            kind = row["kind"]
            if kind == "candidate":
                part = candidate_staging_path(root, row["dest"])
                if (
                    part.relative_to(root).as_posix() != row["part"]
                    or _batch(row["dest"]) != row["batch"]
                ):
                    raise ValueError(f"Invalid staged candidate: {row['part']}")
            else:
                part = _named(root, row["part"])
                if part.parent != dest.parent or not (
                    _PART.fullmatch(part.name)
                    or re.fullmatch(rf"\.{re.escape(dest.name)}\.[a-f0-9]{{32}}\.part", part.name)
                ):
                    raise ValueError(f"Invalid encode scratch: {part}")
            if (
                kind not in {"partial", "draw", "manual", "mask", "candidate"}
                or (kind == "draw" and _batch(row["dest"]) != row["batch"])
                or (kind == "manual" and not _PICK.fullmatch(row["dest"]))
                or (kind == "mask" and not _MASK.fullmatch(row["dest"]))
            ):
                raise ValueError(f"Invalid encode destination: {dest}")
            require_outside_fm(fm, dest, part)
            with output_lock(root) if kind == "mask" else nullcontext():
                if (
                    kind == "mask"
                    and not journal.execute(
                        "SELECT 1 FROM writes WHERE id=?", (row["id"],)
                    ).fetchone()
                ):
                    continue
                part.unlink(missing_ok=True)
                if kind != "partial" and row["identity"] and not _attached(conn, row):
                    try:
                        same = _identity(dest) == row["identity"]
                    except FileNotFoundError:
                        same = False
                    if same:
                        dest.unlink()
                journal.execute("DELETE FROM writes WHERE id=?", (row["id"],))
