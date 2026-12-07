"""Read QC evidence for the particular generated master selected from image history."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

# Keep the row visible to the publisher so it can withdraw a copy made by an older version.
# json_extract(...)=1 would also accept JSON numbers 1 and 1.0.
PASSED_SQL = (
    "CASE WHEN json_valid(i.check_result) THEN json_type(i.check_result, '$.passed') END = 'true'"
)


def json_record(raw: str | None) -> dict[str, Any] | None:
    try:
        value = json.loads(raw) if raw is not None else {}
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def candidate(check: dict, attempt: int, index: int) -> dict | None:
    records = check.get("candidates")
    if not isinstance(records, list):
        return None
    return next(
        (
            c
            for c in records
            if isinstance(c, dict) and (c.get("attempt"), c.get("index")) == (attempt, index)
        ),
        None,
    )


def passed(record: object) -> bool:
    return isinstance(record, dict) and record.get("passed") is True


def source_path(master: str, version: int, cand: dict) -> str | None:
    """The candidate written alongside this version, including a rekeyed officer's old folder."""
    attempt, index, seed = (cand.get(k) for k in ("attempt", "index", "seed"))
    if not all(type(n) is int and n >= 0 for n in (attempt, index, seed)):
        return None
    folder = PurePosixPath(master.replace("\\", "/")).parent
    expected = folder / f"v{version:03d}-candidates" / f"a{attempt}c{index}-{seed}.webp"
    path = cand.get("path")
    if expected.parts[:1] != ("masters",) or ".." in expected.parts:
        return None
    return (
        str(expected)
        if isinstance(path, str) and path.replace("\\", "/") == str(expected)
        else None
    )


def restorable(
    master: str | None, check: dict | None, *, version: int, seed: int, render: dict | None
) -> bool:
    """Check the selected master. A hand pick uses the base candidate without the detail pass."""
    if not master or master.endswith("-rejected.png") or check is None or not passed(check):
        return False
    name = PurePosixPath(master.replace("\\", "/")).name
    picked = "auto" in check or ("selected" in check and "-pick-" in name)
    if (
        "chosen" in check
        or "selected" in check
        or "candidates" in check
        or picked
        or "-pick-" in name
    ):
        chosen = check.get("selected", check.get("chosen"))
        if not isinstance(chosen, dict) or chosen.get("seed") != seed:
            return False
        attempt, index = chosen.get("attempt"), chosen.get("index")
        cand = candidate(check, attempt, index)
        if not cand or not passed(cand) or cand.get("seed") != seed:
            return False
        if not source_path(master, version, cand):
            return False
        if picked:
            return name == f"v{version:03d}-pick-a{attempt}c{index}.png"
        if name != f"v{version:03d}.png":
            return False
    if "result" in check and not passed(check["result"]):
        return False
    if render is None:
        return False
    detail = render.get("detail")
    return detail is None or (
        isinstance(detail, dict)
        and (
            detail.get("used") is False
            or (detail.get("used") is True and passed(detail.get("check")))
        )
    )


def png_seed(path: Path, row: sqlite3.Row, picked: dict | None) -> int | None:
    """The PNG's seed if its model, prompt and pick provenance belong to this draw."""
    from PIL import Image

    try:
        with Image.open(path) as picture:
            meta = json_record(picture.info.get("facegen"))
            if (
                picture.format == "PNG"
                and meta is not None
                and type(meta.get("seed")) is int
                and meta.get("picked") == picked
                and meta.get("model") == row["model"]
                and meta.get("prompt") == row["prompt"]
                and meta.get("negative") == row["negative_prompt"]
            ):
                return meta["seed"]
    except (FileNotFoundError, IsADirectoryError, ValueError, SyntaxError):
        return None
    except OSError as exc:
        if exc.errno is not None:
            raise  # Retry an I/O failure without withdrawing a previously accepted picture.
    return None


def png_matches(path: Path, row: sqlite3.Row, seed: int, picked: dict | None) -> bool:
    """Match the provenance saved in a worker or hand-picked master, without decoding pixels."""
    return png_seed(path, row, picked) == seed


type _Selection = tuple[bool, bool, tuple[int, int] | None]


def _selection(row: sqlite3.Row, check: dict | None, render: dict | None) -> _Selection:
    ok = restorable(
        row["master_path"], check, version=row["version"], seed=row["seed"], render=render
    )
    has_chosen = check is not None and ("chosen" in check or "selected" in check)
    if ok and has_chosen and "-pick-" in PurePosixPath(row["master_path"].replace("\\", "/")).name:
        chosen = check.get("selected", check.get("chosen"))
        return True, True, (chosen["attempt"], chosen["index"])
    return ok, has_chosen, None


def _matches_selection(
    row: sqlite3.Row, selection: _Selection, data_dir: Path | None, restoring: bool
) -> bool:
    ok, has_chosen, picked = selection
    if not ok:
        return False
    # Legacy summary-only rows have no per-candidate identity. Modern automatic masters
    # are checked on restoration. Every use of a hand pick checks the on-disk selection:
    # older pick actions could reuse the wrong PNG solely by its filename.
    if picked is None and not (restoring and has_chosen):
        return True
    provenance = {"attempt": picked[0], "index": picked[1]} if picked is not None else None
    return data_dir is not None and png_matches(
        data_dir / row["master_path"].replace("\\", "/"), row, row["seed"], provenance
    )


def selected_master_passed(
    row: sqlite3.Row,
    check: dict | None,
    render: dict | None,
    data_dir: Path | None,
    *,
    restoring: bool = False,
) -> bool:
    return _matches_selection(row, _selection(row, check, render), data_dir, restoring)


def history_restorable(
    data_dir: Path | None,
    *,
    current: bool,
    qc_passed: bool,
    master_path: str | None,
) -> bool:
    return bool(
        data_dir is not None
        and not current
        and qc_passed
        and master_path
        and (data_dir / master_path).is_file()
    )


@dataclass(slots=True)
class _Evidence:
    selection: _Selection | None = None


@lru_cache(maxsize=16384)
def _evidence(digest: bytes) -> _Evidence:
    """Retain only the digest and its decoded decision, even for long candidate histories."""
    return _Evidence()


def accepted_master_passed(row: sqlite3.Row, data_dir: Path | None) -> bool:
    """Check the publisher's raw SQLite evidence and re-open every hand-picked PNG."""
    check = row["accepted_check"]
    if check is None:
        return False
    render = row["render"]
    digest = hashlib.blake2b(digest_size=16)
    for value in (row["master_path"], row["version"], row["seed"], check, render):
        # SQLite can distinguish NULL, empty TEXT and BLOBs. Preserve that distinction.
        raw = value if isinstance(value, bytes) else str(value).encode()
        digest.update(type(value).__name__.encode())
        digest.update(len(raw).to_bytes(4))
        digest.update(raw)
    evidence = _evidence(digest.digest())
    if evidence.selection is None:
        evidence.selection = _selection(row, json_record(check), json_record(render))
    return _matches_selection(row, evidence.selection, data_dir, restoring=False)
