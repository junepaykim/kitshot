"""Read QC evidence for the particular generated master selected from image history."""

from __future__ import annotations

import json
import sqlite3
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
    picked = "auto" in check
    if "chosen" in check or "candidates" in check or picked or "-pick-" in name:
        chosen = check.get("chosen")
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


def png_matches(path: Path, row: sqlite3.Row, seed: int, picked: dict | None) -> bool:
    """Match the provenance saved in a worker or hand-picked master, without decoding pixels."""
    from PIL import Image

    try:
        with Image.open(path) as picture:
            meta = json_record(picture.info.get("facegen"))
            return (
                picture.format == "PNG"
                and meta is not None
                and meta.get("picked") == picked
                and meta.get("seed") == seed
                and meta.get("model") == row["model"]
                and meta.get("prompt") == row["prompt"]
                and meta.get("negative") == row["negative_prompt"]
            )
    except (FileNotFoundError, IsADirectoryError, ValueError, SyntaxError):
        return False
    except OSError as exc:
        if exc.errno is not None:
            raise  # Retry an I/O failure without withdrawing a previously accepted picture.
        return False  # Pillow could not identify or read the PNG header.


def selected_master_passed(
    row: sqlite3.Row,
    check: dict | None,
    render: dict | None,
    data_dir: Path | None,
    *,
    restoring: bool = False,
) -> bool:
    if not restorable(
        row["master_path"], check, version=row["version"], seed=row["seed"], render=render
    ):
        return False
    # Legacy summary-only rows have no per-candidate identity. Modern automatic masters
    # are checked on restoration. Every use of a hand pick checks the on-disk selection:
    # older pick actions could reuse the wrong PNG solely by its filename.
    if check is None or "chosen" not in check or ("auto" not in check and not restoring):
        return True
    picked = (
        {key: check["chosen"][key] for key in ("attempt", "index")} if "auto" in check else None
    )
    return data_dir is not None and png_matches(
        data_dir / row["master_path"], row, row["seed"], picked
    )
