"""Publication eligibility, protection/QC checks and pack diff planning (Hard Rule 3).

Never-draw pins, failed QC evidence, custom overrides and existing native or external
pictures suppress Kitshot's pack copy while retaining its master. Every publication pass
re-evaluates each current picture against person, pin, QC and photo records.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from kitshot.core.classify import portrait_protection, whys_from_json
from kitshot.persistence import image_checks, masks
from kitshot.pipeline.pack_encoding import published_bytes, published_pictures
from kitshot.pipeline.pack_files import _guard


@dataclass(frozen=True, slots=True)
class PublishReport:
    folder: Path
    written: int
    unchanged: int
    missing: tuple[int, ...]
    """Players whose master picture is missing; left unmapped."""
    config_changed: bool
    mapped: int
    """Players config.xml maps; 0 for a pack that is not active."""
    active: bool = True
    """Whether this is the active career's pack, the one FM27 is shown."""
    deactivated: tuple[str, ...] = ()
    """Other careers' packs whose mappings were just removed."""
    facepack_kept: int = 0
    """People whose Kitshot portrait is left out in favor of an external facepack."""
    withdrawn: int = 0
    """Kitshot copies removed because the generated portrait can no longer be published."""

    @property
    def changed(self) -> bool:
        return bool(self.written or self.config_changed or self.deactivated or self.withdrawn)


@dataclass(frozen=True, slots=True)
class _Outstanding:
    """A current picture whose published copy is missing or out of date, with what its row
    said it is drawn from."""

    image_id: int
    master: Path
    dest: Path
    size: int
    aspect: str
    master_path: str
    group: str
    mask: Path | None

    @property
    def background(self) -> str:
        return "cutout" if self.mask is not None else "studio"


@dataclass(frozen=True, slots=True)
class _Plan:
    """What a career's pack needs, from one read of its current pictures."""

    in_place: tuple[int, ...]
    """Image IDs whose published copy is in place."""
    missing: tuple[int, ...]
    mapped: tuple[int, ...]
    outstanding: tuple[_Outstanding, ...]
    kept: tuple[tuple[int, int, str | None], ...]
    """Image ID, person UID and recorded path for each suppressed current portrait."""
    facepack_kept: int


def _current_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    *,
    published_only: bool = False,
    selected: Collection[int] | None = None,
) -> sqlite3.Cursor:
    where = ""
    params: tuple = (
        masks.MODEL,
        career_id,
    )
    if selected is not None:
        where = " AND i.unique_id IN (SELECT value FROM json_each(?))"
        params += (json.dumps(list(selected)),)
    return conn.execute(
        "SELECT i.id, i.unique_id, i.group_name, i.master_path, i.published_path, i.aspect,"
        " i.version, i.seed, i.render, i.model, i.prompt, i.negative_prompt,"
        " EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id) AS custom,"
        f" CASE WHEN {image_checks.PASSED_SQL} THEN i.check_result END AS accepted_check,"
        " i.published_background, m.status AS mask_status, m.source_sha256,"
        " CASE WHEN m.status='done' THEN m.mask_path END AS mask_path,"
        " m.source_size, m.source_mtime_ns,"
        " p.pin, (p.present AND p.at_my_club) AS at_my_club, p.media_role,"
        " CASE WHEN p.group_name IS NULL AND p.pin IS NULL THEN p.why END AS excluded_why,"
        " ph.facepack, ph.game FROM images i"
        " LEFT JOIN image_masks m ON m.image_id = i.id AND m.master_path = i.master_path"
        " AND m.model = ?"
        " LEFT JOIN players p ON p.career_id = i.career_id AND p.unique_id = i.unique_id"
        " LEFT JOIN photos ph ON ph.unique_id = i.unique_id"
        " WHERE i.career_id = ? AND i.is_current = 1"
        + (" AND i.published_path IS NOT NULL" if published_only else "")
        + where
        + " ORDER BY i.unique_id",
        params,
    )


def _withheld_reason(
    row: sqlite3.Row, ignore_at_my_club: bool, data_dir: Path | None
) -> str | None:
    if not image_checks.selected_master_passed(
        row,
        image_checks.json_record(row["accepted_check"]),
        image_checks.json_record(row["render"]),
        data_dir,
    ):
        return "quality_check"
    if row["custom"]:
        return "custom"
    # Other exclusions (such as leaving the managed club) retain historical portraits.
    if (
        row["at_my_club"]
        and row["excluded_why"]
        and any(w.code == "my_club_manual" for w in whys_from_json(row["excluded_why"]) or ())
    ):
        return "my_club_manual"
    return portrait_protection(
        pin=row["pin"],
        at_my_club=bool(row["at_my_club"]),
        ignore_at_my_club=ignore_at_my_club,
        media=row["media_role"],
        facepack=bool(row["facepack"]),
        photo=bool(row["game"]),
    )


def publication_needs_reconciliation(
    conn: sqlite3.Connection,
    career_id: int,
    ignore_at_my_club: bool,
    *,
    selected: Collection[int] | None = None,
    data_dir: Path | None = None,
) -> bool:
    """On startup check already published copies for withdrawals. After a pin action,
    check the selected people for both withdrawals and restorations of their masters.
    """
    rows = _current_pictures(conn, career_id, published_only=selected is None, selected=selected)
    for row in rows:
        reason = _withheld_reason(row, ignore_at_my_club, data_dir)
        if reason != "custom" and (row["published_path"] is not None) != (reason is None):
            return True
    return False


@lru_cache(maxsize=4096)
def _png_background(path: Path, file_key: tuple[int, int, int]) -> str | None:
    """Both encoders write 8-bit RGB or RGBA. Cache by the atomic replacement's stat."""
    with path.open("rb") as stream:
        header = stream.read(26)
    if len(header) != 26 or not header.startswith(
        bytes.fromhex("89504e470d0a1a0a0000000d49484452")
    ):
        return None
    return {2: "studio", 6: "cutout"}.get(header[25]) if header[24] == 8 else None


def _published_file_matches(path: Path, background: str, has_mask_history: bool) -> bool:
    if not has_mask_history:
        return path.is_file()
    try:
        stat = path.stat()
        return _png_background(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns)) == background
    except (FileNotFoundError, IsADirectoryError):
        return False


def _plan(
    conn: sqlite3.Connection,
    career_id: int,
    folder: Path,
    fm_user_dir: Path,
    sizes: dict[str, int],
    data_dir: Path,
    ignore_at_my_club: bool,
    background: str,
) -> _Plan:
    in_place: list[int] = []
    missing: list[int] = []
    mapped: list[int] = []
    outstanding: list[_Outstanding] = []
    kept: list[tuple[int, int, str | None]] = []
    facepack_kept = 0
    for r in _current_pictures(conn, career_id):
        if reason := _withheld_reason(r, ignore_at_my_club, data_dir):
            if reason == "custom":
                continue  # Keep a valid generated copy for when the user clears the override.
            kept.append((r["id"], r["unique_id"], r["published_path"]))
            facepack_kept += reason == "facepack"
            continue
        dest = folder / f"{r['unique_id']}.png"
        mask = None
        if background == "cutout" and r["mask_path"]:
            mask = masks.verified_mask(
                data_dir,
                r["master_path"],
                r["source_sha256"],
                r["mask_path"],
                r["source_size"],
                r["source_mtime_ns"],
            )
        actual = "cutout" if mask is not None else "studio"
        # A crash can occur after replacing the numeric PNG and before SQLite records
        # which variant was written. Check the file when the portrait has had mask work.
        if (
            r["published_path"] == str(dest)
            and r["published_background"] == actual
            and _published_file_matches(dest, actual, r["mask_status"] is not None)
        ):
            in_place.append(r["id"])
            mapped.append(r["unique_id"])
            continue
        master = Path(r["master_path"]) if r["master_path"] else None
        if master is not None and not master.is_absolute():
            master = data_dir / master
        if master is None or not master.is_file():
            missing.append(r["unique_id"])
            continue
        _guard(dest, fm_user_dir)
        size = sizes[r["group_name"]]
        outstanding.append(
            _Outstanding(
                r["id"], master, dest, size, r["aspect"], r["master_path"], r["group_name"], mask
            )
        )
        mapped.append(r["unique_id"])
    return _Plan(
        tuple(in_place),
        tuple(missing),
        tuple(mapped),
        tuple(outstanding),
        tuple(kept),
        facepack_kept,
    )


def _withdraw(
    conn: sqlite3.Connection,
    kept: Sequence[tuple[int, int, str | None]],
    folder: Path,
    fm_user_dir: Path,
) -> int:
    """Withdraw only the numeric PNG at its canonical place, even after interrupted staging."""
    withdrawn = 0
    for image_id, unique_id, published in kept:
        path = folder / f"{unique_id}.png"
        existed = path.is_file()
        if existed:
            _guard(path, fm_user_dir)
            path.unlink(missing_ok=True)
        if published is not None:
            conn.execute("UPDATE images SET published_path = NULL WHERE id = ?", (image_id,))
        withdrawn += existed or published is not None
    return withdrawn


def _encoded(items: Sequence[_Outstanding]) -> Iterator[tuple[_Outstanding, bytes]]:
    """Each picture with its published bytes, encoded together so the Rust encoder can work on
    several at once."""
    for masked, group in groupby(items, key=lambda item: item.mask is not None):
        if masked:
            for item in group:
                yield item, published_bytes(item.master, item.size, item.aspect, mask=item.mask)
        else:
            batch = list(group)
            pictures = published_pictures([(i.master, i.size, i.aspect) for i in batch])
            yield from zip(batch, pictures, strict=True)
