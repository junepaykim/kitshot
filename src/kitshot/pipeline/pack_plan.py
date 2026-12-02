"""Publication eligibility, protection/QC checks and pack diff planning (Hard Rule 3).

Never-draw pins, failed QC evidence, custom overrides and existing native or external
pictures suppress Kitshot's pack copy while retaining its master. Every publication pass
re-evaluates each current picture against person, pin, QC and photo records.
"""

from __future__ import annotations

import json
import os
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

    pictures: tuple[sqlite3.Row, ...]
    in_place: tuple[int, ...]
    """Image IDs whose published copy is in place."""
    missing: tuple[int, ...]
    mapped: tuple[int, ...]
    outstanding: tuple[_Outstanding, ...]
    kept: tuple[tuple[int, int, str | None], ...]
    """Image ID, person UID and recorded path for each suppressed current portrait."""
    facepack_kept: int
    entries: dict[str, os.DirEntry[str]]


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
        " p.pin, p.present, p.at_my_club, p.media_role, p.group_name AS player_group, p.why,"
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
    if not image_checks.accepted_master_passed(row, data_dir):
        return "quality_check"
    if row["custom"]:
        return "custom"
    # Other exclusions (such as leaving the managed club) retain historical portraits.
    at_my_club = bool(row["present"] and row["at_my_club"])
    if (
        at_my_club
        and row["player_group"] is None
        and row["pin"] is None
        and any(w.code == "my_club_manual" for w in whys_from_json(row["why"]) or ())
    ):
        return "my_club_manual"
    return portrait_protection(
        pin=row["pin"],
        at_my_club=at_my_club,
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


@lru_cache(maxsize=16384)
def _png_background(path: Path, file_key: tuple[int, int, int]) -> str | None:
    """Both encoders write 8-bit RGB or RGBA. Cache by the atomic replacement's stat.

    Windows DirEntry.stat().st_ino can be zero, leaving st_size and st_mtime_ns as the key.
    """
    with path.open("rb") as stream:
        header = stream.read(26)
    if len(header) != 26 or not header.startswith(
        bytes.fromhex("89504e470d0a1a0a0000000d49484452")
    ):
        return None
    return {2: "studio", 6: "cutout"}.get(header[25]) if header[24] == 8 else None


def _folder_entries(folder: Path) -> dict[str, os.DirEntry[str]]:
    """Index exact names first, accepting the case variants FM can open on NTFS."""
    if not folder.is_dir():
        return {}
    entries = {}
    with os.scandir(folder) as listing:
        for entry in listing:
            entries[entry.name] = entry
            entries.setdefault(entry.name.casefold(), entry)
    return entries


def _published_file_matches(
    path: Path, background: str, has_mask_history: bool, entries: dict[str, os.DirEntry[str]]
) -> bool:
    entry = entries.get(path.name) or entries.get(path.name.casefold())
    if not has_mask_history:
        return entry is not None and entry.is_file()
    if entry is None:
        return False
    try:
        stat = entry.stat()
        actual_path = path.with_name(entry.name)
        key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return _png_background(actual_path, key) == background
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
    entries = _folder_entries(folder)
    remaining = {name[:-4] for name in entries if name.endswith(".png") and name[:-4].isdecimal()}
    pictures = tuple(_current_pictures(conn, career_id))
    for r in pictures:
        remaining.discard(str(r["unique_id"]))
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
        entry = entries.get(dest.name)
        recorded_here = r["published_path"] == str(dest) or (
            entry is not None and r["published_path"] == str(dest.with_name(entry.name))
        )
        if (
            recorded_here
            and r["published_background"] == actual
            and _published_file_matches(dest, actual, r["mask_status"] is not None, entries)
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
    if remaining:
        # A removal may commit before its PNG is unlinked. Only clean slots that
        # belong to this career's retained image history and have no current portrait.
        kept.extend(
            (r[0], r[1], None)
            for r in conn.execute(
                "SELECT MAX(id), unique_id FROM images WHERE career_id=?"
                " AND unique_id IN (SELECT value FROM json_each(?))"
                " GROUP BY unique_id HAVING MAX(is_current)=0",
                (career_id, json.dumps(sorted(remaining))),
            )
        )
    return _Plan(
        pictures,
        tuple(in_place),
        tuple(missing),
        tuple(mapped),
        tuple(outstanding),
        tuple(kept),
        facepack_kept,
        entries,
    )


def _withdraw(plan: _Plan, folder: Path, fm_user_dir: Path) -> set[int]:
    """Withdraw only the numeric PNG at its canonical place, even after interrupted staging."""
    withdrawn: set[int] = set()
    for image_id, unique_id, published in plan.kept:
        name = f"{unique_id}.png"
        entry = plan.entries.get(name)
        existed = _unlink_entry(entry, folder, fm_user_dir)
        if existed or published is not None:
            withdrawn.add(image_id)
    return withdrawn


def _unlink_entry(entry: os.DirEntry[str] | None, folder: Path, fm_user_dir: Path) -> bool:
    if entry is None:
        return False
    path = folder / entry.name
    _guard(path, fm_user_dir)
    if not (entry.is_file() or entry.is_symlink()):
        return False
    path.unlink(missing_ok=True)
    return True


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
