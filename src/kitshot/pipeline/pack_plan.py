"""Publication eligibility, protection/QC checks and pack diff planning (Hard Rule 3).

Never-draw pins, failed QC evidence, custom overrides and existing native or external
pictures suppress Kitshot's pack copy while retaining its master. Every publication pass
re-evaluates each current picture against person, pin, QC and photo records.

With the 건조폼 background each picture uses its recorded card style. The "gunzo:<key>"
identifies the style-specific composition inputs, so a changed name, legacy frame colour,
or crop can be published again from the same master.
"""

from __future__ import annotations

import json
import os
import sqlite3
import struct
from collections.abc import Collection, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from kitshot.core.card import CARD_TEXT_KEY, GUNZO, CardSpec, CardStyle, background_kind
from kitshot.core.classify import portrait_protection, whys_from_json
from kitshot.core.kit_values import KitTable
from kitshot.core.settings_values import MASKED_BACKGROUNDS
from kitshot.persistence import image_checks, masks
from kitshot.pipeline.cards import card_kits, card_spec, selected_render
from kitshot.pipeline.pack_encoding import card_bytes, published_bytes, published_pictures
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
    background: str
    """What is written: "studio", "cutout" or a card's "gunzo:<key>"."""
    card: CardSpec | None = None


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
        " i.version, i.seed, i.render, i.model, i.prompt, i.negative_prompt, i.apply_seq,"
        " EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id) AS custom,"
        f" CASE WHEN {image_checks.PASSED_SQL} THEN i.check_result END AS accepted_check,"
        " i.published_background, m.status AS mask_status, m.source_sha256,"
        " CASE WHEN m.status='done' THEN m.mask_path END AS mask_path,"
        " m.source_size, m.source_mtime_ns,"
        " p.pin, p.present, p.at_my_club, p.group_name AS player_group, p.why,"
        " p.name AS person_name, p.club_id AS person_club,"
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
    row: sqlite3.Row,
    ignore_at_my_club: bool,
    data_dir: Path | None,
    ignore_everywhere: bool = False,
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
        facepack=bool(row["facepack"]),
        photo=bool(row["game"]),
        ignore_everywhere=ignore_everywhere,
    )


def withheld_reason(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    ignore_at_my_club: bool,
    data_dir: Path,
    *,
    ignore_everywhere: bool = False,
) -> str | None:
    """Return the publication restriction on this person's current AI picture, if any."""
    row = _current_pictures(conn, career_id, selected=(uid,)).fetchone()
    if row is None:
        return None
    return _withheld_reason(row, ignore_at_my_club, data_dir, ignore_everywhere)


def publication_needs_reconciliation(
    conn: sqlite3.Connection,
    career_id: int,
    ignore_at_my_club: bool,
    *,
    selected: Collection[int] | None = None,
    data_dir: Path | None = None,
    ignore_everywhere: bool = False,
) -> bool:
    """On startup check already published copies for withdrawals. After a pin action,
    check the selected people for both withdrawals and restorations of their masters.
    """
    rows = _current_pictures(conn, career_id, published_only=selected is None, selected=selected)
    for row in rows:
        reason = _withheld_reason(row, ignore_at_my_club, data_dir, ignore_everywhere)
        if reason != "custom" and (row["published_path"] is not None) != (reason is None):
            return True
    return False


@lru_cache(maxsize=16384)
def _png_background(path: Path, file_key: tuple[int, int, int]) -> str | None:
    """ "studio", "cutout" or "gunzo" for a published PNG, from its first chunks. Both encoders
    write 8-bit RGB or RGBA; a card is RGBA with CARD_TEXT_KEY before its image data. Cache by
    the atomic replacement's stat.

    Windows DirEntry.stat().st_ino can be zero, leaving st_size and st_mtime_ns as the key.
    """
    with path.open("rb") as stream:
        header = stream.read(4096)
    if len(header) < 33 or not header.startswith(_PNG_START) or header[24] != 8:
        return None
    if header[25] != 6:
        return "studio" if header[25] == 2 else None
    at = 33  # past the signature and IHDR
    while at + 8 <= len(header):
        length, kind = struct.unpack_from(">I4s", header, at)
        if kind == b"IDAT":
            break
        if kind == b"tEXt" and header[at + 8 : at + 8 + len(_CARD_TEXT)] == _CARD_TEXT:
            return GUNZO
        at += 12 + length
    return "cutout"


_PNG_START = bytes.fromhex("89504e470d0a1a0a0000000d49484452")
_CARD_TEXT = CARD_TEXT_KEY.encode("latin-1") + b"\0"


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
    path: Path, kind: str, check_file: bool, entries: dict[str, os.DirEntry[str]]
) -> bool:
    """Whether the PNG is there and, when `check_file`, of the `kind` its row records."""
    entry = entries.get(path.name) or entries.get(path.name.casefold())
    if not check_file:
        return entry is not None and entry.is_file()
    if entry is None:
        return False
    try:
        stat = entry.stat()
        actual_path = path.with_name(entry.name)
        key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return _png_background(actual_path, key) == kind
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
    install_dir: Path | None = None,
    ignore_everywhere: bool = False,
) -> _Plan:
    in_place: list[int] = []
    missing: list[int] = []
    mapped: list[int] = []
    outstanding: list[_Outstanding] = []
    kept: list[tuple[int, int, str | None]] = []
    facepack_kept = 0
    cards = background == GUNZO
    kits: KitTable | None = card_kits(data_dir, install_dir) if cards else None
    entries = _folder_entries(folder)
    remaining = {
        uid
        for name in entries
        if name.endswith(".png") and (uid := name[:-4].removeprefix("r-")).isdecimal()
    }
    pictures = tuple(_current_pictures(conn, career_id))
    for r in pictures:
        remaining.discard(str(r["unique_id"]))
        if reason := _withheld_reason(r, ignore_at_my_club, data_dir, ignore_everywhere):
            if reason == "custom":
                continue  # Keep a valid generated copy for when the user clears the override.
            kept.append((r["id"], r["unique_id"], r["published_path"]))
            facepack_kept += reason == "facepack"
            continue
        dest = folder / f"{r['unique_id']}.png"
        mask = None
        if background in MASKED_BACKGROUNDS and r["mask_path"]:
            mask = masks.verified_mask(
                data_dir,
                r["master_path"],
                r["source_sha256"],
                r["mask_path"],
                r["source_size"],
                r["source_mtime_ns"],
            )
        master = Path(r["master_path"]) if r["master_path"] else None
        if master is not None and not master.is_absolute():
            master = data_dir / master
        card = (
            card_spec(
                r["person_name"],
                r["person_club"],
                kits,
                published_background=r["published_background"],
                render=selected_render(r, check_field="accepted_check"),
                master=master,
                mask=mask,
            )
            if cards
            else None
        )
        if card is not None and card.style == CardStyle.CLASSIC:
            # The matte supplies crop geometry only. Classic cards retain the photograph.
            mask = None
        if card is not None:
            actual = card.published_background(mask is not None)
        else:
            actual = "cutout" if mask is not None else "studio"
        # A crash can occur after replacing the numeric PNG and before SQLite records
        # which variant was written. Check the file when the portrait has had mask work or
        # anything but the studio picture is, or was, published.
        recorded = r["published_background"]
        check_file = r["mask_status"] is not None or cards or background_kind(recorded) != "studio"
        entry = entries.get(dest.name)
        recorded_here = r["published_path"] == str(dest) or (
            entry is not None and r["published_path"] == str(dest.with_name(entry.name))
        )
        if (
            recorded_here
            and recorded == actual
            and _published_file_matches(dest, background_kind(actual), check_file, entries)
        ):
            in_place.append(r["id"])
            mapped.append(r["unique_id"])
            continue
        if master is None or not master.is_file():
            missing.append(r["unique_id"])
            continue
        _guard(dest, fm_user_dir)
        size = sizes[r["group_name"]]
        outstanding.append(
            _Outstanding(
                r["id"],
                master,
                dest,
                size,
                r["aspect"],
                r["master_path"],
                r["group_name"],
                mask,
                actual,
                card,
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
    """Withdraw both possible filenames for a known slot, even after interrupted staging."""
    withdrawn: set[int] = set()
    for image_id, unique_id, published in plan.kept:
        existed = _unlink_slot(plan.entries, unique_id, folder, fm_user_dir)
        if existed or published is not None:
            withdrawn.add(image_id)
    return withdrawn


def _unlink_slot(
    entries: dict[str, os.DirEntry[str]], uid: int, folder: Path, fm_user_dir: Path
) -> bool:
    removed = False
    for name in (f"{uid}.png", f"r-{uid}.png"):
        if entry := entries.get(name):
            path = folder / entry.name
            _guard(path, fm_user_dir)
            if entry.is_file() or entry.is_symlink():
                path.unlink(missing_ok=True)
                removed = True
    return removed


def _encoded(
    items: Sequence[_Outstanding], data_dir: Path
) -> Iterator[tuple[_Outstanding, bytes, str | None]]:
    """Each picture with its published bytes, encoded together so the Rust encoder can work on
    several at once. Cards and cutouts are encoded one at a time."""

    def way(item: _Outstanding) -> str:
        return "card" if item.card is not None else "mask" if item.mask is not None else "plain"

    for kind, group in groupby(items, key=way):
        if kind == "plain":
            batch = list(group)
            pictures = published_pictures([(i.master, i.size, i.aspect) for i in batch])
            for item, data in zip(batch, pictures, strict=True):
                yield item, data, None
            continue
        for item in group:
            # A mask is named for its source file. Capture its own byte digest
            # under the writer's lock so the recipe and encoder see the same matte.
            with masks.output_lock(data_dir) if item.mask else nullcontext():
                mask_sha = masks.digest(item.mask) if item.mask else None
                if item.card is not None:
                    data = card_bytes(
                        item.master, item.size, item.aspect, item.card, mask=item.mask
                    )
                else:
                    data = published_bytes(item.master, item.size, item.aspect, mask=item.mask)
            yield item, data, mask_sha
