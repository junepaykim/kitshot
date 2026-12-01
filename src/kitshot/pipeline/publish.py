"""Publish portraits only inside <FM27 user dir>/graphics/kitshot/<career key>/.

Each pack has <unique_id>.png portraits and config.xml mappings for numeric and r- IDs.
Portrait height is the group's published size; non-3:4 masters are cropped centrally.
FM27 loads changes on Reload Skin or restart.

Before Phase 17o the packs were in graphics/facegen/. The next publish of the active pack
writes every picture into graphics/kitshot/ (the stored published paths no longer match),
then removes that old folder of ours (`remove_legacy_packs`).

Never draw and existing native or external pictures suppress Kitshot's pack copy and both
aliases while retaining its master. Publication checks the person, pin and photo index each
time, including after they leave a club or disappear from the latest roster.

Newgen IDs repeat across careers, so only the career with the newest save maps pictures.
Other packs keep their PNGs with empty mappings. `publish_pack` and `publish_active` hold
`publish_lock` to serialize worker/sync writes. Under it they write the pictures that are due
first (`stage_pictures`, each chunk recorded in a short transaction), then bring the pack in
line in one transaction that holds SQLite's write lock only for checks and mappings. Every path
is checked before writing or deleting; atomic replacement and skipping unchanged files make
publishing idempotent.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.classify import portrait_protection, whys_from_json
from kitshot.core.settings_values import ASPECTS
from kitshot.persistence import image_checks, masks, publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.platform import native
from kitshot.platform.locking import file_lock
from kitshot.render.picture import ASPECT, Box, aspect_box, crop_to_aspect, published_size

if TYPE_CHECKING:
    from kitshot.core.settings_values import Settings

RELOAD_HINT = "In FM27: Settings -> Reload Skin (스킨 다시 불러오기) to load the pictures."


class PublishError(RuntimeError):
    """Publishing needs a valid destination under FM27's graphics/kitshot/."""


class FolderNotSetError(PublishError):
    """FM27's user folder is neither set nor found: there is nowhere to publish to."""

    def __init__(self) -> None:
        from kitshot.persistence.settings import folder_not_set_message

        super().__init__(folder_not_set_message())


PACKS = "kitshot"
"""Our folder in FM27's graphics folder (AGENTS.md rule 2)."""
CUSTOM_PACK = "!Kitshot_Custom"
"""The first pack inside graphics/kitshot/, showing only the active career's custom pictures."""
LEGACY_PACKS = "facegen"
"""Our folder's name before Phase 17o: removed once the active pack is in PACKS."""


def packs_root(fm_user_dir: Path) -> Path:
    return fm_user_dir / "graphics" / PACKS


def legacy_packs_root(fm_user_dir: Path) -> Path:
    return fm_user_dir / "graphics" / LEGACY_PACKS


def pack_dir(fm_user_dir: Path, career_key: str) -> Path:
    """This career's pack folder. Refuses any key that would leave graphics/kitshot/."""
    root = packs_root(fm_user_dir)
    if (
        not career_key
        or career_key in (".", "..")
        or career_key.casefold() == CUSTOM_PACK.casefold()
        or any(c in career_key for c in "/\\:")
    ):
        raise PublishError(f"bad career key {career_key!r}")
    folder = root / career_key
    _guard(folder, fm_user_dir)
    return folder


def _guard(path: Path, fm_user_dir: Path) -> None:
    # Resolve the configured FM directory, then keep writes under its graphics/kitshot/.
    root = packs_root(fm_user_dir.resolve())
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise PublishError(f"refusing to write outside {root}: {path}")


def config_xml(ids: Iterable[int], *, custom_names: Mapping[int, str] | None = None) -> str:
    """Map each picture in both FM person namespaces.

    Database people use the numeric ID; generated players and staff use ``r-<ID>``.
    The save adapter does not expose an authoritative graphics-ID flag, and the
    eligibility ``is_newgen`` flag is not one (staff can be first seen mid-career).
    Keep both aliases to the same PNG rather than guess from age, role or ID range.
    Both records point to the same filename, including content-versioned custom pictures.
    """
    records = "".join(
        f'\t\t<record from="{custom_names[i] if custom_names else i}"'
        f' to="graphics/pictures/person/{prefix}{i}/portrait"/>\n'
        for i in sorted(set(ids))
        for prefix in ("", "r-")
    )
    return (
        "<record>\n"
        '\t<boolean id="preload" value="false"/>\n'
        '\t<boolean id="amap" value="false"/>\n'
        '\t<list id="maps">\n'
        f"{records}"
        "\t</list>\n"
        "</record>\n"
    )


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.part")
    # The publish lock is held. Discard any interrupted write before opening a fresh file.
    tmp.unlink(missing_ok=True)
    stream = tmp.open("xb")
    try:
        with stream:
            stream.write(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _published_png(path: Path) -> bool:
    from PIL import Image

    if not path.is_file() or _is_link(path):
        return False
    try:
        with Image.open(path) as picture:
            if picture.format != "PNG":
                return False
            picture.verify()
    except OSError as exc:
        if exc.errno is not None:
            raise
        return False
    except SyntaxError:
        return False
    return True


def _repair_officer_pack(
    conn: sqlite3.Connection, career_id: int, folder: Path, fm_user_dir: Path
) -> None:
    """Finish the press officer ID correction before staging pictures at the new paths."""
    pending = "SELECT 1 FROM press_officer_pack_repairs WHERE career_id = ?"
    if conn.execute(pending, (career_id,)).fetchone() is None:
        return
    if _is_link(folder):
        raise PublishError(f"refusing to move press officer portraits in a linked pack: {folder}")
    with nullcontext() if conn.in_transaction else transaction(conn):
        repairs = conn.execute(
            "SELECT r.old_uid, r.new_uid, i.id, i.unique_id, i.is_current, i.published_path"
            " FROM press_officer_pack_repairs r JOIN images i ON i.id = r.image_id"
            " AND i.career_id = r.career_id WHERE r.career_id = ? ORDER BY r.old_uid DESC",
            (career_id,),
        ).fetchall()
        for row in repairs:
            old = folder / f"{row['old_uid']}.png"
            if row["published_path"] != str(old):
                continue
            _guard(old, fm_user_dir)
            claims = conn.execute(
                "SELECT i.published_path, r.image_id AS moving_here FROM images i"
                " LEFT JOIN press_officer_pack_repairs r ON r.image_id = i.id"
                " AND r.career_id = i.career_id AND r.new_uid = i.unique_id"
                " WHERE i.career_id = ? AND i.is_current = 1 AND i.id != ?"
                " AND (i.unique_id = ? OR i.published_path = ?)",
                (career_id, row["id"], row["old_uid"], str(old)),
            ).fetchall()
            # With adjacent officers the lower one is moving into this slot. The higher
            # officer moves out first, but after a rollback the slot may already hold its
            # new owner's picture. Leave it there when the higher one's destination exists.
            can_move = all(c["moving_here"] and c["published_path"] != str(old) for c in claims)
            published = None
            if row["is_current"] and row["unique_id"] == row["new_uid"]:
                dest = folder / f"{row['new_uid']}.png"
                _guard(dest, fm_user_dir)
                # A user may already have renamed the PNG, or an interrupted publish may
                # have moved it before its database transaction committed.
                other = conn.execute(
                    "SELECT 1 FROM images WHERE career_id = ? AND is_current = 1"
                    " AND id != ? AND published_path = ?",
                    (career_id, row["id"], str(dest)),
                ).fetchone()
                if other is None and not _is_link(dest):
                    if _published_png(dest):
                        published = str(dest)
                    elif can_move and _published_png(old):
                        old.replace(dest)
                        published = str(dest)
            if not claims and not _is_link(old) and old.is_file():
                old.unlink()
            conn.execute(
                "UPDATE images SET published_path = ? WHERE id = ?", (published, row["id"])
            )
        conn.execute("DELETE FROM press_officer_pack_repairs WHERE career_id = ?", (career_id,))
        mark_pictures_changed(conn, career_id)


def write_config(
    folder: Path,
    ids: Iterable[int],
    fm_user_dir: Path,
    *,
    custom_names: Mapping[int, str] | None = None,
) -> bool:
    """Write config.xml if its content would change. Returns whether it was written."""
    path = folder / "config.xml"
    _guard(path, fm_user_dir)
    text = config_xml(ids, custom_names=custom_names).encode("utf-8")
    if path.is_file() and path.read_bytes() == text:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, text)
    return True


_CHUNK = 8
"""Pictures the Rust encoder takes at once: enough to keep the cores busy, few enough that
the decoded masters (about 7 MB each) stay small in memory."""


def published_bytes(
    master: Path,
    long_edge: int,
    aspect: str = "3:4",
    *,
    mask: Path | None = None,
    rust: bool = True,
) -> bytes:
    """The master in its shape (`aspect`: a 3:4 portrait or a 1:1 square) `long_edge` pixels
    high, as PNG bytes.

    The Rust encoder is used when it is built (see `published_pictures`), unless `rust` is
    False.
    """
    ratio = ASPECTS[aspect]
    if mask is not None:
        if rust and native.ext is not None and hasattr(native.ext, "encode_cutout"):
            return native.ext.encode_cutout(
                master, mask, _crop_box(master, ratio), published_size(long_edge, ratio)
            )
        return _pillow_bytes(master, long_edge, ratio, mask=mask)
    if rust and native.ext is not None:
        return native.ext.encode_portrait(
            master, _crop_box(master, ratio), published_size(long_edge, ratio)
        )
    return _pillow_bytes(master, long_edge, ratio)


def published_pictures(
    items: Sequence[tuple[Path, int] | tuple[Path, int, str]], *, rust: bool = True
) -> Iterator[bytes]:
    """`published_bytes` for each (master, long edge[, shape]), in order; 3:4 by default.

    With the Rust extension (native.py), a chunk of pictures at a time is decoded, cropped,
    scaled with Lanczos-3 and saved as an optimised 8-bit RGB PNG on all cores. Without it,
    Pillow does the same one picture at a time. The pictures are not byte-identical: on the
    58 real masters, 99.98% of channel values were within one level of Pillow's (fixed-point
    rounding), and a few pixels on hard edges differed by up to 15, because the Rust resize
    runs its vertical pass before the horizontal one and so clips Lanczos's overshoot at a
    different stage (docs/research.md). The quality and content checks look at the master,
    not at this copy.
    """
    shaped = [(item[0], item[1], ASPECTS[item[2] if len(item) > 2 else "3:4"]) for item in items]
    if not rust or native.ext is None:
        for master, long_edge, ratio in shaped:
            yield _pillow_bytes(master, long_edge, ratio)
        return
    for start in range(0, len(shaped), _CHUNK):
        jobs = [
            (m, _crop_box(m, ratio), published_size(e, ratio))
            for m, e, ratio in shaped[start : start + _CHUNK]
        ]
        yield from native.ext.encode_portraits(jobs)


def _crop_box(master: Path, ratio: tuple[int, int] = ASPECT) -> Box:
    """The box of the master in its shape, from its header alone."""
    from PIL import Image

    with Image.open(master) as im:
        return aspect_box(im.width, im.height, ratio)


def _pillow_bytes(
    master: Path, long_edge: int, ratio: tuple[int, int] = ASPECT, *, mask: Path | None = None
) -> bytes:
    """The Python version of the encoder."""
    import io

    from PIL import Image

    with Image.open(master) as im:
        img = im.convert("RGB")
    if mask is not None:
        with Image.open(mask) as matte:
            if matte.size != img.size:
                raise ValueError("mask dimensions differ from the master")
            img.putalpha(matte.convert("L"))
    img = crop_to_aspect(img, ratio)
    size = published_size(long_edge, ratio)
    if img.size != size:
        # Pillow premultiplies RGBA before Lanczos filtering and restores straight alpha.
        img = img.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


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
    legacy_removed: bool = False
    """Our pack folder from before Phase 17o (graphics/facegen/) was just removed."""
    facepack_kept: int = 0
    """People whose Kitshot portrait is left out in favor of an external facepack."""
    withdrawn: int = 0
    """Kitshot copies removed because the generated portrait can no longer be published."""

    @property
    def changed(self) -> bool:
        return bool(
            self.written
            or self.config_changed
            or self.deactivated
            or self.legacy_removed
            or self.withdrawn
        )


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


def stage_pictures(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    background: str = "studio",
) -> frozenset[int]:
    """Write the career's pictures that are not in place yet, outside any long transaction;
    returns the IDs of the images written and recorded.

    The caller holds `publish_lock` and no transaction. Encoding takes up to 0.4 s a picture
    without the Rust encoder, and a whole pack can be due at once (1490 pictures after the
    Phase 17o move): inside the publish transaction that held SQLite's write lock for ten
    minutes, and syncs waiting behind it failed after their busy timeout (2026-11-25). Each
    chunk is recorded in a short transaction of its own, and only while its row still asks for
    the picture that was written: one picked or restored meanwhile stays due, and
    `publish_career` puts it in place. Files written but not recorded (an error in the chunk)
    are written again by the next publish.
    """
    assert not conn.in_transaction, "staging records each chunk in a transaction of its own"
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    plan = _plan(
        conn, career_id, folder, fm_user_dir, sizes, data_dir, ignore_at_my_club, background
    )
    if not plan.outstanding:
        return frozenset()
    folder.mkdir(parents=True, exist_ok=True)
    recorded: set[int] = set()
    chunk: list[_Outstanding] = []

    def record() -> None:
        with transaction(conn):
            now = {
                item.image_id
                for item in chunk
                if conn.execute(
                    "UPDATE images SET published_path = ?, published_background = ? WHERE id = ? AND is_current = 1"
                    " AND master_path IS ? AND group_name IS ? AND aspect IS ?",
                    (
                        str(item.dest),
                        item.background,
                        item.image_id,
                        item.master_path,
                        item.group,
                        item.aspect,
                    ),
                ).rowcount
            }
            if now:
                mark_pictures_changed(conn, career_id)
        recorded.update(now)
        chunk.clear()

    for item, data in _encoded(plan.outstanding):
        _write_atomic(item.dest, data)
        chunk.append(item)
        if len(chunk) == _CHUNK:
            record()
    if chunk:
        record()
    return frozenset(recorded)


_CUSTOM_NAME = re.compile(r"[0-9]+-[a-f0-9]{64}")


def _prepare_custom(
    conn: sqlite3.Connection, career_id: int, fm_user_dir: Path
) -> tuple[dict[int, str], set[str]]:
    """Stage missing custom PNGs without a long write transaction when restoring a pack."""
    folder = packs_root(fm_user_dir) / CUSTOM_PACK
    names = {
        uid: f"{uid}-{digest}"
        for uid, digest in conn.execute(
            "SELECT unique_id, digest FROM custom_portraits WHERE career_id = ?", (career_id,)
        )
    }
    if not names and not folder.exists():
        return {}, set()
    _guard(folder, fm_user_dir)
    if _is_link(folder):
        raise PublishError(f"refusing to write to a linked custom pack: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for uid, name in names.items():
        if not _CUSTOM_NAME.fullmatch(name):
            raise PublishError(f"invalid digest for custom portrait {uid}")
        dest = folder / f"{name}.png"
        if _is_link(dest):
            raise PublishError(f"refusing a linked custom picture: {dest}")
        if not dest.is_file():
            _guard(dest, fm_user_dir)
            # The row can change while staging, before SQLite's write lock is taken.
            row = conn.execute(
                "SELECT png FROM custom_portraits WHERE career_id=? AND unique_id=? AND digest=?",
                (career_id, uid, name.partition("-")[2]),
            ).fetchone()
            if row is not None:
                _write_atomic(dest, row[0])
                written.add(name)
    return names, written


def _publish_custom(
    conn: sqlite3.Connection, career_id: int, fm_user_dir: Path, staged: Collection[str]
) -> tuple[int, int, bool, int]:
    """Switch both aliases together, then remove old content-versioned PNGs."""
    names, written = _prepare_custom(conn, career_id, fm_user_dir)
    folder = packs_root(fm_user_dir) / CUSTOM_PACK
    if not names and not folder.exists():
        return 0, 0, False, 0
    changed = write_config(folder, names, fm_user_dir, custom_names=names)
    current = set(names.values())
    removed = 0
    for path in folder.glob("*.png"):
        if _CUSTOM_NAME.fullmatch(path.stem) and path.stem not in current:
            _guard(path, fm_user_dir)
            path.unlink()
            removed += 1
    conn.execute(
        "UPDATE custom_portraits SET published=1 WHERE career_id=? AND published=0", (career_id,)
    )
    return len(written | current.intersection(staged)), len(names), changed, removed


def publish_career(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    fm_user_dir: Path,
    sizes: dict[str, int],
    *,
    data_dir: Path,
    ignore_at_my_club: bool = False,
    background: str = "studio",
    active: bool = True,
    staged: Collection[int] = (),
    staged_custom: Collection[str] = (),
) -> PublishReport:
    """Bring the career's pack in line with its current pictures.

    `sizes` maps group to published size (the picture's height) in pixels. A picture already
    published to its place is left alone; config.xml is rewritten only if the mapping changes.
    A pack that is not `active` gets its pictures but a config.xml that maps nothing.
    `staged` are images `stage_pictures` wrote for this publish: in place now, counted as
    written.
    """
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    plan = _plan(
        conn, career_id, folder, fm_user_dir, sizes, data_dir, ignore_at_my_club, background
    )
    if plan.outstanding:
        folder.mkdir(parents=True, exist_ok=True)
    for item, data in _encoded(plan.outstanding):
        _write_atomic(item.dest, data)
        conn.execute(
            "UPDATE images SET published_path = ?, published_background = ? WHERE id = ?",
            (str(item.dest), item.background, item.image_id),
        )
    withdrawn = _withdraw(conn, plan.kept, folder, fm_user_dir)
    if plan.outstanding or withdrawn:
        mark_pictures_changed(conn, career_id)
    restaged = len(set(plan.in_place).intersection(staged))
    shown = plan.mapped if active else ()
    config_changed = (
        write_config(folder, shown, fm_user_dir) if plan.mapped or folder.exists() else False
    )
    custom_written, custom_count, custom_changed, custom_removed = (
        _publish_custom(conn, career_id, fm_user_dir, staged_custom) if active else (0, 0, False, 0)
    )
    return PublishReport(
        folder,
        len(plan.outstanding) + restaged + custom_written,
        len(plan.in_place) - restaged + custom_count - custom_written,
        plan.missing,
        config_changed or custom_changed,
        len(shown) + custom_count,
        active,
        facepack_kept=plan.facepack_kept,
        withdrawn=withdrawn + custom_removed,
    )


def deactivate_packs(fm_user_dir: Path, keep: str | None) -> tuple[str, ...]:
    """Make every pack but `keep` map nothing; their pictures stay. Returns those changed.

    Only folders under graphics/kitshot/ that have a config.xml are touched.
    """
    root = packs_root(fm_user_dir)
    if not root.is_dir():
        return ()
    changed = []
    for folder in sorted(root.iterdir()):
        if (
            (keep is not None and folder.name in (keep, CUSTOM_PACK))
            or folder.is_symlink()
            or not folder.is_dir()
        ):
            continue
        if (folder / "config.xml").is_file() and write_config(folder, (), fm_user_dir):
            changed.append(folder.name)
    return tuple(changed)


def remove_packs(fm_user_dir: Path, data_dir: Path) -> bool:
    """Delete graphics/kitshot/ and everything in it, which the uninstaller offers: FM27
    shows its own photos again from its next start or Reload Skin. Our folder from before
    Phase 17o, graphics/facegen/, goes too. Nothing else in graphics/ is touched (AGENTS.md
    rule 2). False when there was nothing to remove. A later publish writes every picture
    again, as their files are gone.

    Refuses (PublishError) when FM27's graphics folder leads elsewhere (a junction or a
    symbolic link): publishing refuses to write there too, so a folder of ours found there
    is not ours. A link or junction with our name is removed, not what it leads to."""
    with publish_lock(data_dir):
        removed = _remove_root(packs_root(fm_user_dir), fm_user_dir)
        return _remove_root(legacy_packs_root(fm_user_dir), fm_user_dir) or removed


def remove_legacy_packs(fm_user_dir: Path) -> bool:
    """Delete our pack folder from before Phase 17o (graphics/facegen/), as `remove_packs`
    would; False when there is none. Callers hold `publish_lock` and have just published the
    active pack into graphics/kitshot/."""
    return _remove_root(legacy_packs_root(fm_user_dir), fm_user_dir)


def _remove_root(root: Path, fm_user_dir: Path) -> bool:
    if not root.exists() and not _is_link(root):
        return False
    graphics, expected = root.parent, fm_user_dir.resolve() / "graphics"
    if graphics.resolve() != expected:
        raise PublishError(
            f"refusing to delete outside {expected}: {graphics} leads to {graphics.resolve()}"
        )
    if _is_link(root):
        root.unlink()
        return True
    shutil.rmtree(root)
    return True


def _is_link(path: Path) -> bool:
    """A symbolic link or (on Windows) a junction: removing it leaves what it leads to."""
    return path.is_symlink() or path.is_junction()


@contextmanager
def publish_lock(data_dir: Path) -> Iterator[None]:
    """One writer of FM27's packs at a time, across threads and processes.

    Take it before any database transaction that publishing runs in, never inside one.
    """
    with file_lock(data_dir / "publish.lock"):
        yield


def _fm_user_dir(settings: Settings) -> Path:
    fm_user_dir = settings.paths.fm_user_dir
    if fm_user_dir is None:
        raise FolderNotSetError()
    return fm_user_dir


@dataclass(frozen=True, slots=True)
class _Staged:
    images: frozenset[int] = frozenset()
    custom: frozenset[str] = frozenset()
    worker_generation: int | None = None


def _stage(
    conn: sqlite3.Connection, settings: Settings, career_id: int, career_key: str
) -> _Staged:
    """Stage both kinds of pictures for this career before the publish transaction."""
    generation = publication.worker_generation(conn, career_id)
    images = stage_pictures(
        conn,
        career_id,
        career_key,
        _fm_user_dir(settings),
        settings.groups.published_sizes(),
        data_dir=settings.paths.data_dir,
        background=settings.picture.background,
        ignore_at_my_club=settings.facepacks.ignore_at_my_club,
    )
    custom = set()
    if active_career_id(conn) == career_id:
        _, custom = _prepare_custom(conn, career_id, _fm_user_dir(settings))
    return _Staged(images, frozenset(custom), generation)


def _publish_locked(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    active: bool,
    staged: _Staged,
) -> PublishReport:
    """The pack brought in line inside the publish transaction: pictures staged before it are
    already in place, so it reads, checks and writes mappings, and writes only pictures that
    became due since."""
    fm_user_dir = _fm_user_dir(settings)
    report = publish_career(
        conn,
        career_id,
        career_key,
        fm_user_dir,
        settings.groups.published_sizes(),
        data_dir=settings.paths.data_dir,
        background=settings.picture.background,
        ignore_at_my_club=settings.facepacks.ignore_at_my_club,
        active=active,
        staged=staged.images,
        staged_custom=staged.custom,
    )
    if active:
        report = replace(report, deactivated=deactivate_packs(fm_user_dir, career_key))
    if staged.worker_generation is not None:
        publication.clear_worker_due(conn, career_id, staged.worker_generation)
    return report


def _remove_legacy_after_publish(report: PublishReport, settings: Settings) -> PublishReport:
    """`remove_legacy_packs` once the active pack is in place and committed, still under the
    publish lock but outside the transaction: removing a whole old pack takes a while. A
    failure is only logged: the new pack is published, and the next publish tries again."""
    if not report.active:
        return report
    fm_user_dir = _fm_user_dir(settings)
    try:
        removed = remove_legacy_packs(fm_user_dir)
    except (OSError, PublishError) as exc:
        logging.getLogger("kitshot").warning(
            "the old pack folder %s could not be removed: %s", legacy_packs_root(fm_user_dir), exc
        )
        return report
    return replace(report, legacy_removed=removed)


def publish_pack(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int,
    career_key: str,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport:
    """Publish one career's pictures. If it is active, unmap every other career's pack.

    The pictures are written first, outside the transaction (`stage_pictures`); the
    transaction then holds SQLite's write lock only to check them and write the mappings."""
    with publish_lock(settings.paths.data_dir):
        if read_settings is not None:
            settings = read_settings()
        staged = _stage(conn, settings, career_id, career_key)
        with transaction(conn):
            if read_settings is not None:
                settings = read_settings()
            active = active_career_id(conn) == career_id
            report = _publish_locked(
                conn, settings, career_id, career_key, active=active, staged=staged
            )
        return _remove_legacy_after_publish(report, settings)


def publish_active(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    read_settings: Callable[[], Settings] | None = None,
) -> PublishReport | None:
    """Show FM27 the active career's pack and no other; None if there is no career yet.

    Run after every sync: a save from another career switches the pack. Its pictures are
    written first, outside the transaction, as in `publish_pack`.
    """

    def active_career() -> sqlite3.Row | None:
        return conn.execute(
            "SELECT id, key FROM careers WHERE id = ?", (active_career_id(conn),)
        ).fetchone()

    with publish_lock(settings.paths.data_dir):
        before = active_career()
        staged = _Staged()
        if before is not None:
            current = read_settings() if read_settings is not None else settings
            staged = _stage(conn, current, before["id"], before["key"])
        with transaction(conn):
            row = active_career()
            if row is None:
                return None
            # Settings edits and career changes cannot race the writer while it applies and
            # acknowledges the committed sync. An ordinary worker publishing an older job
            # does not acknowledge this marker with its own snapshot of the settings. A
            # career that became active while pictures were staged has its own written here.
            if read_settings is not None:
                settings = read_settings()
            if before is None or row["id"] != before["id"]:
                staged = _Staged(worker_generation=publication.worker_generation(conn, row["id"]))
            report = _publish_locked(
                conn, settings, row["id"], row["key"], active=True, staged=staged
            )
            publication.finish(conn)
        return _remove_legacy_after_publish(report, settings)


def unpublish(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    unique_id: int,
    fm_user_dir: Path | None,
    *,
    active: bool = True,
    ignore_at_my_club: bool = False,
    data_dir: Path | None = None,
) -> bool:
    """Remove a player's published picture and mapping; FM27 then shows its own photo again.

    The picture stops being current; the master and the database history are kept. The
    planner would queue an eligible player again, so the UI's "remove picture"
    pairs this with a "never" pin. A pack that is not `active` keeps mapping nothing.
    Returns whether anything was removed. Callers hold `publish_lock`. Raises
    FolderNotSetError without FM27's folder, before anything changes.
    """
    if fm_user_dir is None:
        raise FolderNotSetError()
    folder = pack_dir(fm_user_dir, career_key)
    _repair_officer_pack(conn, career_id, folder, fm_user_dir)
    dest = folder / f"{unique_id}.png"
    _guard(dest, fm_user_dir)
    existed = dest.is_file()
    dest.unlink(missing_ok=True)
    conn.execute(
        "UPDATE images SET published_path = NULL, is_current = 0"
        " WHERE career_id = ? AND unique_id = ?",
        (career_id, unique_id),
    )
    ids = [
        r["unique_id"]
        for r in _current_pictures(conn, career_id, published_only=True)
        if not _withheld_reason(r, ignore_at_my_club, data_dir)
    ]
    changed = write_config(folder, ids if active else (), fm_user_dir) if folder.exists() else False
    return existed or changed
