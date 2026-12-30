"""Bind generated thumbnail URLs to the selected rendition in one application instance."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from kitshot.core.card import GUNZO, CardSpec
from kitshot.core.kit_values import KitTable
from kitshot.core.settings_values import MASKED_BACKGROUNDS
from kitshot.persistence import db, image_checks, masks
from kitshot.pipeline.cards import card_kits, card_spec

if TYPE_CHECKING:
    from kitshot.core.settings_values import Settings
    from kitshot.web.dependencies import AppDependencies


@dataclass(frozen=True)
class Rendition:
    source: Path
    mask: Path | None
    card: tuple[CardSpec, str] | None
    scope: str
    revision: str
    disk_revision: str
    stamps: tuple[tuple[int, ...], tuple[int, ...] | None]
    verified: bool

    def token(self, size: int) -> str:
        prefix = "t1" if self.verified else "u1"
        return f"{prefix}-{self.scope}.{self.revision}-{size}"

    def url(self, image_id: int, size: int) -> str:
        return f"/pictures/{image_id}?size={size}&v={self.token(size)}"

    def files_match(self) -> bool:
        try:
            return self.stamps == (_stamp(self.source), _stamp(self.mask) if self.mask else None)
        except OSError:
            return False


def _stamp(path: Path) -> tuple[int, ...]:
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or _reparse(st):
        raise FileNotFoundError(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _reparse(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _directory(path: Path) -> bool:
    st = path.lstat()
    return stat.S_ISDIR(st.st_mode) and not _reparse(st)


class _PagePaths:
    """Probe each parent once. Links use the conditional path with full resolution."""

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir.resolve()
        self.directories = {self.root: True}

    def _inside(self, directory: Path) -> bool:
        if directory not in self.directories:
            self.directories[directory] = self._inside(directory.parent) and _directory(directory)
        return self.directories[directory]

    def file(self, name: str, folder: str) -> Path:
        relative = Path(name)
        if relative.anchor or ".." in relative.parts or relative.parts[:1] != (folder,):
            raise ValueError("Invalid portrait path")
        path = self.root / relative
        if not self._inside(path.parent):
            raise ValueError("Linked portrait directory")
        return path


# Framing may decode a master and matte. Retain only the small resolved specs, keyed
# by the exact file stamps, relevant kit and selected provenance, across page requests.
_CARD_CACHE_LIMIT = 2048
_card_cache: OrderedDict[tuple, CardSpec] = OrderedDict()
_card_lock = Lock()


@lru_cache(maxsize=_CARD_CACHE_LIMIT)
def valid_card_mask(
    master: Path, source_stamp: tuple[int, ...], mask: Path, mask_stamp: tuple[int, ...]
) -> bool:
    """Reject unreadable or mismatched mattes before passing them to the card renderer."""
    from PIL import Image

    try:
        with Image.open(master) as source, Image.open(mask) as matte:
            if source.size != matte.size:
                return False
            matte.load()
        return True
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def selected_render(row: sqlite3.Row) -> str | None:
    """Use the picked base candidate's crop when the automatic master is not selected."""
    render = image_checks.json_record(row["render"])
    if render is None:
        return row["render"]
    recipe = render.get("selected_appearance")
    if isinstance(recipe, dict) and (
        recipe.get("master_path") != row["master_path"]
        or recipe.get("seed") != row["seed"]
        or recipe.get("selection_revision") != row["apply_seq"]
    ):
        render.pop("selected_appearance")
    if "-pick-" in Path(row["master_path"]).name:
        render["crop_box"] = None
        check = image_checks.json_record(row["check_result"]) or {}
        chosen = check.get("selected", check.get("chosen"))
        if isinstance(chosen, dict) and chosen.get("seed") == row["seed"]:
            attempt, index = chosen.get("attempt"), chosen.get("index")
            candidate = image_checks.candidate(check, attempt, index)
            if (
                candidate is not None
                and image_checks.passed(candidate)
                and candidate.get("seed") == row["seed"]
                and Path(row["master_path"]).name
                == f"v{row['version']:03d}-pick-a{attempt}c{index}.png"
            ):
                render["crop_box"] = candidate.get("crop_box")
    return json.dumps(render)


def picture_card(
    row: sqlite3.Row,
    kits: KitTable | None,
    master: Path,
    mask: Path | None,
    source_stamp: tuple[int, ...],
    mask_stamp: tuple[int, ...] | None,
) -> CardSpec:
    """Resolve the same card as publication; do not repeatedly analyze unchanged masks."""
    render = selected_render(row)
    kit = kits.kit_for(row["club_id"], False) if kits is not None else None
    key = (
        row["name"],
        row["club_id"],
        kit,
        row["published_background"],
        render,
        master,
        source_stamp,
        mask,
        mask_stamp,
    )
    with _card_lock:
        cached = _card_cache.get(key)
        if cached is not None:
            _card_cache.move_to_end(key)
            return cached
    spec = card_spec(
        row["name"],
        row["club_id"],
        kits,
        published_background=row["published_background"],
        render=render,
        mask=mask,
        master=master,
    )
    with _card_lock:
        _card_cache[key] = spec
        _card_cache.move_to_end(key)
        if len(_card_cache) > _CARD_CACHE_LIMIT:
            _card_cache.popitem(last=False)
    return spec


def renditions(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    ids: Iterable[int],
    background: str,
    settings: Settings | None = None,
    *,
    verify_mask: bool = False,
) -> dict[int, Rendition]:
    """Read one bounded page of metadata. Kit inputs are common to every card on the page."""
    ids = tuple(dict.fromkeys(ids))
    if not ids:
        return {}
    kits = None
    if background == GUNZO:
        paths = (settings or deps.settings_now(conn)).paths
        kits = card_kits(paths.data_dir, paths.fm_install_dir)
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        "SELECT i.id, i.career_id, c.key, i.created_at, i.version, i.unique_id,"
        " i.master_path, i.aspect, i.published_background, i.render, i.seed, i.apply_seq,"
        " i.check_result, p.name, p.club_id,"
        " m.source_sha256,m.source_size,m.source_mtime_ns,m.mask_path FROM images i"
        " JOIN careers c ON c.id=i.career_id"
        " LEFT JOIN players p ON p.career_id=i.career_id AND p.unique_id=i.unique_id"
        " LEFT JOIN image_masks m ON m.image_id=i.id AND m.master_path=i.master_path"
        " AND m.model=? AND m.status='done'"
        f" WHERE i.storage_state='full' AND i.is_current=1 AND i.id IN ({marks})"
        f" AND i.career_id=(SELECT id FROM careers ORDER BY {db.ACTIVE_CAREER_ORDER} LIMIT 1)"
        " AND NOT EXISTS(SELECT 1 FROM custom_portraits cp WHERE cp.career_id=i.career_id"
        " AND cp.unique_id=i.unique_id)",
        (masks.MODEL, *ids),
    )
    paths = _PagePaths(deps.data_dir)
    result = {}
    for r in rows:
        if not r["master_path"]:
            continue
        try:
            path = paths.file(r["master_path"], "masters")
            if path.suffix not in (".png", ".webp"):
                continue
            source_stamp = _stamp(path)
            verified = True
            mask = None
            mask_stamp = None
            if background in MASKED_BACKGROUNDS and r["mask_path"]:
                # A digest fallback can read a whole master. Leave ambiguous metadata
                # to the existing conditional picture endpoint on image delivery.
                if source_stamp[2:4] != (r["source_size"], r["source_mtime_ns"]):
                    verified = False
                if r["source_sha256"]:
                    try:
                        candidate = paths.file(r["mask_path"], "masks")
                        mask_stamp = _stamp(candidate)
                        if (
                            verified
                            or (verify_mask and masks.digest(path) == r["source_sha256"])
                            or (not verify_mask and background != GUNZO)
                        ):
                            mask = candidate
                        else:
                            mask_stamp = None
                    except (ValueError, OSError, RuntimeError):
                        mask_stamp = None
        except (ValueError, OSError, RuntimeError):
            continue
        if (
            background == GUNZO
            and mask is not None
            and not valid_card_mask(path, source_stamp, mask, mask_stamp)
        ):
            mask = None
            mask_stamp = None
        card = (
            (picture_card(r, kits, path, mask, source_stamp, mask_stamp), r["aspect"])
            if background == GUNZO
            else None
        )
        # The same logical image may select another candidate or survive an app restart.
        # Scope conditional recovery to this database, data tree, career and image record.
        portrait = (
            str(deps.ctx.db_path.absolute()),
            str(paths.root),
            r["career_id"],
            r["key"],
            r["unique_id"],
            r["id"],
            r["version"],
            r["created_at"],
        )
        scope = hashlib.sha256(repr(portrait).encode()).hexdigest()[:32]
        identity = (
            "kitshot-web-thumbnail-v1",
            str(path),
            r["id"],
            r["career_id"],
            r["unique_id"],
            r["master_path"],
            source_stamp,
            background,
            verified,
            r["source_sha256"] if mask else None,
            r["mask_path"] if mask else None,
            mask_stamp,
            card[0].published_background(mask is not None) if card else None,
            r["aspect"],
        )
        disk_revision = hashlib.sha256(repr(identity).encode()).hexdigest()
        # Disk reuse follows the bytes across restarts. Browser references additionally
        # expire with the app instance even if the same loopback origin gets reused.
        revision = hashlib.sha256(
            f"{deps.thumbnail_namespace}:{disk_revision}".encode()
        ).hexdigest()[:32]
        result[r["id"]] = Rendition(
            path, mask, card, scope, revision, disk_revision, (source_stamp, mask_stamp), verified
        )
    return result


def decorate(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    rows: list[dict[str, Any]],
    settings: Settings,
    current: int | None = None,
) -> str | None:
    ids = [row["id"] for row in rows if row["id"] is not None]
    if current is not None:
        ids.append(current)
    items = renditions(deps, conn, ids, settings.picture.background, settings)
    for row in rows:
        image_id = row["id"]
        if image_id is None:
            continue
        item = items.get(image_id)
        row["rendition"] = item
    if current is None:
        return None
    item = items.get(current)
    return item.url(current, 192) if item else f"/pictures/{current}?size=192"
