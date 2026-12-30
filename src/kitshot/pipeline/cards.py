"""Resolve per-image Gunzo style, name, and crop for publication and gallery previews.

Legacy cards retain their club colours and version-2 keys. Classic cards retain the
photograph and use the checked draw crop or geometry derived from a verified matte.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import tomllib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path, PurePosixPath

from kitshot.core.card import NEUTRAL, CardSpec, CardStyle, card_colours
from kitshot.core.kit_values import KitError, KitTable
from kitshot.datasource.kits import current_kits
from kitshot.persistence import image_checks
from kitshot.persistence.image_checks import json_record

logger = logging.getLogger(__name__)


def card_kits(data_dir: Path, install_dir: Path | None) -> KitTable | None:
    """The kit table for cards, or None (neutral frames) when it cannot be read."""
    try:
        return current_kits(data_dir, install_dir)
    except (KitError, tomllib.TOMLDecodeError, OSError) as exc:
        logger.warning("Kit colours for cards could not be read: %s", exc)
        return None


def card_style(published_background: str | None, render: dict) -> CardStyle:
    """An explicit draw style wins; unversioned Gunzo publication recipes predate Classic."""
    if render.get("card_style") in (CardStyle.CLASSIC, CardStyle.LEGACY_BORDERED):
        return CardStyle(render["card_style"])
    recipe = render.get("selected_appearance")
    if isinstance(recipe, dict) and isinstance(recipe.get("card"), dict):
        if recipe["card"].get("style") == CardStyle.CLASSIC:
            return CardStyle.CLASSIC
        if recipe["card"].get("style") in (None, CardStyle.LEGACY_BORDERED):
            return CardStyle.LEGACY_BORDERED
    if isinstance(published_background, str) and re.fullmatch(
        r"gunzo:[0-9a-f]{16}", published_background
    ):
        return CardStyle.LEGACY_BORDERED
    return CardStyle.CLASSIC


def valid_crop(value: object, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if not all(type(n) is int for n in value):
        return None
    x0, y0, x1, y1 = value
    if 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1] and x1 - x0 == y1 - y0:
        return x0, y0, x1, y1
    return None


def _stamp(path: Path) -> tuple[int, int, int, int, int]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=4096)
def _master_size(master: Path, stamp: tuple) -> tuple[int, int]:
    from PIL import Image

    with Image.open(master) as picture:
        return picture.size


@lru_cache(maxsize=4096)
def _mask_crop(mask: Path, stamp: tuple, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    from PIL import Image

    from kitshot.render.framing import analyze

    try:
        with Image.open(mask) as matte:
            if (
                matte.size != size
                or matte.mode != "L"
                or matte.format != "PNG"
                or matte.n_frames != 1
            ):
                return None
            framing = analyze(matte, size)
        return valid_crop(framing.crop_box, size) if not framing.failures() else None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _matching_recipe(recipe: object, master: Path) -> bool:
    if not isinstance(recipe, dict) or not isinstance(recipe.get("master_path"), str):
        return False
    parts = PurePosixPath(recipe["master_path"].replace("\\", "/")).parts
    return bool(parts) and master.parts[-len(parts) :] == parts


def _classic_crop(
    render: dict, master: Path | None, mask: Path | None
) -> tuple[int, int, int, int] | None:
    if master is None:
        return None
    # The draw-level crop belongs to the automatic master (possibly mirrored/detailed).
    # Manual picks have their own geometry and must use matching publication or mask data.
    drawn_crop = (
        None
        if "-pick-" in master.stem and render.get("picked_master") != master.name
        else render.get("crop_box")
    )
    recipe = render.get("selected_appearance")
    published_crop = None
    if _matching_recipe(recipe, master):
        card = recipe.get("card")
        if isinstance(card, dict) and card.get("style") == CardStyle.CLASSIC:
            published_crop = card.get("crop_box")
    if drawn_crop is None and published_crop is None and mask is None:
        return None
    from PIL import Image

    try:
        size = _master_size(master, _stamp(master))
        crop = valid_crop(drawn_crop, size) or valid_crop(published_crop, size)
        if crop is not None:
            return crop
        if mask is not None:
            return _mask_crop(mask, _stamp(mask), size)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        pass  # Unavailable/corrupt geometry inputs fall back to the renderer's safe crop.
    return None


def selected_render(row: sqlite3.Row, *, check_field: str = "check_result") -> str | None:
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
    if row["master_path"] and "-pick-" in Path(row["master_path"]).name:
        render["crop_box"] = None
        check = image_checks.json_record(row[check_field]) or {}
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
                render["picked_master"] = Path(row["master_path"]).name
    return json.dumps(render)


def card_spec(
    name: str | None,
    club_id: int | None,
    kits: KitTable | None,
    *,
    published_background: str | None = None,
    render: str | None = None,
    mask: Path | None = None,
    master: Path | None = None,
) -> CardSpec:
    """Resolve a card consistently for publication and thumbnail rendering."""
    provenance = json_record(render) or {}
    style = card_style(published_background, provenance)
    colours = NEUTRAL
    if style == CardStyle.LEGACY_BORDERED and kits is not None and club_id is not None:
        kit, source = (replace(kits, packs={}) if kits.packs else kits).kit_for(club_id, False)
        if source != "fallback":
            colours = card_colours(kit)
    white_studio = provenance.get("prompt_mode") == "white_studio"
    recipe = provenance.get("selected_appearance")
    if (
        provenance.get("prompt_mode") is None
        and master is not None
        and _matching_recipe(recipe, master)
    ):
        saved = recipe.get("card")
        if isinstance(saved, dict) and saved.get("style") == CardStyle.CLASSIC:
            white_studio = saved.get("white_studio") is True
    return CardSpec(
        name or "",
        *colours,
        style=style,
        crop_box=_classic_crop(provenance, master, mask) if style == CardStyle.CLASSIC else None,
        white_studio=style == CardStyle.CLASSIC and white_studio,
    )
