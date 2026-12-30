"""Record a published portrait's recipe and reconstruct it from private, verified inputs."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from kitshot.core.card import GUNZO, CardSpec, CardStyle
from kitshot.core.settings_values import ASPECTS, EDGE_RANGE
from kitshot.persistence import image_checks, masks
from kitshot.pipeline.cards import card_style, valid_crop
from kitshot.platform.retention_locks import private_path, private_root
from kitshot.render.picture import published_size

if TYPE_CHECKING:
    from PIL.Image import Image


class UnreconstructableAppearance(ValueError):
    """Keep the checked master and all its alternatives if its exact appearance is unknown."""


def publication_render(
    row: sqlite3.Row,
    background: str,
    long_edge: int,
    card: CardSpec | None,
    mask_sha: str | None,
    png: bytes,
) -> str:
    """Bind the actual output to the snapshot used by the publisher's conditional UPDATE."""
    from PIL import Image

    render = image_checks.json_record(row["render"])
    if render is None:
        raise ValueError("Invalid selected render metadata")
    recipe = {
        "selection_revision": row["apply_seq"],
        "master_path": row["master_path"],
        "seed": row["seed"],
        "background": background,
        "size": published_size(long_edge, ASPECTS[row["aspect"]]),
    }
    if mask_sha is not None:
        recipe.update(
            mask_path=row["mask_path"], source_sha256=row["source_sha256"], mask_sha256=mask_sha
        )
    # Preserve the per-image style when a studio/cutout publish replaces the last card recipe.
    if card is not None:
        render["card_style"] = card.style
    elif card_style(row["published_background"], render) == CardStyle.LEGACY_BORDERED:
        render["card_style"] = CardStyle.LEGACY_BORDERED
    if card is not None:
        recipe["card"] = {**asdict(card), "club_id": row["person_club"]}
        if card.style == CardStyle.LEGACY_BORDERED:
            # Keep the original version-2 recipe schema for legacy reconstruction.
            for key in ("style", "crop_box", "white_studio"):
                recipe["card"].pop(key)
        # Font availability and rendering can differ across installations and upgrades.
        # Compare the composed pixels before committing an archive of this card.
        with Image.open(io.BytesIO(png)) as picture:
            recipe["card_sha256"] = hashlib.sha256(picture.tobytes()).hexdigest()
    render["selected_appearance"] = recipe
    return json.dumps(render)


def _private_source(data_dir: Path, name: str, folder: str) -> Path:
    root = private_root(data_dir)
    relative = PurePosixPath(name.replace("\\", "/"))
    if relative.parts[:1] != (folder,) or ".." in relative.parts:
        raise UnreconstructableAppearance("Selection has an invalid private path")
    return private_path(root, root / relative)


def _verified_matte(data_dir: Path, recipe: dict, master_sha: str, size: tuple[int, int]) -> Image:
    from PIL import Image

    path = recipe.get("mask_path")
    if not isinstance(path, str) or not isinstance(recipe.get("mask_sha256"), str):
        raise UnreconstructableAppearance(
            "Matte verification is missing for the published appearance"
        )
    if recipe.get("source_sha256") != master_sha:
        raise UnreconstructableAppearance("Matte source differs from the selected master")
    if path.replace("\\", "/") != f"masks/{masks.MODEL}/{master_sha}.png":
        raise UnreconstructableAppearance("Matte path does not belong to the selected master")
    try:
        with _private_source(data_dir, path, "masks").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != recipe["mask_sha256"]:
                raise UnreconstructableAppearance(
                    "Matte digest differs from the published appearance"
                )
            stream.seek(0)
            with Image.open(stream) as matte:
                if (
                    matte.format != "PNG"
                    or matte.mode != "L"
                    or matte.size != size
                    or matte.n_frames != 1
                ):
                    raise UnreconstructableAppearance(
                        "Matte dimensions or format differ from the source"
                    )
                return matte.copy()
    except FileNotFoundError as exc:
        raise UnreconstructableAppearance("Matte is missing from the recorded appearance") from exc


def _card(recipe: dict, rgb: Image, matte: Image | None) -> Image:
    from kitshot.render.card import compose_card

    card, size = recipe.get("card"), recipe.get("size")
    if not isinstance(card, dict) or not isinstance(card.get("name"), str):
        raise UnreconstructableAppearance("Card recipe is missing for the published appearance")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or not all(type(n) is int and 0 < n <= EDGE_RANGE[1] for n in size)
    ):
        raise UnreconstructableAppearance("Card dimensions are missing or invalid")
    colours = [card.get("body"), card.get("accent")]
    if not all(
        isinstance(c, list) and len(c) == 3 and all(type(v) is int and 0 <= v <= 255 for v in c)
        for c in colours
    ):
        raise UnreconstructableAppearance("Card colours are missing or invalid")
    try:
        style = CardStyle(card.get("style", CardStyle.LEGACY_BORDERED))
    except ValueError as exc:
        raise UnreconstructableAppearance("Card recipe has an unknown style") from exc
    crop = valid_crop(card.get("crop_box"), rgb.size)
    white = card.get("white_studio", False)
    if (card.get("crop_box") is not None and crop is None) or type(white) is not bool:
        raise UnreconstructableAppearance("Card crop or backdrop is invalid")
    if style == CardStyle.LEGACY_BORDERED and (crop is not None or white):
        raise UnreconstructableAppearance("Card recipe conflicts with legacy style")
    spec = CardSpec(card["name"], tuple(colours[0]), tuple(colours[1]), style, crop, white)
    if spec.published_background(matte is not None) != recipe["background"]:
        raise UnreconstructableAppearance("Card recipe differs from the published style")
    composed = compose_card(rgb, tuple(size), spec, matte)
    if hashlib.sha256(composed.tobytes()).hexdigest() != recipe.get("card_sha256"):
        raise UnreconstructableAppearance("Card pixels differ from the published appearance")
    return composed


def selected_raster(data_dir: Path, row: sqlite3.Row) -> tuple[Image, str]:
    """The selected PNG at native geometry or the exact card from its last successful publish."""
    from PIL import Image

    master = _private_source(data_dir, row["master_path"], "masters")
    check = image_checks.json_record(row["check_result"])
    render = image_checks.json_record(row["render"])
    if not image_checks.selected_master_passed(row, check, render, data_dir, restoring=True):
        raise UnreconstructableAppearance("Selection has no matching quality-checked master")
    assert render is not None
    recipe = render.get("selected_appearance", {})
    if not isinstance(recipe, dict) or (
        recipe
        and (
            recipe.get("master_path") != row["master_path"]
            or recipe.get("seed") != row["seed"]
            or recipe.get("selection_revision") != row["apply_seq"]
        )
    ):
        raise UnreconstructableAppearance("Selection differs from the recorded appearance")
    background = row["published_background"]
    if recipe and (recipe.get("background") or "studio") != background:
        raise UnreconstructableAppearance(
            "Selection background differs from the published appearance"
        )
    if not isinstance(background, str) or (
        background not in ("studio", "cutout")
        and not re.fullmatch(r"gunzo:[0-9a-f]{16}", background)
    ):
        raise UnreconstructableAppearance("Selection has an unknown published background")
    if background == "studio" and {"mask_path", "mask_sha256", "source_sha256"}.intersection(
        recipe
    ):
        raise UnreconstructableAppearance("Matte conflicts with the published studio appearance")
    if not background.startswith(f"{GUNZO}:") and {"card", "card_sha256"}.intersection(recipe):
        raise UnreconstructableAppearance("Card recipe conflicts with the published background")
    masked = background == "cutout" or recipe.get("mask_path") is not None
    with master.open("rb") as stream:
        if masked:
            source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
        with Image.open(stream) as im:
            if im.format != "PNG" or im.n_frames != 1:
                raise UnreconstructableAppearance("Selection is not a single PNG master")
            mode = "RGBA" if "A" in im.getbands() or im.has_transparency_data else "RGB"
            image = im.convert(mode)
            profile = im.info.get("icc_profile")
    matte = _verified_matte(data_dir, recipe, source_sha, image.size) if masked else None
    if background.startswith(f"{GUNZO}:"):
        image = _card(recipe, image.convert("RGB"), matte)
    elif matte is not None:
        image.putalpha(matte)
    if profile is not None:
        image.info["icc_profile"] = profile
    return image, background
