"""Encode and verify the selected portrait in its claim's private archive staging file."""

from __future__ import annotations

import hashlib
import io
import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from kitshot.persistence import image_checks
from kitshot.persistence.image_store import ARCHIVE_REUSE_QUALITIES
from kitshot.platform.retention_locks import private_path, private_root

if TYPE_CHECKING:
    from PIL.Image import Image

ARCHIVE_WEBP_QUALITY = 94


def _verify(source: BinaryIO, raster: Image, *, match_pixels: bool = False) -> None:
    from PIL import Image

    with Image.open(source) as decoded:
        if decoded.format != "WEBP" or decoded.n_frames != 1 or decoded.size != raster.size:
            raise ValueError("Archive WebP format, frame count or dimensions changed")
        decoded.load()
        if decoded.info.get("icc_profile") != raster.info.get("icc_profile"):
            raise ValueError("Archive WebP colour profile changed")
        if raster.mode == "RGBA":
            # libwebp elides the alpha channel when every source pixel is opaque.
            alpha = decoded.convert("RGBA").getchannel("A").tobytes()
            if alpha != raster.getchannel("A").tobytes():
                raise ValueError("Archive WebP alpha changed")
        elif decoded.mode != "RGB":
            raise ValueError("Unexpected alpha in archive WebP")
        if match_pixels and decoded.tobytes() != raster.tobytes():
            raise ValueError("Candidate WebP differs from the selected pick")


def _selected_candidate(
    row: sqlite3.Row, raster: Image, data_dir: Path, background: str
) -> tuple[bytes, int] | None:
    # The generation encoder writes studio RGB. Any composed appearance or intrinsic
    # alpha requires the archive encoder, even if its dimensions and seed match.
    if background != "studio" or raster.mode != "RGB":
        return None
    check = image_checks.json_record(row["check_result"]) or {}
    chosen = check.get("selected", check.get("chosen"))
    if not isinstance(chosen, dict) or chosen.get("seed") != row["seed"]:
        return None
    if "selected" in check and "chosen" in check:
        recorded = check["chosen"]
        if not isinstance(recorded, dict) or any(
            recorded.get(k) != chosen.get(k) for k in ("attempt", "index", "seed")
        ):
            return None
    candidate = image_checks.candidate(check, chosen.get("attempt"), chosen.get("index"))
    if not image_checks.passed(candidate) or candidate.get("seed") != row["seed"]:
        return None
    proof = candidate.get("encoding")
    if not isinstance(proof, dict) or proof.get("encoder") != "pillow-webp-rgb-v1":
        return None
    quality = proof.get("quality")
    if type(quality) is not int or quality not in ARCHIVE_REUSE_QUALITIES:
        return None
    if proof.get("size") != list(raster.size):
        return None
    expected_pick = f"v{row['version']:03d}-pick-a{chosen.get('attempt')}c{chosen.get('index')}.png"
    manual = Path(row["master_path"].replace("\\", "/")).name == expected_pick
    if not manual and hashlib.sha256(raster.tobytes()).hexdigest() != proof.get("input_sha256"):
        return None
    name = image_checks.source_path(row["master_path"], row["version"], candidate)
    if name is None:
        return None
    root = private_root(data_dir)
    try:
        data = private_path(root, root / name).read_bytes()
    except FileNotFoundError:
        return None
    if hashlib.sha256(data).hexdigest() != proof.get("sha256"):
        return None
    # A manual pick was materialized *from the decoded candidate*. Its current pixels
    # must match those bytes, whereas an automatic master must match the encoder input.
    try:
        _verify(io.BytesIO(data), raster, match_pixels=manual)
    except (ValueError, OSError):
        return None
    return data, quality


def write_archive(
    temp: Path, raster: Image, row: sqlite3.Row, data_dir: Path, *, background: str
) -> dict:
    """Exclusively create, fsync and fully decode the staged WebP before publication."""
    if raster.mode not in ("RGB", "RGBA"):
        raise ValueError("Archive requires an RGB or RGBA portrait")
    root = private_root(data_dir)
    temp = private_path(root, temp.absolute())
    reusable = _selected_candidate(row, raster, data_dir, background)
    # The caller owns the per-image slot, journal and the validated, claim-specific
    # archive directory. An existing file must go through claim recovery first.
    writer = temp.open("xb")
    try:
        with writer:
            quality = ARCHIVE_WEBP_QUALITY
            if reusable is None:
                raster.save(
                    writer,
                    format="WEBP",
                    lossless=False,
                    quality=quality,
                    method=4,
                    alpha_quality=100,
                    exact=True,
                    icc_profile=raster.info.get("icc_profile"),
                )
            else:
                data, quality = reusable
                writer.write(data)
            writer.flush()
            os.fsync(writer.fileno())
        with temp.open("rb") as result:
            _verify(result, raster)
            result.seek(0)
            digest = hashlib.file_digest(result, "sha256").hexdigest()
            length = os.fstat(result.fileno()).st_size
        if reusable is not None and digest != hashlib.sha256(reusable[0]).hexdigest():
            raise ValueError("Staged archive differs from the selected candidate bytes")
        return {
            "sha256": digest,
            "bytes": length,
            "width": raster.width,
            "height": raster.height,
            "quality": quality,
            "reused": reusable is not None,
        }
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
