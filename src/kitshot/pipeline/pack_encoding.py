"""Encode master portraits into FM27 pack PNG bytes via the native extension or Pillow."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.card import CardStyle
from kitshot.core.settings_values import ASPECTS
from kitshot.platform import native
from kitshot.render.picture import ASPECT, Box, aspect_box, crop_to_aspect, published_size

if TYPE_CHECKING:
    from kitshot.core.card import CardSpec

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


def card_bytes(
    master: Path,
    long_edge: int,
    aspect: str,
    spec: CardSpec,
    *,
    mask: Path | None = None,
) -> bytes:
    """The master's 건조폼 card in its shape, `long_edge` pixels high, as PNG bytes marked with
    its published background (render/card.py; Pillow, one picture at a time)."""
    from kitshot.render.card import card_image, card_png

    if spec.style == CardStyle.CLASSIC:
        mask = None  # Crop provenance is already resolved; preserve the photograph.
    card = card_image(master, published_size(long_edge, ASPECTS[aspect]), spec, mask=mask)
    return card_png(card, spec.published_background(mask is not None))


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
    different stage. The 12-master pixel comparison is in
    docs/research/windows-and-runtime.md#cpu-time-and-the-rust-extension-2026-11-12-wheels-2026-11-14--2026-11-15.
    The quality and content checks look at the master, not at this copy.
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
