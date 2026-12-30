"""Draw a 건조폼 card (Gunzo style, FEAT-006); core/card.py says what it shows.

The card is the picture at its published size: with a mask, the cutout figure and a soft
shadow on a dark gradient tinted by the shirt, crossed by two diagonal stripes in the club's
colours; without one, the studio picture as drawn. Then the person's name in pale gold
condensed capitals at the bottom (each character the condensed font lacks, such as Hangul,
from the next system font that has it: platform/fonts.py), and a frame in the shirt's colour
with a line in the second colour inside it and rounded, transparent corners. Lengths are pixels on a card 768 wide and
scale with its width, so both shapes and every group's size look alike.

Classic Gunzo retains the photograph, with rounded corners, a lower scrim and Bebas Neue
lettering. A recorded head-normalized crop is applied before scaling to the published size.

Pillow only, imported where it is used. The parts that depend only on the size and colours
(gradients, frame masks, backdrops, fonts) are kept between cards.
"""

from __future__ import annotations

import io
import itertools
import unicodedata
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.card import CARD_TEXT_KEY, CardSpec, CardStyle
from kitshot.platform.fonts import BAHNSCHRIFT, card_fonts, has_glyph
from kitshot.render.picture import Box, aspect_box

if TYPE_CHECKING:
    from PIL.Image import Image
    from PIL.ImageFont import FreeTypeFont, ImageFont

    from kitshot.core.kit_values import RGB

_BASE_WIDTH = 768

# Backdrop
DARK: RGB = (16, 20, 26)
TINT = 0.35
"""Share of the shirt colour at the top of the dark gradient."""
STRIPES = ((120, 110, 70), (270, 110, 55))
"""Each stripe's left edge at the bottom, its width and its opacity (0-255): the first in
the shirt's colour, the second in the second colour."""
SLANT = 0.6
"""How far a stripe leans over the card's height, as a share of the height."""
SHADOW = 0.45
"""Strength of the figure's soft shadow."""

# Frame
BAND = 22
GAP = 6
LINE = 5
RADIUS = 40

# Name
NAME_AXES = (600, 75)
"""Bahnschrift's weight and width axes: SemiBold Condensed."""
NAME_CAP = 44
"""Height of a capital letter."""
NAME_TRACK = 0.04
"""Extra space between letters, as a share of the font size."""
NAME_TOP: RGB = (250, 243, 224)
NAME_BOTTOM: RGB = (216, 196, 150)
NAME_EDGE: RGB = (24, 22, 20)
NAME_STROKE = 3
NAME_SHADOW = 0.8
NAME_MAX_W = 0.80
"""The longest name's share of the card's width; a longer name gets smaller letters."""
NAME_ABOVE = 24
"""Space between the letters' baseline and the frame's inner line."""


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t),
            round(a[2] + (b[2] - a[2]) * t))  # fmt: skip


@lru_cache(maxsize=32)
def _vertical(size: tuple[int, int], stops: tuple[tuple[float, RGB], ...]) -> Image:
    """A top-to-bottom gradient through (position 0-1, colour) stops."""
    from PIL import Image

    h = size[1]
    pixels = []
    for y in range(h):
        t = y / max(h - 1, 1)
        for (t0, c0), (t1, c1) in itertools.pairwise(stops):
            if t <= t1 or (t1, c1) == stops[-1]:
                share = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                pixels.append(_mix(c0, c1, min(max(share, 0.0), 1.0)))
                break
    column = Image.new("RGB", (1, h))
    column.putdata(pixels)
    return column.resize(size, Image.Resampling.NEAREST)


@lru_cache(maxsize=32)
def _backdrop(size: tuple[int, int], body: RGB, accent: RGB) -> Image:
    from PIL import ImageDraw

    k = size[0] / _BASE_WIDTH
    h = size[1]
    bg = _vertical(size, ((0.0, _mix(DARK, body, TINT)), (1.0, DARK))).copy()
    draw = ImageDraw.Draw(bg, "RGBA")
    for (left, wide, opacity), colour in zip(STRIPES, (body, accent), strict=True):
        x, w, lean = left * k, wide * k, h * SLANT
        draw.polygon(
            [(x, h), (x + w, h), (x + w + lean, 0), (x + lean, 0)], fill=(*colour, opacity)
        )
    return bg


def _figure_on(bg: Image, figure: Image, mask: Image, k: float) -> Image:
    from PIL import Image, ImageChops, ImageFilter

    shadow = mask.filter(ImageFilter.GaussianBlur(18 * k)).point(lambda v: round(v * SHADOW))
    shifted = ImageChops.offset(shadow, round(10 * k), round(14 * k))
    out = Image.composite(Image.new("RGB", bg.size, (0, 0, 0)), bg, shifted)
    return Image.composite(figure, out, mask)


@lru_cache(maxsize=48)
def _rounded(size: tuple[int, int], radius: float, inset: float = 0.0) -> Image:
    """A rounded rectangle shrunk by `inset`, drawn at twice the size for smooth edges."""
    from PIL import Image, ImageDraw

    w, h, i = size[0] * 2, size[1] * 2, round(inset * 2)
    shape = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shape).rounded_rectangle(
        (i, i, w - 1 - i, h - 1 - i), max(round(radius * 2) - i, 0), fill=255
    )
    return shape.resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=8)
def _frame_masks(size: tuple[int, int]) -> tuple[Image, Image, Image]:
    """The card's outline, the inside of the band and the ring of the inner line."""
    from PIL import ImageChops

    k = size[0] / _BASE_WIDTH
    r, band, gap, line = RADIUS * k, BAND * k, GAP * k, LINE * k
    ring = ImageChops.subtract(_rounded(size, r, band + gap), _rounded(size, r, band + gap + line))
    return _rounded(size, r), _rounded(size, r, band), ring


def _frame(img: Image, spec: CardSpec) -> Image:
    from PIL import Image

    outline, inside, ring = _frame_masks(img.size)
    out = Image.composite(img.convert("RGBA"), Image.new("RGBA", img.size, (*spec.body, 255)),
                          inside)  # fmt: skip
    out = Image.composite(Image.new("RGBA", img.size, (*spec.accent, 255)), out, ring)
    out.putalpha(outline)
    return out


@lru_cache(maxsize=128)
def _font(index: int, px: int, classic: bool = False) -> FreeTypeFont | ImageFont:
    """The `index`th of card_fonts at `px`, Pillow's own font when there is none."""
    from PIL import ImageFont

    fonts = card_fonts(True) if classic else card_fonts()
    if not fonts:
        return ImageFont.load_default(size=px)
    path = fonts[index]
    font = ImageFont.truetype(str(path), px)
    if path.name.lower() == BAHNSCHRIFT:
        try:
            font.set_variation_by_axes(list(NAME_AXES))
        except (OSError, AttributeError):  # FreeType built without variable fonts
            pass
    return font


@lru_cache(maxsize=1024)
def _pick(ch: str, classic: bool = False) -> int:
    """The index in card_fonts of the first font that draws `ch`; the name's own font for a
    space and for a character no font has."""
    if ch.isspace():
        return 0
    fonts = card_fonts(True) if classic else card_fonts()
    return next((i for i, path in enumerate(fonts) if has_glyph(path, ch)), 0)


@lru_cache(maxsize=16)
def _cap(index: int, classic: bool = False) -> float:
    """Height of a capital H in the `index`th font at 100 px; 0 when it has no H."""
    fonts = card_fonts(True) if classic else card_fonts()
    if fonts and not has_glyph(fonts[index], "H"):
        return 0.0
    font = _font(index, 100, True) if classic else _font(index, 100)
    box = font.getbbox("H", anchor="ls")
    return float(box[3] - box[1])


def _scale(index: int, classic: bool = False) -> float:
    """Size of the `index`th font relative to the name's own, so their capitals match."""
    cap_height = partial(_cap, classic=True) if classic else _cap
    cap = cap_height(index)
    return cap_height(0) / cap if index and cap > 0 and cap_height(0) > 0 else 1.0


def _name(img: Image, name: str, baseline: float, k: float, *, classic: bool = False) -> Image:
    """`name` in capitals centred on `baseline`, made smaller until it fits NAME_MAX_W. Each
    character comes from the first card font that has it, sized so capitals match."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    text = unicodedata.normalize("NFC", name.upper())
    pick = partial(_pick, classic=True) if classic else _pick
    cap_height = partial(_cap, classic=True) if classic else _cap
    font = partial(_font, classic=True) if classic else _font
    scale = partial(_scale, classic=True) if classic else _scale
    picks = [pick(ch) for ch in text]
    size = 100 * NAME_CAP * k / max(cap_height(0), 1)
    while True:
        fonts = [font(i, max(round(size * scale(i)), 6)) for i in picks]
        track = NAME_TRACK * size
        width = sum(f.getlength(ch) for f, ch in zip(fonts, text, strict=True))
        width += track * (len(text) - 1)
        if width <= NAME_MAX_W * img.width or size < 12 * k:
            break
        size *= 0.95
    xs, x = [], (img.width - width) / 2
    for f, ch in zip(fonts, text, strict=True):
        xs.append(x)
        x += f.getlength(ch) + track

    def letters(stroke: int) -> Image:
        layer = Image.new("L", img.size, 0)
        draw = ImageDraw.Draw(layer)
        for ch, f, left in zip(text, fonts, xs, strict=True):
            draw.text((left, baseline), ch, font=f, anchor="ls", fill=255,
                      stroke_width=stroke, stroke_fill=255)  # fmt: skip
        return layer

    edge = letters(max(round(NAME_STROKE * k), 1))
    soft = edge.filter(ImageFilter.GaussianBlur(7 * k)).point(lambda v: round(v * NAME_SHADOW))
    out = Image.composite(Image.new("RGB", img.size, (0, 0, 0)), img,
                          ImageChops.offset(soft, 0, round(4 * k)))  # fmt: skip
    out = Image.composite(Image.new("RGB", img.size, NAME_EDGE), out, edge)
    cap = NAME_CAP * k
    top, bottom = (baseline - cap) / img.height, baseline / img.height
    gold = _vertical(
        img.size, ((0.0, NAME_TOP), (top, NAME_TOP), (bottom, NAME_BOTTOM), (1.0, NAME_BOTTOM))
    )
    return Image.composite(gold, out, letters(0))


def head_normalized_crop(size: tuple[int, int], head_box: Box) -> Box:
    """Square centred on the measured head, targeting 41% width and 6% headroom."""
    width, height = size
    left, top, right, bottom = head_box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("head box outside the master")
    side = min(width, height, max(1, round((right - left) / 0.41), bottom - top))
    x = max(0, min(width - side, round((left + right - side) / 2)))
    y = max(0, min(height - side, round(top - 0.06 * side)))
    return x, y, x + side, y + side


def _classic_box(source: tuple[int, int], size: tuple[int, int], crop: Box | None) -> Box:
    """Fit the recorded square crop to the published aspect without stretching the face."""
    width, height = source
    if crop is None:
        crop = aspect_box(width, height, (1, 1))
    left, top, right, bottom = crop
    if right <= left or bottom <= top:
        raise ValueError("invalid classic crop box")
    aw, ah = size
    w = min(right - left, width, max(1, height * aw // ah))
    h = min(height, max(1, round(w * ah / aw)))
    x = max(0, min(width - w, round((left + right - w) / 2)))
    y = max(0, min(height - h, top))
    return x, y, x + w, y + h


@lru_cache(maxsize=16)
def _classic_scrim(size: tuple[int, int], white_studio: bool) -> Image:
    from PIL import Image

    height = size[1]
    strength = 0.45 if white_studio else 0.78
    column = Image.new("L", (1, height))
    values = []
    for y in range(height):
        t = max(0.0, (y / max(height - 1, 1) - 0.5) / 0.5)
        values.append(round(255 * strength * t * t * (3 - 2 * t)))
    column.putdata(values)
    return column.resize(size, Image.Resampling.NEAREST)


def _classic_card(picture: Image, spec: CardSpec) -> Image:
    from PIL import Image

    k = picture.width / _BASE_WIDTH
    out = Image.composite(
        Image.new("RGB", picture.size),
        picture.convert("RGB"),
        _classic_scrim(picture.size, spec.white_studio),
    )
    if spec.name.strip():
        out = _name(out, spec.name, picture.height - 42 * k, k, classic=True)
    out = out.convert("RGBA")
    out.putalpha(_rounded(picture.size, min(picture.size) * 0.145))
    return out


def draw_card(picture: Image, mask: Image | None, spec: CardSpec) -> Image:
    """The RGBA card of an RGB `picture` already at the card's size, with its mask (L, same
    size) when there is one."""
    if spec.style == CardStyle.CLASSIC:
        return _classic_card(picture, spec)
    k = picture.size[0] / _BASE_WIDTH
    if mask is not None:
        out = _figure_on(_backdrop(picture.size, spec.body, spec.accent), picture, mask, k)
    else:
        out = picture.convert("RGB")
    if spec.name.strip():
        out = _name(out, spec.name, picture.size[1] - (BAND + GAP + LINE + NAME_ABOVE) * k, k)
    return _frame(out, spec)


def card_image(
    master: Path, size: tuple[int, int], spec: CardSpec, *, mask: Path | None = None
) -> Image:
    """The card of a master picture at `size` (width, height), cropped to that shape as the
    plain published picture is (picture.aspect_box)."""
    from PIL import Image

    with Image.open(master) as im:
        rgb = im.convert("RGB")
    matte = None
    if mask is not None:
        with Image.open(mask) as mm:
            matte = mm.convert("L")
    return compose_card(rgb, size, spec, matte)


def compose_card(rgb: Image, size: tuple[int, int], spec: CardSpec, matte: Image | None) -> Image:
    """Compose a card from the same decoded portrait and matte that the caller verified."""
    from PIL import Image

    if matte is not None and matte.size != rgb.size:
        raise ValueError("mask dimensions differ from the master")
    box = (
        _classic_box(rgb.size, size, spec.crop_box)
        if spec.style == CardStyle.CLASSIC
        else aspect_box(rgb.width, rgb.height, size)
    )
    picture = rgb.crop(box)
    if picture.size != size:
        picture = picture.resize(size, Image.Resampling.LANCZOS)
    if matte is not None and spec.style == CardStyle.LEGACY_BORDERED:
        matte = matte.crop(box)
        if matte.size != size:
            matte = matte.resize(size, Image.Resampling.LANCZOS)
    return draw_card(picture, matte, spec)


def card_png(card: Image, key: str) -> bytes:
    """The card as PNG bytes, marked with CARD_TEXT_KEY."""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text(CARD_TEXT_KEY, key)
    buf = io.BytesIO()
    card.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()
