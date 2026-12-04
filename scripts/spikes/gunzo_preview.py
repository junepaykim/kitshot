"""FEAT-006 probe: Gunzo-style (건조폼) cards over existing Kitshot pictures.

Reads the installed app's data folder (database, masters, cutout masks, FM27 kit cache) without
changing it, and writes trial cards plus one contact sheet to `--out` (default
data/gunzo-preview/). Nothing is published to FM27. Player names are never printed, only
written into the pictures.

Direction (user, 2026-12-03): 건조 is a third published background beside studio and cutout;
every other setting holds, so each card keeps its picture's own shape. Card style A: a dark
backdrop tinted by the shirt with two diagonal stripes in club colours, the cutout figure with
a soft shadow, a club-colour frame with an inner accent line and rounded, transparent corners,
and the player's name in pale gold condensed capitals at the bottom. Stadium backdrops (drawn
stands, real photos) were tried and withdrawn.

    uv run --no-sync python scripts/spikes/gunzo_preview.py --data "/mnt/c/Users/<you>/AppData/Local/facegen/data"
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from kitshot.render.picture import aspect_box

RGB = tuple[int, int, int]

# --- Knobs to adjust (lengths are px at 768 wide and scale with the width) ------------------
SIZES = {"3:4": (768, 1024), "1:1": (1024, 1024)}  # published size at the default long edge
ZOOM = 1.0  # figure scale, anchored at 30% height

# Backdrop
DARK = (16, 20, 26)  # base of the dark gradient
TINT = 0.35  # shirt colour at the top of the gradient
STRIPES = ((120, 110, 70), (270, 110, 55))  # (left at the bottom, width, opacity 0-255)
SLANT = 0.6  # stripe lean over the full height, as a share of the height
SHADOW = 0.45  # figure shadow strength

# Frame
BAND = 22  # frame thickness, in the shirt's body colour
GAP = 6  # space between the frame and the inner line
LINE = 5  # inner line thickness, in the club's accent colour
RADIUS = 40  # corner radius

# Name
NAME_FONT = "/mnt/c/Windows/Fonts/bahnschrift.ttf"
NAME_AXES = [600, 75]  # Bahnschrift weight, width: SemiBold Condensed
NAME_CAP = 44  # capital height
NAME_TRACK = 0.04  # extra letter spacing, share of the font size
NAME_TOP = (250, 243, 224)  # pale cream at the top of the letters ...
NAME_BOTTOM = (216, 196, 150)  # ... to light gold at the baseline, as in the examples
NAME_EDGE = (24, 22, 20)
NAME_STROKE = 3
NAME_SHADOW = 0.8  # soft shadow under the letters
NAME_MAX_W = 0.80  # longest name as a share of the width; longer names get smaller
NAME_ABOVE = 24  # gap between the letters' baseline and the frame

LABEL = "건조 · 사선 배경 + 이름 (각 그림의 원래 비율)"


@dataclass(frozen=True)
class Sample:
    unique_id: int
    name: str
    aspect: str
    body: RGB
    accent: RGB
    master: Path
    mask: Path


def _rgb(text: str) -> RGB:
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _dist(a: RGB, b: RGB) -> int:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def _lum(c: RGB) -> float:
    return (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255


def club_colours(entry: list | None) -> tuple[RGB, RGB]:
    """Body (slot 2) and an accent that differs from it; neutral when FM27 has no kit."""
    if not entry or not entry[0]:
        return (120, 124, 132), (235, 235, 235)
    _style, s1, s2, s3 = entry[0]
    body = _rgb(s2)
    for cand in (s1, s3):
        if _dist(_rgb(cand), body) > 90:
            return body, _rgb(cand)
    return body, (20, 20, 20) if _lum(body) > 0.6 else (240, 240, 240)


def load_samples(data: Path, count: int, squares: int) -> list[Sample]:
    """Current pictures with a finished mask, one per club: `squares` 1:1, the rest 3:4."""
    kits = json.loads((data / "game-kits.json").read_text(encoding="utf-8"))["clubs"]
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("facegen.db", "facegen.db-wal", "facegen.db-shm"):
            if (data / name).exists():
                shutil.copy2(data / name, Path(tmp) / name)
        con = sqlite3.connect(Path(tmp) / "facegen.db")
        rows = con.execute(
            """select i.unique_id, i.club_id, p.name, i.aspect, i.master_path, m.mask_path
               from images i
               join image_masks m on m.image_id = i.id and m.master_path = i.master_path
               join players p on p.career_id = i.career_id and p.unique_id = i.unique_id
               where i.is_current = 1 and m.status = 'done'
               order by i.aspect = '3:4', i.id"""
        ).fetchall()
        con.close()
    picked: list[Sample] = []
    seen: set[int] = set()
    for uid, club_id, name, aspect, master, mask in rows:
        n_sq = sum(1 for p in picked if p.aspect == "1:1")
        if club_id in seen or (aspect == "1:1" and n_sq >= squares):
            continue
        seen.add(club_id)
        body, accent = club_colours(kits.get(str(club_id)))
        picked.append(Sample(uid, name, aspect, body, accent, data / master, data / mask))
        if len(picked) == count:
            break
    return picked


def _cropped(s: Sample, size: tuple[int, int]) -> tuple[Image.Image, Image.Image]:
    with Image.open(s.master) as im:
        rgb = im.convert("RGB")
    with Image.open(s.mask) as mm:
        mask = mm.convert("L")
    box = aspect_box(rgb.width, rgb.height, size)
    return (
        rgb.crop(box).resize(size, Image.Resampling.LANCZOS),
        mask.crop(box).resize(size, Image.Resampling.LANCZOS),
    )


def _zoomed(img: Image.Image, z: float) -> Image.Image:
    if z == 1.0:
        return img
    w, h = img.size
    big = img.resize((round(w * z), round(h * z)), Image.Resampling.LANCZOS)
    ax, ay = w / 2, h * 0.30
    out = Image.new(img.mode, img.size, 0)
    out.paste(big, (round(ax - ax * z), round(ay - ay * z)))
    return out


def _vertical(size: tuple[int, int], stops: list[tuple[float, RGB]]) -> Image.Image:
    """A top-to-bottom gradient through (position 0-1, colour) stops."""
    h = size[1]
    col = Image.new("RGB", (1, h))
    pixels = []
    for y in range(h):
        t = y / (h - 1)
        for (t0, c0), (t1, c1) in itertools.pairwise(stops):
            if t <= t1 or (t1, c1) == stops[-1]:
                pixels.append(_mix(c0, c1, min(max((t - t0) / (t1 - t0), 0), 1)))
                break
    col.putdata(pixels)
    return col.resize(size, Image.Resampling.NEAREST)


def _backdrop(s: Sample, size: tuple[int, int], k: float) -> Image.Image:
    """A dark gradient tinted by the shirt, with diagonal stripes in the club's colours."""
    h = size[1]
    bg = _vertical(size, [(0, _mix(DARK, s.body, TINT)), (1, DARK)])
    d = ImageDraw.Draw(bg, "RGBA")
    for (left, wide, opacity), colour in zip(STRIPES, (s.body, s.accent), strict=True):
        x, w, lean = left * k, wide * k, h * SLANT
        d.polygon([(x, h), (x + w, h), (x + w + lean, 0), (x + lean, 0)], fill=(*colour, opacity))
    return bg


def _figure_on(bg: Image.Image, fig: Image.Image, mask: Image.Image, k: float) -> Image.Image:
    shadow = mask.filter(ImageFilter.GaussianBlur(18 * k)).point(lambda v: round(v * SHADOW))
    shifted = ImageChops.offset(shadow, round(10 * k), round(14 * k))
    out = Image.composite(Image.new("RGB", bg.size, (0, 0, 0)), bg, shifted)
    return Image.composite(fig, out, mask)


def _rounded(size: tuple[int, int], radius: float, inset: float = 0) -> Image.Image:
    """A rounded rectangle shrunk by `inset`, drawn at 2x and reduced for smooth edges."""
    w, h, i = size[0] * 2, size[1] * 2, round(inset * 2)
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle(
        (i, i, w - 1 - i, h - 1 - i), max(round(radius * 2) - i, 0), fill=255
    )
    return m.resize(size, Image.Resampling.LANCZOS)


def _frame(img: Image.Image, s: Sample, k: float) -> Image.Image:
    """The body-colour band, the accent line inside it, transparent outside the card."""
    size, r = img.size, RADIUS * k
    band, gap, line = BAND * k, GAP * k, LINE * k
    out = Image.composite(img.convert("RGBA"), Image.new("RGBA", size, (*s.body, 255)),
                          _rounded(size, r, band))  # fmt: skip
    ring = ImageChops.subtract(_rounded(size, r, band + gap), _rounded(size, r, band + gap + line))
    out = Image.composite(Image.new("RGBA", size, (*s.accent, 255)), out, ring)
    out.putalpha(_rounded(size, r))
    return out


def _font(px: float) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(NAME_FONT, max(round(px), 8))
    font.set_variation_by_axes(NAME_AXES)
    return font


def _name(img: Image.Image, name: str, baseline: float, k: float) -> Image.Image:
    """The name in capitals, centred on `baseline`, shrunk to fit NAME_MAX_W."""
    text = name.upper()
    cap_box = _font(100).getbbox("H", anchor="ls")
    size = 100 * NAME_CAP * k / (cap_box[3] - cap_box[1])
    while True:
        font = _font(size)
        track = NAME_TRACK * size
        width = sum(font.getlength(ch) for ch in text) + track * (len(text) - 1)
        if width <= NAME_MAX_W * img.width or size < 12 * k:
            break
        size *= 0.95
    xs, x = [], (img.width - width) / 2
    for ch in text:
        xs.append(x)
        x += font.getlength(ch) + track

    def letters(stroke: int) -> Image.Image:
        layer = Image.new("L", img.size, 0)
        d = ImageDraw.Draw(layer)
        for ch, lx in zip(text, xs, strict=True):
            d.text((lx, baseline), ch, font=font, anchor="ls", fill=255,
                   stroke_width=stroke, stroke_fill=255)  # fmt: skip
        return layer

    edge = letters(round(NAME_STROKE * k))
    soft = edge.filter(ImageFilter.GaussianBlur(7 * k)).point(lambda v: round(v * NAME_SHADOW))
    out = Image.composite(Image.new("RGB", img.size, (0, 0, 0)), img,
                          ImageChops.offset(soft, 0, round(4 * k)))  # fmt: skip
    out = Image.composite(Image.new("RGB", img.size, NAME_EDGE), out, edge)
    cap = NAME_CAP * k
    t0, t1 = (baseline - cap) / img.height, baseline / img.height
    gold = _vertical(img.size, [(0, NAME_TOP), (t0, NAME_TOP), (t1, NAME_BOTTOM), (1, NAME_BOTTOM)])
    return Image.composite(gold, out, letters(0))


def card(s: Sample) -> Image.Image:
    size = SIZES[s.aspect]
    k = size[0] / 768
    fig, mask = _cropped(s, size)
    out = _figure_on(_backdrop(s, size, k), _zoomed(fig, ZOOM), _zoomed(mask, ZOOM), k)
    out = _name(out, s.name, size[1] - (BAND + GAP + LINE + NAME_ABOVE) * k, k)
    return _frame(out, s, k)


def contact_sheet(pics: list[Image.Image], out: Path) -> None:
    tw, gap, label = 240, 18, 46
    th = tw * 4 // 3
    sheet = Image.new("RGB", (gap + len(pics) * (tw + gap), gap + label + th + gap), (43, 47, 54))
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/malgunbd.ttf", 22)
    d.text((gap, gap + 8), LABEL, fill=(235, 235, 235), font=font)
    y = gap + label
    for i, pic in enumerate(pics):
        thumb = pic.resize((tw, round(tw * pic.height / pic.width)), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (gap + i * (tw + gap), y + th - thumb.height), thumb)
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="the app's data folder")
    ap.add_argument("--out", type=Path, default=Path("data/gunzo-preview"))
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--squares", type=int, default=2, help="how many 1:1 pictures to include")
    args = ap.parse_args()
    samples = load_samples(args.data, args.count, args.squares)
    args.out.mkdir(parents=True, exist_ok=True)
    pics = []
    for s in samples:
        pic = card(s)
        pic.save(args.out / f"{s.unique_id}.png")
        pics.append(pic)
        print(f"{s.unique_id}  {s.aspect}  body #{s.body}  accent #{s.accent}")
    contact_sheet(pics, args.out / "contact-sheet.png")
    print(f"{len(samples)} cards -> {args.out}")


if __name__ == "__main__":
    main()
