"""Bounded, read-only analysis of transparent front-facing 2D football shirts."""

from __future__ import annotations

import io
import math
import os
import stat
import struct
from dataclasses import asdict, fields
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any, Literal, get_args

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from kitshot.core.kit_values import PATTERNS, RGB, GameShirt, PackShirt, TwoToneRegion

EXTRACTOR_VERSION = 6
MAX_PNG_BYTES = 16 * 1024 * 1024
MAX_DIMENSION = 4096
SIZE = 128
_PATTERNS = frozenset(PATTERNS) - {"cross"}
_COLLARS = ("round", "v", "polo")


def _rgb(value: Any) -> RGB:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError("invalid pack RGB")
    if any(type(channel) is not int or not 0 <= channel <= 255 for channel in value):
        raise ValueError("invalid pack RGB channel")
    return tuple(value)


def decode_pack_shirt(data: dict[str, Any]) -> PackShirt:
    """Validate the complete cache record before returning prompt metadata."""
    if not isinstance(data, dict) or set(data) != {"version", *(f.name for f in fields(PackShirt))}:
        raise ValueError("invalid pack record fields")
    if type(data["version"]) is not int or data["version"] != EXTRACTOR_VERSION:
        raise ValueError("unsupported pack record version")
    pattern = data["pattern"]
    if not isinstance(pattern, str) or pattern not in _PATTERNS:
        raise ValueError("invalid pack pattern")
    colours = data["pattern_rgbs"]
    if not isinstance(colours, (list, tuple)):
        raise TypeError("invalid pattern colours")
    low, high = PATTERNS[pattern]
    if not low <= len(colours) + 1 <= high:
        raise ValueError("invalid pattern colour count")
    body = _rgb(data["body_rgb"])
    pattern_rgbs = tuple(_rgb(rgb) for rgb in colours)
    if len({body, *pattern_rgbs}) != len(pattern_rgbs) + 1:
        raise ValueError("duplicate pattern colours")
    collar = data["collar_shape"]
    if collar is not None and collar not in _COLLARS:
        raise ValueError("invalid pack collar")
    optional = {
        key: None if data[key] is None else _rgb(data[key])
        for key in ("collar_rgb", "sleeve_rgb", "accent_rgb")
    }
    for key in ("directional", "shoulder_stripes"):
        if type(data[key]) is not bool:
            raise ValueError("invalid pack flag")
    if data["shoulder_stripes"] and optional["accent_rgb"] is None:
        raise ValueError("missing shoulder stripe colour")
    region = data["two_tone_region"]
    if region is not None and (
        pattern != "two-tone"
        or region not in get_args(TwoToneRegion)
        or data["directional"] != (region not in ("top", "bottom"))
    ):
        raise ValueError("invalid two-tone region")
    return PackShirt(
        body_rgb=body,
        pattern=pattern,
        pattern_rgbs=pattern_rgbs,
        collar_shape=collar,
        **optional,
        directional=data["directional"],
        shoulder_stripes=data["shoulder_stripes"],
        two_tone_region=region,
    )


def encode_pack_shirt(shirt: PackShirt) -> dict[str, Any]:
    data = {"version": EXTRACTOR_VERSION, **asdict(shirt)}
    decode_pack_shirt(data)
    return data


def _load(path: Path) -> Image.Image | None:
    if path.is_symlink() or path.is_junction():
        return None
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_PNG_BYTES:
        return None
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_PNG_BYTES:
            return None
        contents = stream.read(MAX_PNG_BYTES + 1)
    if len(contents) > MAX_PNG_BYTES or len(contents) < 33:
        return None
    # Inspect IHDR before Pillow parses ancillary chunks or decompresses pixels.
    if contents[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        return None
    width, height = struct.unpack_from(">II", contents, 16)
    if min(width, height) < 32 or max(width, height) > MAX_DIMENSION:
        return None
    try:
        with Image.open(io.BytesIO(contents), formats=("PNG",)) as image:
            if image.size != (width, height) or getattr(image, "n_frames", 1) != 1:
                return None
            if "A" not in image.getbands() and "transparency" not in image.info:
                return None
            image.verify()
        with Image.open(io.BytesIO(contents), formats=("PNG",)) as image:
            rgba = image.convert("RGBA")
    except Exception:  # noqa: BLE001 - isolate the untrusted PNG decoder
        # Pillow can raise arbitrary parser exceptions on ancillary chunks, even
        # after CRC verification, when convert() finishes loading the pixel data.
        return None
    alpha = rgba.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
    box = alpha.getbbox()
    if box is None:
        return None
    width, height = box[2] - box[0], box[3] - box[1]
    if min(width, height) < 24 or not 0.75 <= width / height <= 1.8:
        return None
    return rgba.crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR)


def _count(mask: Image.Image) -> int:
    return mask.histogram()[255]


def _fraction(mask: Image.Image) -> float:
    return _count(mask) / (mask.width * mask.height)


def _silhouette(alpha: Image.Image) -> tuple[int, int] | None:
    """Find the lower torso edges and require bilateral upper sleeve extensions."""
    lower = alpha.crop((0, 82, SIZE, 119))
    box = lower.getbbox()
    if box is None:
        return None
    left, _, right, _ = box
    width = right - left
    if not 0.43 * SIZE <= width <= 0.83 * SIZE or abs(left + right - SIZE) > 12:
        return None
    if _fraction(lower.crop((left + 3, 0, right - 3, lower.height))) < 0.94:
        return None
    if not 0.45 <= _fraction(alpha) <= 0.88:
        return None
    upper_left = alpha.crop((0, 19, left, 62))
    upper_right = alpha.crop((right, 19, SIZE, 62))
    if min(_fraction(upper_left), _fraction(upper_right)) < 0.24:
        return None
    if (
        _fraction(ImageChops.difference(alpha, alpha.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        > 0.12
    ):
        return None
    if _fraction(alpha.crop((left + 4, 34, right - 4, 81))) < 0.94:
        return None
    # A back collar can fill the neck opening in a front-facing kit icon.
    # Without a clear opening, require stronger evidence of the shirt contour:
    # tapered shoulders, sleeves extending past the torso and straight sides.
    if _fraction(alpha.crop((SIZE // 2 - 5, 0, SIZE // 2 + 5, 8))) > 0.65:
        top = alpha.crop((0, 0, SIZE, 8)).getbbox()
        sleeves = alpha.crop((0, 19, SIZE, 62)).getbbox()
        if top is None or sleeves is None:
            return None
        if min(top[0] - sleeves[0], sleeves[2] - top[2]) < 12:
            return None
        if min(left - sleeves[0], sleeves[2] - right) < 8:
            return None
        for y in (74, 90, 106, 122):
            row = alpha.crop((0, y, SIZE, y + 1)).getbbox()
            if row is None or max(abs(row[0] - left), abs(row[2] - right)) > 6:
                return None
    return left, right


def _lab(rgb: RGB) -> tuple[float, float, float]:
    """sRGB to D65 CIE L*a*b*, evaluated only on palette entries."""
    linear = [
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (c / 255 for c in rgb)
    ]
    r, g, b = linear
    xyz = (
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.072175 * b,
        (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883,
    )
    x, y, z = (v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116 for v in xyz)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _distance(first: RGB, second: RGB) -> float:
    a, b = _lab(first), _lab(second)
    # Reduce the contribution of luminance to group shaded fabric.
    return math.dist((a[0] * 0.68, *a[1:]), (b[0] * 0.68, *b[1:]))


def _same_fabric(first: RGB, second: RGB) -> bool:
    """Recognize multiplicative shading while retaining contrasting dark/light fabrics."""
    if _distance(first, second) < 19:
        return True
    high, low = sorted((max(first), max(second)), reverse=True)
    if low < 0.42 * high or high - low > 105:
        return False
    # The chromaticity of a shaded textile changes much less than its luminance.
    a = tuple(c / max(1, max(first)) for c in first)
    b = tuple(c / max(1, max(second)) for c in second)
    return math.dist(a, b) < 0.075


def _fabric_rgb(image: Image.Image, mask: Image.Image) -> RGB:
    """Sample the lighter quartile of the original pixels in each fabric group."""
    # A quantizer bin may average sparse trim and unrelated sponsor colours.
    # Channel percentiles preserve the prevailing shade without that averaging.
    histogram = image.histogram(mask=mask)
    target = _count(mask) * 0.72

    def channel(start: int) -> int:
        cumulative = accumulate(histogram[start : start + 256])
        return next(i for i, count in enumerate(cumulative) if count >= target)

    return channel(0), channel(256), channel(512)


def _merge_shades(groups: list[tuple[RGB, Image.Image]]) -> list[tuple[RGB, Image.Image]]:
    """Join masks whose representative colours converged after shade compensation."""
    result: list[tuple[RGB, Image.Image]] = []
    for rgb, mask in groups:
        for index, (previous_rgb, previous_mask) in enumerate(result):
            if _same_fabric(rgb, previous_rgb):
                result[index] = (previous_rgb, ImageChops.lighter(previous_mask, mask))
                break
        else:
            result.append((rgb, mask))
    return result


def _palette(
    image: Image.Image, alpha: Image.Image, hint: GameShirt | None
) -> list[tuple[RGB, Image.Image]]:
    # Quantize in Pillow, then merge neighbouring palette bins in perceptual space.
    indexed = image.convert("RGB").quantize(colors=32, dither=Image.Dither.NONE)
    palette = indexed.getpalette()
    assert palette is not None
    hist = indexed.histogram(mask=alpha)
    groups: list[tuple[RGB, list[int]]] = []
    for index in sorted(range(32), key=lambda i: -hist[i]):
        if not hist[index]:
            continue
        rgb = _rgb(palette[3 * index : 3 * index + 3])
        close = min(
            (g for g in groups if _same_fabric(rgb, g[0])),
            key=lambda g: _distance(rgb, g[0]),
            default=None,
        )
        if close is not None:
            close[1].append(index)
        else:
            groups.append((rgb, [index]))
    shades = []
    for rgb, indices in groups:
        # The lighter quartile compensates typical downward shading without whitening black.
        candidates = sorted(indices, key=lambda i: _lab(_rgb(palette[3 * i : 3 * i + 3]))[0])
        remaining = sum(hist[i] for i in candidates) * 0.72
        for i in candidates:
            remaining -= hist[i]
            if remaining <= 0:
                rgb = _rgb(palette[3 * i : 3 * i + 3])
                break
        lookup = [255 if i in indices else 0 for i in range(256)]
        mask = indexed.point(lookup, mode="L")
        mask = ImageChops.multiply(mask, alpha)
        shades.append((rgb, mask))
    # Resolve fine colours from the original fabric after grouping quantized
    # bins. This can reunite shaded ends of a stripe split by antialiasing.
    fabrics = _merge_shades(shades)
    result = _merge_shades([(_fabric_rgb(image, mask), mask) for _, mask in fabrics])
    if hint is not None:
        anchored = []
        for rgb, mask in result:
            closest = min(hint.colours, key=lambda c: _distance(rgb, c))
            if _distance(rgb, closest) < 14:
                rgb = _rgb([round(0.65 * a + 0.35 * b) for a, b in zip(rgb, closest, strict=True)])
            anchored.append((rgb, mask))
        return anchored
    return result


def _profile(mask: Image.Image, *, vertical: bool) -> list[float]:
    if not vertical:
        mask = mask.transpose(Image.Transpose.TRANSPOSE)
    return [_fraction(mask.crop((x, 0, x + 1, mask.height))) for x in range(mask.width)]


def _runs(values: list[float], threshold: float = 0.68) -> list[tuple[int, int]]:
    runs = []
    start = None
    for index, value in enumerate([*values, 0]):
        if value >= threshold and start is None:
            start = index
        elif value < threshold and start is not None:
            if index - start >= 2:
                runs.append((start, index))
            start = None
    return runs


def _mark_occlusion(masks: list[Image.Image]) -> Image.Image:
    """Identify compact chest colour groups that cannot span a fabric panel."""
    occlusion = Image.new("L", masks[0].size)
    for mask in masks:
        box = mask.getbbox()
        if box is None:
            continue
        x0, y0, x1, y1 = box
        if (
            _fraction(mask) <= 0.12
            and 0 < x0 < x1 < mask.width
            and 0 < y0 < y1 <= mask.height * 0.65
            and x1 - x0 <= mask.width * 0.85
            and y1 - y0 <= mask.height * 0.35
        ):
            occlusion = ImageChops.lighter(occlusion, mask)
    return occlusion


def _axis_pattern(mask: Image.Image, vertical: bool, occlusion: Image.Image) -> str | None:
    profile = _profile(mask, vertical=vertical)
    # Ignore compact foreign-colour marks when measuring fabric continuity. Require
    # visible fabric on at least a fifth of the line so an entirely hidden region
    # cannot be interpreted as a stripe.
    hidden = _profile(occlusion, vertical=vertical)
    profile = [
        min(1.0, value / (1 - lost)) if lost <= 0.8 else value
        for value, lost in zip(profile, hidden, strict=True)
    ]
    runs = _runs(profile, 0.78)
    if not vertical and len(runs) >= 2:
        # A body-coloured sponsor on a chest band can split its full-width
        # runs. Bridge compact chest gaps only where the fabric continues
        # along both sides; actual gaps between hoops lack that continuity.
        edge = max(1, mask.width // 8)
        for (_, start), (end, _) in pairwise(runs):
            if end - start > 0.15 * mask.height or end > 0.65 * mask.height:
                continue
            left = mask.crop((0, start, edge, end))
            right = mask.crop((mask.width - edge, start, mask.width, end))
            if min(_fraction(left), _fraction(right)) >= 0.90:
                profile[start:end] = [1.0] * (end - start)
        runs = _runs(profile, 0.78)
    if not runs or sum(b - a for a, b in runs) < 0.70 * sum(profile):
        return None
    size = len(profile)
    if len(runs) >= 2:
        thin = max(b - a for a, b in runs) <= 0.10 * size
        return (
            ("pinstripes" if thin else "stripes")
            if vertical
            else ("thin-hoops" if thin else "hoops")
        )
    start, end = runs[0]
    if (start < 3 or end > size - 3) and end - start >= 0.30 * size:
        return "two-tone"
    # A broad oval or other organic motif can peak near full coverage once;
    # require sustained continuity across the stripe instead.
    if start >= 3 and end <= size - 3 and sum(profile[start:end]) >= 0.90 * (end - start):
        return (
            "centre-stripe"
            if vertical and abs((start + end) / 2 - size / 2) < size * 0.15
            else "band"
            if not vertical
            else None
        )
    return None


def _diagonal(mask: Image.Image) -> str | None:
    # Row-centres of a continuous diagonal band (or two halves of a V).
    def slope(part: Image.Image) -> float | None:
        centers = []
        for y in range(0, part.height, 3):
            box = part.crop((0, y, part.width, min(y + 3, part.height))).getbbox()
            if box is not None and 2 <= box[2] - box[0] <= part.width * 0.8:
                centers.append((y, (box[0] + box[2]) / 2))
        if len(centers) < part.height / 7:
            return None
        ys, xs = zip(*centers, strict=True)
        ym, xm = sum(ys) / len(ys), sum(xs) / len(xs)
        variance = sum((y - ym) ** 2 for y in ys)
        gradient = sum((y - ym) * (x - xm) for y, x in centers) / variance
        error = sum(abs(x - xm - gradient * (y - ym)) for y, x in centers) / len(centers)
        return gradient if abs(gradient) >= 0.25 and error <= 4 else None

    half = mask.width // 2
    left = slope(mask.crop((0, 0, half, mask.height)))
    right = slope(mask.crop((half, 0, mask.width, mask.height)))
    if left is not None and right is not None and left * right < 0:
        return "chevron"
    if slope(mask) is not None:
        # A diagonal division fills one side of the shirt; a sash is a bounded band.
        edge_rows = _profile(mask, vertical=False)
        if _fraction(mask) >= 0.36 and max(edge_rows) >= 0.90:
            return "two-tone"
        return "sash"
    return None


def _pattern(mask: Image.Image, occlusion: Image.Image) -> str | None:
    # Opening removes isolated logo pixels; directional continuity is checked on the raw
    # mask so fine pinstripes survive. Low-coverage marks must have long continuous runs.
    for vertical in (True, False):
        if pattern := _axis_pattern(mask, vertical, occlusion):
            return pattern
    fraction = _fraction(mask)
    # A thin blended edge can follow the entire diagonal of a sash. Require
    # enough fabric area for an independent diagonal panel.
    if fraction >= 0.045 and (pattern := _diagonal(mask)):
        return pattern
    if fraction < 0.17:
        return None
    opened = mask.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    if _count(opened) < 0.7 * _count(mask):
        return None
    # Alternating, repeated blocks versus a four-quarter shirt.
    rows = [
        _runs(_profile(mask.crop((0, y, mask.width, y + 1)), vertical=True))
        for y in range(0, mask.height, 4)
    ]
    cols = [
        _runs(_profile(mask.crop((x, 0, x + 1, mask.height)), vertical=False))
        for x in range(0, mask.width, 4)
    ]
    if (
        sum(len(r) >= 2 for r in rows) > len(rows) * 0.5
        and sum(len(c) >= 2 for c in cols) > len(cols) * 0.5
    ):
        return "checks"
    quadrants = [
        _fraction(mask.crop((x, y, x + mask.width // 2, y + mask.height // 2)))
        for y in (0, mask.height // 2)
        for x in (0, mask.width // 2)
    ]
    if (
        min(quadrants[0], quadrants[3]) > 0.75
        and max(quadrants[1], quadrants[2]) < 0.25
        or min(quadrants[1], quadrants[2]) > 0.75
        and max(quadrants[0], quadrants[3]) < 0.25
    ):
        return "two-tone"
    if sum(q > 0.10 for q in quadrants) >= 3 and fraction >= 0.23:
        return "mixed"
    return None


def _two_tone_region(body: Image.Image, other: Image.Image) -> TwoToneRegion | None:
    """Match both fabric masks to complementary layouts, ignoring uncovered marks."""
    width, height = body.size
    mid_x, mid_y = width // 2, height // 2
    layouts: list[tuple[TwoToneRegion, TwoToneRegion, list[list[tuple[int, int]]]]] = [
        ("left", "right", [[(0, 0), (mid_x - 1, 0), (mid_x - 1, height), (0, height)]]),
        ("top", "bottom", [[(0, 0), (width, 0), (width, mid_y - 1), (0, mid_y - 1)]]),
        ("upper-left", "lower-right", [[(0, 0), (width - 1, 0), (0, height - 1)]]),
        ("upper-right", "lower-left", [[(0, 0), (width - 1, 0), (width - 1, height - 1)]]),
        (
            "quarters-upper-left",
            "quarters-upper-right",
            [
                [(0, 0), (mid_x - 1, 0), (mid_x - 1, mid_y - 1), (0, mid_y - 1)],
                [(mid_x, mid_y), (width, mid_y), (width, height), (mid_x, height)],
            ],
        ),
    ]
    body_count, other_count = _count(body), _count(other)
    if not body_count or not other_count:
        return None
    scores = []
    for first, second, polygons in layouts:
        panel = Image.new("L", body.size)
        draw = ImageDraw.Draw(panel)
        for polygon in polygons:
            draw.polygon(polygon, fill=255)
        body_overlap = _count(ImageChops.multiply(body, panel)) / body_count
        other_overlap = _count(ImageChops.multiply(other, panel)) / other_count
        scores.extend(
            [
                (min(body_overlap, 1 - other_overlap), first),
                (min(1 - body_overlap, other_overlap), second),
            ]
        )
    scores.sort(reverse=True)
    best, region = scores[0]
    return region if best >= 0.80 and best - scores[1][0] >= 0.08 else None


def _collar(
    palette: list[tuple[RGB, Image.Image]], alpha: Image.Image, body: RGB
) -> tuple[RGB | None, Literal["round", "v", "polo"] | None]:
    region = (43, 0, 85, 32)
    opening = ImageChops.invert(alpha.crop(region))
    # Only the central neck opening is used; transparent corners are excluded.
    center = opening.crop((12, 0, 30, 32))
    box = center.getbbox()
    if box is None or box[3] < 3:
        return None, None
    depth = box[3]
    # Trim follows the inside edge on both sides and across the bottom. Ignore
    # the top corners where the outer shoulder contour can touch this crop.
    edge = ImageChops.subtract(opening.filter(ImageFilter.MaxFilter(3)), opening)
    sections = [(x, 3, x + 14, 32) for x in (0, 14, 28)]
    lengths = [_count(edge.crop(box)) for box in sections]
    best_rgb = None
    best_mask = None
    for rgb, mask in palette:
        if rgb == body:
            continue
        overlap = ImageChops.multiply(mask.crop(region), edge)
        if not all(
            length >= 3 and _count(overlap.crop(box)) >= 0.7 * length
            for box, length in zip(sections, lengths, strict=True)
        ):
            continue
        # A solid upper panel surrounds the opening but extends past both sides.
        if all(_fraction(mask.crop((x, 7, x + 8, 18))) > 0.8 for x in (35, 85)):
            continue
        best_rgb, best_mask = rgb, mask
        break
    if best_mask is not None:
        # A polo has two broad tabs that end above the chest. Vertical fabric
        # stripes can flank the opening too, but continue below the collar.
        lower = best_mask.crop((43, min(depth + 3, 24), 85, 32))
        below = best_mask.crop((43, 36, 85, 36 + lower.height))
        tabs = ImageChops.subtract(lower, below)
        left = _fraction(tabs.crop((0, 0, 18, tabs.height)))
        middle = _fraction(tabs.crop((18, 0, 24, tabs.height)))
        right = _fraction(tabs.crop((24, 0, 42, tabs.height)))
        # Hoops add the same coverage to both tabs and the gap between them.
        if min(left, right) - middle >= 0.1:
            return best_rgb, "polo"

    # At half depth a V opening tapers faster than a rounded opening.
    def width(y: int) -> int:
        line = opening.crop((0, y, 42, y + 1)).getbbox()
        return line[2] - line[0] if line else 0

    top = max(width(y) for y in range(min(4, depth)))
    middle = width(min(depth - 1, round(depth * 0.65)))
    return best_rgb, "v" if depth >= 7 and middle < top * 0.61 else "round"


def _details(
    palette: list[tuple[RGB, Image.Image]],
    alpha: Image.Image,
    left: int,
    right: int,
    body: RGB,
    pattern_rgbs: list[RGB],
) -> tuple[RGB | None, RGB | None]:
    sleeve = accent = None
    sleeve_boxes = ((4, 24, left, 55), (right, 24, SIZE - 4, 55))
    sleeve_sizes = [_count(alpha.crop(box)) for box in sleeve_boxes]
    for rgb, mask in palette:
        if rgb == body:
            continue
        sleeve_cover = [
            _count(mask.crop(box)) / max(1, count)
            for box, count in zip(sleeve_boxes, sleeve_sizes, strict=True)
        ]
        if min(sleeve_cover) >= 0.78 and sleeve is None:
            sleeve = rgb
        # Shoulder accents are local. A shaded portion of a torso pattern can
        # occupy a separate palette group and still reach both shoulders.
        if rgb == sleeve or rgb in pattern_rgbs:
            continue
        shoulders = (mask.crop((left - 4, 5, 42, 28)), mask.crop((86, 5, right + 4, 28)))
        if (
            all(
                part.width >= 8
                and any(len(_runs(_profile(part, vertical=v), 0.42)) >= 2 for v in (True, False))
                for part in shoulders
            )
            and _fraction(mask.crop((left, 32, right, 48))) < 0.1
        ):
            accent = rgb
    return sleeve, accent


def extract_pack_shirt(path: Path, hint: GameShirt | None = None) -> PackShirt | None:
    """Extract fixed vocabulary metadata from a bounded PNG; invalid images fall back."""
    try:
        image = _load(path)
        if image is None:
            return None
        alpha = image.getchannel("A").point(lambda a: 255 if a >= 220 else 0)
        torso = _silhouette(alpha)
        if torso is None:
            return None
        left, right = torso
        palette = _palette(image, alpha, hint)
        box = (left + 4, 32, right - 4, 119)
        ranked = sorted(palette, key=lambda item: -_count(item[1].crop(box)))
        if not ranked:
            return None
        occlusion = _mark_occlusion([mask.crop(box) for _, mask in ranked])
        body = ranked[0][0]
        pattern = "plain"
        others: list[RGB] = []
        directional = False
        two_tone_region = None
        for rgb, mask in ranked[1:]:
            if rgb == body or rgb in others:
                continue
            candidate = _pattern(ImageChops.subtract(mask.crop(box), occlusion), occlusion)
            if candidate is None:
                continue
            if not others:
                pattern = candidate
                if pattern == "sash":
                    directional = True
                elif pattern == "two-tone":
                    panel = mask.crop(box)
                    two_tone_region = _two_tone_region(ranked[0][1].crop(box), panel)
                    directional = (
                        _fraction(
                            ImageChops.difference(
                                panel, panel.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                            )
                        )
                        > 0.30
                    )
                    if two_tone_region is not None:
                        directional = two_tone_region not in ("top", "bottom")
            if candidate == pattern and len(others) < PATTERNS[pattern][1] - 1:
                others.append(rgb)
        sleeve, accent = _details(palette, alpha, left, right, body, others)
        if pattern == "plain" and sleeve is not None:
            pattern, others = "sleeves", [sleeve]
        collar_rgb, collar_shape = _collar(palette, alpha, body)
        return PackShirt(
            body_rgb=body,
            pattern=pattern,
            pattern_rgbs=tuple(others),
            collar_rgb=collar_rgb,
            collar_shape=collar_shape,
            sleeve_rgb=sleeve,
            accent_rgb=accent,
            directional=directional,
            shoulder_stripes=accent is not None,
            two_tone_region=two_tone_region,
        )
    except (OSError, ValueError, SyntaxError, EOFError, struct.error, Image.DecompressionBombError):
        return None
