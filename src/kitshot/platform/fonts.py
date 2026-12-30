"""The fonts for text drawn into pictures: the name on a 건조폼 card (FEAT-006, BUG-021).

Bahnschrift, a condensed face that ships with Windows 10 and later, from Windows' fonts folder
(also from WSL, under /mnt/c), followed by the system fonts that cover what it lacks: Malgun
Gothic for Hangul, Yu Gothic and Microsoft YaHei for Japanese and Chinese, Segoe UI for most
other scripts. Elsewhere DejaVu Sans Condensed Bold, then Noto Sans CJK, NanumGothic and
DejaVu Sans where the system has them. With none of them the caller uses Pillow's own font.
Classic Gunzo first uses the bundled Bebas Neue (SIL OFL 1.1), followed by system fonts.

Pillow draws a character missing from a font as a box and never looks in another font, so
`has_glyph` reads each font's character map (its `cmap` table) and the caller draws every
character with the first font in `card_fonts` that has it.
"""

from __future__ import annotations

import os
import struct
import sys
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import BinaryIO

BEBAS_NEUE = "BebasNeue-Regular.ttf"
BAHNSCHRIFT = "bahnschrift.ttf"
_WINDOWS = (
    BAHNSCHRIFT,
    "malgunbd.ttf",
    "malgun.ttf",
    "YuGothB.ttc",
    "msyhbd.ttc",
    "segoeuib.ttf",
    "segoeui.ttf",
)
"""Font files in Windows' fonts folder, in the order a character tries them."""
_SYSTEM = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
    Path("/usr/share/fonts/dejavu/DejaVuSansCondensed-Bold.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
)
"""Font files of other systems, tried after Windows' own."""


def _windows_fonts() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    return Path("/mnt/c/Windows/Fonts")


@lru_cache(maxsize=2)
def card_fonts(classic: bool = False) -> tuple[Path, ...]:
    """The card's font files present on this PC, looked up once per process: the name's own
    font first, then the fonts for characters it lacks. Empty when none is present."""
    folder = _windows_fonts()
    paths = (*(folder / name for name in _WINDOWS), *_SYSTEM)
    if classic:
        bundled = resources.files("kitshot").joinpath("data", "fonts", BEBAS_NEUE)
        paths = (Path(str(bundled)), *paths)
    return tuple(p for p in paths if p.is_file())


def has_glyph(path: Path, ch: str) -> bool:
    """Whether the font file at `path` draws the character `ch`: False for a font whose
    character map cannot be read."""
    return ord(ch) in coverage(path)


@lru_cache(maxsize=16)
def coverage(path: Path) -> frozenset[int]:
    """The code points the font file at `path` maps to a glyph (the first font of a
    collection); empty when the file is missing or not a TrueType/OpenType font."""
    try:
        with path.open("rb") as f:
            return frozenset(_read_cmap(f))
    except (OSError, ValueError, struct.error):
        return frozenset()


def _read(f: BinaryIO, offset: int, size: int) -> bytes:
    f.seek(offset)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated font file")
    return data


def _read_cmap(f: BinaryIO) -> set[int]:
    start = 0
    if _read(f, 0, 4) == b"ttcf":
        (start,) = struct.unpack(">I", _read(f, 12, 4))
    (count,) = struct.unpack(">H", _read(f, start + 4, 2))
    records = _read(f, start + 12, 16 * count)
    for i in range(count):
        tag, _, offset, length = struct.unpack_from(">4sIII", records, 16 * i)
        if tag == b"cmap":
            return _cmap_codes(_read(f, offset, length))
    raise ValueError("no cmap table")


def _cmap_codes(cmap: bytes) -> set[int]:
    """The code points of every Unicode subtable (formats 4 and 12) in a `cmap` table."""
    (count,) = struct.unpack_from(">H", cmap, 2)
    codes: set[int] = set()
    for i in range(count):
        platform, encoding, offset = struct.unpack_from(">HHI", cmap, 4 + 8 * i)
        if platform == 0 or (platform == 3 and encoding in (1, 10)):
            (fmt,) = struct.unpack_from(">H", cmap, offset)
            if fmt == 4:
                codes |= _format4(cmap, offset)
            elif fmt == 12:
                codes |= _format12(cmap, offset)
    return codes


def _format4(cmap: bytes, at: int) -> set[int]:
    (seg_x2,) = struct.unpack_from(">H", cmap, at + 6)
    segs = seg_x2 // 2
    ends = at + 14
    starts = ends + seg_x2 + 2
    deltas = starts + seg_x2
    range_offsets = deltas + seg_x2
    codes: set[int] = set()
    for s in range(segs):
        (end,) = struct.unpack_from(">H", cmap, ends + 2 * s)
        (first,) = struct.unpack_from(">H", cmap, starts + 2 * s)
        (delta,) = struct.unpack_from(">h", cmap, deltas + 2 * s)
        where = range_offsets + 2 * s
        (range_offset,) = struct.unpack_from(">H", cmap, where)
        for code in range(first, min(end, 0xFFFE) + 1):
            if range_offset == 0:
                glyph = (code + delta) & 0xFFFF
            else:
                (glyph,) = struct.unpack_from(">H", cmap, where + range_offset + 2 * (code - first))
                if glyph:
                    glyph = (glyph + delta) & 0xFFFF
            if glyph:
                codes.add(code)
    return codes


def _format12(cmap: bytes, at: int) -> set[int]:
    (groups,) = struct.unpack_from(">I", cmap, at + 12)
    codes: set[int] = set()
    for g in range(groups):
        first, end, glyph = struct.unpack_from(">III", cmap, at + 16 + 12 * g)
        codes.update(range(first + (glyph == 0), end + 1))
    return codes
