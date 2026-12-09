"""The card's fonts (BUG-021): the fallback order and each font's characters."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from PIL import ImageFont

from kitshot.platform import fonts


def _cmap(*subtables: tuple[int, int, bytes]) -> bytes:
    """A `cmap` table of (platform, encoding, subtable) records."""
    head = struct.pack(">HH", 0, len(subtables))
    offset = 4 + 8 * len(subtables)
    records, bodies = b"", b""
    for platform, encoding, body in subtables:
        records += struct.pack(">HHI", platform, encoding, offset + len(bodies))
        bodies += body
    return head + records + bodies


def _format4(segments: list[tuple[int, int, int, list[int] | None]]) -> bytes:
    """Segments of (first, last, delta, glyph ids or None for the delta alone)."""
    segs = len(segments)
    ends = b"".join(struct.pack(">H", last) for _, last, _, _ in segments)
    starts = b"".join(struct.pack(">H", first) for first, _, _, _ in segments)
    deltas = b"".join(struct.pack(">h", delta) for _, _, delta, _ in segments)
    offsets, glyphs = b"", b""
    for s, (_, _, _, ids) in enumerate(segments):
        if ids is None:
            offsets += struct.pack(">H", 0)
        else:
            # From this segment's idRangeOffset word to its first glyph id.
            offsets += struct.pack(">H", 2 * (segs - s) + len(glyphs))
            glyphs += b"".join(struct.pack(">H", g) for g in ids)
    body = ends + b"\0\0" + starts + deltas + offsets + glyphs
    return struct.pack(">HHHHHHH", 4, 14 + len(body), 0, 2 * segs, 0, 0, 0) + body


def _format12(groups: list[tuple[int, int, int]]) -> bytes:
    body = b"".join(struct.pack(">III", *g) for g in groups)
    return struct.pack(">HHIII", 12, 0, 16 + len(body), 0, len(groups)) + body


def _sfnt(cmap: bytes, at: int = 0) -> bytes:
    """A font with only a `cmap` table, as if it started `at` bytes into its file."""
    table_at = at + 12 + 16
    return (
        struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
        + struct.pack(">4sIII", b"cmap", 0, table_at, len(cmap))
        + cmap
    )


TABLE = _cmap(
    (
        3,
        1,
        _format4(
            [
                (ord("A"), ord("C"), 10, None),
                # The middle code maps to glyph 0: missing.
                (ord("x"), ord("z"), 0, [5, 0, 7]),
                (0xFFFF, 0xFFFF, 1, None),
            ]
        ),
    ),
    (1, 0, _format12([(ord("Q"), ord("Q"), 3)])),  # a Macintosh table: not read
    (3, 10, _format12([(0xAC00, 0xAC02, 0), (0x1F600, 0x1F600, 9)])),
)


def test_coverage_reads_unicode_subtables(tmp_path: Path) -> None:
    font = tmp_path / "font.ttf"
    font.write_bytes(_sfnt(TABLE))
    assert fonts.coverage(font) == {
        ord("A"), ord("B"), ord("C"), ord("x"), ord("z"), 0xAC01, 0xAC02, 0x1F600
    }  # fmt: skip
    assert fonts.has_glyph(font, "B") and fonts.has_glyph(font, "\U0001f600")
    assert not fonts.has_glyph(font, "y")  # glyph 0
    assert not fonts.has_glyph(font, "가")  # the group's first code is glyph 0
    assert not fonts.has_glyph(font, "Q")


def test_coverage_reads_the_first_font_of_a_collection(tmp_path: Path) -> None:
    font = tmp_path / "fonts.ttc"
    font.write_bytes(b"ttcf" + struct.pack(">HHII", 1, 0, 1, 16) + _sfnt(TABLE, at=16))
    assert fonts.has_glyph(font, "A") and fonts.has_glyph(font, "각")


def test_unreadable_fonts_cover_nothing(tmp_path: Path) -> None:
    garbage, truncated = tmp_path / "garbage.ttf", tmp_path / "truncated.ttf"
    garbage.write_bytes(b"not a font at all")
    truncated.write_bytes(_sfnt(TABLE)[:40])
    for path in (garbage, truncated, tmp_path / "missing.ttf"):
        assert fonts.coverage(path) == frozenset()
        assert not fonts.has_glyph(path, "A")


def test_a_real_font_lacks_hangul(tmp_path: Path) -> None:
    """Pillow's own font, a Latin face, as a file: Latin letters yes, Hangul no."""
    font = tmp_path / "aileron.ttf"
    font.write_bytes(ImageFont.load_default(size=10).font_bytes)  # type: ignore[union-attr]
    assert all(fonts.has_glyph(font, ch) for ch in "SON HEUNG-MIN")
    assert not any(fonts.has_glyph(font, ch) for ch in "손흥민")


def test_card_fonts_keep_the_fallback_order_and_skip_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = tmp_path / "Windows" / "Fonts"
    windows.mkdir(parents=True)
    for name in ("segoeuib.ttf", "malgunbd.ttf", fonts.BAHNSCHRIFT):
        (windows / name).write_bytes(b"")
    system = tmp_path / "DejaVuSans-Bold.ttf"
    system.write_bytes(b"")
    monkeypatch.setattr(fonts, "_windows_fonts", lambda: windows)
    monkeypatch.setattr(fonts, "_SYSTEM", (tmp_path / "missing.ttc", system))
    fonts.card_fonts.cache_clear()
    try:
        found = fonts.card_fonts()
        assert [p.name for p in found] == [
            fonts.BAHNSCHRIFT, "malgunbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"
        ]  # fmt: skip
        monkeypatch.setattr(fonts, "_windows_fonts", lambda: tmp_path / "nowhere")
        monkeypatch.setattr(fonts, "_SYSTEM", ())
        fonts.card_fonts.cache_clear()
        assert fonts.card_fonts() == ()
    finally:
        fonts.card_fonts.cache_clear()
