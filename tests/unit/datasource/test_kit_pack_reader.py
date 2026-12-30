from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from kitshot.core.kit_values import RGB, GameShirt, Kit, PackShirt, colour_name, fine_shade_name
from kitshot.core.zimage_kit import directional_kit, shirt_sentence
from kitshot.datasource.kit_pack_reader import (
    EXTRACTOR_VERSION,
    MAX_PNG_BYTES,
    decode_pack_shirt,
    encode_pack_shirt,
    extract_pack_shirt,
)
from kitshot.datasource.kit_packs import load_pack_shirts

RED = (205, 25, 30)
BLUE = (25, 60, 200)
WHITE = (245, 245, 245)


def _shirt(
    pattern: str,
    collar: str = "round",
    *,
    clutter: bool = False,
    shaded: bool = False,
    full_pattern: bool = False,
    trim: RGB | None = WHITE,
    closed_neck: bool = False,
) -> Image.Image:
    size = (128, 128)
    alpha = Image.new("L", size)
    draw = ImageDraw.Draw(alpha)
    draw.polygon(
        [
            (45, 0),
            (83, 0),
            (110, 12),
            (127, 47),
            (105, 60),
            (99, 47),
            (99, 127),
            (29, 127),
            (29, 47),
            (22, 60),
            (0, 47),
            (17, 12),
        ],
        fill=255,
    )
    if not closed_neck and collar == "v":
        draw.polygon([(48, 0), (80, 0), (64, 22)], fill=0)
    elif not closed_neck:
        draw.ellipse((48, -13, 80, 18), fill=0)
    fabric = Image.new("RGB", size, RED)
    draw = ImageDraw.Draw(fabric)
    if pattern in ("stripes", "pinstripes"):
        if full_pattern:
            width, starts = (
                (3, range(0, 128, 10)) if pattern == "pinstripes" else (7, range(-3, 128, 14))
            )
        else:
            width, starts = (3 if pattern == "pinstripes" else 9), (35, 54, 73, 92)
        for x in starts:
            draw.rectangle((x, 0 if full_pattern else 25, x + width - 1, 127), fill=BLUE)
    elif pattern in ("hoops", "thin-hoops"):
        if full_pattern:
            width, starts = (
                (3, range(3, 128, 8)) if pattern == "thin-hoops" else (11, range(3, 128, 22))
            )
        else:
            width, starts = (4 if pattern == "thin-hoops" else 11), (39, 61, 83, 105)
        x0, x1 = (0, 127) if full_pattern else (29, 99)
        for y in starts:
            draw.rectangle((x0, y, x1, y + width - 1), fill=BLUE)
    elif pattern == "centre-stripe":
        draw.rectangle((55, 24, 73, 127), fill=BLUE)
    elif pattern == "band":
        draw.rectangle((29, 59, 99, 78), fill=BLUE)
    elif pattern == "sash":
        draw.line((21, 20, 106, 125), fill=BLUE, width=15)
    elif pattern == "chevron":
        draw.line((29, 45, 64, 81, 99, 45), fill=BLUE, width=12)
    elif pattern == "two-tone":
        draw.rectangle((64, 0, 127, 127) if full_pattern else (64, 24, 99, 127), fill=BLUE)
    elif pattern == "checks":
        for y in range(26, 128, 16):
            for x in range(29, 100, 16):
                if ((x - 29) // 16 + (y - 26) // 16) % 2 == 0:
                    draw.rectangle((x, y, min(x + 15, 99), y + 15), fill=BLUE)
    elif pattern == "mixed":
        draw.ellipse((34, 44, 91, 95), fill=BLUE)
    elif pattern == "sleeves":
        draw.polygon([(0, 0), (38, 0), (48, 24), (29, 48), (29, 64), (0, 64)], fill=BLUE)
        draw.polygon([(128, 0), (90, 0), (80, 24), (99, 48), (99, 64), (128, 64)], fill=BLUE)
    if trim is not None:
        if collar == "v":
            draw.line((48, 0, 64, 22, 80, 0), fill=trim, width=7)
        elif collar == "polo":
            draw.arc((45, -16, 83, 22), 0, 180, fill=trim, width=7)
            draw.polygon([(45, 7), (61, 18), (52, 33), (43, 16)], fill=trim)
            draw.polygon([(83, 7), (67, 18), (76, 33), (85, 16)], fill=trim)
        else:
            draw.arc((45, -16, 83, 23), 0, 180, fill=trim, width=7)
    if clutter:
        draw.rectangle((38, 51, 49, 62), fill=(10, 220, 50))
        if pattern in {"band", "centre-stripe"}:
            draw.rectangle((41, 66, 87, 72), fill=(240, 210, 10))
        else:
            for x in range(41, 88, 7):
                draw.rectangle((x, 66, x + 3, 72), fill=(240, 210, 10))
    if shaded:
        shade = Image.new("L", (1, 128))
        shade.putdata([round(255 - y * 1.2) for y in range(128)])
        shade = shade.resize(size)
        fabric = ImageChops.multiply(fabric, Image.merge("RGB", (shade, shade, shade)))
    fabric.putalpha(alpha)
    return fabric


def _antialiased(shirt: Image.Image) -> Image.Image:
    return shirt.resize((512, 512), Image.Resampling.NEAREST).resize(
        (320, 320), Image.Resampling.LANCZOS
    )


@pytest.mark.parametrize(
    "pattern",
    [
        "plain",
        "stripes",
        "hoops",
        "pinstripes",
        "thin-hoops",
        "centre-stripe",
        "band",
        "sash",
        "chevron",
        "two-tone",
        "checks",
        "sleeves",
        "mixed",
    ],
)
@pytest.mark.parametrize("antialiased", [False, True])
def test_patterns(tmp_path: Path, pattern: str, antialiased: bool) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern)
    if antialiased:
        shirt = _antialiased(shirt)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    expected_colours = {"red"} if pattern == "plain" else {"red", "blue"}
    colours = (result.body_rgb, *result.pattern_rgbs)
    assert {colour_name(rgb) for rgb in colours} == expected_colours
    assert len(colours) == len(expected_colours)
    assert result.directional == (pattern in {"sash", "two-tone"})
    assert decode_pack_shirt(json.loads(json.dumps(encode_pack_shirt(result)))) == result


@pytest.mark.parametrize("collar", ["round", "v", "polo"])
@pytest.mark.parametrize("pattern,trim", [("plain", WHITE), ("stripes", BLUE), ("hoops", BLUE)])
def test_collar(tmp_path: Path, collar: str, pattern: str, trim: RGB) -> None:
    path = tmp_path / "shirt.png"
    _shirt(pattern, collar, full_pattern=True, trim=trim).save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    assert result.collar_shape == collar
    assert result.collar_rgb == trim
    assert colour_name(result.collar_rgb) == ("white" if pattern == "plain" else "blue")


def _assert_red_and_blue(result: PackShirt) -> None:
    colours = (result.body_rgb, *result.pattern_rgbs)
    assert sorted(colour_name(rgb) for rgb in colours) == ["blue", "red"]


@pytest.mark.parametrize("antialiased", [False, True])
@pytest.mark.parametrize("lettering", [False, True])
@pytest.mark.parametrize("sponsor_colour", [RED, BLUE], ids=["body", "pattern"])
def test_band_with_fabric_coloured_sponsor(
    tmp_path: Path, antialiased: bool, lettering: bool, sponsor_colour: RGB
) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt("band")
    draw = ImageDraw.Draw(shirt)
    y = 66 if sponsor_colour == RED else 43
    if lettering:
        for x in range(41, 88, 7):
            draw.rectangle((x, y, x + 3, y + 6), fill=(*sponsor_colour, 255))
    else:
        draw.rectangle((41, y, 87, y + 6), fill=(*sponsor_colour, 255))
    if antialiased:
        shirt = _antialiased(shirt)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == "band"
    _assert_red_and_blue(result)
    assert {result.body_rgb, *result.pattern_rgbs} == {RED, BLUE}


@pytest.mark.parametrize(
    "pattern,full_pattern", [("stripes", True), ("two-tone", True), ("hoops", False)]
)
@pytest.mark.parametrize("collar", ["round", "v"])
@pytest.mark.parametrize("antialiased", [False, True])
def test_pattern_at_self_coloured_neck(
    tmp_path: Path, pattern: str, full_pattern: bool, collar: str, antialiased: bool
) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, collar, full_pattern=full_pattern, trim=None)
    if antialiased:
        shirt = _antialiased(shirt)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    assert result.collar_shape == collar
    assert result.collar_rgb is None
    _assert_red_and_blue(result)


@pytest.mark.parametrize("pattern", ["stripes", "pinstripes", "hoops", "thin-hoops"])
@pytest.mark.parametrize("antialiased", [False, True])
def test_pattern_across_shoulders(tmp_path: Path, pattern: str, antialiased: bool) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, full_pattern=True)
    if antialiased:
        shirt = _antialiased(shirt)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    _assert_red_and_blue(result)
    assert result.accent_rgb is None
    assert result.shoulder_stripes is False
    assert result.collar_shape == "round"
    assert result.collar_rgb is not None and colour_name(result.collar_rgb) == "white"


@pytest.mark.parametrize(
    "pattern,collar",
    [("stripes", "round"), ("pinstripes", "v"), ("thin-hoops", "polo"), ("centre-stripe", "v")],
)
def test_shaded_pattern_and_trim(tmp_path: Path, pattern: str, collar: str) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, collar, full_pattern=True, clutter=True, shaded=True)
    _antialiased(shirt).save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    _assert_red_and_blue(result)
    assert result.collar_shape == collar
    assert result.collar_rgb is not None and colour_name(result.collar_rgb) == "white"
    assert result.accent_rgb is None
    assert result.shoulder_stripes is False


@pytest.mark.parametrize(
    "pattern",
    [
        "plain",
        "stripes",
        "hoops",
        "thin-hoops",
        "band",
        "centre-stripe",
        "sash",
        "two-tone",
        "pinstripes",
        "sleeves",
        "chevron",
        "checks",
        "mixed",
    ],
)
@pytest.mark.parametrize("antialiased", [False, True])
def test_clutter_and_shading(tmp_path: Path, pattern: str, antialiased: bool) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, clutter=True, shaded=True)
    if antialiased:
        shirt = _antialiased(shirt)
    shirt.save(path)
    result = extract_pack_shirt(path, GameShirt(1, (WHITE, RED, BLUE)))
    assert result is not None
    assert result.pattern == pattern
    expected_colours = {"red"} if pattern == "plain" else {"red", "blue"}
    colours = (result.body_rgb, *result.pattern_rgbs)
    assert {colour_name(rgb) for rgb in colours} == expected_colours
    assert len(colours) == len(expected_colours)
    expected_sleeve = "blue" if pattern == "sleeves" else None
    if not antialiased and pattern in {"plain", "stripes", "hoops"}:
        assert colour_name(result.body_rgb) == "red"
    if (
        pattern in {"stripes", "hoops", "checks", "two-tone"}
        and colour_name(result.body_rgb) == "blue"
    ):
        expected_sleeve = "red"
    assert (colour_name(result.sleeve_rgb) if result.sleeve_rgb else None) == expected_sleeve
    assert result.accent_rgb is None


@pytest.mark.parametrize(
    "pattern,shallow,shaded",
    [("plain", False, False), ("plain", True, False), ("stripes", False, True)],
)
def test_closed_neck_shirts(tmp_path: Path, pattern: str, shallow: bool, shaded: bool) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, closed_neck=True, shaded=shaded, clutter=shaded)
    if shallow:
        alpha = shirt.getchannel("A")
        ImageDraw.Draw(alpha).rectangle((59, 0, 68, 0), fill=0)
        shirt.putalpha(alpha)
    if shaded:
        shirt = shirt.resize((768, 768), Image.Resampling.NEAREST).resize(
            (480, 480), Image.Resampling.LANCZOS
        )
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    if pattern == "plain":
        assert result.body_rgb == RED
        assert result.pattern_rgbs == ()
    else:
        _assert_red_and_blue(result)
    assert result.collar_shape is None
    assert result.collar_rgb is None


@pytest.mark.parametrize(
    "kind",
    [
        "square",
        "circle",
        "opaque",
        "corrupt",
        "tiny",
        "oversized",
        "texture",
        "shield",
        "badge",
        "tapered-badge",
    ],
)
def test_invalid_images(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "shirt.png"
    if kind == "corrupt":
        path.write_bytes(b"not a PNG")
    elif kind == "opaque":
        Image.new("RGB", (128, 128), RED).save(path)
    elif kind == "tiny":
        Image.new("RGBA", (12, 12), RED).save(path)
    elif kind == "oversized":
        Image.new("RGBA", (4097, 32), RED).save(path)
    else:
        image = Image.new("RGBA", (128, 128))
        draw = ImageDraw.Draw(image)
        if kind == "circle":
            draw.ellipse((4, 4, 123, 123), fill=RED)
        elif kind == "shield":
            draw.polygon([(0, 0), (127, 0), (127, 45), (64, 127), (0, 45)], fill=RED)
        elif kind == "badge":
            draw.polygon(
                [(0, 0), (127, 0), (127, 55), (99, 78), (99, 127), (29, 127), (29, 78), (0, 55)],
                fill=RED,
            )
        elif kind == "tapered-badge":
            draw.polygon(
                [
                    (45, 0),
                    (83, 0),
                    (110, 12),
                    (127, 47),
                    (99, 73),
                    (99, 84),
                    (88, 127),
                    (39, 127),
                    (29, 84),
                    (29, 73),
                    (0, 47),
                    (17, 12),
                ],
                fill=RED,
            )
        elif kind == "texture":
            draw.rectangle((4, 4, 56, 123), fill=RED)
            draw.rectangle((70, 4, 123, 123), fill=BLUE)
        else:
            draw.rectangle((8, 8, 120, 120), fill=RED)
        image.save(path)
    assert extract_pack_shirt(path) is None


@pytest.mark.parametrize("pattern,accent", [("plain", BLUE), ("hoops", WHITE)])
def test_shoulder_stripes(tmp_path: Path, pattern: str, accent: RGB) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt(pattern, full_pattern=True)
    alpha = shirt.getchannel("A")
    draw = ImageDraw.Draw(shirt)
    for y in (12, 18, 24):
        draw.rectangle((27, y, 41, y + 2), fill=accent)
        draw.rectangle((86, y, 100, y + 2), fill=accent)
    shirt.putalpha(alpha)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == pattern
    assert result.shoulder_stripes
    assert result.accent_rgb == accent


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 0),
        ("version", EXTRACTOR_VERSION - 1),
        ("version", True),
        ("pattern", "sponsor text"),
        ("pattern", []),
        ("body_rgb", [256, 0, 0]),
        ("body_rgb", [1, False, 3]),
        ("pattern_rgbs", [[1, 2, 3]]),
        ("collar_shape", "brand"),
        ("collar_rgb", [1, 2]),
        ("directional", "yes"),
        ("shoulder_stripes", True),
        ("extra", "free text"),
        ("two_tone_region", "left"),
        ("two_tone_region", "sponsor text"),
    ],
)
def test_codec_rejects_invalid_payload(tmp_path: Path, field: str, value: object) -> None:
    path = tmp_path / "shirt.png"
    _shirt("plain").save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    payload = encode_pack_shirt(result)
    payload[field] = value
    with pytest.raises((ValueError, TypeError)):
        decode_pack_shirt(payload)


@pytest.mark.parametrize(
    "region,directional", [("top", True), ("left", False), ("brand", True), ([], True)]
)
def test_codec_rejects_invalid_two_tone_region(region, directional):
    payload = encode_pack_shirt(PackShirt(RED, "two-tone", (BLUE,)))
    payload.update(two_tone_region=region, directional=directional)
    with pytest.raises(ValueError):
        decode_pack_shirt(payload)


def test_cache_round_trip_and_invalid_payload(tmp_path: Path) -> None:
    graphics = tmp_path / "fm" / "graphics"
    graphics.mkdir(parents=True)
    path = graphics / "shirt.png"
    _shirt("stripes").save(path)
    (graphics / "config.xml").write_text(
        '<root><record from="shirt" to="graphics/pictures/team/123/kits/home"/></root>',
        encoding="utf-8",
    )
    data = tmp_path / "data"
    calls = []

    def extract(path: Path, hint: GameShirt | None) -> PackShirt | None:
        calls.append(hint)
        return extract_pack_shirt(path, hint)

    def load(
        version: int = EXTRACTOR_VERSION, hint: GameShirt | None = None
    ) -> dict[int, PackShirt]:
        return load_pack_shirts(
            graphics,
            data,
            extract=extract,
            encode=encode_pack_shirt,
            decode=decode_pack_shirt,
            extractor_version=version,
            hints={123: hint} if hint else None,
        )

    first = load()
    assert first[123].pattern == "stripes"
    assert load() == first
    assert len(calls) == 1
    entry = data / "kit-packs" / "123.json"
    payload = json.loads(entry.read_text())
    payload["shirt"]["pattern"] = "untrusted text"
    entry.write_text(json.dumps(payload))
    assert load() == first
    assert len(calls) == 2
    payload = json.loads(entry.read_text())
    payload["shirt"]["two_tone_region"] = "left"
    entry.write_text(json.dumps(payload))
    assert load() == first
    assert len(calls) == 3
    hint = GameShirt(3, (BLUE, RED, WHITE))
    assert load(hint=hint)[123].pattern == "stripes"
    assert calls[-1] == hint
    assert len(calls) == 4
    assert load(EXTRACTOR_VERSION + 1, hint)[123].pattern == "stripes"
    assert len(calls) == 5


@pytest.mark.parametrize("kind", ["bytes", "dimensions"])
def test_bounds_rejected_before_pillow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    path = tmp_path / "huge.png"
    if kind == "bytes":
        with path.open("wb") as stream:
            stream.truncate(MAX_PNG_BYTES + 1)
    else:
        Image.new("RGBA", (4097, 32), RED).save(path)

    def unexpected_open(*args: object, **kwargs: object) -> None:
        pytest.fail("unsafe PNG reached Pillow")

    monkeypatch.setattr(Image, "open", unexpected_open)
    assert extract_pack_shirt(path) is None


def test_hint_only_anchors_nearby_colours(tmp_path: Path) -> None:
    path = tmp_path / "shirt.png"
    _shirt("plain", shaded=True).save(path)
    base = extract_pack_shirt(path)
    distant = extract_pack_shirt(path, GameShirt(1, (BLUE, BLUE, BLUE)))
    anchored = extract_pack_shirt(path, GameShirt(1, (RED, RED, RED)))
    assert base is not None and distant is not None and anchored is not None
    assert distant.body_rgb == base.body_rgb
    assert base.body_rgb[0] < anchored.body_rgb[0] <= RED[0]
    assert anchored.pattern == "plain"


@pytest.mark.parametrize(
    "layout,directional,blue_region,red_region,geometry",
    [
        ("horizontal", False, "bottom", "top", "split horizontally"),
        ("horizontal-top", False, "top", "bottom", "split horizontally"),
        ("diagonal", True, "upper-left", "lower-right", "split diagonally"),
        ("diagonal-other", True, "upper-right", "lower-left", "split diagonally"),
        ("diagonal-lower-left", True, "lower-left", "upper-right", "split diagonally"),
        ("diagonal-lower-right", True, "lower-right", "upper-left", "split diagonally"),
        (
            "quarters",
            True,
            "quarters-upper-left",
            "quarters-upper-right",
            "four alternating quarters",
        ),
        (
            "quarters-other",
            True,
            "quarters-upper-right",
            "quarters-upper-left",
            "four alternating quarters",
        ),
        ("vertical-left", True, "left", "right", "split vertically"),
        ("vertical-right", True, "right", "left", "split vertically"),
    ],
)
def test_two_tone_variants(
    tmp_path: Path, layout: str, directional: bool, blue_region: str, red_region: str, geometry: str
) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt("plain")
    alpha = shirt.getchannel("A")
    draw = ImageDraw.Draw(shirt)
    if layout == "horizontal":
        draw.rectangle((29, 77, 99, 127), fill=BLUE)
    elif layout == "diagonal":
        draw.polygon([(29, 32), (99, 32), (29, 119)], fill=BLUE)
    elif layout == "horizontal-top":
        draw.rectangle((29, 24, 99, 73), fill=BLUE)
    elif layout == "diagonal-other":
        draw.polygon([(29, 32), (99, 32), (99, 119)], fill=BLUE)
    elif layout == "diagonal-lower-left":
        draw.polygon([(29, 32), (29, 119), (99, 119)], fill=BLUE)
    elif layout == "diagonal-lower-right":
        draw.polygon([(99, 32), (29, 119), (99, 119)], fill=BLUE)
    elif layout == "vertical-left":
        draw.rectangle((29, 24, 61, 127), fill=BLUE)
    elif layout == "vertical-right":
        draw.rectangle((67, 24, 99, 127), fill=BLUE)
    elif layout == "quarters-other":
        draw.rectangle((64, 32, 99, 75), fill=BLUE)
        draw.rectangle((29, 76, 63, 119), fill=BLUE)
    else:
        draw.rectangle((29, 32, 63, 75), fill=BLUE)
        draw.rectangle((64, 76, 99, 119), fill=BLUE)
    shirt.putalpha(alpha)
    shirt.save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == "two-tone"
    assert result.directional is directional
    assert result.two_tone_region == (
        blue_region if colour_name(result.body_rgb) == "blue" else red_region
    )
    result = decode_pack_shirt(json.loads(json.dumps(encode_pack_shirt(result))))
    kit = Kit(("red", "blue"), "two-tone", pack_shirt=result)
    assert directional_kit(kit) is directional
    sentence = shirt_sentence(kit)
    assert geometry in sentence
    for rgb in (result.body_rgb, *result.pattern_rgbs):
        colour = colour_name(rgb)
        shade = fine_shade_name(rgb, colour)
        region = blue_region if colour == "blue" else red_region
        if region.startswith("quarters-"):
            side = region.removeprefix("quarters-upper-")
            opposite = "left" if side == "right" else "right"
            assert f"{shade} upper {side} and lower {opposite}" in sentence
        else:
            assert f"{shade} {region} half" in sentence


@pytest.mark.parametrize("colour", [(245, 245, 245), (22, 22, 22)])
def test_neutral_shading(tmp_path: Path, colour: tuple[int, int, int]) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt("plain")
    alpha = shirt.getchannel("A")
    fabric = Image.new("RGB", shirt.size, colour)
    shade = Image.new("L", (1, 128))
    shade.putdata([round(255 - y * 0.8) for y in range(128)])
    shade = shade.resize(shirt.size)
    fabric = ImageChops.multiply(fabric, Image.merge("RGB", (shade, shade, shade)))
    fabric.putalpha(alpha)
    fabric.save(path)
    result = extract_pack_shirt(path, GameShirt(1, (colour, colour, colour)))
    assert result is not None
    assert result.pattern == "plain"
    assert colour_name(result.body_rgb) == colour_name(colour)


def test_png_integrity_and_animation(tmp_path: Path) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt("plain")
    shirt.save(path)
    contents = path.read_bytes()
    path.write_bytes(contents[:-30])
    assert extract_pack_shirt(path) is None
    shirt.save(path, save_all=True, append_images=[_shirt("stripes")], duration=100, loop=0)
    assert extract_pack_shirt(path) is None
    shirt.convert("RGB").save(path, format="JPEG")
    assert extract_pack_shirt(path) is None


def test_empty_iccp_after_idat(tmp_path: Path) -> None:
    path = tmp_path / "shirt.png"
    _shirt("plain").save(path)
    png = path.read_bytes()
    # A valid CRC passes verify(), but Pillow parses this chunk during load_end().
    empty_profile = struct.pack(">I4sI", 0, b"iCCP", zlib.crc32(b"iCCP"))
    path.write_bytes(png[:-12] + empty_profile + png[-12:])
    assert extract_pack_shirt(path) is None


def test_three_colour_stripes_and_palette_png(tmp_path: Path) -> None:
    path = tmp_path / "shirt.png"
    shirt = _shirt("plain")
    alpha = shirt.getchannel("A")
    draw = ImageDraw.Draw(shirt)
    for x, colour in ((36, BLUE), (48, WHITE), (60, BLUE), (72, WHITE)):
        draw.rectangle((x, 34, x + 6, 127), fill=colour)
    shirt.putalpha(alpha)
    shirt.quantize(colors=16).save(path)
    result = extract_pack_shirt(path)
    assert result is not None
    assert result.pattern == "stripes"
    assert {colour_name(rgb) for rgb in (result.body_rgb, *result.pattern_rgbs)} == {
        "red",
        "blue",
        "white",
    }
