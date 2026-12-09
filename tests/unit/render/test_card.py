"""Drawing a 건조폼 card (FEAT-006): its shape, frame, name and PNG marker; names in scripts
the condensed font lacks (BUG-021)."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageFont

from kitshot.core.card import CARD_TEXT_KEY, CardSpec
from kitshot.platform import fonts
from kitshot.render import card
from kitshot.render.card import BAND, GAP, LINE, card_image, card_png, draw_card

SIZE = (768, 1024)
"""The card's base width, where its lengths are in pixels."""
BODY, ACCENT = (200, 16, 46), (240, 240, 240)
FIGURE = (10, 200, 30)


def _spec(name: str = "") -> CardSpec:
    return CardSpec(name, BODY, ACCENT)


def _mask() -> Image.Image:
    mask = Image.new("L", SIZE, 0)
    mask.paste(255, (250, 300, 520, 1000))
    return mask


def _close(a: tuple[int, ...], b: tuple[int, ...], within: int = 8) -> bool:
    return all(abs(x - y) <= within for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("masked", [False, True])
def test_card_has_a_frame_in_club_colours_and_transparent_corners(masked: bool) -> None:
    picture = Image.new("RGB", SIZE, FIGURE)
    card = draw_card(picture, _mask() if masked else None, _spec())
    assert card.mode == "RGBA" and card.size == SIZE
    w, h = SIZE
    for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        assert card.getpixel(corner)[3] == 0
    middle = h // 2
    assert card.getpixel((BAND // 2, middle)) == (*BODY, 255)
    assert _close(card.getpixel((BAND + GAP + LINE // 2, middle)), (*ACCENT, 255))
    assert card.getpixel((w // 2, middle)) == (*FIGURE, 255)
    # Without a mask the studio picture fills the frame; with one, the backdrop is behind it.
    inside = card.getpixel((BAND + GAP + LINE + 20, 40))
    assert (inside == (*FIGURE, 255)) is not masked


def test_name_sits_at_the_bottom_inside_the_frame() -> None:
    picture = Image.new("RGB", SIZE, FIGURE)
    plain = draw_card(picture, _mask(), _spec())
    named = draw_card(picture, _mask(), _spec("Bartholomew Featherstonehaugh-Wolstenholme"))
    box = ImageChops.difference(plain.convert("RGB"), named.convert("RGB")).getbbox()
    assert box is not None
    left, top, right, bottom = box
    inner = BAND + GAP + LINE
    assert top > SIZE[1] * 0.8 and bottom <= SIZE[1] - inner
    assert left >= inner and right <= SIZE[0] - inner


def test_card_png_is_marked_and_repeatable(tmp_path: Path) -> None:
    master = tmp_path / "master.png"
    Image.new("RGB", (900, 1000), FIGURE).save(master)
    spec = _spec("Short")
    key = spec.published_background(False)
    first = card_png(card_image(master, (384, 512), spec), key)
    assert first == card_png(card_image(master, (384, 512), spec), key)
    with Image.open(io.BytesIO(first)) as im:
        assert (im.mode, im.size) == ("RGBA", (384, 512))
        assert im.text[CARD_TEXT_KEY] == key
    # The marker comes before the image data, where publication looks for it.
    assert first.index(CARD_TEXT_KEY.encode()) < first.index(b"IDAT")


def test_card_image_refuses_a_mask_of_another_size(tmp_path: Path) -> None:
    master, mask = tmp_path / "master.png", tmp_path / "mask.png"
    Image.new("RGB", (48, 64)).save(master)
    Image.new("L", (64, 64)).save(mask)
    with pytest.raises(ValueError, match="mask dimensions"):
        card_image(master, (48, 64), _spec(), mask=mask)


# --- names the condensed font lacks (BUG-021) --------------------------------------------


@pytest.fixture
def fresh_fonts() -> Iterator[None]:
    """Forget the fonts kept between cards before and after a test that swaps them."""
    caches = (card._font, card._pick, card._cap)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def _latin_fonts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Two copies of Pillow's own Latin font as the card's fonts; the second one claims
    every character, so whatever the first lacks comes from it."""
    data = ImageFont.load_default(size=10).font_bytes  # type: ignore[union-attr]
    primary, fallback = tmp_path / "primary.ttf", tmp_path / "fallback.ttf"
    primary.write_bytes(data)
    fallback.write_bytes(data)
    monkeypatch.setattr(card, "card_fonts", lambda: (primary, fallback))
    monkeypatch.setattr(
        card, "has_glyph", lambda path, ch: path == fallback or fonts.has_glyph(path, ch)
    )
    return primary, fallback


def test_each_character_comes_from_the_first_font_that_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_fonts: None
) -> None:
    _latin_fonts(tmp_path, monkeypatch)
    assert [card._pick(ch) for ch in "SON 손흥민"] == [0, 0, 0, 0, 1, 1, 1]
    used: list[int] = []
    font = card._font

    def spy(index: int, px: int) -> object:
        used.append(index)
        return font(index, px)

    monkeypatch.setattr(card, "_font", spy)
    picture = Image.new("RGB", SIZE, FIGURE)
    for name in ("손흥민", "Son 흥민"):
        used.clear()
        draw_card(picture, _mask(), _spec(name))
        assert set(used) == {0, 1}  # the primary sets the capitals' height either way


def test_a_name_no_font_has_stays_in_the_primary_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_fonts: None
) -> None:
    primary, _ = _latin_fonts(tmp_path, monkeypatch)
    monkeypatch.setattr(card, "card_fonts", lambda: (primary,))
    assert [card._pick(ch) for ch in "A 손"] == [0, 0, 0]


def _hangul_fonts() -> tuple[Path, ...]:
    found = fonts.card_fonts()
    if not any(fonts.has_glyph(path, "손") for path in found):
        pytest.skip("no system font with Hangul on this PC")
    if fonts.has_glyph(found[0], "손"):
        pytest.skip("the name's own font already has Hangul")
    return found


@pytest.mark.parametrize("name", ["손흥민", "Son 흥민 Heung-Min"])
def test_korean_names_are_drawn_from_a_system_font_inside_the_frame(
    name: str, monkeypatch: pytest.MonkeyPatch, fresh_fonts: None
) -> None:
    found = _hangul_fonts()
    picture = Image.new("RGB", SIZE, FIGURE)
    plain = draw_card(picture, _mask(), _spec())
    named = draw_card(picture, _mask(), _spec(name))
    assert named.tobytes() == draw_card(picture, _mask(), _spec(name)).tobytes()
    box = ImageChops.difference(plain.convert("RGB"), named.convert("RGB")).getbbox()
    assert box is not None
    left, top, right, bottom = box
    inner = BAND + GAP + LINE
    assert top > SIZE[1] * 0.8 and bottom <= SIZE[1] - inner
    assert left >= inner and right <= SIZE[0] - inner
    # Only the primary font: the same name as boxes, which the fallback replaces.
    monkeypatch.setattr(card, "card_fonts", lambda: found[:1])
    for cache in (card._font, card._pick, card._cap):
        cache.cache_clear()
    boxes = draw_card(picture, _mask(), _spec(name))
    assert boxes.tobytes() != named.tobytes()
