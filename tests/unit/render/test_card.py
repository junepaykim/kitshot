"""Drawing a 건조폼 card (FEAT-006): its shape, frame, name and PNG marker."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from kitshot.core.card import CARD_TEXT_KEY, CardSpec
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
