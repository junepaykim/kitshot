"""건조폼 cards (Gunzo style, FEAT-006): the frame colours and the identity of a card.

With `picture.background` "gunzo", each published picture becomes a card: the cutout figure
on a dark backdrop with two diagonal stripes in the club's colours (the studio picture until
its mask exists), a frame in the club's colours with rounded, transparent corners, and the
person's name in capitals at the bottom. render/card.py draws it. This module turns a kit into
the two frame colours and names a card, so publication can tell when a new name, a new club or
a new mask needs a new copy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum

from kitshot.core.kit_values import RGB, Kit

GUNZO = "gunzo"
"""The `picture.background` value that publishes cards."""

CARD_TEXT_KEY = "kitshot:card"
"""PNG text chunk that marks a published card, its value the card's published background:
publication tells a card from a plain cutout by it, as both are RGBA (pipeline/pack_plan.py)."""

CARD_VERSION = 2
"""Version of the legacy bordered drawing and its published key."""

CLASSIC_CARD_VERSION = 1


class CardStyle(StrEnum):
    LEGACY_BORDERED = "legacy_bordered"
    CLASSIC = "classic"


CARD_RGB: dict[str, RGB] = {
    "red": (200, 16, 46),
    "claret": (122, 22, 50),
    "white": (240, 240, 240),
    "black": (24, 24, 24),
    "blue": (0, 82, 204),
    "sky": (108, 172, 228),
    "navy": (20, 36, 82),
    "yellow": (250, 210, 0),
    "amber": (247, 160, 30),
    "orange": (240, 110, 20),
    "green": (0, 132, 61),
    "purple": (100, 50, 140),
    "grey": (128, 128, 128),
    "pink": (236, 100, 150),
}
"""Each kit colour (`kit_values.COLOURS`) as a card draws it."""

NEUTRAL: tuple[RGB, RGB] = ((122, 126, 134), (232, 232, 232))
"""Frame and line colours for a person without a known club kit."""

_DISTINCT = 90
"""Summed RGB difference for a second colour to stand apart from the body."""


@dataclass(frozen=True, slots=True)
class CardSpec:
    """Card typography, legacy club colours, and Classic composition provenance."""

    name: str
    body: RGB
    """The frame, the backdrop's tint and its first stripe: the shirt's main colour."""
    accent: RGB
    """The line inside the frame and the second stripe."""

    style: CardStyle = CardStyle.LEGACY_BORDERED
    crop_box: tuple[int, int, int, int] | None = None
    """Classic square crop in master pixel coordinates (left, top, right, bottom)."""
    white_studio: bool = False
    """Classic white-backdrop portraits use a lighter scrim."""

    def published_background(self, masked: bool) -> str:
        """The `images.published_background` of this card: "gunzo:" and a key that changes
        with the name and style-specific inputs that affect the drawing."""
        if self.style == CardStyle.CLASSIC:
            text = (
                f"{CardStyle.CLASSIC}|{CLASSIC_CARD_VERSION}|{self.name}|"
                f"{self.crop_box}|{int(self.white_studio)}"
            )
        else:
            text = f"{CARD_VERSION}|{self.name}|{self.body}|{self.accent}|{int(masked)}"
        return f"{GUNZO}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def background_kind(published: str) -> str:
    """ "studio", "cutout" or "gunzo" for a recorded `published_background`."""
    return GUNZO if published.startswith(f"{GUNZO}:") else published


def _distance(a: RGB, b: RGB) -> int:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def _luminance(c: RGB) -> float:
    return (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255


def card_colours(kit: Kit | None) -> tuple[RGB, RGB]:
    """The body colour of the home shirt and a second colour that stands apart from it: the
    shirt's next colour, else its collar, else black on a light shirt and white on a dark one.
    NEUTRAL without a kit."""
    if kit is None or not kit.shirt or kit.shirt[0] not in CARD_RGB:
        return NEUTRAL
    body = CARD_RGB[kit.shirt[0]]
    for name in (*kit.shirt[1:], kit.trim):
        colour = CARD_RGB.get(name) if name else None
        if colour is not None and _distance(colour, body) > _DISTINCT:
            return body, colour
    return body, (20, 20, 20) if _luminance(body) > 0.6 else (240, 240, 240)
