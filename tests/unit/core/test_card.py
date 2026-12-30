"""건조폼 card colours and identity (FEAT-006)."""

from __future__ import annotations

import pytest

from kitshot.core.card import (
    CARD_RGB,
    CARD_VERSION,
    GUNZO,
    NEUTRAL,
    CardSpec,
    CardStyle,
    background_kind,
    card_colours,
)
from kitshot.core.kit_values import COLOURS, GameShirt, Kit, game_home_kit

WHITE = (240, 240, 240)
BLACK = (20, 20, 20)


def test_every_kit_colour_has_a_card_colour() -> None:
    assert set(CARD_RGB) == set(COLOURS)


@pytest.mark.parametrize(
    ("kit", "expected"),
    [
        (None, NEUTRAL),
        (Kit(("red", "white")), (CARD_RGB["red"], CARD_RGB["white"])),
        # Claret is too close to red to show as a line, so the collar is used.
        (Kit(("red", "claret"), trim="navy"), (CARD_RGB["red"], CARD_RGB["navy"])),
        # Nothing stands apart: white on a dark shirt, black on a light one.
        (Kit(("red", "claret")), (CARD_RGB["red"], WHITE)),
        (Kit(("navy",), trim="navy"), (CARD_RGB["navy"], WHITE)),
        (Kit(("yellow",)), (CARD_RGB["yellow"], BLACK)),
        (Kit(("white",)), (CARD_RGB["white"], BLACK)),
    ],
)
def test_card_colours(kit: Kit | None, expected: tuple) -> None:
    assert card_colours(kit) == expected


def test_game_rgb_metadata_keeps_canonical_card_colours() -> None:
    source = GameShirt(3, ((250, 250, 250), (180, 10, 40), (20, 120, 50)))
    kit = game_home_kit(source)
    assert kit.game_shirt == source
    assert card_colours(kit) == (CARD_RGB["red"], CARD_RGB["white"])


def test_published_background_names_the_card() -> None:
    spec = CardSpec("Alex Example", CARD_RGB["red"], CARD_RGB["white"])
    key = spec.published_background(False)
    assert key.startswith(f"{GUNZO}:") and len(key) == len(GUNZO) + 1 + 16
    assert key == CardSpec("Alex Example", CARD_RGB["red"], CARD_RGB["white"]).published_background(
        False
    )
    others = {
        spec.published_background(True),
        CardSpec("Alex Examples", spec.body, spec.accent).published_background(False),
        CardSpec(spec.name, CARD_RGB["blue"], spec.accent).published_background(False),
        CardSpec(spec.name, spec.body, CARD_RGB["black"]).published_background(False),
    }
    assert key not in others and len(others) == 4


def test_a_new_drawing_version_names_every_card_anew(monkeypatch: pytest.MonkeyPatch) -> None:
    from kitshot.core import card

    # 2: names in scripts the condensed font lacks drawn from a fallback font (BUG-021).
    assert card.CARD_VERSION >= 2
    spec = CardSpec("손흥민", CARD_RGB["red"], CARD_RGB["white"])
    now = (spec.published_background(False), spec.published_background(True))
    monkeypatch.setattr(card, "CARD_VERSION", card.CARD_VERSION - 1)
    before = (spec.published_background(False), spec.published_background(True))
    assert not set(now) & set(before)


@pytest.mark.parametrize(
    ("recorded", "kind"),
    [("studio", "studio"), ("cutout", "cutout"), ("gunzo:0123456789abcdef", GUNZO)],
)
def test_background_kind(recorded: str, kind: str) -> None:
    assert background_kind(recorded) == kind


def test_classic_card_key_has_independent_provenance() -> None:
    from dataclasses import replace

    legacy = CardSpec("Alex Example", CARD_RGB["red"], CARD_RGB["white"])
    assert CARD_VERSION == 2
    assert legacy.published_background(False) == "gunzo:59624397fd269e30"
    assert legacy.published_background(True) == "gunzo:fae8492480a92ab3"
    classic = replace(legacy, style=CardStyle.CLASSIC)
    key = classic.published_background(False)
    assert key != legacy.published_background(False)
    assert background_kind(key) == GUNZO
    assert key == classic.published_background(True)
    assert key == replace(classic, body=NEUTRAL[0], accent=NEUTRAL[1]).published_background(False)
    changed = (
        replace(classic, name="Another Name"),
        replace(classic, white_studio=True),
        replace(classic, crop_box=(10, 20, 210, 220)),
    )
    assert len({key, *(spec.published_background(False) for spec in changed)}) == 4
