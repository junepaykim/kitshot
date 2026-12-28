"""Fine colour descriptors and their compatibility with canonical kits."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core.kit_values import (
    COLOURS,
    ClubKits,
    GameShirt,
    Kit,
    colour_name,
    custom_kits_data,
    families,
    fine_shade_name,
    parse_custom_kits,
)
from kitshot.core.man_prompt import jacket_sentence, shirt_sentence


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((220, 20, 60), "crimson"),
        ((189, 25, 82), "crimson"),
        ((110, 20, 40), "claret burgundy"),
        ((255, 36, 0), "scarlet red"),
        ((50, 90, 210), "royal blue"),
        ((0, 99, 165), "royal blue"),
        ((135, 206, 235), "sky blue"),
        ((0, 0, 128), "midnight navy"),
        ((0, 128, 128), "teal"),
        ((0, 210, 190), "turquoise"),
        ((20, 165, 90), "emerald green"),
        ((20, 100, 40), "forest green"),
        ((150, 235, 180), "mint green"),
        ((125, 240, 20), "lime green"),
        ((255, 180, 0), "amber gold"),
        ((255, 230, 0), "bright yellow"),
        ((255, 200, 0), "golden yellow"),
        ((255, 110, 0), "vivid orange"),
        ((245, 150, 180), "rose pink"),
        ((145, 40, 170), "deep purple"),
        ((200, 170, 230), "lavender"),
        ((12, 12, 12), "jet black"),
        ((55, 55, 55), "charcoal"),
        ((120, 120, 120), "slate grey"),
        ((90, 74, 66), "slate grey"),
        ((200, 200, 200), "silver grey"),
        ((140, 156, 173), "silver grey"),
        ((255, 255, 255), "bright white"),
        ((250, 248, 230), "ivory white"),
        ((255, 240, 200), "cream"),
    ],
)
def test_rgb_shades(rgb: tuple[int, int, int], expected: str) -> None:
    canonical = colour_name(rgb)
    assert fine_shade_name(rgb, canonical) == expected
    assert fine_shade_name(rgb, "black") == expected


FALLBACK_SHADES = {
    "red": "crimson",
    "claret": "claret burgundy",
    "white": "ivory white",
    "black": "jet black",
    "blue": "royal blue",
    "sky": "sky blue",
    "navy": "midnight navy",
    "yellow": "bright yellow",
    "amber": "amber gold",
    "orange": "vivid orange",
    "green": "emerald green",
    "purple": "deep purple",
    "grey": "slate grey",
    "pink": "rose pink",
}


def test_canonical_fallback_shades_cover_the_whole_vocabulary() -> None:
    assert {colour: fine_shade_name(None, colour) for colour in COLOURS} == FALLBACK_SHADES


@pytest.mark.parametrize("goalkeeper", [False, True])
def test_source_metadata_preserves_legacy_kit_contracts(goalkeeper: bool) -> None:
    legacy = Kit(("amber",), trim="white", goalkeeper=goalkeeper)
    source = GameShirt(3, ((150, 20, 40), (250, 180, 5), (250, 250, 250)))
    enriched = replace(legacy, game_shirt=source)
    assert legacy.game_shirt is None
    assert legacy.game_pattern is None
    assert enriched.game_pattern == "stripes"
    assert enriched == legacy
    assert hash(enriched) == hash(legacy)
    assert repr(enriched) == repr(legacy)
    assert enriched.signature() == legacy.signature()
    assert enriched.describe() == legacy.describe()
    assert enriched.data() == legacy.data()
    assert enriched.rank_tags() == legacy.rank_tags()
    assert enriched.colours() == legacy.colours()
    assert families(enriched.colours()) == families(legacy.colours())
    assert enriched.words() == legacy.words()
    assert enriched.words(crop="bust", gesture="gloves") == legacy.words(
        crop="bust", gesture="gloves"
    )
    assert shirt_sentence(enriched) == shirt_sentence(legacy)
    assert jacket_sentence(enriched) == jacket_sentence(legacy)


def test_custom_kit_serialization_excludes_game_metadata() -> None:
    source = GameShirt(1, ((255, 255, 255), (210, 20, 30), (20, 20, 20)))
    home = Kit(("red",), trim="white", shorts="black")
    keeper = Kit(("green",), gloves="black", goalkeeper=True)
    enriched = ClubKits(replace(home, game_shirt=source), replace(keeper, game_shirt=source))
    data = custom_kits_data({123: enriched})
    assert data == custom_kits_data({123: ClubKits(home, keeper)})
    restored = parse_custom_kits(data)[123]
    assert restored == enriched
    assert restored.signatures() == enriched.signatures()
    assert restored.home.game_shirt is restored.goalkeeper.game_shirt is None
