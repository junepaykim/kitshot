"""Synthetic FM27 template and enriched trim metadata regressions (FEAT-052)."""

from __future__ import annotations

import pytest

from kitshot.core.kit_values import (
    SHIRT_STYLES,
    GameShirt,
    Kit,
    game_collar_slot,
    game_home_kit,
    game_kits,
    game_plain_accent,
    parse_kit,
)

BLUE = (0, 0, 255)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)


@pytest.mark.parametrize(
    ("style", "pattern", "slots"),
    [
        (17, "centre-stripe", (1,)),
        (18, "centre-stripe", (1,)),
        (26, "sleeves", (1,)),
        (27, "sleeves", (1,)),
        (34, "band", (1,)),
        (40, "band", (1, 3)),
        (42, "stripes", (1, 3)),
        (50, "band", (1, 3)),
        (52, "band", (1, 3)),
        (54, "band", (1, 3)),
        (55, "pinstripes", (1,)),
    ],
)
def test_expanded_template_slots(style: int, pattern: str, slots: tuple[int, ...]) -> None:
    assert SHIRT_STYLES[style] == (pattern, slots)
    source = GameShirt(style, (RED, BLUE, WHITE))
    kits = game_kits(source, source)
    expected = ("blue", "red", "white") if len(slots) == 2 else ("blue", "red")
    assert kits.home == Kit(expected, pattern)
    assert kits.home.game_shirt == kits.goalkeeper.game_shirt == source
    assert kits.home.game_pattern == kits.goalkeeper.game_pattern == pattern
    assert kits.goalkeeper == Kit(("blue",), goalkeeper=True)
    assert parse_kit("synthetic", kits.home.data(), goalkeeper=False, shorts_required=False) == (
        kits.home
    )
    assert game_home_kit(GameShirt(style, (BLUE, BLUE, BLUE))) == Kit(("blue",))
    assert game_collar_slot(source) == (None if len(slots) == 2 else 3)
    assert game_plain_accent(source) is None


@pytest.mark.parametrize("style", [40, 42, 50, 52, 54])
@pytest.mark.parametrize(
    ("first", "body", "third", "expected_home", "expected_keeper"),
    [
        (RED, BLUE, GREEN, ("blue", "red", "green"), "green"),
        (GREEN, BLUE, (255, 255, 0), ("blue", "green", "yellow"), "yellow"),
        (BLUE, BLUE, GREEN, ("blue", "green"), "green"),
        (RED, BLUE, RED, ("blue", "red"), "green"),
        (RED, BLUE, BLUE, ("blue", "red"), "green"),
    ],
)
def test_new_third_slot_preserves_inferred_goalkeeper(
    style: int,
    first: tuple[int, int, int],
    body: tuple[int, int, int],
    third: tuple[int, int, int],
    expected_home: tuple[str, ...],
    expected_keeper: str,
) -> None:
    kits = game_kits(GameShirt(style, (first, body, third)), None)
    assert kits.home.shirt == expected_home
    assert kits.goalkeeper == Kit((expected_keeper,), goalkeeper=True)
    assert kits.goalkeeper.game_shirt is None


@pytest.mark.parametrize(
    ("style", "placement", "collar_slot", "matching_collar_slot"),
    [
        (1, "subtle trim details", 3, 1),
        (10, "side panels", 2, 2),
        (25, "thin shoulder stripes", 3, 1),
        (35, "V-insert below the neck", 3, 3),
        (36, "shoulder-seam piping", 2, 2),
    ],
)
def test_plain_accent_and_collar_projection_preserve_legacy_signature(
    style: int, placement: str, collar_slot: int, matching_collar_slot: int
) -> None:
    source = GameShirt(style, (RED, BLUE, WHITE))
    matching = GameShirt(style, (RED, BLUE, BLUE))
    for shirt in (source, matching):
        kit = game_home_kit(shirt)
        assert kit.signature() == "home|blue|plain|trim=red|shorts="
        assert kit.data() == {"shirt": ["blue"], "pattern": "plain", "trim": "red"}
        assert game_plain_accent(shirt) == (placement, "scarlet red")
    assert game_collar_slot(source) == collar_slot
    assert game_collar_slot(matching) == matching_collar_slot
    assert game_plain_accent(GameShirt(style, (BLUE, BLUE, WHITE))) is None


def test_plain_accent_retains_distinct_fine_shades_within_one_legacy_colour() -> None:
    source = GameShirt(25, ((0, 255, 0), (0, 100, 0), WHITE))
    assert game_home_kit(source).signature() == "home|green|plain|trim=|shorts="
    assert game_plain_accent(source) == ("thin shoulder stripes", "bright green")
    assert game_collar_slot(source) == 3


def test_unknown_template_still_uses_only_body_and_slot_one() -> None:
    assert game_home_kit(GameShirt(255, (RED, BLUE, WHITE))) == Kit(("blue", "red"), "mixed")
    assert game_home_kit(GameShirt(255, (BLUE, BLUE, RED))) == Kit(("blue",))
    assert game_plain_accent(GameShirt(255, (RED, BLUE, WHITE))) is None
