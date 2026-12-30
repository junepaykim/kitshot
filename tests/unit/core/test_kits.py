"""Synthetic FM27 template and enriched trim metadata regressions (FEAT-052)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from kitshot.core.kit_values import (
    SHIRT_STYLES,
    ClubKits,
    GameShirt,
    Kit,
    KitTable,
    PackShirt,
    custom_kits_data,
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


PACK_SHIRT = PackShirt(
    body_rgb=(230, 230, 230),
    pattern="sash",
    pattern_rgbs=((200, 20, 30),),
    collar_rgb=(30, 30, 30),
    collar_shape="v",
    sleeve_rgb=(20, 60, 180),
    accent_rgb=(210, 170, 20),
    directional=True,
    shoulder_stripes=True,
)
PACK = Kit(("white", "red"), pattern="sash", trim="black", pack_shirt=PACK_SHIRT)
CUSTOM = ClubKits(Kit(("purple",)), Kit(("orange",), goalkeeper=True))
TABLE = ClubKits(Kit(("blue",)), Kit(("yellow",), goalkeeper=True))
GAME = ClubKits(Kit(("red",)), Kit(("green",), goalkeeper=True))
CATALOG = ClubKits(Kit(("sky",)), Kit(("purple",), goalkeeper=True))
BUNDLED = ClubKits(Kit(("navy",)), Kit(("black",), goalkeeper=True))
FALLBACK = ClubKits(Kit(("grey",)), Kit(("white",), goalkeeper=True))


@pytest.mark.parametrize("report_first", [False, True])
def test_pack_precedence_and_goalkeeper_isolation(report_first: bool) -> None:
    table = KitTable(
        clubs={1: TABLE, 2: TABLE, 3: TABLE, 4: TABLE},
        fallback=FALLBACK,
        game={club: GAME for club in range(1, 7)},
        catalog={club: CATALOG for club in range(1, 9)},
        bundled={club: BUNDLED for club in range(1, 10)},
        custom={1: CUSTOM, 2: CUSTOM},
        packs={1: PACK, 3: PACK, 5: PACK, 7: PACK, 10: PACK},
        report_first=report_first,
    )
    estimate, estimate_source = (CATALOG, "catalog") if report_first else (BUNDLED, "bundled")
    cases = [
        (1, CUSTOM.home, "custom", CUSTOM.goalkeeper, "custom"),
        (2, CUSTOM.home, "custom", CUSTOM.goalkeeper, "custom"),
        (3, PACK, "pack", TABLE.goalkeeper, "table"),
        (4, TABLE.home, "table", TABLE.goalkeeper, "table"),
        (5, PACK, "pack", GAME.goalkeeper, "game"),
        (6, GAME.home, "game", GAME.goalkeeper, "game"),
        (7, PACK, "pack", estimate.goalkeeper, estimate_source),
        (8, estimate.home, estimate_source, estimate.goalkeeper, estimate_source),
        (9, BUNDLED.home, "bundled", BUNDLED.goalkeeper, "bundled"),
        (10, PACK, "pack", FALLBACK.goalkeeper, "fallback"),
        (11, FALLBACK.home, "fallback", FALLBACK.goalkeeper, "fallback"),
        (None, FALLBACK.home, "fallback", FALLBACK.goalkeeper, "fallback"),
    ]
    for club_id, home, home_source, keeper, keeper_source in cases:
        assert table.kit_for(club_id, False) == (home, home_source)
        assert table.kit_for(club_id, True) == (keeper, keeper_source)
        assert table.signature_for(club_id, False) == home.signature()
        assert table.signature_for(club_id, True) == keeper.signature()


def test_pack_metadata_is_immutable_plain_data() -> None:
    assert asdict(PACK_SHIRT) == {
        "body_rgb": (230, 230, 230),
        "pattern": "sash",
        "pattern_rgbs": ((200, 20, 30),),
        "collar_rgb": (30, 30, 30),
        "collar_shape": "v",
        "sleeve_rgb": (20, 60, 180),
        "accent_rgb": (210, 170, 20),
        "directional": True,
        "shoulder_stripes": True,
        "two_tone_region": None,
    }
    assert hash(PACK_SHIRT) == hash(replace(PACK_SHIRT))
    with pytest.raises(FrozenInstanceError):
        PACK_SHIRT.directional = False


def test_pack_changes_signature_without_changing_canonical_kit_contract() -> None:
    canonical = replace(PACK, pack_shirt=None)
    assert canonical.signature() == "home|white+red|sash|trim=black|shorts="
    assert PACK.signature() != canonical.signature()
    assert PACK.signature() == replace(PACK, pack_shirt=replace(PACK_SHIRT)).signature()
    altered = replace(PACK, pack_shirt=replace(PACK_SHIRT, collar_shape="polo"))
    assert PACK.signature() != altered.signature()
    assert PACK.rank_tags() == canonical.rank_tags()
    assert PACK.words() == canonical.words()
    assert custom_kits_data({1: ClubKits(PACK, GAME.goalkeeper)}) == custom_kits_data(
        {1: ClubKits(canonical, GAME.goalkeeper)}
    )


def test_pack_two_tone_region_changes_signature():
    top = Kit(
        ("red", "blue"),
        "two-tone",
        pack_shirt=PackShirt((200, 20, 30), "two-tone", ((20, 60, 180),), two_tone_region="top"),
    )
    bottom = replace(top, pack_shirt=replace(top.pack_shirt, two_tone_region="bottom"))
    assert top.signature() != bottom.signature()
    assert top.words() == bottom.words()
