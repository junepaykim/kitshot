"""Home kit pack selection and pure shirt metadata."""

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from kitshot.core.kit_values import ClubKits, Kit, KitTable, PackShirt, custom_kits_data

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
