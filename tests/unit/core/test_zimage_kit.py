"""Offline contracts for the approved Z-Image match kits and wardrobe."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core.kit_values import (
    PATTERNS,
    SHIRT_STYLES,
    GameShirt,
    Kit,
    game_home_kit,
    game_kits,
)
from kitshot.core.shoot import LOOKS as PLAYER_LOOKS
from kitshot.core.shoot import KitLook, ResolvedShot
from kitshot.core.wardrobe import AGENT_ROLES, LOOKS, PROPS, ROLES, dress
from kitshot.core.zimage_kit import (
    directional_kit,
    kit_clothes_sentence,
    kit_shades,
    outfit_clothes_and_prop,
    shirt_sentence,
    wardrobe_posture_shot,
)

WHITE = (255, 255, 255)
RED = (200, 16, 46)
NAVY = (15, 30, 75)
HOME = Kit(("red", "white"), "stripes", shorts="white")


@pytest.mark.parametrize(
    ("style", "geometry"),
    [
        (5, "solid crimson right half and a solid bright white left half"),
        (6, "crimson upper right and lower left and bright white upper left and lower right"),
        (19, "solid crimson top half and a solid bright white bottom half"),
        (28, "solid bright white upper-right half and a solid crimson lower-left half"),
        (43, "solid bright white upper-left half and a solid crimson lower-right half"),
    ],
)
def test_two_tone_geometry(style: int, geometry: str) -> None:
    source = GameShirt(style, (WHITE, RED, NAVY))
    home = game_home_kit(source)
    keeper = game_kits(source, source).goalkeeper
    for kit in (home, keeper):
        assert geometry in kit_clothes_sentence(kit)
        assert directional_kit(kit) == (style in (28, 43))


def test_custom_two_tone_uses_vertical_halves() -> None:
    kit = Kit(("red", "white"), "two-tone")
    assert "solid crimson right half and a solid ivory white left half" in shirt_sentence(kit)
    assert not directional_kit(kit)


@pytest.mark.parametrize("style", SHIRT_STYLES)
def test_every_fm_pattern_has_shirt_and_keeper_projection(style: int) -> None:
    source = GameShirt(style, (WHITE, RED, NAVY))
    home = game_home_kit(source)
    keeper = game_kits(source, source).goalkeeper
    assert keeper.pattern == "plain"
    assert kit_shades(home)[0] == kit_shades(keeper)[0] == home.game_pattern
    words = kit_clothes_sentence(keeper)
    assert "long-sleeved" in words and "goalkeeper match jersey" in words
    assert "bright white" in words and "crimson" in words
    assert directional_kit(keeper) == (
        home.game_pattern == "sash" or style in (17, 18, 26, 27, 28, 42, 43)
    )
    if 3 in SHIRT_STYLES[style][1]:
        assert "midnight navy" in words


@pytest.mark.parametrize("pattern", PATTERNS)
def test_every_custom_pattern_has_a_match_jersey(pattern: str) -> None:
    count = PATTERNS[pattern][1]
    kit = Kit(("red", "white", "navy")[:count], pattern)
    words = shirt_sentence(kit)
    assert "athletic match jersey" in words
    assert "crimson" in words
    assert "embroidered geometric shield emblem stitched on the left chest" in words
    assert "unbranded front" in words


def test_source_shades_and_keeper_trim() -> None:
    source = GameShirt(24, (WHITE, RED, NAVY))
    assert kit_shades(game_home_kit(source)) == (
        "stripes",
        ["crimson", "bright white", "midnight navy"],
        None,
    )
    source = GameShirt(2, (WHITE, RED, NAVY))
    keeper = game_kits(source, source).goalkeeper
    assert kit_shades(keeper) == ("sleeves", ["crimson", "bright white"], "midnight navy")
    assert "solid crimson torso and contrasting bright white long raglan sleeves" in (
        kit_clothes_sentence(keeper)
    )
    assert "ribbed crew neck trimmed in midnight navy" in kit_clothes_sentence(keeper)
    source = GameShirt(3, (RED, RED, RED))
    assert kit_shades(game_home_kit(source)) == ("plain", ["crimson"], None)


def test_round_two_placket_and_sleeve_separation() -> None:
    kit = Kit(("claret", "sky"), "sleeves")
    assert "solid claret burgundy torso and contrasting sky blue raglan sleeves" in (
        kit_clothes_sentence(KitLook(kit, "short sleeves"))
    )
    assert "solid claret burgundy torso and contrasting sky blue long raglan sleeves" in (
        kit_clothes_sentence(KitLook(kit, "long sleeves"))
    )
    polo = kit_clothes_sentence(KitLook(Kit(("amber",), trim="navy"), "collared shirt"))
    assert "classic turned-down knit polo collar with a short buttoned placket" in polo
    assert "sleeve cuffs trimmed in midnight navy" in polo


@pytest.mark.parametrize("look", PLAYER_LOOKS)
def test_all_player_looks_are_layered_and_crop_aware(look: str) -> None:
    wear = KitLook(HOME, look, "armband")
    face = kit_clothes_sentence(wear)
    waist = kit_clothes_sentence(wear, ResolvedShot("waist"))
    assert "shorts" not in face and "armband" not in face
    assert "armband" in waist
    assert ("athletic match shorts" in waist) == (not PLAYER_LOOKS[look].jacket)
    assert "emblem" in waist
    if look == "open jacket":
        assert "worn open over a short-sleeved athletic match jersey" in waist
    if look == "layered sleeves":
        assert "worn over a fitted long-sleeved athletic compression layer" in waist


def test_goalkeeper_gloves_respect_crop_and_gesture() -> None:
    kit = Kit(("green",), goalkeeper=True)
    assert "gloves" not in kit_clothes_sentence(kit, ResolvedShot("bust"))
    assert "padded jet black goalkeeper gloves" in kit_clothes_sentence(
        kit, ResolvedShot("bust", gesture="gloves")
    )
    assert "gloves" not in kit_clothes_sentence(kit)


@pytest.mark.parametrize("look", LOOKS)
def test_every_role_look_builds_complete_clothes(look: str) -> None:
    agent = look in ROLES[AGENT_ROLES[0]].looks
    outfit = dress(None if agent else HOME, AGENT_ROLES[0] if agent else "staff", look)
    clothes, prop = outfit_clothes_and_prop(outfit, ResolvedShot("waist"))
    assert clothes and not prop
    assert "{" not in clothes
    assert "football" not in clothes and "soccer player" not in clothes
    assert all(word not in clothes for word in ("sleeveless", "bare chest", "cropped top"))


@pytest.mark.parametrize("prop", PROPS)
@pytest.mark.parametrize("woman", [False, True])
def test_every_prop_is_covered_once_and_respects_crop(prop: str, woman: bool) -> None:
    outfit = dress(HOME, "journalist", "press cardigan", prop, press_pass=True)
    clothes, active = outfit_clothes_and_prop(outfit, ResolvedShot("waist", prop=prop), woman=woman)
    assert "press credential pass" in clothes
    expected = {"none": "", "lanyard": "lanyard", "portfolio": "portfolio", "satchel": "satchel"}
    marker = expected.get(prop, prop)
    if marker:
        assert marker in clothes + active
        assert (clothes + active).count(marker) == 1
    face_clothes, face_active = outfit_clothes_and_prop(outfit, woman=woman)
    if not outfit.prop_visible("face"):
        assert marker not in face_clothes + face_active
    assert not face_active
    assert "broadcast" not in active


@pytest.mark.parametrize("woman", [False, True])
@pytest.mark.parametrize("prop", ["wristwatch", "portfolio", "smartphone"])
def test_agent_round_two_active_prop_and_wristwatch_posture(prop: str, woman: bool) -> None:
    outfit = dress(None, AGENT_ROLES[0], "pinstripe suit", prop)
    shot = ResolvedShot("upper", prop=prop, gesture="crossed" if prop == "wristwatch" else "none")
    clothes, action = outfit_clothes_and_prop(outfit, shot, woman=woman)
    assert "chalk-pinstripe wool suit jacket" in clothes
    assert prop not in clothes and prop in action
    if prop == "wristwatch":
        assert "arms folded naturally" in action
        assert wardrobe_posture_shot(outfit, shot).gesture == "none"
        assert shot.gesture == "crossed"
    elif prop == "portfolio":
        assert "forearm at mid-chest level" in action
    else:
        assert "near waist-to-chest height" in action
    assert outfit_clothes_and_prop(outfit)[1] == ""


def test_custom_outfit_passes_verbatim() -> None:
    outfit = dress(HOME, "journalist", "press cardigan", "notebook", press_pass=True)
    custom = "  tailored navy jacket.\n상의와 셔츠.  "
    assert outfit_clothes_and_prop(replace(outfit, custom=custom), ResolvedShot("waist")) == (
        custom,
        "",
    )
