"""Women's photo prompts in sentences (user, 2026-12-01). The content-rule tests here guard
AGENTS.md hard rule 3: every term of the women's content negative, "fully clothed" and one
person, and the young-look negative under 18."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core import traits
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import PHOTO_CONTENT_NEGATIVE
from kitshot.core.prompt import CONTENT_NEGATIVE, STAFF_NEGATIVE, YOUNG_NEGATIVE
from kitshot.core.settings_values import MyClubSettings
from kitshot.core.shoot import Backdrop, KitLook, Pose
from kitshot.core.traits import CharacterSheet
from kitshot.core.wardrobe import HELD_PROPS, ROLES, dress
from kitshot.core.woman_photo import (
    ACCESSORY,
    EYE_SHAPE,
    FRINGE,
    HAIR_STYLE,
    MARK,
    ONLY_PERSON,
    SKIN,
    photo_prompt,
)

SHEET = CharacterSheet(
    hair_colour="brown",
    hair_style="short",
    fringe="swept",
    eye_colour="green",
    eye_shape="gentle",
    skin="light",
    accessory="none",
    mark="freckles",
    expression="cheerful",
    height="tall",
    build="muscular",
    base_seed=9,
)
HOME = Kit(shirt=("red", "white"), pattern="stripes", shorts="black", trim="navy")
KEEPER = Kit(shirt=("green",), goalkeeper=True)
BACKDROP = Backdrop("plain", ("grey",))
MY_CLUB = MyClubSettings(frozenset({"freckles", "muscular"}), round_eyes=0.0)


def terms(text: str) -> set[str]:
    return set(text.split(", "))


def test_she_is_drawn_at_her_age_in_years_in_sentences() -> None:
    p = photo_prompt(SHEET, 22, HOME, backdrop=BACKDROP)
    assert p.positive == (
        "Professional studio headshot photograph of a 22-year-old woman, a female football "
        "player, head and shoulders, centred, facing the camera and looking into the lens. "
        "She has light skin, short brown hair with side-swept bangs, droopy green eyes, light "
        "freckles and a warm smile. She wears a football shirt with red and white vertical "
        "stripes and a navy blue collar, fully clothed. A plain grey studio background, soft "
        "even lighting, sharp focus, natural skin texture, realistic photo. "
        f"{ONLY_PERSON}"
    )
    for anime in ("1girl", "masterpiece", "score", "tareme", "teenage", "W0"):
        assert anime not in p.positive
    assert "an 18-year-old woman" in photo_prompt(SHEET, 18, HOME).positive
    assert photo_prompt(SHEET, 22, HOME) == photo_prompt(SHEET, 22, HOME)


@pytest.mark.parametrize("extra", ["은빛 단추", "은빛 단추."])
def test_extra_is_a_sentence_before_the_backdrop(extra: str) -> None:
    base = photo_prompt(SHEET, 17, HOME, my_club=MY_CLUB)
    assert base == photo_prompt(SHEET, 17, HOME, my_club=MY_CLUB, extra="")
    result = photo_prompt(SHEET, 17, HOME, my_club=MY_CLUB, extra=extra)
    assert result.positive == base.positive.replace("fully clothed. ", "fully clothed. 은빛 단추. ")
    assert result.negative == base.negative


def test_every_negative_keeps_the_content_terms() -> None:
    for wear in (HOME, KitLook(HOME, "open jacket"), dress(HOME, "manager", "suit and tie")):
        for age in (16, 22, 64):
            negative = terms(photo_prompt(SHEET, age, wear, my_club=MY_CLUB).negative)
            assert terms(CONTENT_NEGATIVE) <= negative
            assert terms(PHOTO_CONTENT_NEGATIVE) <= negative
            assert {"multiple people", "two people", "anime"} <= negative


def test_under_18_she_is_a_girl_with_the_young_negative() -> None:
    young = photo_prompt(SHEET, 17, HOME)
    assert "of a 17-year-old girl, a female football player" in young.positive
    assert terms(YOUNG_NEGATIVE) <= terms(young.negative)
    adult = photo_prompt(SHEET, 18, HOME)
    assert "woman" in adult.positive and "girl" not in adult.positive
    assert not terms(YOUNG_NEGATIVE) & terms(adult.negative)


def test_my_clubs_rules_apply() -> None:
    sheet = replace(SHEET, eye_shape="sharp", accessory="glasses")
    other = photo_prompt(sheet, 25, HOME)
    assert "upturned green eyes, light freckles and" in other.positive
    assert "She wears glasses." in other.positive
    rounder = MyClubSettings(frozenset({"freckles", "glasses"}), round_eyes=1.0)
    mine = photo_prompt(sheet, 25, HOME, my_club=rounder)
    assert "freckles" not in mine.positive and "glasses" not in mine.positive
    assert "skin, short brown hair with side-swept bangs, green eyes and a warm smile." in (
        mine.positive
    )
    assert {"freckles", "glasses"} <= terms(mine.negative)
    assert "freckles" not in other.negative


def test_dark_skin_is_said_twice_and_kept_from_fair() -> None:
    dark = photo_prompt(replace(SHEET, skin="dark"), 25, HOME)
    assert "of a 25-year-old dark-skinned woman," in dark.positive
    assert "She has dark skin," in dark.positive
    assert {"pale skin", "fair skin"} <= terms(dark.negative)
    toned = photo_prompt(replace(SHEET, skin_tone=16), 25, HOME)
    assert "dark-skinned woman" in toned.positive and "She has dark brown skin," in toned.positive
    assert "pale skin" not in photo_prompt(SHEET, 25, HOME).negative


def test_who_she_is_follows_the_wear() -> None:
    assert "a female football goalkeeper, head" in photo_prompt(SHEET, 30, KEEPER).positive
    for role in ROLES:
        look = next(iter(ROLES[role].looks))
        p = photo_prompt(SHEET, 40, dress(HOME, role, look))
        assert "male" not in p.positive.replace("female", "")
        assert ", a female " in p.positive
        assert terms(STAFF_NEGATIVE) <= terms(p.negative)


@pytest.mark.parametrize("framing", ["face", "varied"])
def test_props_are_hers(framing: str) -> None:
    whistle = dress(HOME, "coach", "track jacket", "whistle")
    worn = photo_prompt(SHEET, 40, whistle, framing=framing)
    assert "with a whistle on a cord around her neck, fully clothed." in worn.positive
    for prop in HELD_PROPS:
        outfit = dress(HOME, "journalist", "press cardigan", prop, "grey")
        text = photo_prompt(SHEET, 40, outfit, framing=framing).positive
        assert ("She is holding" in text) == (framing == "varied"), prop
        assert " He " not in text and " his " not in text


def test_varied_framing_has_her_pose() -> None:
    varied = photo_prompt(SHEET, 24, HOME, framing="varied", pose=Pose("crossed"))
    assert "Professional studio photograph of a 24-year-old woman" in varied.positive
    assert "standing" in varied.positive and "Pose: crossed arms" in varied.positive
    assert "head and shoulders" not in varied.positive


def test_every_trait_has_words() -> None:
    assert HAIR_STYLE.keys() == traits.HAIR_STYLE.keys()
    assert FRINGE.keys() == traits.FRINGE.keys()
    assert EYE_SHAPE.keys() == traits.EYE_SHAPE.keys()
    assert SKIN.keys() == traits.SKIN.keys()
    assert ACCESSORY.keys() == traits.ACCESSORY.keys()
    assert MARK.keys() == traits.MARK.keys()
    for style in traits.HAIR_STYLE:
        for colour in traits.HAIR_COLOUR:
            sheet = replace(SHEET, hair_style=style, hair_colour=colour)
            text = photo_prompt(sheet, 25, HOME).positive
            assert f"{colour} hair" in text and "{" not in text and "  " not in text
