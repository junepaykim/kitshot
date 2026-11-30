"""Prompt assembly. The content-rule tests here guard AGENTS.md hard rule 3."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core.age import WORDINGS
from kitshot.core.prompt import (
    COMPOSITION_NEGATIVE,
    CONTENT_NEGATIVE,
    CONTENT_POSITIVE,
    QUALITY,
    QUALITY_NEGATIVE,
    YOUNG_NEGATIVE,
    build_prompt,
    drawn_traits,
)
from kitshot.core.traits import POSE, CharacterSheet, eyes_drawn_round, sample_sheet
from kitshot.datasource.kits import Kit
from kitshot.persistence.settings import MyClubSettings

SHEET = CharacterSheet(
    hair_colour="black",
    hair_style="long",
    fringe="blunt",
    eye_colour="brown",
    eye_shape="gentle",
    skin="dark",
    accessory="hairband",
    mark="freckles",
    expression="cheerful",
    height="average",
    build="average",
    base_seed=1,
)
KIT = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
GK = Kit(shirt=("yellow",), goalkeeper=True)
MY_CLUB = MyClubSettings(banned_traits=frozenset({"freckles"}))


def test_prompt_order_matches_the_recipe() -> None:
    p = build_prompt(SHEET, "W06", KIT, "crossed", framing="varied")
    assert p.positive == (
        "1girl, solo, safe, young adult woman, upper body, looking at viewer, standing, "
        "black hair, long hair, straight hair, "
        "blunt bangs, brown eyes, tareme, dark skin, dark-skinned female, hairband, freckles, "
        "blue and white vertical-striped shirt, short sleeves, blue shorts, crossed arms, "
        "smile, open mouth, simple background, "
        "grey background, sportswear, soccer uniform, soccer, "
        "masterpiece, high score, great score, absurdres"
    )
    assert p.negative == f"{CONTENT_NEGATIVE}, {COMPOSITION_NEGATIVE}, {QUALITY_NEGATIVE}"


@pytest.mark.parametrize("wording", sorted(WORDINGS))
@pytest.mark.parametrize("pose", sorted(POSE))
@pytest.mark.parametrize("framing", ["face", "varied"])
def test_content_terms_are_always_there(wording: str, pose: str, framing: str) -> None:
    for my_club in (None, MY_CLUB):
        for kit in (KIT, GK):
            p = build_prompt(SHEET, wording, kit, pose, my_club, framing=framing)
            assert p.positive.startswith("1girl, solo, safe, ")
            assert CONTENT_POSITIVE in p.positive
            assert p.positive.endswith(QUALITY)
            assert p.negative.startswith(CONTENT_NEGATIVE)
            young = YOUNG_NEGATIVE in p.negative
            assert young == WORDINGS[wording].young


def test_young_wordings_are_w01_to_w05() -> None:
    young = {k for k, w in WORDINGS.items() if w.young}
    assert young == {"W01", "W02", "W03", "W04", "W05"}
    for adult in ("W06", "W10", "W11", "W12"):
        assert YOUNG_NEGATIVE not in build_prompt(SHEET, adult, KIT, "v").negative
    p = build_prompt(SHEET, "W01", KIT, "v")
    assert p.negative.startswith(f"{CONTENT_NEGATIVE}, {YOUNG_NEGATIVE}, ")


def test_negative_has_no_logo_or_lettering_terms() -> None:
    """Kit logos and lettering are accepted (decisions.md, 2026-11-10)."""
    p = build_prompt(SHEET, "W01", KIT, "v", MY_CLUB)
    for term in ("logo", "brand", "lettering", "clothes writing", "number", "adidas", "nike"):
        assert term not in p.negative


def test_unknown_wording_is_an_error() -> None:
    with pytest.raises(KeyError):
        build_prompt(SHEET, "W13", KIT, "v")


def test_my_club_bans_freckles() -> None:
    elsewhere = build_prompt(SHEET, "W07", KIT, "v")
    mine = build_prompt(SHEET, "W07", KIT, "v", MY_CLUB)
    assert "freckles" in elsewhere.positive and "freckles" not in elsewhere.negative
    assert "freckles" not in mine.positive
    # Banned traits sit after the content and young terms, before composition.
    assert (
        mine.negative == f"{CONTENT_NEGATIVE}, freckles, {COMPOSITION_NEGATIVE}, {QUALITY_NEGATIVE}"
    )
    # Other traits are unaffected.
    assert "dark skin, dark-skinned female" in mine.positive
    assert "hairband" in mine.positive


def test_banned_trait_order_with_a_young_wording() -> None:
    mc = MyClubSettings(banned_traits=frozenset({"freckles", "glasses"}))
    p = build_prompt(SHEET, "W02", KIT, "v", mc)
    assert p.negative == f"{CONTENT_NEGATIVE}, {YOUNG_NEGATIVE}, freckles, glasses, {COMPOSITION_NEGATIVE}, {QUALITY_NEGATIVE}"  # fmt: skip


def test_banned_trait_the_sheet_lacks_still_goes_to_the_negative() -> None:
    sheet = replace(SHEET, mark="none", accessory="none")
    p = build_prompt(sheet, "W08", KIT, "v", MY_CLUB)
    assert "freckles" in p.negative and "freckles" not in p.positive


def test_goalkeeper_prompt() -> None:
    p = build_prompt(SHEET, "W04", GK, "ball")
    assert "goalkeeper, yellow shirt, long sleeves, black gloves, holding ball, soccer ball" in (
        p.positive
    )


def test_same_inputs_same_prompt() -> None:
    s = sample_sheet("k", 1, 1)
    assert build_prompt(s, "W03", KIT, "v", MY_CLUB) == build_prompt(s, "W03", KIT, "v", MY_CLUB)


def test_drawn_traits_drop_bans_and_empty_values() -> None:
    assert drawn_traits(SHEET)["mark"] == "freckles"
    mine = drawn_traits(SHEET, MY_CLUB)
    assert "mark" not in mine and mine["accessory"] == "hairband"
    plain = drawn_traits(replace(SHEET, accessory="none", mark="none"))
    assert "accessory" not in plain and "mark" not in plain


def test_some_sharp_eyes_are_drawn_round_at_my_club_only() -> None:
    mc = replace(MY_CLUB, round_eyes=0.2)
    sharp = [replace(SHEET, eye_shape="sharp", base_seed=seed) for seed in range(400)]
    rounded = [s for s in sharp if eyes_drawn_round("sharp", s.base_seed, 0.2)]
    kept = [s for s in sharp if not eyes_drawn_round("sharp", s.base_seed, 0.2)]
    assert rounded and kept
    for s in rounded:
        assert "tsurime" not in build_prompt(s, "W07", KIT, "v", mc).positive
        assert "tsurime" in build_prompt(s, "W07", KIT, "v").positive  # elsewhere: as sheet
        assert drawn_traits(s, mc)["eye_shape"] == "round"
        assert drawn_traits(s)["eye_shape"] == "sharp"
    for s in kept:
        assert "tsurime" in build_prompt(s, "W07", KIT, "v", mc).positive
    # Gentle eyes are never changed, whatever the share.
    gentle = replace(SHEET, eye_shape="gentle")
    assert "tareme" in build_prompt(gentle, "W07", KIT, "v", replace(mc, round_eyes=1.0)).positive


def test_height_and_build_words_follow_the_skin() -> None:
    sheet = replace(SHEET, height="tall", build="slim", skin="light")
    p = build_prompt(sheet, "W07", KIT, "v")
    assert "brown eyes, tareme, tall female, skinny, hairband, freckles, blue and white" in (
        p.positive
    )
    short = build_prompt(replace(SHEET, height="short", build="average"), "W02", KIT, "v")
    assert "petite" in short.positive and "petite" not in short.negative


def test_muscular_is_banned_at_my_club_only() -> None:
    sheet = replace(SHEET, build="muscular")
    mc = MyClubSettings(banned_traits=frozenset({"freckles", "muscular"}))
    elsewhere = build_prompt(sheet, "W08", KIT, "v")
    mine = build_prompt(sheet, "W08", KIT, "v", mc)
    assert "muscular female" in elsewhere.positive and "muscular" not in elsewhere.negative
    assert "muscular" not in mine.positive
    assert mine.negative == (
        f"{CONTENT_NEGATIVE}, freckles, muscular female, {COMPOSITION_NEGATIVE}, {QUALITY_NEGATIVE}"
    )
    # Every player at my club carries the ban, whatever their build.
    assert "muscular female" in build_prompt(SHEET, "W08", KIT, "v", mc).negative


def test_fm_skin_depth_at_my_club_matches_the_sheet() -> None:
    sheet = replace(SHEET, skin_tone=12, hair_shade="copper auburn")
    normal = build_prompt(sheet, "W07", KIT, "crossed")
    assert "dark skin, medium warm brown skin" in normal.positive
    assert "pale skin, fair skin" in normal.negative
    assert "brown hair, copper auburn hair" in normal.positive
    photo = build_prompt(sheet, "W07", KIT, "crossed", photo_model=True)
    assert "dark-skinned female" in photo.positive
    assert "dark skin, medium warm brown skin" in photo.positive

    mine = build_prompt(sheet, "W07", KIT, "crossed", MY_CLUB)
    assert "dark skin, medium warm brown skin" in mine.positive
    assert "pale skin, fair skin" in mine.negative


def test_anime_hair_wording_keeps_the_individual_dark_blonde_and_copper_variants() -> None:
    for shade, anchor in (("dark honey blonde", "dark golden blonde"), ("russet auburn", "brown")):
        sheet = replace(SHEET, hair_shade=shade)
        prompt = build_prompt(sheet, "W07", KIT, "crossed")
        assert f"{anchor} hair, {shade} hair" in prompt.positive
        photo = build_prompt(sheet, "W07", KIT, "crossed", photo_model=True)
        assert f"{shade} hair" in photo.positive


def test_warm_black_hair_and_light_tan_keep_their_colour_in_anime() -> None:
    sheet = replace(SHEET, hair_shade="brown-black", skin_tone=7)
    anime = build_prompt(sheet, "W07", KIT, "crossed")
    assert "black hair with warm brown undertones" in anime.positive
    assert "lightly tanned skin, warm light tan skin" in anime.positive
    photo = build_prompt(sheet, "W07", KIT, "crossed", photo_model=True)
    assert "brown-black hair" in photo.positive
    assert "lightly tanned skin" not in photo.positive
