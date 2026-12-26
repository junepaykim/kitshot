"""Prompt assembly. The content-rule tests here guard AGENTS.md hard rule 3."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core.age import WORDINGS
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.man_prompt import PHOTO_CONTENT_NEGATIVE, photo_prompt
from kitshot.core.man_traits import sample_man_sheet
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
from kitshot.core.shoot import KitLook, ResolvedShot
from kitshot.core.swatch import skin_presentation, swatch_by_id
from kitshot.core.traits import POSE, CharacterSheet, eyes_drawn_round, sample_sheet
from kitshot.core.wardrobe import dress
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
    base_seed=2,  # Its freckles are among the illustrations that keep them.
)
KIT = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
GK = Kit(shirt=("yellow",), goalkeeper=True)
MY_CLUB = MyClubSettings(banned_traits=frozenset({"freckles"}))


def _terms(text: str) -> set[str]:
    return set(text.split(", "))


def test_prompt_order_matches_the_recipe() -> None:
    p = build_prompt(SHEET, "W06", KIT, "crossed", framing="varied")
    assert p.positive == (
        "1girl, safe, solo, young adult woman, upper body, looking at viewer, standing, "
        "black hair, long hair, straight hair, "
        "blunt bangs, brown eyes, tareme, dark skin, dark-skinned female, hairband, freckles, "
        "vertical-striped shirt, blue shirt, white shirt, short sleeves, blue shorts, crossed arms, "
        "smile, open mouth, simple background, "
        "grey background, sportswear, soccer uniform, soccer, "
        "masterpiece, high score, great score, absurdres"
    )
    assert _terms(
        f"{CONTENT_NEGATIVE}, {COMPOSITION_NEGATIVE}, {QUALITY_NEGATIVE}, pale skin"
    ) == _terms(p.negative)


@pytest.mark.parametrize("wording", sorted(WORDINGS))
@pytest.mark.parametrize("pose", sorted(POSE))
@pytest.mark.parametrize("framing", ["face", "varied"])
def test_content_terms_are_always_there(wording: str, pose: str, framing: str) -> None:
    for my_club in (None, MY_CLUB):
        for kit in (KIT, GK):
            p = build_prompt(SHEET, wording, kit, pose, my_club, framing=framing)
            assert p.positive.startswith("1girl, safe, solo, ")
            assert CONTENT_POSITIVE in p.positive
            assert p.positive.endswith(QUALITY)
            assert _terms(CONTENT_NEGATIVE) <= _terms(p.negative)
            young = YOUNG_NEGATIVE in p.negative
            assert young == WORDINGS[wording].young


def test_young_wordings_are_w01_to_w05() -> None:
    young = {k for k, w in WORDINGS.items() if w.young}
    assert young == {"W01", "W02", "W03", "W04", "W05"}
    for adult in ("W06", "W10", "W11", "W12"):
        assert YOUNG_NEGATIVE not in build_prompt(SHEET, adult, KIT, "v").negative
    p = build_prompt(SHEET, "W01", KIT, "v")
    assert _terms(YOUNG_NEGATIVE) <= _terms(p.negative)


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
    assert _terms(mine.negative) == _terms(elsewhere.negative) | {"freckles"}
    # Other traits are unaffected.
    assert "dark skin, dark-skinned female" in mine.positive
    assert "hairband" in mine.positive


def test_banned_traits_and_young_negative_work_together() -> None:
    mc = MyClubSettings(banned_traits=frozenset({"freckles", "glasses"}))
    p = build_prompt(SHEET, "W02", KIT, "v", mc)
    assert _terms(p.negative) == _terms(build_prompt(SHEET, "W02", KIT, "v").negative) | {
        "freckles",
        "glasses",
    }
    assert _terms(YOUNG_NEGATIVE) <= _terms(p.negative)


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
    assert (
        "brown eyes, tareme, tall female, skinny, hairband, freckles, vertical-striped shirt"
        in (p.positive)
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
    assert _terms(mine.negative) == _terms(elsewhere.negative) | {"freckles", "muscular female"}
    # Every player at my club carries the ban, whatever their build.
    assert "muscular female" in build_prompt(SHEET, "W08", KIT, "v", mc).negative


def test_fm_skin_depth_at_my_club_matches_the_sheet() -> None:
    sheet = replace(SHEET, skin_tone=12, hair_shade="copper auburn")
    normal = build_prompt(sheet, "W07", KIT, "crossed")
    assert "dark skin, medium warm brown skin" in normal.positive
    assert "pale skin" in _terms(normal.negative) and "fair skin" not in _terms(normal.negative)
    assert "brown hair, copper auburn hair" in normal.positive

    mine = build_prompt(sheet, "W07", KIT, "crossed", MY_CLUB)
    assert "dark skin, medium warm brown skin" in mine.positive
    assert "pale skin" in _terms(mine.negative) and "fair skin" not in _terms(mine.negative)


def test_anime_hair_wording_keeps_the_individual_dark_blonde_and_copper_variants() -> None:
    for shade, anchor in (("dark honey blonde", "dark golden blonde"), ("russet auburn", "brown")):
        sheet = replace(SHEET, hair_shade=shade)
        prompt = build_prompt(sheet, "W07", KIT, "crossed")
        assert f"{anchor} hair, {shade} hair" in prompt.positive


def test_warm_black_hair_and_light_tan_keep_their_colour_in_anime() -> None:
    sheet = replace(SHEET, hair_shade="brown-black", skin_tone=7)
    anime = build_prompt(sheet, "W07", KIT, "crossed")
    assert "black hair with warm brown undertones" in anime.positive
    assert "lightly tanned skin, warm light tan skin" in anime.positive


@pytest.mark.parametrize("tone", range(20))
def test_stylized_skin_in_final_tags_respects_all_source_bands(tone: int) -> None:
    for uid in range(8):  # Include the seeded +/- 1 offsets at band boundaries.
        sheet = sample_sheet("calibration", uid, 1, palette_mode="stylized", fm_skin_tone=tone)
        assert sheet.skin_step is not None
        p = build_prompt(sheet, "W08", KIT, "", framing="face")
        terms = set(p.positive.split(", "))
        assert set(skin_presentation(sheet.skin_step, mode="stylized").tags) <= terms
        assert ("pale skin" in terms) == (tone < 2)
        assert ("lightly tanned skin" in terms) == (8 <= tone <= 9)
        if 2 <= tone <= 7:
            assert all("fair" not in t and "pale" not in t for t in terms if "skin" in t)
        if sheet.skin_step >= 12:
            assert {"dark skin"} <= terms
            assert "pale skin" in _terms(p.negative) and "fair skin" not in _terms(p.negative)


def test_composed_tags_use_painted_swatch_and_all_semantic_axes_once() -> None:
    sheet = sample_sheet("shoot", 27, 1, palette_mode="stylized", fm_hair_colour=15)
    appearance = replace(
        sheet.appearance,
        swatch_id="stylized.15.3",
        base_cut="bob",
        texture="wavy",
        fringe="wispy",
        hair_detail="hairpin",
        eye_primary="grey",
        eye_shape="tsurime",
        eye_secondary=None,
        sanpaku=True,
        iris_effect="gradient",
        pupil_shape="ringed",
        expression="light smile",
    )
    sheet = replace(sheet, appearance=appearance, accessory="clip")
    shot = ResolvedShot("bust", "side", "above", "three_quarter", "forward", "head_tilt", "chest")
    wear = KitLook(KIT, "long sleeves", "wristband")
    p = build_prompt(sheet, "W02", wear, shot.to_pose())
    tags = p.positive.split(", ")
    assert set(swatch_by_id(appearance.swatch_id).tags) <= set(tags)
    assert {
        "bob cut",
        "wavy hair",
        "wispy bangs",
        "hairpin",
        "grey eyes",
        "tsurime",
        "sanpaku",
        "gradient eyes",
        "ringed eyes",
        "light smile",
    } <= set(tags)
    assert "soccer player" not in tags
    assert set(shot.tag_words().split(", ")) <= set(tags)
    assert {
        "looking at viewer",
        "black hair",
        "brown hair",
        "hairclip",
        "blue shorts",
        "wristband",
    }.isdisjoint(tags)
    assert tags.count("hairpin") == 1
    club = MyClubSettings({"clip"}, round_eyes=1.0)
    rounded = build_prompt(sheet, "W02", wear, shot, club)
    assert {"hairpin", "tsurime", "sanpaku"}.isdisjoint(rounded.positive.split(", "))
    assert "round eyes" in rounded.positive


@pytest.mark.parametrize("shape", ["jitome", "half-closed", "tareme"])
def test_round_eye_setting_leaves_other_v2_shapes_alone(shape: str) -> None:
    sheet = sample_sheet("eye guard", 1, 1, palette_mode="free")
    appearance = replace(sheet.appearance, eye_shape=shape, sanpaku=shape == "jitome")
    sheet = replace(sheet, appearance=appearance)
    text = build_prompt(sheet, "W08", KIT, "", MyClubSettings(frozenset(), round_eyes=1)).positive
    assert (shape if shape != "half-closed" else "half-closed eyes") in text
    assert ("sanpaku" in text) == (shape == "jitome")


def test_resolved_shot_owns_every_held_prop_and_crops_the_wardrobe() -> None:
    outfit = dress(KIT, "journalist", "press cardigan", "microphone", "grey")
    mic = ResolvedShot("bust", "away", "below", prop="microphone", role="media")
    p = build_prompt(SHEET, "W08", outfit, "crossed", shot=mic)
    assert p.positive.count("holding microphone") == 1
    assert {"looking away", "from below"} <= set(p.positive.split(", "))
    assert "sports journalist" not in p.positive
    assert "looking at viewer" not in p.positive and "crossed arms" not in p.positive
    relaxed = replace(mic, prop="none", gesture="none")
    wristwatch = dress(KIT, "manager", "suit and tie", "wristwatch")
    assert "wristwatch" not in build_prompt(SHEET, "W08", wristwatch, relaxed).positive
    assert "gloves" not in build_prompt(SHEET, "W08", GK, relaxed).positive
    assert (
        "black gloves" in build_prompt(SHEET, "W08", GK, replace(relaxed, gesture="chest")).positive
    )
    assert "blue shorts" in build_prompt(SHEET, "W08", KIT, replace(relaxed, crop="waist")).positive


def test_tag_conditioned_photo_projects_a_grounded_swatch_and_eye_effects() -> None:
    sheet = sample_sheet("tag-photo", 2, 1, palette_mode="stylized", fm_skin_tone=1)
    appearance = replace(
        sheet.appearance,
        swatch_id="stylized.3.6",
        base_cut="bob",
        texture="wavy",
        hair_detail="ahoge",
        eye_primary="purple",
        eye_secondary=None,
        eye_shape="jitome",
        iris_effect="gradient",
        pupil_shape="slit",
    )
    sheet = replace(sheet, appearance=appearance)
    shot = ResolvedShot("face", gaze="side")
    tags = build_prompt(sheet, "W07", KIT, shot, photo=True).positive.split(", ")
    assert {
        "muted rose-auburn hair",
        "cowlick",
        "grey eyes",
        "subtle iris gradient",
        "round pupils",
        "looking to the side",
        "centered composition",
        "head and shoulders",
    } <= set(tags)
    assert {
        "pink hair",
        "purple eyes",
        "ahoge",
        "slit pupils",
        "looking at viewer",
        "pale skin",
    }.isdisjoint(tags)
    assert tags.count("looking to the side") == 1


@pytest.mark.parametrize("age", [16, 18, 27, 45])
def test_realistic_man_retains_content_beard_and_identity(age: int) -> None:
    seed = next(
        seed
        for seed in range(100)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).archetype
        == "stocky"
    )
    man = replace(
        sample_man_sheet("realism", 1, 1, palette_mode="faithful", nation=5),
        base_seed=seed,
        facial_hair="full beard",
    )
    for wear in (
        KIT,
        dress(KIT, "coach", "training vest"),
        dress(KIT, "journalist", "press cardigan"),
    ):
        prompt = photo_prompt(man, age, wear, shot=ResolvedShot("face"), face_realism="realistic")
        assert f"age {age}" in prompt.positive
        assert "stocky" in prompt.positive.split(". ")[0]
        assert "fully clothed." in prompt.positive and "only person" in prompt.positive
        assert set(PHOTO_CONTENT_NEGATIVE.split(", ")) <= set(prompt.negative.split(", "))
        assert {"glamour", "model", "handsome"} <= set(prompt.negative.split(", "))
        assert "jaw" not in prompt.positive and "chin" not in prompt.positive
        if age >= 21:
            assert "full beard" in prompt.positive
