"""Women's photo prompts in sentences (user, 2026-12-01). The content-rule tests here guard
AGENTS.md hard rule 3: the women's content safeguards, "fully clothed" and one person,
and the young-look negative under 18."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core import traits
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.kit_values import Kit
from kitshot.core.prompt import CONTENT_NEGATIVE, STAFF_NEGATIVE, YOUNG_NEGATIVE
from kitshot.core.settings_values import MyClubSettings
from kitshot.core.shoot import Backdrop, KitLook, Pose, ResolvedShot
from kitshot.core.swatch import skin_presentation, swatch_by_id
from kitshot.core.traits import CharacterSheet
from kitshot.core.wardrobe import HELD_PROPS, ROLES, dress
from kitshot.core.woman_photo import (
    ACCESSORY,
    EYE_SHAPE,
    FRINGE,
    HAIR_STYLE,
    MARK,
    ONLY_PERSON,
    PHOTO_WOMAN_CONTENT_NEGATIVE,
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
        "Professional studio headshot photograph of a 22-year-old woman, a female athlete, "
        "head and shoulders, centred, facing the camera and looking into the lens. "
        "She wears a short-sleeved sports shirt with red and white vertical stripes and a "
        "navy blue collar, fully clothed. She has light skin, short brown hair with side-swept "
        "bangs, droopy green eyes, light freckles and a warm smile. "
        "A plain grey studio background, soft "
        "even lighting, sharp focus, natural skin texture, realistic photo. "
        f"{ONLY_PERSON}"
    )
    for anime in ("1girl", "masterpiece", "score", "tareme", "teenage", "W0"):
        assert anime not in p.positive
    assert "an 18-year-old woman" in photo_prompt(SHEET, 18, HOME).positive
    assert photo_prompt(SHEET, 22, HOME) == photo_prompt(SHEET, 22, HOME)


def test_every_negative_keeps_the_content_terms() -> None:
    safeguards = terms(
        "nsfw, explicit, nude, topless, underwear, swimsuit, bikini, cleavage, revealing clothes, "
        "sleeveless, tank top, basketball jersey, nipples, lingerie, midriff, navel, see-through, "
        "suggestive, large breasts"
    )
    aliases = terms(
        "naked, swimwear, shirtless, bare chest, two people, questionable, sensitive, logo"
    )
    assert terms(PHOTO_WOMAN_CONTENT_NEGATIVE) == safeguards
    for wear in (HOME, KitLook(HOME, "open jacket"), dress(HOME, "manager", "suit and tie")):
        for age in (16, 22, 64):
            negative = terms(photo_prompt(SHEET, age, wear, my_club=MY_CLUB).negative)
            assert safeguards | {"multiple people", "anime"} <= negative
            assert not negative & aliases


def test_under_18_she_is_a_girl_with_the_young_negative() -> None:
    young = photo_prompt(SHEET, 17, HOME)
    assert "of a 17-year-old girl, a female athlete" in young.positive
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
    assert "a female athlete, head" in photo_prompt(SHEET, 30, KEEPER).positive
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
    assert (
        "standing. She wears a short-sleeved sports shirt with red and white vertical stripes "
        "and a navy blue collar, fully clothed. Pose: crossed arms. She has light skin,"
    ) in varied.positive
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


@pytest.mark.parametrize("photo", [True, False])
def test_expanded_woman_shares_identity_shot_content_and_wardrobe(photo: bool) -> None:
    sheet = traits.sample_sheet("media day", 79, 2, palette_mode="free", fm_skin_tone=16)
    appearance = replace(
        sheet.appearance,
        swatch_id="stylized.3.6",
        base_cut="low ponytail",
        texture="wavy",
        fringe="forehead",
        hair_detail="ribbon",
        eye_primary="blue",
        eye_secondary="amber",
        eye_shape="half-closed",
        sanpaku=False,
        iris_effect="heterochromia",
        pupil_shape="plain",
        expression="closed mouth",
    )
    sheet = replace(sheet, appearance=appearance, accessory="ribbon")
    shot = ResolvedShot("bust", "away", "above", "three_quarter", prop="microphone", role="media")
    wear = dress(HOME, "journalist", "press cardigan", "microphone", "grey")
    p = photo_prompt(sheet, 17, wear, framing="varied", shot=shot, photo=photo)
    subject, _, after_subject = p.positive.partition(". ")
    assert "female sports journalist" in subject
    assert after_subject.startswith(
        "The frame starts at mid-chest. She wears a grey cardigan over a white collared shirt, "
        "fully clothed. "
    )
    assert p.positive.index("fully clothed.") < p.positive.index("Her gaze turns")
    swatch = swatch_by_id(appearance.swatch_id)
    skin = skin_presentation(appearance.skin_step, mode="free")
    assert (swatch.photo if photo else swatch.illustration) in p.positive
    assert (skin.photo if photo else skin.illustration) in p.positive
    assert appearance.iris_words(photo=photo) in p.positive
    for words in (
        "mid-chest",
        "slightly above eye level",
        "shoulders at a shallow angle",
        "Her gaze turns toward a point beside the photographer",
        "one ponytail gathered low at the nape",
        "loose S-shaped waves",
        "a ribbon tied around the gathered hair",
        "17-year-old dark-skinned girl",
        "female sports journalist",
        "fully clothed",
        ONLY_PERSON,
    ):
        assert words in p.positive
    assert p.positive.count("ribbon") == 1
    assert p.positive.count("microphone") == 1
    assert "realistic photo" in p.positive if photo else "illustration" in p.positive
    assert ("anime" in terms(p.negative)) == photo
    content = PHOTO_WOMAN_CONTENT_NEGATIVE if photo else CONTENT_NEGATIVE
    assert {"pale skin"} | terms(YOUNG_NEGATIVE) | terms(content) <= terms(p.negative)
    assert ("fair skin" in terms(p.negative)) is photo
    for excluded in (
        "Pose:",
        "looking at viewer",
        "eyes meet the lens",
        "his ",
        "looking into the lens",
    ):
        assert excluded not in p.positive


def test_slit_pupils_and_cowlick_use_the_targets_wording() -> None:
    sheet = traits.sample_sheet("expressive", 3, 1, palette_mode="free")  # a cut that takes ahoge
    appearance = replace(
        sheet.appearance,
        hair_detail="ahoge",
        eye_primary="pink",
        eye_secondary=None,
        eye_shape="tsurime",
        sanpaku=True,
        iris_effect="gradient",
        pupil_shape="slit",
    )
    sheet = replace(sheet, appearance=appearance)
    studio = {
        "my_club": MyClubSettings(frozenset(), round_eyes=1),
        "shot": ResolvedShot("upper", "side"),
    }
    art = photo_prompt(sheet, 29, HOME, photo=False, **studio).positive
    photo = photo_prompt(sheet, 29, HOME, photo=True, **studio).positive
    for semantic in (
        "rose pink",
        "slender vertical pupils",
        "shaded from light to dark",
        "springy strand",
        "softly rounded",
    ):
        assert semantic in art and semantic not in photo
    for grounded in (
        "hazel with a copper undertone",
        "ordinary round pupils",
        "a small natural cowlick",
        "a subtle tonal gradient",
        "naturally rounded eyes",
    ):
        assert grounded in photo
    assert "white below" not in photo and "white showing beneath" not in art
    assert "Her eyes glance just off camera" in art and "Her eyes glance just off camera" in photo


@pytest.mark.parametrize("photo", [True, False])
def test_expanded_wear_obeys_crop_and_selected_gesture(photo: bool) -> None:
    sheet = traits.sample_sheet("keeper", 23, 1, palette_mode="stylized")
    relaxed = ResolvedShot("bust", "side", role="keeper")

    def render(wear, shot):
        return photo_prompt(sheet, 25, wear, framing="varied", shot=shot, photo=photo).positive

    assert "gloves" not in render(KEEPER, relaxed)
    assert "gloves" in render(KEEPER, replace(relaxed, gesture="chest"))
    wrist = KitLook(HOME, "long sleeves", "wristband")
    assert "wristband" not in render(wrist, relaxed)
    assert "shorts" not in render(HOME, relaxed)
    assert "shorts" in render(HOME, replace(relaxed, crop="waist"))
    outfit = dress(HOME, "coach", "track jacket", "wristwatch")
    assert "wristwatch" not in render(outfit, relaxed)


@pytest.mark.parametrize("age", [16, 18, 27])
def test_realistic_woman_is_bare_faced_in_safe_clothing(age: int) -> None:
    seed = next(
        seed
        for seed in range(100)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).tier
        == "characterful"
    )
    sheet = replace(traits.sample_sheet("realism", 1, 1, palette_mode="faithful"), base_seed=seed)
    for wear in (
        HOME,
        dress(HOME, "coach", "training vest"),
        dress(HOME, "journalist", "press cardigan"),
    ):
        prompt = photo_prompt(sheet, age, wear, shot=ResolvedShot("face"), face_realism="realistic")
        assert f"age {age}" in prompt.positive
        assert "Her face has bare skin with no makeup." in prompt.positive
        assert "fully clothed." in prompt.positive and ONLY_PERSON in prompt.positive
        assert set(PHOTO_WOMAN_CONTENT_NEGATIVE.split(", ")) <= set(prompt.negative.split(", "))
        assert {"glamour", "model", "pretty", "makeup"} <= set(prompt.negative.split(", "))
        if age < 19:
            assert "jaw" not in prompt.positive and "chin" not in prompt.positive
        if age < 18:
            assert set(YOUNG_NEGATIVE.split(", ")) <= set(prompt.negative.split(", "))
