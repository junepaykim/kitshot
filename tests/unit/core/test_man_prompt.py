"""Men's prompts (Phase 15f). The content-rule tests here guard AGENTS.md hard rule 3 and the
negatives the user approved on 2026-11-20."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import (
    ADULT_FROM_AGE,
    BOY_NEGATIVE,
    DARK_SKIN_NEGATIVE,
    MAN_COMPOSITION_NEGATIVE,
    MAN_CONTENT_NEGATIVE,
    MAN_SUBJECT,
    ONLY_PERSON,
    OUTFIT_SENTENCES,
    PHOTO_NEGATIVE,
    PROP_SENTENCES,
    ROLE_WORDS,
    anime_age_words,
    anime_prompt,
    backdrop_sentence,
    jacket_sentence,
    kit_sentence,
    outfit_sentence,
    photo_prompt,
    shirt_sentence,
)
from kitshot.core.man_traits import LOOKS as MAN_LOOKS
from kitshot.core.man_traits import ManSheet, ManSheetV2, sample_man_sheet
from kitshot.core.prompt import CONTENT_NEGATIVE, CONTENT_POSITIVE, QUALITY, content_terms
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import MyClubSettings
from kitshot.core.shoot import LOOKS as KIT_LOOKS
from kitshot.core.shoot import Backdrop, KitLook, Pose, ResolvedShot
from kitshot.core.swatch import skin_presentation, swatch_by_id
from kitshot.core.wardrobe import HELD_PROPS, LOOKS, PROPS, ROLES, dress, outfit_for

SHEET = ManSheet(
    look="west african",
    skin="dark brown",
    hair_colour="black",
    hair_style="close fade",
    facial_hair="short beard",
    eye_colour="dark brown",
    expression="confident",
    greying_from=45,
    glasses=True,
    base_seed=1,
)
HOME = Kit(shirt=("red", "white"), pattern="stripes", shorts="black", trim="navy")
KEEPER = Kit(shirt=("green",), goalkeeper=True)
APPROVED_PHOTO_CONTENT = (
    "nsfw", "nude", "shirtless", "topless", "underwear", "swimwear",
    "revealing clothes", "suggestive",
)  # fmt: skip
SHOWS_SKIN = (
    "short sleeves", "sleeveless", "unzipped", "unbuttoned", "open shirt", "crop top",
    "tank top", "shorts", "skirt", "vest top", "singlet", "shirtless", "bare", "topless",
)  # fmt: skip


def terms(text: str) -> list[str]:
    return [t.strip() for t in text.split(",")]


# --- photo ----------------------------------------------------------------------------------


def test_photo_prompt_follows_the_measured_template() -> None:
    p = photo_prompt(SHEET, 27, KitLook(HOME, "short sleeves"))
    assert p.positive == (
        "Professional studio headshot photograph of a 27-year-old West African male athlete, "
        "head and shoulders, centred, facing the camera and looking into the lens. "
        "He wears a short-sleeved sports shirt with red and white vertical stripes and a "
        "navy blue collar, fully clothed. He has dark brown skin, a close-cropped black fade, "
        "a short trimmed beard, dark brown eyes and a confident smile. "
        "A plain grey studio background, soft "
        "even lighting, sharp focus, natural skin texture, realistic photo. He is the only "
        "person in the picture."
    )
    assert set(terms(p.negative)) == set(terms(PHOTO_NEGATIVE)) | set(terms(DARK_SKIN_NEGATIVE))


def test_photo_negative_preserves_content_and_discourages_sleeveless_shirts() -> None:
    content = (*APPROVED_PHOTO_CONTENT, "sleeveless", "tank top", "basketball jersey")
    assert set(content) <= set(terms(PHOTO_NEGATIVE))
    assert not {"naked", "bare chest", "two people", "logo"}.intersection(terms(PHOTO_NEGATIVE))


@pytest.mark.parametrize("age", [15, 16, 17, 18, 24, 35, 52, 70])
def test_every_photo_states_the_clothing_and_one_person(age: int) -> None:
    for uid in range(40):
        s = sample_man_sheet("c", uid, 1, nation=765)
        for wear in (KitLook(HOME, "track jacket"), outfit_for(HOME, "coach", age, uid, 1)):
            p = photo_prompt(s, age, wear, backdrop=Backdrop("gradient", ("blue",)))
            assert ", fully clothed." in p.positive and p.positive.endswith(ONLY_PERSON)
            assert f" {age}-year-old " in p.positive
            negative = set(terms(p.negative))
            assert set(terms(PHOTO_NEGATIVE)) <= negative
            assert (set(terms(BOY_NEGATIVE)) <= negative) == (age < ADULT_FROM_AGE)
            if wear_negative := content_terms(wear)[1]:
                assert set(terms(wear_negative)) <= negative
            assert not re.search(r"\b(woman|girl|female|she|her)\b", p.positive, re.IGNORECASE)
            assert len(p.positive.split()) < 130  # well under Z-Image-Turbo's 512 tokens


def test_age_articles() -> None:
    for age, text in ((8, "an 8-"), (11, "an 11-"), (18, "an 18-"), (24, "a 24-"), (83, "an 83-")):
        assert f"photograph of {text}year-old" in photo_prompt(SHEET, age, HOME).positive


def test_no_facial_hair_under_18_and_greying_with_age() -> None:
    young = photo_prompt(SHEET, 17, HOME).positive
    assert "no facial hair" in young and "beard" not in young
    assert "a short trimmed beard" in photo_prompt(SHEET, 25, HOME).positive
    assert "going grey at the temples" in photo_prompt(SHEET, 45, HOME).positive
    assert "a close-cropped grey fade" in photo_prompt(SHEET, 57, HOME).positive


def test_glasses_on_staff_and_media_only() -> None:
    assert "He wears glasses." not in photo_prompt(SHEET, 30, HOME).positive
    outfit = dress(HOME, "coach", "track jacket")
    assert "He wears glasses." in photo_prompt(SHEET, 30, outfit).positive
    assert "glasses" in anime_prompt(SHEET, 30, outfit, "crossed").positive
    assert "glasses" not in anime_prompt(SHEET, 30, HOME, "crossed").positive
    plain = replace(SHEET, glasses=False)
    assert "glasses" not in photo_prompt(plain, 30, outfit).positive


def test_who_he_is_follows_the_wear() -> None:
    keeper = photo_prompt(SHEET, 30, KEEPER).positive
    assert "male athlete," in keeper and "goalkeeper" not in keeper.split(". ")[0]
    assert "He wears a green long-sleeved goalkeeper jersey" in keeper
    for role in ROLES:
        look = next(iter(ROLES[role].looks))
        p = photo_prompt(SHEET, 40, dress(HOME, role, look))
        if role in AGENT_ROLES:
            assert f"{ROLE_WORDS[role]}, centred." in p.positive
            assert "head and shoulders" in p.positive
        else:
            assert f"{ROLE_WORDS[role]}, head and shoulders" in p.positive


def test_shirts_in_words() -> None:
    plain = Kit(shirt=("orange",), shorts="black")
    assert shirt_sentence(plain) == "an orange sports shirt"
    assert (
        shirt_sentence(replace(plain, trim="white")) == "an orange sports shirt with a white collar"
    )
    assert shirt_sentence(Kit(shirt=("blue", "white"), pattern="hoops")) == (
        "a sports shirt with blue and white horizontal stripes"
    )
    assert shirt_sentence(Kit(shirt=("red", "white"), pattern="sleeves", trim="black")) == (
        "a red sports shirt with white sleeves and a black collar"
    )
    assert shirt_sentence(Kit(shirt=("sky", "navy"), pattern="two-tone"), "long-sleeved") == (
        "a light blue and navy blue two-tone long-sleeved sports shirt"
    )
    assert shirt_sentence(Kit(shirt=("yellow", "black"), pattern="mixed")) == (
        "a yellow and black sports shirt"
    )
    assert kit_sentence(plain) == "an orange short-sleeved sports shirt"
    assert kit_sentence(KEEPER) == "a green long-sleeved goalkeeper jersey"
    assert jacket_sentence(HOME) == "a red and white athletic track jacket with a navy blue collar"


def test_every_kit_look_has_words_that_cover_him() -> None:
    for kit in (HOME, KEEPER, Kit(shirt=("blue", "white"), pattern="sleeves", shorts="blue")):
        for look in KIT_LOOKS:
            text = kit_sentence(KitLook(kit, look, "armband"))
            assert "shirt" in text or "jersey" in text or "jacket" in text, (look, text)
            for word in ("sleeveless", "shirtless", "bare", "unzipped", "crop"):
                assert word not in text
    assert kit_sentence(KitLook(Kit(("orange",)), "short sleeves")) == (
        "an orange short-sleeved sports shirt"
    )
    assert kit_sentence(KitLook(Kit(("orange",)), "long sleeves")) == (
        "an orange long-sleeved sports shirt"
    )
    assert kit_sentence(KitLook(Kit(("orange",)), "layered sleeves")) == (
        "an orange sports shirt over a long-sleeved base layer"
    )
    assert kit_sentence(KitLook(Kit(("orange",)), "collared shirt")) == (
        "an orange collared sports shirt"
    )
    assert kit_sentence(KitLook(HOME, "track jacket")) == (
        "a red and white athletic track jacket with a navy blue collar, zipped up"
    )
    assert kit_sentence(KitLook(HOME, "high collar")) == (
        "a red and white athletic track jacket with a navy blue collar, zipped up to its high collar"
    )
    assert kit_sentence(KitLook(HOME, "open jacket")) == (
        "an open red and white athletic track jacket with a navy blue collar over a sports shirt "
        "with red and white vertical stripes and a navy blue collar"
    )


def test_every_outfit_and_prop_has_words_that_show_no_skin() -> None:
    assert set(OUTFIT_SENTENCES) == set(LOOKS) and set(PROP_SENTENCES) == set(PROPS)
    for name, look in LOOKS.items():
        fields = set(re.findall(r"{(\w+)}", OUTFIT_SENTENCES[name]))
        assert ("tone" in fields) == bool(look.tones), name
        assert fields <= {"tone", "club", "accent", "jacket"}, name
        for tone in look.tones or (None,):
            for prop in PROPS:
                text = outfit_sentence(dress(HOME, "staff", name, prop, tone))
                assert "{" not in text and "  " not in text, text
                for word in SHOWS_SKIN:
                    assert not re.search(rf"\b{word}", text), (word, text)
    for prop in HELD_PROPS:
        assert PROP_SENTENCES[prop].startswith("He is holding")


def test_a_held_prop_is_its_own_sentence_in_varied_portraits() -> None:
    outfit = dress(HOME, "journalist", "press cardigan", "notebook", "grey")
    varied = photo_prompt(SHEET, 40, outfit, framing="varied", pose=Pose("crossed")).positive
    assert (
        ". He wears a grey cardigan over a white collared shirt, fully clothed. "
        "Pose: crossed arms. He has dark brown skin,"
    ) in varied
    assert ". He is holding a notebook and a pen. A plain grey studio background" in varied
    face = photo_prompt(SHEET, 40, outfit, framing="face")
    assert "He wears a grey cardigan over a white collared shirt, fully clothed." in face.positive
    assert "notebook" not in face.positive


@pytest.mark.parametrize("framing", ["face", "varied"])
def test_worn_props_follow_the_crop(framing: str) -> None:
    whistle = dress(HOME, "coach", "track jacket", "whistle")
    worn = photo_prompt(SHEET, 40, whistle, framing=framing)
    assert "zipped up, with a whistle on a cord around his neck, fully clothed." in worn.positive
    watch = dress(HOME, "coach", "track jacket", "wristwatch")
    assert ("with a wristwatch" in photo_prompt(SHEET, 40, watch, framing=framing).positive) == (
        framing == "varied"
    )


def test_backdrops_in_words() -> None:
    assert backdrop_sentence(Backdrop("plain", ("grey",))) == "A plain grey studio background"
    assert backdrop_sentence(Backdrop("gradient", ("blue",))) == "A blue gradient studio background"
    assert backdrop_sentence(Backdrop("two-tone", ("blue", "red"))) == (
        "A two-tone blue and red studio background"
    )


# --- anime ----------------------------------------------------------------------------------


@pytest.mark.parametrize("age", [15, 17, 18, 29, 30, 44, 45, 59, 60, 75])
def test_anime_negative_keeps_every_content_term_and_adds_the_mens(age: int) -> None:
    for wear in (KitLook(HOME, "short sleeves"), KEEPER, dress(HOME, "doctor", "lab coat and tie")):
        p = anime_prompt(SHEET, age, wear, Pose("crossed"))
        negative = terms(p.negative)
        for term in (*terms(CONTENT_NEGATIVE), *terms(MAN_CONTENT_NEGATIVE)):
            assert term in negative, term
        for term in terms(MAN_COMPOSITION_NEGATIVE):
            assert term in negative, term
        assert ({"adult", "mature male"} <= set(negative)) is (age < ADULT_FROM_AGE)
        assert "mature face" not in negative
        assert p.positive.startswith(f"{MAN_SUBJECT}, {anime_age_words(age)}, ")
        assert p.positive.endswith(QUALITY)
        assert not re.search(r"\b(1girl|girl|woman|female)\b", p.positive)


def test_anime_clothing_terms_are_the_womens() -> None:
    assert f"{CONTENT_POSITIVE}, " in anime_prompt(SHEET, 25, HOME, "crossed").positive
    staff = anime_prompt(SHEET, 50, dress(HOME, "director", "suit and tie"), "crossed")
    assert "long sleeves" in staff.positive and "soccer uniform" in staff.negative


def test_anime_age_words() -> None:
    assert anime_age_words(16) == "teenage boy, teenage, youthful face"
    assert anime_age_words(18) == "young man"
    assert anime_age_words(30) == "mature male, adult"
    assert anime_age_words(45) == "mature male, middle-aged man"
    assert anime_age_words(60) == "old man, mature male, wrinkled skin"


def test_anime_look_words() -> None:
    p = anime_prompt(SHEET, 25, HOME, "crossed").positive
    assert "black hair, very short hair, beard, brown eyes, dark skin, dark-skinned male" in p
    assert "stubble" in anime_prompt(SHEET, 19, HOME, "crossed").positive


def test_same_inputs_same_prompts() -> None:
    s = sample_man_sheet("c", 5, 1, nation=1651)
    assert photo_prompt(s, 22, HOME) == photo_prompt(s, 22, HOME)
    assert anime_prompt(s, 22, HOME, "v") == anime_prompt(s, 22, HOME, "v")


@pytest.mark.parametrize("framing", ["face", "varied"])
def test_fm_brown_photo_names_both_the_complexion_and_the_seeded_look(framing: str) -> None:
    sheet = replace(SHEET, skin="brown", fm_skin_tone=12)
    prompt = photo_prompt(sheet, 19, HOME, framing=framing).positive
    assert f"brown-skinned {MAN_LOOKS[sheet.look].words}" in prompt
    assert "medium warm brown skin" in prompt


def v2_man(mode: str = "free", tone: int = 15) -> ManSheetV2:
    man = sample_man_sheet("sdxl", 5, 1, palette_mode=mode, fm_skin_tone=tone)
    assert isinstance(man, ManSheetV2)
    return replace(
        man,
        appearance=replace(
            man.appearance,
            swatch_id="free.aqua.2.split" if mode == "free" else "stylized.15.3",
            skin_step=tone,
            base_cut="taper fade",
            texture="curly",
            fringe="forehead",
            hair_detail="ahoge",
            eye_primary="purple",
            eye_secondary=None,
            eye_shape="tsurime",
            sanpaku=True,
            iris_effect="gradient",
            pupil_shape="slit",
            expression="focused",
            eye_intensity=None,
        ),
        hair_style="close fade",
        greying_from=45,
        glasses=True,
        facial_hair="short beard",
        fm_skin_tone=tone,
    )


COACH = dress(HOME, "coach", "track jacket", "wristwatch")
OFF_CAMERA = ResolvedShot(
    "bust",
    gaze="side",
    orientation="three_quarter",
    elevation="above",
    lean="forward",
    tilt="head_tilt",
    gesture="adjust_glasses",
    role="staff",
)


def test_first_sdxl_chunk_includes_anime_identity_and_photo_clothing() -> None:
    # These exact prefixes use 63 Animagine identity tokens and 51 RealVisXL clothing
    # tokens on both of their respective CLIP tokenizers, excluding BOS and EOS.
    sheet = v2_man()
    ani = anime_prompt(sheet, 32, COACH, OFF_CAMERA)
    first_tags = (
        "1boy, safe, solo, male focus, mature male, adult, chest up, portrait, "
        "dark skin, medium-dark brown skin, aqua hair, clear aqua hair, split-color hair, "
        "violet on one side, taper fade, short hair, curly hair, forehead, ahoge, purple eyes"
    )
    assert ani.positive.startswith(first_tags)
    prose = photo_prompt(sheet, 32, COACH, shot=OFF_CAMERA)
    clothing_prefix = (
        "Professional studio photograph of a 32-year-old dark-skinned Central African male "
        "soccer coach. The frame starts at mid-chest. "
        "He wears a red and white athletic track jacket with a navy blue collar, zipped up, "
        "fully clothed."
    )
    through_clothing, marker, after_clothing = prose.positive.partition("fully clothed. ")
    assert marker and through_clothing + marker.rstrip() == clothing_prefix

    face_prefix = (
        "The skin appears medium-dark brown in neutral light. "
        "Beneath natural roots the hair is dyed clear aqua on the left and "
        "violet on the right. The irises are grey with a violet undertone."
    )
    assert after_clothing.startswith(face_prefix)
    for prompt in (ani, prose):
        assert "wristwatch" not in prompt.positive
        assert "looking at viewer" not in prompt.positive and "Pose:" not in prompt.positive
    for direction in (
        "three-quarter view",
        "looking to the side",
        "from above",
        "leaning forward",
        "head tilt",
        "adjusting eyewear",
    ):
        assert direction in terms(ani.positive)
    frame, _, posture = OFF_CAMERA.sentence_words("he").partition(". ")
    assert frame in clothing_prefix
    assert posture in after_clothing[len(face_prefix) :]


@pytest.mark.parametrize("tone", range(20))
def test_v2_male_skin_uses_one_catalog_projection_in_both_dialects(tone: int) -> None:
    man = v2_man("stylized", tone)
    tags = anime_prompt(man, 35, HOME, OFF_CAMERA)
    expected = skin_presentation(tone, mode="stylized")
    for token in expected.tags:
        assert terms(tags.positive).count(token) == 1
    assert ("pale skin" in terms(tags.positive)) == (tone <= 1)
    assert ("lightly tanned skin" in tags.positive) == (tone in (8, 9))
    assert ("pale skin" in terms(tags.negative)) == (tone >= 12)
    assert "fair skin" not in terms(tags.negative)
    if 2 <= tone <= 7:
        assert "fair skin" not in tags.positive
    for photo, sentence in ((True, expected.photo), (False, expected.illustration)):
        prose = photo_prompt(man, 35, HOME, shot=OFF_CAMERA, photo=photo)
        assert sentence in prose.positive
        assert ("pale skin" in terms(prose.negative)) == (tone >= 12)
        assert ("fair skin" in terms(prose.negative)) == (photo and tone >= 12)


@pytest.mark.parametrize(
    "skin,dark", [("light brown", False), ("brown", True), ("dark brown", True), ("deep", True)]
)
def test_illustration_skin_negative_uses_fallback_when_fm_tone_is_missing(
    skin: str, dark: bool
) -> None:
    man = replace(SHEET, skin=skin)
    prose = photo_prompt(man, 35, HOME, shot=OFF_CAMERA, photo=False)
    assert ("pale skin" in terms(prose.negative)) == dark
    assert "fair skin" not in terms(prose.negative)


@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
def test_mode_and_visual_treatment_control_male_art_accents(mode: str) -> None:
    # Force rare features, including ones a faithful sampler would already rule out.
    man = v2_man(mode)
    swatch = swatch_by_id(man.swatch_id)
    for photo in (False, True):
        art = mode == "free" and not photo
        tags = terms(anime_prompt(man, 32, HOME, OFF_CAMERA, photo=photo).positive)
        assert ("ahoge" in tags) is art and ("cowlick" in tags) is not art
        assert ("slit pupils" in tags) is art
        # Danbooru has no round-pupils tag: a grounded illustration keeps the default pupil.
        assert ("round pupils" in tags) is photo
        assert ("purple eyes" in tags) is art and ("grey eyes" in tags) is not art
        if photo:
            assert ("natural roots" in tags) is (mode == "free")
            assert any("dyed hair" in tag or "cast" in tag for tag in tags)
        else:
            assert all(token in tags for token in swatch.tags)
        assert "black hair" not in tags and "brown hair" not in tags
        prose = photo_prompt(man, 32, HOME, shot=OFF_CAMERA, photo=photo).positive
        assert (swatch.photo if photo else swatch.illustration) in prose
        assert ("a small natural cowlick" in prose) is not art
        assert ("ordinary round pupils" in prose) is not art
        assert ("slender vertical pupils" in prose) is art
        assert ("realistic photo" in prose) is photo
        assert "fully clothed" in prose and prose.endswith(ONLY_PERSON)


def test_age_changes_hair_and_beard_without_replacing_any_other_v2_axis() -> None:
    man = v2_man()

    def prompts(age: int) -> tuple[str, str]:
        return (
            anime_prompt(man, age, COACH, OFF_CAMERA).positive,
            photo_prompt(man, age, COACH, shot=OFF_CAMERA).positive,
        )

    tags, prose = prompts(16)
    assert "beard" not in tags and "no facial hair" in prose
    tags, prose = prompts(19)
    assert "stubble" in tags and "light stubble" in prose
    tags, prose = prompts(45)
    assert "greying temples" in tags and "going grey at the temples" in prose
    assert "aqua hair" in tags and "clear aqua" in prose and "short trimmed beard" in prose
    tags, prose = prompts(57)
    assert "grey hair" in tags and "The hair is grey." in prose
    assert all("aqua" not in p and "violet on the right" not in p for p in (tags, prose))
    assert "taper fade" in tags and "forehead" in prose
    man = replace(
        man,
        hair_style="shaved",
        appearance=replace(
            man.appearance,
            base_cut="bald",
            texture="none",
            fringe="none",
            hair_detail="none",
        ),
    )
    for age in (16, 45, 57):
        tags, prose = prompts(age)
        assert "bald" in tags and "shaved head" in prose
        for p in (tags, prose):
            assert not any(term in p for term in ("aqua", "temples", "grey hair", "cowlick"))


def test_male_club_rules_clear_only_rounded_tsurime_overlay_and_hidden_glasses() -> None:
    club = MyClubSettings(frozenset({"glasses"}), round_eyes=1)
    man = v2_man()
    shot = ResolvedShot("upper", gaze="away")
    for shape, rounded in (("tsurime", True), ("jitome", False)):
        sheet = replace(man, appearance=replace(man.appearance, eye_shape=shape))
        tags = terms(anime_prompt(sheet, 32, COACH, shot, my_club=club).positive)
        assert ("round eyes" in tags) == rounded
        assert ("sanpaku" in tags) != rounded
        assert "glasses" not in tags and "looking at viewer" not in tags
        prose = photo_prompt(sheet, 32, COACH, shot=shot, my_club=club).positive
        assert "glasses" not in prose and ("sliver of white" in prose) != rounded
    assert "glasses" in terms(anime_prompt(man, 32, COACH, shot).positive)
    assert "glasses" not in terms(anime_prompt(man, 32, HOME, shot).positive)


@pytest.mark.parametrize(
    "crop,gesture,visible",
    [
        ("face", "none", False),
        ("bust", "none", False),
        ("bust", "chest", True),
        ("upper", "none", True),
        ("waist", "none", True),
    ],
)
def test_every_clothing_projection_uses_both_crop_and_gesture(
    crop: str,
    gesture: str,
    visible: bool,
) -> None:
    shot = ResolvedShot(crop, gesture=gesture, role="keeper")
    sheet = v2_man()
    for wear, item, allowed in (
        (KitLook(KEEPER, "track jacket"), "gloves", visible),
        (HOME, "shorts", crop == "waist"),
        (KitLook(HOME, "short sleeves", "wristband"), "wristband", crop == "waist"),
        (COACH, "wristwatch", crop == "waist"),
    ):
        assert (item in anime_prompt(sheet, 32, wear, shot.to_pose()).positive) == allowed
        assert (item in photo_prompt(sheet, 32, wear, shot=shot).positive) == allowed
