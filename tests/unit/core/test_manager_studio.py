from dataclasses import replace

import pytest

from kitshot.core import man_prompt, manager_prompt, prompt, woman_photo
from kitshot.core.face_structure import realism_structure_sentence, resolve_face_realism
from kitshot.core.kit_values import GameShirt, game_home_kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_studio import (
    BUILTIN_PRESETS,
    PROMPT_LIMIT,
    StudioSettings,
    fill_colours,
    normalize_preset_name,
    normalize_prompt,
)
from kitshot.core.records import Personality
from kitshot.core.settings_values import IMAGE_MODELS, StyleSettings
from kitshot.core.shoot import ResolvedShot
from kitshot.core.swatch import skin_key, swatch_by_id
from kitshot.core.traits import CharacterSheet, sample_sheet


def test_normalization():
    assert normalize_prompt("  짙은\x00\x1f\x7f\x91\t 청색 {club} ") == "짙은 청색 {club}"
    assert normalize_prompt("가" * 299 + " 나") == "가" * 299
    assert normalize_prompt("가" * 301) == "가" * 300
    assert normalize_prompt(None) == normalize_prompt(123) == ""
    assert normalize_preset_name("  가\x01 나  ") == "가 나"
    assert normalize_preset_name("가" * 26) == "가" * 24
    assert normalize_preset_name(False) == ""


def test_gender_and_prompt():
    for gender in ["man", "woman", None]:
        assert StudioSettings(gender, " 은빛  단추 ").gender == gender
    assert StudioSettings("unknown", " 은빛  단추 ") == StudioSettings(None, "은빛 단추")


@pytest.mark.parametrize(
    ("players", "staff", "effective", "prefix", "negative"),
    [
        ("animagine", "same", "animagine", "1girl, safe, solo", True),
        ("animagine", "realvis", "realvis", "Professional studio photograph", True),
        ("realvis", "zimage_turbo", "zimage_turbo", "An editorial club studio", False),
        ("realvis", "animagine", "animagine", "1girl, safe, solo", True),
    ],
)
def test_manager_prompt_uses_the_effective_staff_model(players, staff, effective, prefix, negative):
    style = StyleSettings(players, staff_model=staff, journalist_model="zimage_turbo")
    mixed = manager_prompt.assemble(style, "woman", "small freckles", "silver coat")
    single = manager_prompt.assemble(
        StyleSettings(effective), "woman", "small freckles", "silver coat"
    )
    assert mixed == single
    assert mixed.positive.startswith(prefix)
    assert bool(mixed.negative) == negative
    changed = replace(style, model="realvis", staff_model="realvis")
    frozen = manager_prompt.assemble(
        changed, "woman", "small freckles", "silver coat", model_key=effective
    )
    assert frozen == mixed


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("model", ["realvis", "zimage_turbo", "animagine"])
@pytest.mark.parametrize("v2", [True, False])
def test_automatic_manager_realism_changes_only_v2_photo_appearance(gender, model, v2):
    from kitshot.core.man_traits import drawn

    mode = "realistic"
    seed = next(
        n
        for n in range(100)
        if resolve_face_realism(n, mode=mode, appearance_schema=2, photo=True).active
    )
    sample = sample_man_sheet if gender == "man" else sample_sheet
    sheet = replace(
        sample("career", 31, 1, palette_mode="faithful" if v2 else None), base_seed=seed
    )
    style = StyleSettings(model, face_realism=mode)
    standard = replace(style, face_realism="standard")
    args = (gender, "dark hair and green eyes", "a blue jacket")
    kwargs = {"automatic_subject": sheet, "age": 46}
    automatic = manager_prompt.assemble(style, *args, **kwargs)
    polished = manager_prompt.assemble(standard, *args, **kwargs)
    active = v2 and model != "animagine"
    assert (automatic != polished) == active
    if active:
        realism = resolve_face_realism(seed, mode=mode, appearance_schema=2, photo=True)
        structure = realism_structure_sentence(
            realism,
            male=gender == "man",
            age=46,
            facial_hair=drawn(sheet, 46).facial_hair if gender == "man" else "none",
        )
        if model == "zimage_turbo":
            from kitshot.core.zimage_prompt import studio_anatomy

            anatomy = studio_anatomy(sheet, 46, realism)
            assert automatic.positive.startswith("An unretouched editorial")
            assert all(cue in automatic.positive for cue in anatomy.cues)
            assert "85mm portrait lens" in automatic.positive
        else:
            assert automatic.positive.startswith("Unretouched team ID")
            assert structure in automatic.positive
            assert "flat direct studio lighting" in automatic.positive
        assert ("no makeup" in automatic.positive) == (gender == "woman")
        assert ("glamour" in automatic.negative) == (model == "realvis")
        assert "fully clothed" in automatic.positive and "only person" in automatic.positive
        if model == "zimage_turbo":
            assert automatic.positive.index("facial features include") < automatic.positive.index(
                "wears a blue jacket"
            )
        else:
            assert automatic.positive.index("wears a blue jacket") < automatic.positive.index(
                args[1]
            )
    for appearance in ("", "handsome face, styled hair and pink makeup"):
        custom = manager_prompt.assemble(style, gender, appearance, args[2])
        assert custom == manager_prompt.assemble(standard, gender, appearance, args[2])
        assert appearance in custom.positive and "Unretouched team ID" not in custom.positive


@pytest.mark.parametrize("depth", ["brown", "dark brown", "deep"])
def test_manager_realism_uses_the_male_skin_cue(depth):
    tone = next(n for n in range(20) if skin_key(n, male=True) == depth)
    seed = next(
        n
        for n in range(100)
        if resolve_face_realism(n, mode="realistic", appearance_schema=2, photo=True).active
    )
    sheet = sample_man_sheet("career", 31, 1, palette_mode="faithful", fm_skin_tone=tone)
    sheet = replace(sheet, base_seed=seed, appearance=replace(sheet.appearance, skin_step=tone))
    text = manager_prompt.assemble(
        StyleSettings("realvis", face_realism="realistic"),
        "man",
        "brown eyes",
        "a navy coat",
        automatic_subject=sheet,
        age=45,
    )
    expected = "brown-skinned" if depth == "brown" else "dark-skinned"
    assert f"{expected} male soccer manager" in text.positive
    assert "pale skin" in text.negative


def test_presets_and_colour_tokens():
    assert [p.id for p in BUILTIN_PRESETS] == [
        "auto",
        "suit",
        "smart_casual",
        "touchline_coat",
        "training_kit",
    ]
    assert BUILTIN_PRESETS[0].prompt == ""
    assert (
        fill_colours("{club} + {accent} {a.b} {} {bad", "navy blue", "red")
        == "navy blue + red {a.b} {} {bad"
    )


def test_manager_defaults_use_save_colours_and_gender_sheet():
    from kitshot.core.fm_palette import fm_hair_shade
    from kitshot.core.manager_prompt import default_appearance
    from kitshot.core.swatch import skin_shade

    facts = {"age": 51, "nation": None, "fm_skin_tone": 10, "fm_hair_colour": 4}
    man = default_appearance("man", "career", 100, **facts)
    woman = default_appearance("woman", "career", 100, **facts)
    for appearance in (man, woman):
        assert "51 years old" in appearance and skin_shade(10) + " skin" in appearance
        assert fm_hair_shade(4) in appearance and "eyes" in appearance
        assert len(appearance) <= 300
    assert man != woman


def test_manager_outfit_uses_club_trim_or_secondary_and_a_neutral_fallback():
    from kitshot.core.kit_values import Kit
    from kitshot.core.manager_prompt import NEUTRAL_KIT, resolve_outfit

    template = "{club} jacket, {primary} shirt, {accent} tie"
    assert resolve_outfit(template, Kit(("blue", "red"), trim="white")) == (
        "blue jacket, blue shirt, white tie"
    )
    assert resolve_outfit(template, Kit(("red", "white"))) == "red jacket, red shirt, white tie"
    assert (
        resolve_outfit(template, NEUTRAL_KIT) == "navy blue jacket, navy blue shirt, navy blue tie"
    )


@pytest.mark.parametrize("model", ["realvis", "animagine", "zimage_turbo"])
def test_studio_automatic_and_preset_colours_follow_the_staff_model(model):
    # Slot 1 reads as the white body. Only the enriched shirt exposes slot 3 to the tie.
    colours = ((245, 245, 245), (255, 255, 255), (200, 16, 46))
    home = game_home_kit(GameShirt(40, colours))
    suit = next(p.prompt for p in BUILTIN_PRESETS if p.id == "suit")
    enriched = model == "zimage_turbo"
    assert manager_prompt.resolve_outfit(suit, home, model_key=model).endswith(
        "a red tie" if enriched else "a white tie"
    )
    custom = "a green jacket with silver buttons"
    assert manager_prompt.resolve_outfit(custom, home, model_key=model) == custom
    text, outfit = manager_prompt.automatic_outfit(
        home, "club", 7, 45, model_key=model, female=False
    )
    assert outfit.look == "suit and tie"
    assert ("crimson silk necktie" if enriched else "navy blue tie") in text
    assert outfit.rank_tags()["club colour"] == {"red necktie" if enriched else "blue necktie"}


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("photo", [False, True])
def test_automatic_suggestion_follows_allocation_and_keeps_the_selected_face(gender, photo):
    key, uid, ver = "career", 23, 2
    facts = {"fm_skin_tone": 4, "fm_hair_colour": 15, "nation": 765}
    descriptions = []
    for mode in ("faithful", "stylized", "free"):
        kwargs = {**facts, "palette_mode": mode}
        sheet = (
            sample_man_sheet(key, uid, ver, **kwargs)
            if gender == "man"
            else sample_sheet(key, uid, ver, manager=True, **kwargs)
        )
        words = manager_prompt.default_appearance(
            gender, key, uid, version=ver, age=24, photo=photo, **kwargs
        )
        assert "24 years old" in words and "skin" in words and len(words) <= 300
        swatch = swatch_by_id(sheet.swatch_id)
        if sheet.appearance.base_cut == "bald":
            assert "shaven head" in words
        else:
            assert (swatch.photo if photo else swatch.illustration) in words
        changed = manager_prompt.default_appearance(
            gender,
            key,
            uid,
            version=ver,
            age=24,
            photo=photo,
            palette_mode="stylized",
            fm_skin_tone=18,
            fm_hair_colour=3,
            nation=None,
            **{"man" if gender == "man" else "sheet": sheet},
        )
        assert changed == words
        descriptions.append(words)
    assert len(set(descriptions)) == 3


@pytest.mark.parametrize("legacy", [False, True], ids=["pinned-v2", "legacy-v1"])
def test_late_studio_man_matches_companion_for_selected_parent(legacy):
    key, uid, version = "studio", 73, 3
    original = {
        "nation": 765,
        "fm_hair_colour": 17,
        "fm_skin_tone": 4,
        "personality": Personality(19, 15, 10, 14, 16, 18, 10, 5),
        "personality_weight": 10,
        "round_eyes": 1.0,
        "banned_traits": ("glasses",),
        "palette_mode": None if legacy else "stylized",
    }
    parent = sample_sheet(key, uid, version, manager=True, **original)
    parent = CharacterSheet.from_json(parent.to_json(), parent.base_seed)
    today = {"nation": 12, "fm_hair_colour": 4, "fm_skin_tone": 19}
    actual = manager_prompt.default_appearance(
        "man", key, uid, version=version, age=33, sheet=parent, palette_mode="free", **today
    )
    inputs = today if legacy else original
    companion = sample_man_sheet(key, uid, version, **inputs)
    expected = manager_prompt.default_appearance(
        "man", key, uid, version=version, age=33, man=companion, **today
    )
    assert actual == expected

    if not legacy:
        # The stored revision is obligatory even when the current catalog cannot replay it.
        future = replace(parent, appearance=replace(parent.appearance, palette_revision=99))
        with pytest.raises(ValueError, match="revision 99"):
            manager_prompt.default_appearance(
                "man", key, uid, version=version, age=33, sheet=future, **today
            )


@pytest.mark.parametrize("gender", ["woman", "man"])
def test_stored_studio_glasses_follow_current_club_ban(gender):
    key, uid = "club", 198  # Her sampled cut wears a hairpin.
    facts = {"age": 33, "nation": None, "fm_skin_tone": None, "fm_hair_colour": None}
    if gender == "woman":
        selected = replace(
            sample_sheet(key, uid, 1, manager=True, palette_mode="free"), accessory="glasses"
        )
        fields = {"sheet": selected}
    else:
        selected = replace(sample_man_sheet(key, uid, 1, palette_mode="free"), glasses=True)
        fields = {"man": selected}
    displayed = manager_prompt.default_appearance(gender, key, uid, **facts, **fields)
    banned = manager_prompt.default_appearance(
        gender, key, uid, banned_traits=("glasses", "clip"), **facts, **fields
    )
    assert "glasses" in displayed and "glasses" not in banned
    if gender == "woman":
        assert "a slim pin securing the hair above the ear" in displayed
        assert "a slim pin securing the hair above the ear" not in banned


@pytest.mark.parametrize("extra", [0, 1])
def test_studio_appearance_fits_complete_phrases_even_when_baseline_overflows(monkeypatch, extra):
    key, uid, version = "career", 23, 2
    sheet = sample_sheet(key, uid, version, manager=True, palette_mode="faithful")
    eyes = sheet.appearance.iris_words(photo=True).replace("The irises are ", "The eyes are ", 1)
    swatch = swatch_by_id(sheet.swatch_id)
    # At the limit only the eye and hair sentences fit; one more character drops the hair sentence.
    colour = "A" * (PROMPT_LIMIT - len(eyes) - 2 + extra) + "."
    long_swatch = replace(swatch, photo=colour)
    monkeypatch.setattr(manager_prompt, "swatch_by_id", lambda *args, **kwargs: long_swatch)
    words = manager_prompt.default_appearance(
        "woman",
        key,
        uid,
        version=version,
        sheet=sheet,
        age=33,
        nation=None,
        fm_skin_tone=None,
        fm_hair_colour=None,
    )
    assert len(words) <= PROMPT_LIMIT
    assert eyes in words
    if extra == 0:
        assert words == eyes + " " + colour
    else:
        assert colour not in words and words.startswith("33 years old, ")


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("model", ["animagine", "realvis", "zimage_turbo", "illustration"])
def test_manager_face_prompt_keeps_legacy_order(monkeypatch, gender, model):
    monkeypatch.setitem(IMAGE_MODELS, "illustration", replace(IMAGE_MODELS["realvis"], photo=False))
    style = StyleSettings(model, framing="face")
    shot = ResolvedShot("waist", gaze="side", role="studio")
    result = manager_prompt.assemble(style, gender, "small freckles", "silver coat", shot=shot)
    male = gender == "man"
    if model == "zimage_turbo":
        assert result.positive.startswith("An editorial club studio")
        assert result.positive.index("small freckles") < result.positive.index("silver coat")
        assert "85mm portrait lens" in result.positive and "only person" in result.positive
        assert result.negative == ""
        return
    if model == "animagine":
        expected = ", ".join(
            (
                man_prompt.MAN_SUBJECT if male else prompt.SUBJECT,
                "small freckles",
                "silver coat",
                prompt.HEADSHOT,
                "simple background, grey background",
                prompt.STAFF_POSITIVE,
                prompt.QUALITY,
            )
        )
    else:
        photo = IMAGE_MODELS[model].photo
        medium = "Professional studio photograph" if photo else "Studio illustration"
        subject = "male" if male else "female"
        pronoun = "He" if male else "She"
        expected = " ".join(
            (
                f"{medium} of a {subject} soccer manager, head and shoulders, centred and facing the camera.",
                "small freckles.",
                f"{pronoun} wears silver coat, fully clothed.",
                f"A plain grey studio background, {man_prompt.LIGHTING}."
                if photo
                else "Soft light models the face against a plain grey studio background.",
                man_prompt.ONLY_PERSON if male else woman_photo.ONLY_PERSON,
            )
        )
    assert result.positive == expected


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("dialect", ["tags", "sentences"])
@pytest.mark.parametrize("photo", [False, True])
@pytest.mark.parametrize("negative", [False, True])
def test_manager_varied_prompt_uses_shot_and_independent_capabilities(
    monkeypatch, gender, dialect, photo, negative
):
    model = replace(IMAGE_MODELS["realvis"], dialect=dialect, photo=photo, negative=negative)
    monkeypatch.setitem(IMAGE_MODELS, "fixture", model)
    style = StyleSettings("fixture", framing="varied")
    shot = ResolvedShot(
        "upper",
        gaze="side",
        elevation="above",
        orientation="three_quarter",
        tilt="head_tilt",
        lean="forward",
        gesture="crossed",
        role="studio",
    )
    result = manager_prompt.assemble(style, gender, "small freckles", "silver coat", shot=shot)
    words = result.positive
    assert words.count("small freckles") == words.count("silver coat") == 1
    # The illustration tag dialect drops "football", which Danbooru reads as American football.
    assert ("soccer manager" in words) == (dialect == "sentences" or photo)
    assert "fully clothed" in words
    assert "looking at viewer" not in words and "Pose:" not in words
    assert bool(result.negative) == negative
    if dialect == "tags":
        assert shot.tag_words() in words and "solo" in words
    else:
        pronoun = "he" if gender == "man" else "she"
        assert shot.sentence_words(pronoun) in words and "only person" in words
        assert ("studio photograph" in words) == photo
        assert ("Studio illustration" in words) == (not photo)
    empty = manager_prompt.assemble(style, gender, "", "", shot=shot)
    assert "freckles" not in empty.positive and "coat" not in empty.positive
    assert "hair" not in empty.positive and "wears " not in empty.positive
    if dialect == "tags":
        assert prompt.STAFF_POSITIVE in words and prompt.STAFF_POSITIVE in empty.positive


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize("mode", ["standard", "realistic"])
def test_studio_zimage_recipe_routes_with_editorial_wrapper(
    monkeypatch, gender, automatic, framing, mode
):
    from kitshot.core import zimage_prompt

    original = zimage_prompt.assemble_manager
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(zimage_prompt, "assemble_manager", record)
    sample = sample_man_sheet if gender == "man" else sample_sheet
    subject = sample("studio-recipe", 7, 1, palette_mode="faithful")
    seed = next(
        n
        for n in range(100)
        if resolve_face_realism(n, mode="realistic", appearance_schema=2, photo=True).active
    )
    subject = replace(subject, base_seed=seed)
    style = StyleSettings("realvis", staff_model="zimage_turbo", framing=framing, face_realism=mode)
    args = (style, gender, "green eyes", "a navy coat")
    kwargs = {
        "automatic_subject": subject if automatic else None,
        "age": 46,
        "shot": ResolvedShot("face" if framing == "face" else "upper"),
    }
    legacy = manager_prompt.assemble(*args, model_key="realvis", **kwargs)
    assert not calls
    for model_key in (None, "zimage_turbo"):
        actual = manager_prompt.assemble(*args, model_key=model_key, **kwargs)
        assert actual.positive != legacy.positive and actual.negative == ""
        assert "85mm portrait lens" in actual.positive and "a navy coat" in actual.positive
        if not automatic:
            assert "green eyes" in actual.positive
        assert calls[-1]["automatic_subject"] is kwargs["automatic_subject"]
    assert len(calls) == 2
