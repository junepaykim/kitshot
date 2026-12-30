"""Narrative integration contracts for the Z-Image-only recipe."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from unittest.mock import Mock

import pytest

from kitshot.core import zimage_prompt
from kitshot.core.body import BodyThresholds
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.hair_catalog import BASE_CUTS
from kitshot.core.kit_values import GameShirt, Kit, game_home_kit, game_kits
from kitshot.core.man_traits import LOOKS, sample_man_sheet
from kitshot.core.settings_values import IMAGE_MODELS, MyClubSettings, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, KitLook, ResolvedShot
from kitshot.core.style import portrait_prompt
from kitshot.core.swatch import _SWATCH_BY_ID, expanded_hair_shade
from kitshot.core.traits import effective_palette_mode, sample_sheet
from kitshot.core.wardrobe import Outfit, dress
from kitshot.core.zimage_anatomy import derive_female_look, select_editorial_lighting
from kitshot.core.zimage_kit import directional_kit, jacket_sentence, kit_shades, shirt_sentence


def _prompt(sheet, man=None, **kwargs):
    defaults = {
        "sheet": sheet,
        "man": man,
        "age": 27,
        "wear": Kit(("red", "white"), "stripes"),
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
    }
    return zimage_prompt.portrait_prompt("man" if man else "woman", **(defaults | kwargs))


WHITE = (255, 255, 255)
RED = (200, 16, 46)
NAVY = (15, 30, 75)


@pytest.mark.parametrize(
    "style,geometry,directional",
    [
        (17, "single wide vertical bright white stripe panel on the viewer's right", True),
        (18, "single wide vertical bright white stripe panel on the viewer's left", True),
        (26, "bright white raglan sleeve on the viewer's left", True),
        (27, "bright white raglan sleeve on the viewer's right", True),
        (34, "bright white shoulder yoke across the upper chest", False),
        (40, "two thin chest chevrons, an upper bright white V and a lower midnight navy V", False),
        (42, "midnight navy side stripe on the viewer's left and a bright white side stripe", True),
        (50, "bright white shoulder yoke and matching sleeves", False),
        (
            52,
            "two broad chest chevrons, an upper midnight navy V and a lower bright white V",
            False,
        ),
        (54, "narrow horizontal bright white band above a solid midnight navy lower body", False),
        (55, "paired fine vertical bright white pinstripes running down the front", False),
    ],
)
def test_new_game_template_prompts(style, geometry, directional):
    source = GameShirt(style, (WHITE, RED, NAVY))
    kits = game_kits(source, source)
    sheet = sample_sheet("synthetic kit", 31, 1)
    for kit in (kits.home, kits.goalkeeper):
        sentence = shirt_sentence(kit)
        assert geometry in sentence
        assert directional_kit(kit) is directional
        assert "crimson" in sentence and "midnight navy" in sentence
        if style == 42:
            assert "on the viewer's right, and crimson sleeves with matching split edge" in sentence
        if style == 50:
            assert "midnight navy horizontal divider stripe" in sentence
        prompt = _prompt(sheet, wear=kit)
        assert prompt.negative == ""
        assert "fully clothed" in prompt.positive and "athlete" in prompt.positive
        assert len(prompt.positive.split()) < 300
        assert not any(
            term in prompt.positive.lower()
            for term in (
                "football",
                "soccer player",
                "sponsor",
                "nike",
                "adidas",
                "sleeveless",
                "bare chest",
                "shirtless",
                "cropped top",
            )
        )
        if kit.goalkeeper:
            assert (
                "long-sleeved" in prompt.positive and "goalkeeper match jersey" in prompt.positive
            )


@pytest.mark.parametrize(
    "style,placement,collar",
    [
        (1, "subtle trim details", "midnight navy"),
        (10, "side panels", None),
        (25, "thin shoulder stripes", "midnight navy"),
        (35, "V-insert below the neck", "midnight navy"),
        (36, "shoulder-seam piping", None),
    ],
)
def test_plain_game_accent_and_collar(style, placement, collar):
    kit = game_home_kit(GameShirt(style, (WHITE, RED, NAVY)))
    assert kit_shades(kit) == ("plain", ["crimson"], collar)
    words = shirt_sentence(kit)
    assert f"bright white {placement}" in words
    assert "subtle bright white piping" in jacket_sentence(kit)
    assert not directional_kit(kit)
    if collar:
        assert f"ribbed crew neck trimmed in {collar}" in words
    else:
        assert "crimson ribbed crew neck" in words and "midnight navy" not in words
    prompt = _prompt(sample_sheet("synthetic kit", 31, 1), wear=kit)
    assert "fully clothed" in prompt.positive and "athlete" in prompt.positive
    assert prompt.negative == ""
    assert not any(
        term in prompt.positive.lower()
        for term in ("football", "soccer player", "sponsor", "nike", "adidas", "shirtless")
    )
    assert len(prompt.positive.split()) < 300


@pytest.mark.parametrize("style", [1, 25])
def test_plain_collar_falls_back_to_accent(style):
    kit = game_home_kit(GameShirt(style, (WHITE, RED, RED)))
    assert kit_shades(kit) == ("plain", ["crimson"], "bright white")
    assert "ribbed crew neck trimmed in bright white" in shirt_sentence(kit)


def test_new_template_preserves_distinct_rgb_shades_and_slot_order():
    # Both blues occupy the same broad colour bucket, but remain distinct textile shades.
    kit = game_home_kit(GameShirt(40, ((20, 40, 130), (20, 70, 180), WHITE)))
    assert kit.shirt == ("blue", "white")
    assert "royal blue athletic match jersey" in shirt_sentence(kit)
    assert "upper midnight navy V and a lower bright white V" in shirt_sentence(kit)
    # Slot 1 can coincide with the body without moving slot 3 into the upper chevron.
    kit = game_home_kit(GameShirt(40, (RED, RED, NAVY)))
    assert "upper crimson V and a lower midnight navy V" in shirt_sentence(kit)


@pytest.mark.parametrize("style", [17, 18, 26, 27, 34, 40, 42, 50, 52, 54, 55])
@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("male", [False, True])
def test_legacy_models_preserve_unmapped_game_template_prompt(style, model, male):
    sheet = sample_sheet("synthetic kit", 31, 1)
    man = sample_man_sheet("synthetic kit", 31, 1) if male else None
    kwargs = {
        "sheet": sheet,
        "man": man,
        "wording": "W08",
        "age": 27,
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
    }
    for look in (None, "open jacket", "long sleeves"):
        actual = game_home_kit(GameShirt(style, (WHITE, RED, NAVY)))
        legacy = game_home_kit(GameShirt(0, (WHITE, RED, NAVY)))
        if look is not None:
            actual = KitLook(actual, look, "armband")
            legacy = KitLook(legacy, look, "armband")
        gender = "man" if male else "woman"
        assert portrait_prompt(model, gender, wear=actual, **kwargs) == portrait_prompt(
            model, gender, wear=legacy, **kwargs
        )


@pytest.mark.parametrize("style", [17, 18, 26, 27, 34, 40, 42, 50, 52, 54, 55])
@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("male", [False, True])
def test_legacy_models_preserve_unmapped_game_template_outfits(style, model, male):
    kwargs = {
        "sheet": sample_sheet("synthetic staff", 31, 1),
        "man": sample_man_sheet("synthetic staff", 31, 1) if male else None,
        "wording": "W08",
        "age": 40,
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
    }
    gender = "man" if male else "woman"
    for colours in ((WHITE, RED, NAVY), ((245, 245, 245), WHITE, RED)):
        home = game_home_kit(GameShirt(style, colours))
        legacy = game_home_kit(GameShirt(0, colours))
        for role, look, prop in (
            ("coach", "track jacket", "clipboard"),
            ("press officer", "suit and tie", "microphone"),
        ):
            actual = dress(home, role, look, prop, press_pass=True)
            expected = dress(legacy, role, look, prop, press_pass=True)
            for framing in ("face", "varied"):
                assert portrait_prompt(
                    model, gender, wear=actual, framing=framing, **kwargs
                ) == portrait_prompt(
                    IMAGE_MODELS[model], gender, wear=expected, framing=framing, **kwargs
                )


@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("male", [False, True])
def test_legacy_outfit_projection_preserves_custom_text(model, male):
    kwargs = {
        "sheet": sample_sheet("synthetic staff", 31, 1),
        "man": sample_man_sheet("synthetic staff", 31, 1) if male else None,
        "wording": "W08",
        "age": 40,
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
    }
    gender = "man" if male else "woman"
    home = game_home_kit(GameShirt(40, (WHITE, RED, NAVY)))
    custom = "long-sleeved green jacket, white collared shirt"
    for outfit in (
        replace(dress(home, "staff", "track jacket"), custom=custom),
        Outfit("manager", "custom", "none", custom, False, home=home, custom=custom),
    ):
        prompt = portrait_prompt(model, gender, wear=outfit, **kwargs)
        assert custom in prompt.positive
        assert prompt == portrait_prompt(
            model, gender, wear=replace(outfit, home=Kit(("green",))), **kwargs
        )


@pytest.mark.parametrize("palette", [None, "free"])
@pytest.mark.parametrize("male", [False, True])
def test_identity_first_and_redraw_anatomy(palette, male):
    sheet = sample_sheet("narrative", 31, 1, palette_mode=palette, nation=765)
    man = sample_man_sheet("narrative", 31, 1, palette_mode=palette) if male else None
    subject = man or sheet
    realism = resolve_face_realism(
        subject.base_seed, mode="realistic", appearance_schema=subject.appearance_schema, photo=True
    )
    _, anatomy = zimage_prompt.portrait_anatomy(
        subject, sheet, age=27, realism=realism, is_player=True
    )
    prompts = [_prompt(sheet, man, face_realism="realistic", image_version=v) for v in range(1, 9)]
    for version, prompt in enumerate(prompts, 1):
        assert prompt.negative == ""
        text = prompt.positive
        assert all(cue in text for cue in anatomy.cues)
        assert (
            text.index("facial features include")
            < text.index(", fully clothed.")
            < text.index("filling the entire frame")
        )
        assert text.endswith("is the only person in the picture.")
        assert select_editorial_lighting(subject.base_seed, version, role="player")[1] in text
        assert not any(
            term in text
            for term in ("football", "soccer player", "softbox", "broadcast", "catchlights")
        )
    assert len(set(prompts)) > 1


@pytest.mark.parametrize("male", [False, True])
def test_resolved_appearance_can_be_reused_without_reselecting(monkeypatch, male):
    sheet = sample_sheet("narrative", 31, 1, palette_mode="faithful", nation=135)
    man = sample_man_sheet("narrative", 31, 1, palette_mode="faithful") if male else None
    expected = _prompt(sheet, man, face_realism="realistic")
    resolve = Mock(wraps=zimage_prompt.portrait_anatomy)
    monkeypatch.setattr(zimage_prompt, "portrait_anatomy", resolve)
    appearance = zimage_prompt.resolve_portrait_appearance(
        man or sheet, sheet, age=27, face_realism="realistic", is_player=True
    )
    assert _prompt(sheet, man, face_realism="realistic", resolved_appearance=appearance) == expected
    resolve.assert_called_once()
    with pytest.raises(TypeError):
        appearance.anatomy.axes["brows"] = "invented"


def test_body_thresholds_and_bans_reach_narrative():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="faithful")
    man = sample_man_sheet("narrative", 31, 1, palette_mode="faithful")
    body = BodyThresholds(tall_from_cm=180, muscular_strength_from=10)
    facts = {"height_cm": 181, "strength": 11, "body": body}
    text = _prompt(sheet, man, **facts).positive
    assert "tall, broad-shouldered, powerfully built" in text
    banned = MyClubSettings(frozenset({"tall", "muscular", "glasses"}))
    assert "powerfully built" not in _prompt(sheet, man, my_club=banned, **facts).positive
    youth = _prompt(sheet, man, age=17, face_realism="realistic", **facts).positive
    assert not any(word in youth for word in ("rugged", "full beard", "jawline", "stocky", "gaunt"))


@pytest.mark.parametrize(
    "prop", ["wristwatch", "portfolio", "smartphone", "notebook", "microphone"]
)
def test_active_prop_follows_wardrobe(prop):
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free")
    agent = prop in {"wristwatch", "portfolio", "smartphone"}
    wear = dress(
        None if agent else Kit(("red",)),
        "agent" if agent else "journalist",
        "pinstripe suit" if agent else "press trench coat",
        prop,
    )
    shot = ResolvedShot(
        "upper", role="media", gesture="crossed" if prop == "wristwatch" else "none", prop=prop
    )
    text = _prompt(sheet, wear=wear, shot=shot).positive
    assert text.index("fully clothed") < text.index(prop) < text.index("85mm")
    if prop == "wristwatch":
        assert "forearms are folded" not in text


def test_all_catalog_cuts_and_accent_swatches_are_well_formed():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free")
    appearance = sheet.appearance
    assert len(BASE_CUTS) == 51
    for cut in BASE_CUTS:
        text = zimage_prompt._cohesive_hair_sentence(
            replace(appearance, base_cut=cut), pronoun="She", poss="Her", male=False, banned=()
        )
        assert text.endswith(".") and "hair is styled as hair" not in text
    for swatch in _SWATCH_BY_ID.values():
        if swatch.accent:
            text = zimage_prompt._cohesive_hair_sentence(
                replace(appearance, base_cut="long", swatch_id=swatch.swatch_id),
                pronoun="She",
                poss="Her",
                male=False,
                banned=(),
            )
            assert expanded_hair_shade(swatch.accent, photo=True, free=True) in text


def test_unknown_age_automatic_studio_and_verbatim_custom():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free", nation=765)
    style = StyleSettings("zimage_turbo", framing="varied")
    auto = zimage_prompt.assemble_manager(
        style, "woman", "", "a navy coat", automatic_subject=sheet, nation=765
    )
    assert "facial features include" in auto.positive and "None" not in auto.positive
    appearance = "  자연스러운 검은 머리. " * 100
    outfit = "  짙은 남색의 재킷.  "
    first = zimage_prompt.assemble_manager(style, "woman", appearance, outfit)
    last = zimage_prompt.assemble_manager(style, "woman", appearance, outfit, image_version=8)
    assert appearance in first.positive and outfit in first.positive
    assert first.negative == last.negative == ""
    assert (
        first.positive.split("filling the entire frame")[1]
        == last.positive.split("filling the entire frame")[1]
    )


def test_compound_iris_colours_and_intensity_are_grammatical():
    appearance = sample_sheet("narrative", 31, 1, palette_mode="free").appearance
    appearance = replace(
        appearance,
        eye_primary="purple",
        eye_secondary=None,
        eye_shape="round",
        eye_intensity="moderate",
        iris_effect="plain",
    )
    words = zimage_prompt._cohesive_eye_phrase(appearance, base_seed=1, my_club=None, male=False)
    assert "naturally rounded grey eyes" in words
    assert "a violet undertone" in words
    assert "moderate pigmentation" in words
    hetero = replace(appearance, eye_secondary="pink", iris_effect="heterochromia")
    words = zimage_prompt._cohesive_eye_phrase(hetero, base_seed=1, my_club=None, male=False)
    assert "left iris grey with a violet undertone" in words
    assert "right iris hazel with a copper undertone" in words


@pytest.mark.parametrize("look,nation", [("east asian", 135), ("southeast asian", 140)])
@pytest.mark.parametrize("tier", ["standard", "ordinary", "distinctive", "characterful"])
@pytest.mark.parametrize(
    "male,age,beard",
    [
        (True, 28, "none"),
        (True, 28, "full beard"),
        (True, 18, "none"),
        (False, 28, "none"),
        (False, 18, "none"),
    ],
)
def test_regional_prompts_across_tiers(look, nation, tier, male, age, beard):
    sheet = sample_sheet("regional", 31, 1, palette_mode="faithful", nation=nation, fm_skin_tone=5)
    man = (
        replace(
            sample_man_sheet("regional", 31, 1, palette_mode="faithful"),
            look=look,
            facial_hair=beard,
        )
        if male
        else None
    )
    count = 0
    for seed in range(100000):
        realism = resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True)
        if realism.tier != tier:
            continue
        if (
            not male
            and derive_female_look(
                seed, nation, skin_step=sheet.skin_step, palette_mode=effective_palette_mode(sheet)
            )
            != look
        ):
            continue
        woman = replace(sheet, base_seed=seed)
        man_for_seed = replace(man, base_seed=seed) if man else None
        subject = man_for_seed or woman
        _, anatomy = zimage_prompt.portrait_anatomy(
            subject,
            woman,
            age=age,
            realism=realism,
            is_player=True,
            nation=nation,
        )
        for version in (1, 2):
            prompt = _prompt(
                woman,
                man_for_seed,
                age=age,
                nation=nation,
                face_realism="realistic",
                image_version=version,
            )
            text = prompt.positive
            assert LOOKS[look].words in text
            assert all(cue in text for cue in anatomy.cues)
            assert not any(
                term in text
                for term in (
                    "hooked",
                    "aquiline",
                    "high-bridged",
                    "prominent brow ridge",
                    "deep-set eyes",
                    "weak receding chin",
                    "blotchy skin",
                    "acne scars",
                    "overweight",
                )
            )
            assert "fully clothed" in text and prompt.negative == ""
            if age < 19 or beard == "full beard":
                assert "jaw" not in anatomy.axes
            if age < 19:
                assert not any(term in text for term in ("full beard", "gaunt", "hollow-cheeked"))
        count += 1
        if count == 1000:
            break
    assert count == 1000


def _nonregional_prompt_digest(monkeypatch):
    digest = sha256()
    sheet = sample_sheet("freeze regional", 31, 1, palette_mode="faithful")
    # Freeze the input eye colour independently of future sheet sampling changes.
    sheet = replace(
        sheet, eye_colour="green", appearance=replace(sheet.appearance, eye_primary="green")
    )
    man = sample_man_sheet("freeze regional", 31, 1, palette_mode="faithful")
    for look in sorted(LOOKS.keys() - {"east asian", "southeast asian"}):
        # Isolate every regional key, including looks with small nation-specific priors.
        monkeypatch.setattr(zimage_prompt, "derive_female_look", lambda *a, look=look, **kw: look)
        for seed, male, age in product(range(100), (True, False), (17, 28, 45)):
            woman = replace(sheet, base_seed=seed)
            man_for_seed = replace(man, base_seed=seed, look=look) if male else None
            prompt = _prompt(woman, man_for_seed, age=age, face_realism="realistic")
            digest.update(repr(prompt).encode())
    return digest.hexdigest()


def test_nonregional_prompt_freeze(monkeypatch):
    # FEAT-044 baseline for the complete narrative, including punctuation and wardrobe.
    assert (
        _nonregional_prompt_digest(monkeypatch)
        == "87284af019fef695a0badf63473305502bcc1d79fb9ec834256c7fcd19d72da8"
    )


@pytest.mark.parametrize("look,nation", [("east asian", 135), ("southeast asian", 140)])
def test_automatic_female_studio_uses_companion_nation_and_skin(look, nation):
    sheet = sample_sheet(
        "regional studio", 31, 1, palette_mode="faithful", nation=nation, fm_skin_tone=5
    )
    seed = next(
        seed
        for seed in range(1000)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).tier
        == "characterful"
        and derive_female_look(seed, nation, skin_step=sheet.skin_step) == look
    )
    sheet = replace(sheet, base_seed=seed)
    realism = resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True)
    style = StyleSettings("zimage_turbo", face_realism="realistic")
    kwargs = {"automatic_subject": sheet, "age": 28}
    for version in (1, 8):
        automatic = zimage_prompt.assemble_manager(
            style, "woman", "", "a navy coat", image_version=version, **kwargs
        )
        explicit = zimage_prompt.assemble_manager(
            style, "woman", "", "a navy coat", image_version=version, nation=nation, **kwargs
        )
        anatomy = zimage_prompt.studio_anatomy(sheet, 28, realism)
        assert automatic == explicit
        assert LOOKS[look].words in automatic.positive
        assert all(cue in automatic.positive for cue in anatomy.cues)
        assert not any(
            term in automatic.positive
            for term in (
                "hooked",
                "aquiline",
                "high-bridged",
                "prominent brow ridge",
                "deep-set eyes",
            )
        )
        assert anatomy == zimage_prompt.studio_anatomy(sheet, 28, realism, nation=nation)


def test_pack_shirt_prompt_projects_details_and_directionality():
    from kitshot.core.kit_values import PackShirt
    from kitshot.core.zimage_kit import directional_kit

    kit = Kit(
        ("red", "blue"),
        "sash",
        pack_shirt=PackShirt(
            (180, 20, 35),
            "sash",
            ((20, 55, 155),),
            collar_rgb=(250, 250, 250),
            collar_shape="v",
            sleeve_rgb=(20, 55, 155),
            accent_rgb=(250, 250, 250),
            directional=True,
            shoulder_stripes=True,
        ),
    )
    sheet = sample_sheet("narrative", 31, 1, palette_mode="faithful", nation=135)
    prompt = _prompt(sheet, wear=kit)
    assert prompt.negative == ""
    assert directional_kit(kit)
    for detail in (
        "fully clothed",
        "royal blue diagonal sash",
        "V-neck",
        "contrasting royal blue sleeves",
        "crimson athletic match jersey",
        "bright white shoulder stripes",
    ):
        assert detail in prompt.positive


def test_unknown_pack_two_tone_uses_neutral_wording():
    from kitshot.core.kit_values import GameShirt, PackShirt
    from kitshot.core.zimage_kit import directional_kit, shirt_sentence

    kit = Kit(
        ("red", "blue"),
        "two-tone",
        game_shirt=GameShirt(19, ((180, 20, 35), (20, 55, 155), (250, 250, 250))),
        pack_shirt=PackShirt((180, 20, 35), "two-tone", ((20, 55, 155),)),
    )
    assert not directional_kit(kit)
    assert "solid crimson and royal blue two-tone panels" in shirt_sentence(kit)
    assert "split" not in shirt_sentence(kit)
    assert directional_kit(replace(kit, pack_shirt=replace(kit.pack_shirt, directional=True)))
