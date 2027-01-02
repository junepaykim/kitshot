"""Synthetic Classic Gunzo prompt contracts, including compatibility with studio draws."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from kitshot.core import style, zimage_match
from kitshot.core.kit_values import GameShirt, game_home_kit, game_kits
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.shoot import DEFAULT_BACKDROP, KitLook, ResolvedShot
from kitshot.core.traits import sample_sheet
from kitshot.core.wardrobe import dress
from kitshot.core.zimage_anatomy import derive_female_look

SOURCE = GameShirt(6, ((255, 255, 255), (200, 16, 46), (15, 30, 75)))
HOME = game_home_kit(SOURCE)
KEEPER = game_kits(SOURCE, SOURCE).goalkeeper
LOOKS = (
    ("short sleeves", "short-sleeved"),
    ("long sleeves", "long-sleeved"),
    ("layered sleeves", "compression layer"),
    ("collared shirt", "turned-down knit polo collar"),
    ("track jacket", "long-sleeved"),
    ("open jacket", "long-sleeved"),
    ("high collar", "long-sleeved"),
)
FORBIDDEN = ("football", "soccer player", "softbox", "broadcast", "catchlights")
EXPECTED_MOMENTS = {
    "sprinting across the pitch",
    "chasing the play",
    "turning to follow the play",
    "watching play intently",
    "shouting instructions during play",
    "catching breath during a pause in play",
    "smiling naturally during the match",
    "glancing sideways at the approaching play",
    "turning the head slightly left with shoulders almost square",
    "leaning slightly forward with shoulders angled and eyes fixed ahead",
    "lifting the chin slightly to follow an aerial ball",
    "reacting to a near miss with a brief look of surprise",
    "looking toward the touchline with a focused expression",
}
EXPECTED_SCENES = {
    "night stadium floodlights with softly blurred distant stands",
    "natural daylight with a distant crowd blurred into indistinct colours",
    "warm evening light with softly blurred stadium seating",
    "natural outdoor light with a softly blurred green pitch backdrop",
    "sunlit pitch light on the face with softly blurred shaded stands",
    "cool dusk light with softly blurred stadium floodlights",
    "soft stadium light with hazy blurred night lights",
    "diffused daylight with softly blurred bands of crowd colour",
    "overcast pitch light with softly blurred stadium terraces",
}


def _prompt(gender="man", model="zimage_turbo", **kwargs):
    defaults = {
        "sheet": sample_sheet("match", 31, 1, palette_mode="faithful", nation=135, fm_skin_tone=5),
        "man": replace(
            sample_man_sheet("match", 31, 1, palette_mode="faithful"), look="east asian"
        ),
        "wording": "W07",
        "age": 28,
        "wear": HOME,
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
        "nation": 135,
        "face_realism": "realistic",
        "prompt_mode": "gunzo",
    }
    prompt = style.portrait_prompt(model, gender, **(defaults | kwargs))
    assert prompt is not None
    return prompt


def _safe(prompt):
    assert prompt.negative == ""
    assert "fully clothed" in prompt.positive
    assert prompt.positive.endswith("is the only person in the picture.")
    assert not any(phrase in prompt.positive.lower() for phrase in FORBIDDEN)


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("kit", [HOME, KEEPER])
@pytest.mark.parametrize("look,garment", LOOKS)
def test_match_kit_and_camera(gender, kit, look, garment):
    wear = KitLook(kit, look)
    prompt = _prompt(gender, wear=wear, shot=ResolvedShot("waist", gesture="thumb"))
    _safe(prompt)
    text = prompt.positive
    assert "candid match-action photograph" in text
    assert "centered head and upper shoulders" in text
    assert "arms and hands below the face" in text
    assert "200–300mm telephoto lens" in text and "shallow depth of field" in text
    assert "blurred" in text and "85mm" not in text
    assert garment in text
    assert "crimson upper right and lower left and bright white upper left and lower right" in text
    assert "geometric shield emblem" in text
    assert "match jersey" in text
    assert ("goalkeeper gloves" in text) == kit.goalkeeper
    assert not any(word in text for word in ("jacket", "coat", "thumb", "waist up"))
    assert _prompt(gender, wear=wear, shot=ResolvedShot("face")) == prompt
    assert wear.look == look


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("kit", [HOME, KEEPER])
def test_seeded_moments_and_lighting_vary_by_version_and_seed(gender, kit):
    man = sample_man_sheet("match", 31, 1)
    sheet = sample_sheet("match", 31, 1)
    subject = man if gender == "man" else sheet
    pairs = set()
    for version in range(1, 129):
        kwargs = {"man": man, "sheet": sheet, "image_version": version, "wear": kit}
        prompt = _prompt(gender, **kwargs)
        assert prompt == _prompt(gender, **kwargs)
        _safe(prompt)
        moment = zimage_match.select_match_moment(subject.base_seed, version)
        scene = zimage_match.select_stadium_lighting(subject.base_seed, version)
        assert {choice for choice in EXPECTED_MOMENTS if choice in prompt.positive} == {moment}
        assert {choice for choice in EXPECTED_SCENES if choice in prompt.positive} == {scene}
        assert "face clearly visible" in prompt.positive
        assert "arms and hands below the face" in prompt.positive
        assert ("goalkeeper gloves" in prompt.positive) == kit.goalkeeper
        pairs.add((moment, scene))
    assert {moment for moment, _ in pairs} == EXPECTED_MOMENTS
    assert {scene for _, scene in pairs} == EXPECTED_SCENES
    assert all(
        len({scene for pose, scene in pairs if pose == moment}) > 1 for moment in EXPECTED_MOMENTS
    )
    assert all(
        len({moment for moment, backdrop in pairs if backdrop == scene}) > 1
        for scene in EXPECTED_SCENES
    )
    assert {zimage_match.select_match_moment(seed, 1) for seed in range(64)} == EXPECTED_MOMENTS
    assert {zimage_match.select_stadium_lighting(seed, 1) for seed in range(64)} == EXPECTED_SCENES


@pytest.mark.parametrize("age,beard", [(17, "full beard"), (28, "full beard"), (28, "stubble")])
def test_identity_anatomy_and_facial_hair_match_studio(age, beard):
    man = replace(
        sample_man_sheet("match", 31, 1, palette_mode="faithful"),
        look="east asian",
        facial_hair=beard,
    )
    match = _prompt(man=man, age=age)
    studio = _prompt(man=man, age=age, prompt_mode="studio")
    _safe(match)
    identity = studio.positive.split(". ", 1)[1].split(" He wears ", 1)[0]
    assert identity in match.positive
    assert "East Asian" in match.positive
    assert not any(word in match.positive for word in ("aquiline", "hooked", "deep-set eyes"))
    if age < 19:
        assert not any(word in identity for word in ("full beard", "jawline", "rugged", "gaunt"))
    elif beard == "full beard":
        assert "full beard" in identity and "jawline" not in identity
    else:
        assert "stubble" in identity


@pytest.mark.parametrize("age", [17, 28])
def test_female_regional_identity_matches_studio(age):
    sheet = sample_sheet("match", 31, 1, palette_mode="faithful", nation=135, fm_skin_tone=5)
    seed = next(
        seed
        for seed in range(1000)
        if derive_female_look(seed, 135, skin_step=sheet.skin_step) == "east asian"
    )
    sheet = replace(sheet, base_seed=seed)
    match = _prompt("woman", sheet=sheet, age=age)
    studio = _prompt("woman", sheet=sheet, age=age, prompt_mode="studio")
    _safe(match)
    assert "East Asian" in match.positive
    identity = studio.positive.split(". ", 1)[1].split(" She wears ", 1)[0]
    assert identity in match.positive
    assert not any(term in identity for term in ("hooked", "aquiline", "deep-set eyes"))
    if age < 19:
        assert "jawline" not in identity


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize(
    "wear,wardrobe",
    [
        (dress(HOME, "coach", "track jacket"), "track jacket"),
        (dress(HOME, "journalist", "press trench coat", "notebook"), "trench coat"),
        (dress(None, "agent", "pinstripe suit", "portfolio"), "pinstripe wool suit"),
    ],
)
def test_white_studio_keeps_role_wardrobe_and_identity(gender, wear, wardrobe):
    shot = ResolvedShot("upper", role="media", prop=wear.prop)
    prompt = _prompt(gender, wear=wear, shot=shot)
    studio = _prompt(gender, wear=wear, shot=shot, prompt_mode="studio")
    _safe(prompt)
    text = prompt.positive
    assert wardrobe in text
    assert "clean, seamless pure-white studio backdrop" in text
    assert "85mm" in text and "match-action" not in text and "stadium" not in text
    assert (
        text.split(zimage_match.WHITE_STUDIO_BACKDROP)[0]
        == studio.positive.split("A seamless", 1)[0]
    )


@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("wear", [HOME, KEEPER, dress(HOME, "coach", "track jacket")])
def test_non_zimage_models_ignore_gunzo_prompt_mode(model, gender, wear):
    assert _prompt(gender, model, wear=wear) == _prompt(
        gender, model, wear=wear, prompt_mode="studio"
    )


def test_zimage_model_spec_routes_gunzo():
    assert _prompt(model=IMAGE_MODELS["zimage_turbo"]) == _prompt()
    assert _prompt(prompt_mode="studio") != _prompt()
    with pytest.raises(ValueError, match="unknown Z-Image prompt mode"):
        _prompt(prompt_mode="invalid")


def test_cached_qwen_token_budget():
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    config = hub.try_to_load_from_cache(
        IMAGE_MODELS["zimage_turbo"].repo, "tokenizer/tokenizer_config.json"
    )
    if not isinstance(config, str):
        pytest.skip("Z-Image-Turbo Qwen3 tokenizer unavailable in local cache")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(Path(config).parent), local_files_only=True
    )
    wears = [KitLook(kit, look) for kit, (look, _) in product((HOME, KEEPER), LOOKS)]
    wears.extend(
        (
            dress(HOME, "journalist", "press trench coat", "notebook"),
            dress(None, "agent", "pinstripe suit", "portfolio"),
        )
    )
    for seed, gender, age, wear in product(range(8), ("man", "woman"), (17, 28, 55), wears):
        sheet = sample_sheet("token-budget", seed, 1, palette_mode="free", nation=135)
        man = replace(
            sample_man_sheet("token-budget", seed, 1, palette_mode="free"),
            look="east asian",
            facial_hair="full beard",
        )
        prompt = _prompt(gender, sheet=sheet, man=man, age=age, wear=wear, image_version=seed + 1)
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.positive}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        assert len(tokenizer(text, truncation=False).input_ids) < 512
