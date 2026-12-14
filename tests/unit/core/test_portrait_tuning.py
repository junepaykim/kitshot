"""FEAT-016: hair, camera, marks, journalist props and Z-Image-Turbo poses after 0.5.0 review."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest

from kitshot.core import man_traits
from kitshot.core.hair_catalog import BASE_CUTS, CUT_WEIGHT, FULL_SILHOUETTE_CUTS, HAIR_TEXTURES
from kitshot.core.kit_values import BAG_PROPS, CROPS, HELD_PROPS, Kit, prop_visible
from kitshot.core.man_prompt import PROP_SENTENCES, anime_prompt, photo_prompt
from kitshot.core.man_traits import ManSheet, sample_hair_structure, sample_man_sheet
from kitshot.core.prompt import (
    HEADSHOT_QUALITY_NEGATIVE,
    QUALITY_NEGATIVE,
    build_prompt,
    drawn_appearance,
    drawn_mark,
    hair_structure_words,
)
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    MIRROR_PERCENT,
    ResolvedShot,
    gesture_weights,
    mirrored_picture,
    resolve_shot,
)
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import CharacterSheet, sample_sheet
from kitshot.core.wardrobe import PROPS, ROLES, dress, outfit_for

HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
PHOTO_MODELS = [name for name, model in IMAGE_MODELS.items() if model.photo]
N = 4000


def _woman(uid: int, mode: str = "free") -> CharacterSheet:
    return sample_sheet("feat16", uid, 1, palette_mode=mode)


# --- hair -------------------------------------------------------------------------------------


def _share(cut: str, *, male: bool, mode: str = "free") -> float:
    names = [sample_hair_structure(s, mode, male=male).base_cut for s in range(N)]
    return names.count(cut) / N


def test_buzz_is_rarer_for_men_and_locs_for_everyone(monkeypatch) -> None:
    now = {"men buzz": _share("buzz", male=True), "locs": _share("locs", male=False)}
    # The weights before FEAT-016: every cut at the usual weight.
    for name in ("buzz", "locs"):
        cut = BASE_CUTS[name]
        monkeypatch.setitem(
            BASE_CUTS, name, replace(cut, woman_weight=CUT_WEIGHT, man_weight=CUT_WEIGHT)
        )
    man_traits._cut_families.cache_clear()
    try:
        before = {"men buzz": _share("buzz", male=True), "locs": _share("locs", male=False)}
    finally:
        monkeypatch.undo()
        man_traits._cut_families.cache_clear()
    assert 0 < now["men buzz"] < 0.75 * before["men buzz"]
    assert 0 < now["locs"] < 0.75 * before["locs"]
    # A woman's buzz keeps its share; only an illustration draws it as another cut.
    assert BASE_CUTS["buzz"].woman_weight == CUT_WEIGHT


def test_coily_is_retired_without_leaving_a_cut_without_textures() -> None:
    assert "coily" not in HAIR_TEXTURES
    for name, cut in BASE_CUTS.items():
        assert cut.textures and all(t in HAIR_TEXTURES or t == "none" for t in cut.textures), name
    for look in man_traits.LOOKS.values():
        for seed in range(40):
            hair = sample_hair_structure(seed, "faithful", male=True, look=look)
            assert hair.texture in BASE_CUTS[hair.base_cut].textures
    for seed in range(N // 4):
        assert sample_hair_structure(seed, "free").texture != "coily"


def test_a_stored_coily_sheet_still_loads_and_draws_curly_hair() -> None:
    sheet = sample_man_sheet("feat16", 7, 1, palette_mode="faithful", nation=5)
    stored = json.loads(sheet.to_json())
    stored.update(base_cut="afro", texture="coily", fringe="none", hair_detail="none")
    loaded = ManSheet.from_json(json.dumps(stored), sheet.base_seed)
    assert loaded.appearance is not None and loaded.appearance.texture == "coily"
    words = hair_structure_words(loaded.appearance, tags=True, photo=True)
    assert words[1] == "curly hair"
    prose = photo_prompt(loaded, 25, HOME, shot=ResolvedShot("upper")).positive
    assert BASE_CUTS["afro"].words.photo in prose and "well-defined curls" in prose
    assert "tightly curled natural coils" not in prose


@pytest.mark.parametrize("cut", sorted(FULL_SILHOUETTE_CUTS))
def test_a_full_silhouette_cut_says_nothing_about_the_forehead(cut: str) -> None:
    identity = replace(_woman(3).appearance, base_cut=cut, texture="curly")
    for fringe in ("none", "forehead"):
        bare = replace(identity, fringe=fringe)
        for tags in (True, False):
            for photo in (True, False):
                words = hair_structure_words(bare, tags=tags, photo=photo)
                assert words[2] == "" and "forehead" not in ", ".join(words)
    # Other cuts keep the bare-hairline words.
    crew = replace(identity, base_cut="crew", fringe="forehead")
    assert hair_structure_words(crew, tags=True, photo=False)[2] == "forehead"


def test_illustrations_draw_no_afro_and_no_buzz_cut_on_a_woman() -> None:
    sheets = [_woman(uid) for uid in range(600)]
    for sheet in sheets:
        a = sheet.appearance
        for cut in ("buzz", "afro"):
            identity = replace(a, base_cut=cut, texture="curly", fringe="none", hair_detail="none")
            drawn = drawn_appearance(identity, photo=False, male=False)
            assert drawn.base_cut == "very short"
            assert drawn.texture in BASE_CUTS["very short"].textures
            assert drawn.fringe in BASE_CUTS["very short"].shape.fringes
            tags = build_prompt(replace(sheet, appearance=identity), "W07", HOME, "").positive
            assert "buzz cut" not in tags and "afro" not in tags
            # A photograph keeps the assigned cut.
            assert drawn_appearance(identity, photo=True, male=False) == identity
    man = sample_man_sheet("feat16", 11, 1, palette_mode="faithful", nation=5)
    afro = replace(man.appearance, base_cut="afro", texture="curly", fringe="none")
    buzz = replace(man.appearance, base_cut="buzz", texture="curly", fringe="none")
    assert drawn_appearance(afro, photo=False, male=True).base_cut == "very short"
    assert drawn_appearance(buzz, photo=False, male=True) == buzz  # men keep the buzz cut
    tags = anime_prompt(replace(man, appearance=afro), 25, HOME, ResolvedShot("upper")).positive
    assert "afro" not in tags


# --- marks ------------------------------------------------------------------------------------


def test_illustrated_women_keep_a_third_of_their_freckles() -> None:
    freckled = [replace(_woman(uid), mark="freckles") for uid in range(3000)]
    kept = sum(drawn_mark(s, photo=False) == "freckles" for s in freckled) / len(freckled)
    assert 0.29 < kept < 0.38
    assert all(drawn_mark(s, photo=True) == "freckles" for s in freckled)
    assert all(drawn_mark(s, photo=False, banned={"freckles"}) == "none" for s in freckled)
    for sheet in freckled[:60]:
        tags = build_prompt(sheet, "W07", HOME, "").positive
        assert ("freckles" in tags) == (drawn_mark(sheet, photo=False) == "freckles")


# --- camera, gaze and the ball ----------------------------------------------------------------


@pytest.mark.parametrize("model", sorted(IMAGE_MODELS))
def test_every_shot_looks_at_the_viewer(model: str) -> None:
    for seed in range(N // 4):
        assert resolve_shot(seed, 1, framing="varied", model=model, mode="free").gaze == "viewer"


@pytest.mark.parametrize("role", ["player", "media", "studio"])
def test_illustrations_keep_the_lens_at_eye_level_and_the_body_upright(role: str) -> None:
    shots = [
        resolve_shot(seed, 2, framing="varied", model="animagine", role=role, mode="free")
        for seed in range(N)
    ]
    assert {s.elevation for s in shots} == {"eye"}
    assert {s.lean for s in shots} == {"none"}
    for shot in shots:
        assert "from below" not in shot.tag_words() and "from above" not in shot.tag_words()
        assert "leaning forward" not in shot.tag_words()


@pytest.mark.parametrize("model", PHOTO_MODELS)
def test_photo_models_keep_a_rare_mild_low_angle(model: str) -> None:
    shots = [resolve_shot(s, 1, framing="varied", model=model, mode="free") for s in range(N)]
    elevations = Counter(s.elevation for s in shots)
    assert 0 < elevations["below"] / N < 0.035
    low = next(s for s in shots if s.elevation == "below")
    assert "slightly below" not in low.sentence_words("she")
    assert "a touch below eye level" in low.sentence_words("she")
    assert any(s.lean == "forward" for s in shots)


@pytest.mark.parametrize("model", sorted(IMAGE_MODELS))
def test_a_ball_is_held_only_in_a_steady_composition(model: str) -> None:
    balls = 0
    for seed in range(N):
        shot = resolve_shot(seed, 1, framing="varied", model=model, role="player", mode="free")
        if shot.gesture == "ball":
            balls += 1
            assert shot.orientation in ("front", "slight_left", "slight_right")
            assert shot.elevation == "eye" and shot.lean == "none"
    assert balls
    assert "ball" not in gesture_weights("upper", mode="free", role="player", steady=False)


# --- Z-Image-Turbo ----------------------------------------------------------------------------


def test_z_image_turbo_prunes_awkward_hands_and_favours_plain_profiles() -> None:
    def gestures(model: str | None) -> Counter[str]:
        return Counter(
            resolve_shot(s, 3, framing="varied", model=model, role="player", **caps(s)).gesture
            for s in range(N)
        )

    def caps(seed: int) -> dict[str, bool]:
        return {"has_collar": seed % 2 == 0, "hair_tuckable": seed % 3 == 0}

    turbo, realvis = gestures("zimage_turbo"), gestures("realvis")
    assert not {"cheek", "chin", "behind_head"} & set(turbo)
    assert {"cheek", "chin"} <= set(realvis)
    assert turbo["chest"] < 0.25 * realvis["chest"]
    assert turbo["ball"] < realvis["ball"]
    assert turbo["none"] > 1.5 * realvis["none"]
    weights = gesture_weights("upper", mode="free", role="player", model="zimage_turbo")
    assert weights["none"].weight == 16 and "behind_head" not in weights


def test_z_image_turbo_turns_slightly_left_or_right() -> None:
    shots = [resolve_shot(s, 1, framing="varied", model="zimage_turbo") for s in range(N)]
    orientations = Counter(s.orientation for s in shots)
    assert orientations["slight_left"] > 0.1 * N and orientations["slight_right"] > 0.1 * N
    left = next(s for s in shots if s.orientation == "slight_left")
    assert "facing slightly left" in left.sentence_words("he")
    assert "facing slightly left" in left.tag_words()
    other = {resolve_shot(s, 1, framing="varied", model="realvis").orientation for s in range(N)}
    assert other == {"front", "three_quarter", "look_back"}


@pytest.mark.parametrize("gender", ["woman", "man"])
@pytest.mark.parametrize("role", ["player", "goalkeeper", "manager", "journalist"])
def test_no_sentence_prompt_says_football(gender: str, role: str) -> None:
    sheet = sample_sheet("feat16", 21, 1, palette_mode="faithful")
    man = sample_man_sheet("feat16", 21, 1, palette_mode="faithful")
    if role in ("manager", "journalist"):
        wear = outfit_for(HOME, role, 40, sheet.base_seed, 1)
    else:
        wear = replace(HOME, goalkeeper=role == "goalkeeper")
    for version in range(1, 9):
        for model in PHOTO_MODELS:
            prompt = portrait_prompt(
                model, gender, sheet=sheet, man=man, wording="W07", age=27, wear=wear,
                pose="", backdrop=DEFAULT_BACKDROP, framing="varied", image_version=version,
            )  # fmt: skip
            assert prompt is not None
            assert "football" not in prompt.positive.lower()
            # Players and keepers are athletes in match kits, holding at most
            # a soccer ball; a journalist is a sports journalist.
            text = prompt.positive.replace("soccer ball", "ball")
            assert ("soccer" in text) == (role == "manager")


def test_the_ball_sentence_says_soccer_ball() -> None:
    shot = ResolvedShot("upper", gesture="ball")
    assert "A soccer ball is cradled against the torso." in shot.sentence_words("he")


def test_about_thirty_percent_of_z_image_turbo_pictures_are_mirrored() -> None:
    flips = [mirrored_picture(seed, 1, model="zimage_turbo") for seed in range(N)]
    assert abs(sum(flips) / N - MIRROR_PERCENT / 100) < 0.025
    assert flips == [mirrored_picture(seed, 1, model="zimage_turbo") for seed in range(N)]
    assert {mirrored_picture(7, v, model="zimage_turbo") for v in range(1, 40)} == {True, False}
    for model in ("realvis", "animagine", None):
        assert not any(mirrored_picture(seed, 1, model=model) for seed in range(N // 4))
    assert not any(
        mirrored_picture(seed, 1, model="zimage_turbo", directional=True) for seed in range(400)
    )


# --- anime negative ---------------------------------------------------------------------------


def test_animagine_negatives_no_longer_reject_a_crop() -> None:
    assert "cropped" not in QUALITY_NEGATIVE and "cropped" not in HEADSHOT_QUALITY_NEGATIVE
    framing_tags = {"close-up", "head out of frame", "full body", "wide shot"}
    assert framing_tags <= set(HEADSHOT_QUALITY_NEGATIVE.split(", "))
    assert "extreme close-up" not in HEADSHOT_QUALITY_NEGATIVE
    sheet = _woman(5)
    for framing in ("face", "varied"):
        negative = build_prompt(sheet, "W07", HOME, "", framing=framing).negative
        assert "cropped" not in negative and "extreme close-up" not in negative
        tags = set(negative.split(", "))
        assert (tags & framing_tags) == (framing_tags if framing == "face" else set())


# --- journalist props -------------------------------------------------------------------------


def _props(crop: str | None) -> Counter[str]:
    return Counter(outfit_for(HOME, "journalist", 40, s, 1, crop=crop).prop for s in range(N))


def test_journalists_carry_press_props_and_bags_only_as_an_accent() -> None:
    """FEAT-020: notebook and microphone lead the props in hand, a press pass is worn in
    about 40% of pictures besides them, and the three bags stay at or under 5%."""
    role = ROLES["journalist"]
    weights = role.props
    total = sum(weights.values())
    assert role.press_pass == 40 and "lanyard" not in weights
    assert all(weights[bag] > 0 for bag in BAG_PROPS)
    assert sum(weights[bag] for bag in BAG_PROPS) / total <= 0.05
    others = {p for p in weights if p not in {"notebook", "microphone", "none"}}
    assert min(weights["notebook"], weights["microphone"]) > max(weights[p] for p in others)
    anywhere = _props(None)
    assert {"earpiece", "smartphone", *BAG_PROPS} <= set(anywhere)
    assert anywhere["notebook"] > anywhere["microphone"] > anywhere["smartphone"]
    # A varied media shot is always the upper body, which frames every journalist prop.
    assert _props("upper") == anywhere


def test_new_props_follow_the_crop_and_have_words() -> None:
    for prop in ("earpiece", "smartphone", *BAG_PROPS):
        assert PROPS[prop].words and PROPS[prop].tags and PROP_SENTENCES[prop]
    assert "smartphone" in HELD_PROPS and not BAG_PROPS & HELD_PROPS
    assert [c for c in CROPS if prop_visible("earpiece", c)] == list(CROPS)
    assert [c for c in CROPS if prop_visible("smartphone", c)] == ["bust", "upper", "waist"]
    for bag in BAG_PROPS:
        assert [c for c in CROPS if prop_visible(bag, c)] == ["upper", "waist"]
    sheet = _woman(9)
    phone = dress(HOME, "journalist", "press cardigan", "smartphone")
    shot = ResolvedShot("bust", prop="smartphone", role="media")
    assert "holding phone" in build_prompt(sheet, "W07", phone, shot).positive
    assert "She holds a smartphone in one hand at chest height." in shot.sentence_words("she")
    satchel = dress(HOME, "journalist", "press cardigan", "satchel")
    assert "satchel" in satchel.words(crop="upper") and "satchel" not in satchel.words(crop="bust")
    man = sample_man_sheet("feat16", 9, 1, palette_mode="faithful")
    prose = photo_prompt(man, 40, satchel, shot=ResolvedShot("waist", role="media")).positive
    assert "a leather satchel on a shoulder strap" in prose
