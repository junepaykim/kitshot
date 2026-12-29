"""FEAT-017: athlete wording, seed-derived face structure, the illustrated keeper's ball and
Z-Image-Turbo's V sign."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace

import pytest

from kitshot.core import shoot
from kitshot.core.face_structure import (
    ADULT_ONLY,
    ADULT_STRUCTURE_FROM_AGE,
    AXES,
    JAW_SHAPES,
    MAX_CUES,
    FaceRealism,
    face_structure,
    realism_build,
    realism_structure_sentence,
    resolve_face_realism,
    structure_cues,
    structure_sentence,
    structure_tables,
    structure_tags,
)
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import anime_prompt, jacket_sentence, shirt_sentence
from kitshot.core.man_prompt import photo_prompt as man_photo
from kitshot.core.man_traits import ManSheet, drawn, sample_man_sheet
from kitshot.core.prompt import build_prompt
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.shoot import KitLook, ResolvedShot, gesture_weights, resolve_shot
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import CharacterSheet, sample_sheet
from kitshot.core.woman_photo import photo_prompt as woman_photo

HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
KEEPER = Kit(("green",), goalkeeper=True)
PHOTO_MODELS = [name for name, model in IMAGE_MODELS.items() if model.photo]
N = 4000
CARICATURE = ("big", "hooked", "crooked", "chubby", "gaunt", "sharply arched", "thin")


def _man(uid: int, mode: str = "faithful") -> ManSheet:
    return sample_man_sheet("feat17", uid, 1, palette_mode=mode, nation=5)


def _woman(uid: int, mode: str = "faithful") -> CharacterSheet:
    return sample_sheet("feat17", uid, 1, palette_mode=mode)


# --- poses ------------------------------------------------------------------------------------


def test_an_illustrated_keeper_never_holds_a_ball() -> None:
    for crop in ("upper", "waist"):
        assert "ball" not in gesture_weights(
            crop, mode="free", role="keeper", has_gloves=True, model="animagine"
        )
        assert "ball" in gesture_weights(crop, mode="free", role="player", model="animagine")
        for model in PHOTO_MODELS:
            assert "ball" in gesture_weights(crop, mode="free", role="keeper", model=model)
    keepers = Counter(
        resolve_shot(s, 1, model="animagine", role="keeper", has_gloves=True, mode="free").gesture
        for s in range(N)
    )
    players = Counter(
        resolve_shot(s, 1, model="animagine", role="player", mode="free").gesture for s in range(N)
    )
    assert keepers["ball"] == 0 and keepers["gloves"] > 0
    assert players["ball"] > 0


@pytest.mark.parametrize("mode", ["stylized", "free"])
def test_z_image_turbo_rarely_gives_a_v_sign(mode: str, monkeypatch) -> None:
    def v_signs() -> int:
        return sum(
            resolve_shot(s, 2, model="zimage_turbo", role="player", mode=mode).gesture == "v"
            for s in range(N)
        )

    for crop in ("bust", "upper"):
        assert (
            gesture_weights(crop, mode=mode, role="player", model="zimage_turbo")["v"].weight == 1
        )
        assert gesture_weights(crop, mode=mode, role="player", model="realvis")["v"].weight == 6
    now = v_signs()
    monkeypatch.delitem(shoot._PLAIN_POSE_WEIGHTS, "v")  # the weights before FEAT-017
    before = v_signs()
    assert 0 < now < 0.3 * before


def test_faithful_v_sign_weight_is_unchanged_on_z_image_turbo() -> None:
    assert (
        gesture_weights("upper", mode="faithful", role="player", model="zimage_turbo")["v"].weight
        == 1
    )


# --- subject and kit wording ------------------------------------------------------------------


@pytest.mark.parametrize("model", PHOTO_MODELS)
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize(
    "kit, garment",
    [
        (HOME, "a short-sleeved sports shirt with red and white vertical stripes"),
        (
            Kit(("blue", "white"), "pinstripes"),
            "a blue short-sleeved sports shirt with vertical white pinstripes",
        ),
        (
            KitLook(Kit(("green", "white"), "hoops"), "short sleeves"),
            "a short-sleeved sports shirt with green and white horizontal stripes",
        ),
        (KEEPER, "a green long-sleeved goalkeeper jersey"),
    ],
)
def test_players_and_keepers_are_athletes_described_clothing_first(
    model: str, gender: str, kit: Kit | KitLook, garment: str
) -> None:
    pronoun = "He" if gender == "man" else "She"
    noun = "male athlete" if gender == "man" else "female athlete"
    for uid in range(12):
        sheet, man = _woman(uid), _man(uid)
        for version in (1, 2, 3):
            for framing in ("face", "varied"):
                prompt = portrait_prompt(
                    model, gender, sheet=sheet, man=man, wording="W07", age=26, wear=kit,
                    pose="", backdrop=shoot.DEFAULT_BACKDROP, framing=framing,
                    image_version=version,
                )  # fmt: skip
                assert prompt is not None
                text = prompt.positive
                opening = text.split(". ")[0]
                assert noun in opening
                for word in ("soccer", "goalkeeper", "football") + (
                    () if model == "zimage_turbo" else ("club",)
                ):
                    assert word not in opening
                for banned in ("soccer player", "soccer goalkeeper", "soccer shirt", "club track"):
                    assert banned not in text
                if model == "zimage_turbo":
                    from kitshot.core.zimage_kit import kit_clothes_sentence

                    garment = kit_clothes_sentence(kit).split(", featuring")[0]
                clothes = text.index(f" {pronoun} wears {garment}")
                clothed = text.index(", fully clothed.", clothes)
                if model == "zimage_turbo":
                    assert text.index("facial features include") < clothes < clothed
                    assert ("goalkeeper match jersey" in text[clothes:]) == (kit == KEEPER)
                else:
                    assert clothes < clothed < text.index("The face has")
                    assert ("goalkeeper jersey" in text[clothes:]) == (kit == KEEPER)
                if model == "zimage_turbo":
                    assert prompt.negative == ""
                else:
                    assert {"sleeveless", "tank top", "basketball jersey"} <= set(
                        prompt.negative.split(", ")
                    )


def test_a_keeper_wears_his_gloves_when_the_crop_shows_them() -> None:
    man = _man(3)
    upper = man_photo(man, 26, KEEPER, shot=ResolvedShot("upper", role="keeper"))
    assert "goalkeeper jersey and black gloves" in upper.positive
    face = man_photo(man, 26, KEEPER, shot=ResolvedShot("face", role="keeper"))
    assert "gloves" not in face.positive


def test_garments_avoid_club_and_soccer_words_but_stay_sportswear() -> None:
    assert shirt_sentence(Kit(("blue",))) == "a blue sports shirt"
    assert shirt_sentence(KEEPER, "long-sleeved") == "a green long-sleeved goalkeeper jersey"
    assert jacket_sentence(HOME) == "a red and white athletic track jacket with a white collar"


# --- face structure ---------------------------------------------------------------------------


@pytest.mark.parametrize("male", [True, False])
def test_structure_is_sparse_subtle_and_shaped_for_each_gender(male: bool) -> None:
    tables = structure_tables(male=male)
    assert tuple(tables) == AXES
    for table in tables.values():
        for option in table.values():
            for word in CARICATURE:
                assert not re.search(rf"\b{word}\b", option.words), option.words
    names = {key for table in tables.values() for key in table}
    if male:
        assert {"square", "angular", "broad", "full_low", "prominent"} <= names
        assert tables["nose"]["prominent"].words == "a strong, straight nose"
    else:
        assert not {"square", "angular", "broad", "full_low", "prominent"} & names
        assert {"soft_jaw", "heart", "slender_oval"} <= names
    picks = [face_structure(seed, male=male) for seed in range(N)]
    for axis, default in (("face_shape", 0.3), ("eyebrows", 0.3), ("nose", 0.5)):
        share = sum(p[axis] == "default" for p in picks) / N
        assert abs(share - default) < 0.03, axis
        assert {p[axis] for p in picks} == set(tables[axis])


@pytest.mark.parametrize("male", [True, False])
def test_at_most_two_cues_hidden_jaw_for_youth_and_beards(male: bool) -> None:
    counts: Counter[int] = Counter()
    for seed in range(N):
        adult = structure_cues(seed, male=male, age=27)
        counts[len(adult)] += 1
        assert len(adult) <= MAX_CUES
        assert list(adult) == [axis for axis in AXES if axis in adult]
        assert adult == structure_cues(seed, male=male, age=27)  # same seed, same cues
        for key in structure_cues(seed, male=male, age=ADULT_STRUCTURE_FROM_AGE - 1).values():
            assert key not in JAW_SHAPES and key not in ADULT_ONLY
        bearded = structure_cues(seed, male=male, age=40, facial_hair="full beard")
        assert not JAW_SHAPES & set(bearded.values())
    assert counts[0] and counts[1] and counts[2]


def test_the_structure_sentence_joins_its_cues() -> None:
    seed = next(s for s in range(N) if len(structure_cues(s, male=True, age=30)) == 2)
    tables = structure_tables(male=True)
    a, b = (
        tables[axis][key].words for axis, key in structure_cues(seed, male=True, age=30).items()
    )
    assert structure_sentence(seed, male=True, age=30) == f"He has {a} and {b}."
    empty = next(s for s in range(N) if not structure_cues(s, male=False, age=30))
    assert structure_sentence(empty, male=False, age=30) == ""


@pytest.mark.parametrize("photo", [True, False])
def test_photo_prompts_place_the_structure_after_the_eyes(photo: bool) -> None:
    found = 0
    for uid in range(40):
        man, woman = _man(uid), _woman(uid)
        for age in (16, 30):
            facial = drawn(man, age).facial_hair
            for sentence, prompt, pronoun in (
                (
                    structure_sentence(man.base_seed, male=True, age=age, facial_hair=facial),
                    man_photo(man, age, HOME, shot=ResolvedShot("upper"), photo=photo),
                    "He",
                ),
                (
                    structure_sentence(woman.base_seed, male=False, age=age),
                    woman_photo(woman, age, HOME, shot=ResolvedShot("upper"), photo=photo),
                    "She",
                ),
            ):
                text = prompt.positive
                if not sentence:
                    continue
                found += 1
                assert text.count(sentence) == 1
                after_eyes = text.index(". ", text.index("The face has")) + 2
                assert text.startswith(sentence, after_eyes)
                clothes = text.index(f" {pronoun} wears ")
                assert text.index(", fully clothed.", clothes) < text.index("The face has")
                if age < ADULT_STRUCTURE_FROM_AGE:
                    assert "jaw" not in sentence
    assert found > 40


def test_the_structure_follows_the_person_not_the_picture() -> None:
    man = replace(_man(8), facial_hair="none")
    sentence = structure_sentence(man.base_seed, male=True, age=30, facial_hair="none")
    texts = {
        man_photo(man, 30, HOME, image_version=v, framing="varied").positive for v in range(1, 6)
    }
    assert len(texts) > 1
    for text in texts:
        assert sentence in text


def test_animagine_draws_only_thick_eyebrows() -> None:
    seen = Counter()
    for uid in range(120):
        man, woman = _man(uid, "free"), _woman(uid, "free")
        for tags, seed, male in (
            (anime_prompt(man, 30, HOME, ResolvedShot("upper")).positive, man.base_seed, True),
            (build_prompt(woman, "W07", HOME, ResolvedShot("upper")).positive, woman.base_seed, False),
        ):  # fmt: skip
            thick = face_structure(seed, male=male)["eyebrows"] == "thick"
            seen[thick] += 1
            assert ("thick eyebrows" in tags) == thick
            assert structure_tags(seed, male=male) == ("thick eyebrows" if thick else "")
            for word in ("jaw", "nose", "oval", "heart-shaped", "arched", "face shape"):
                assert word not in tags
    assert seen[True] and seen[False]


def test_stored_sheets_load_without_a_structure_field() -> None:
    for sheet in (_man(4), _woman(4)):
        stored = json.loads(sheet.to_json())
        assert not {"face_shape", "eyebrows", "nose", "face_structure"} & set(stored)
        loaded = type(sheet).from_json(json.dumps(stored), sheet.base_seed)
        assert loaded == sheet
    legacy = ManSheet(
        look="west african", skin="dark brown", hair_colour="black", hair_style="close fade",
        facial_hair="short beard", eye_colour="dark brown", expression="confident",
        greying_from=45, glasses=False, base_seed=1,
    )  # fmt: skip
    text = man_photo(legacy, 27, HOME).positive
    assert "male athlete" in text and " face." not in text and "eyebrows" not in text


@pytest.mark.parametrize("male", [True, False])
def test_realism_distribution_and_person_stability(male: bool) -> None:
    sheets = [(_man(i) if male else _woman(i)) for i in range(2500)]
    expected = {"standard": 0.25, "ordinary": 0.50, "distinctive": 0.20, "characterful": 0.05}
    counts: Counter[str] = Counter()
    archetypes: dict[str, set[str | None]] = {}
    for sheet in sheets:
        realism = resolve_face_realism(
            sheet.base_seed, mode="realistic", appearance_schema=sheet.appearance_schema, photo=True
        )
        counts[realism.tier] += 1
        archetypes.setdefault(realism.tier, set()).add(realism.archetype)
        assert realism == resolve_face_realism(
            sheet.base_seed, mode="realistic", appearance_schema=2, photo=True
        )
        data = json.loads(sheet.to_json())
        assert not {"face_realism", "realism_tier", "archetype"} & set(data)
        loaded = type(sheet).from_json(json.dumps(data), sheet.base_seed)
        assert loaded == sheet
    for tier, target in expected.items():
        assert abs(counts[tier] / len(sheets) - target) < 0.03, counts
    assert archetypes == {
        "standard": {None},
        "ordinary": {"round face", "narrow face", "natural brows"},
        "distinctive": {"stocky", "lanky", "heavy brow"},
        "characterful": {"stocky", "lanky", "heavy brow"},
    }


@pytest.mark.parametrize("male", [True, False])
def test_realism_anatomy_respects_age_and_full_beard(male: bool) -> None:
    cases = {
        resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True)
        for seed in range(2500)
    }
    for realism in cases:
        adult = realism_structure_sentence(realism, male=male, age=25)
        young = realism_structure_sentence(realism, male=male, age=18)
        beard = realism_structure_sentence(realism, male=male, age=35, facial_hair="full beard")
        assert bool(adult) == realism.active
        assert bool(realism_build(realism)) == realism.active
        for text in (adult, young, beard):
            assert not any(
                word in text
                for word in (
                    "overweight",
                    "receding",
                    "jowls",
                    "acne",
                    "rash",
                    "sickly",
                    "pucker",
                    "crooked closed-mouth",
                )
            )
        for text in (young, beard, realism_build(realism)):
            assert "jaw" not in text and "chin" not in text
        if realism.archetype in ("stocky", "heavy brow"):
            assert "jaw" in adult


@pytest.mark.parametrize("male", [True, False])
def test_realism_follows_a_person_across_image_versions(male: bool) -> None:
    sheets = [(_man(i) if male else _woman(i)) for i in range(100)]
    sheet = next(
        s
        for s in sheets
        if resolve_face_realism(
            s.base_seed, mode="realistic", appearance_schema=2, photo=True
        ).active
    )
    realism = resolve_face_realism(
        sheet.base_seed, mode="realistic", appearance_schema=2, photo=True
    )
    builder = man_photo if male else woman_photo
    facial_hair = drawn(sheet, 27).facial_hair if male else "none"
    structure = realism_structure_sentence(realism, male=male, age=27, facial_hair=facial_hair)
    texts = {
        builder(
            sheet, 27, HOME, framing="varied", image_version=v, face_realism="realistic"
        ).positive
        for v in range(1, 6)
    }
    assert len(texts) > 1
    for text in texts:
        assert structure in text
        assert realism_build(realism) in text.split(". ")[0]


def test_realism_inactive_on_legacy_and_illustrations() -> None:
    for age in (17, 26):
        for schema, photo in ((1, True), (2, False)):
            for seed in range(20):
                assert (
                    resolve_face_realism(
                        seed, mode="realistic", appearance_schema=schema, photo=photo
                    )
                    == FaceRealism()
                )
        for sheet, builder in (
            (sample_sheet("legacy", 1, 1), woman_photo),
            (sample_man_sheet("legacy", 1, 1), man_photo),
            (_woman(1), woman_photo),
            (_man(1), man_photo),
        ):
            for photo in (True, False):
                if photo and sheet.appearance_schema == 2:
                    continue
                assert builder(sheet, age, HOME, photo=photo, face_realism="realistic") == builder(
                    sheet, age, HOME, photo=photo, face_realism="standard"
                )
