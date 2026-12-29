"""Model, gender and framing determine each portrait's prompt and guidance."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from kitshot.core import manager_prompt, woman_photo
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import (
    PHOTO_NEGATIVE,
    anime_prompt,
    outfit_sentence,
    photo_prompt,
    prop_sentence,
)
from kitshot.core.man_traits import HAIR_COLOUR as MAN_HAIR_COLOUR
from kitshot.core.man_traits import ManSheet, drawn, sample_man_sheet
from kitshot.core.prompt import build_prompt
from kitshot.core.settings_values import IMAGE_MODELS, MODEL_CHOICES, MyClubSettings, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, HAIR_FAMILIES, Backdrop, Pose, ResolvedShot
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import BANNABLE, CharacterSheet, sample_sheet
from kitshot.core.wardrobe import HELD_PROPS, dress, outfit_for

SHEET = sample_sheet("career", 7, 1, height_cm=180, strength=12)
MAN = sample_man_sheet("career", 7, 1, nation=765)
KIT = Kit(shirt=("red", "white"), pattern="stripes", shorts="black")
POSE = Pose("crossed")
BACKDROP = Backdrop("gradient", ("blue",))
MY_CLUB = MyClubSettings(frozenset({"freckles"}), round_eyes=1.0)


def prompt(model: str, gender: str, **kw: object):
    args: dict[str, object] = {
        "sheet": SHEET,
        "man": MAN,
        "wording": "W07",
        "age": 27,
        "wear": KIT,
        "pose": POSE,
        "backdrop": BACKDROP,
        "my_club": None,
    }
    args.update(kw)
    return portrait_prompt(model, gender, **args)  # type: ignore[arg-type]


def test_the_choices_are_the_models() -> None:
    assert MODEL_CHOICES == ("zimage_turbo", "realvis", "animagine")  # Settings' order
    assert [m for m in MODEL_CHOICES if IMAGE_MODELS[m].photo] == ["zimage_turbo", "realvis"]
    assert [m for m in MODEL_CHOICES if not IMAGE_MODELS[m].reference] == ["zimage_turbo"]
    assert [m for m in MODEL_CHOICES if not IMAGE_MODELS[m].negative] == ["zimage_turbo"]


@pytest.mark.parametrize("my_club", [None, MY_CLUB])
@pytest.mark.parametrize("framing", ["face", "varied"])
def test_a_woman_is_drawn_from_her_sheet_on_every_model(
    my_club: MyClubSettings | None, framing: str
) -> None:
    """Animagine draws her age wording in tags; a photo model her age in years in sentences
    (woman_photo.py; user, 2026-12-01). Her sheet and my club's rules apply on both."""
    anime = build_prompt(SHEET, "W07", KIT, POSE, my_club, backdrop=BACKDROP, framing=framing)
    assert prompt("animagine", "woman", my_club=my_club, framing=framing, man=None) == anime
    photo = woman_photo.photo_prompt(
        SHEET, 27, KIT, my_club=my_club, backdrop=BACKDROP, framing=framing, pose=POSE
    )
    assert prompt("realvis", "woman", my_club=my_club, framing=framing, man=None) == photo
    turbo = prompt("zimage_turbo", "woman", my_club=my_club, framing=framing, man=None)
    assert turbo is not None and turbo.positive != photo.positive and turbo.negative == ""
    assert "27-year-old" in turbo.positive and "85mm portrait lens" in turbo.positive
    assert "27-year-old woman" in photo.positive
    # The wording is her age band only on a photo model.
    assert prompt("realvis", "woman", wording="W02", framing=framing, my_club=my_club) == photo


def test_a_woman_without_an_age_has_no_photo_prompt() -> None:
    for model in MODEL_CHOICES:
        result = prompt(model, "woman", age=None)
        assert (result is None) == IMAGE_MODELS[model].photo


@pytest.mark.parametrize("framing", ["face", "varied"])
def test_a_man_is_drawn_from_his_sheet_at_his_age(framing: str) -> None:
    assert prompt("animagine", "man", framing=framing) == anime_prompt(
        MAN, 27, KIT, POSE, backdrop=BACKDROP, framing=framing
    )
    photo = photo_prompt(MAN, 27, KIT, backdrop=BACKDROP, pose=POSE, framing=framing)
    assert prompt("realvis", "man", framing=framing) == photo
    fair_player = photo_prompt(replace(MAN, skin="fair"), 27, KIT, framing=framing)
    assert fair_player.negative == PHOTO_NEGATIVE
    turbo = prompt("zimage_turbo", "man", framing=framing)
    assert turbo is not None and turbo.positive != photo.positive and turbo.negative == ""
    assert "27-year-old" in turbo.positive and "85mm portrait lens" in turbo.positive
    assert "27-year-old" in photo.positive
    older = prompt("realvis", "man", age=28, framing=framing)
    assert older is not None and "28-year-old" in older.positive
    assert prompt("realvis", "man", wording="W09", framing=framing) == photo
    for model in MODEL_CHOICES:
        assert prompt(model, "man", my_club=MY_CLUB, framing=framing) == prompt(
            model, "man", framing=framing
        )


@pytest.mark.parametrize("model", ["animagine", "realvis"])
def test_male_club_bans_agree_with_visible_glasses_on_both_shot_paths(model: str) -> None:
    man = replace(MAN, glasses=True)
    staff = dress(KIT, "journalist", "press cardigan")
    club = MyClubSettings(frozenset({"glasses"}))
    legacy = prompt(model, "man", man=man, wear=staff, my_club=club)
    assert legacy is not None and "glasses" in legacy.positive
    assert "glasses" not in legacy.negative.split(", ")

    composed = prompt(model, "man", man=man, wear=staff, my_club=club, shot=ResolvedShot("face"))
    assert composed is not None and "glasses" not in composed.positive
    assert "glasses" in composed.negative.split(", ")


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("gender", ["woman", "man"])
def test_default_headshot_and_varied_portrait_show_the_selected_framing(
    model: str, gender: str
) -> None:
    headshot = prompt(model, gender)
    varied = prompt(model, gender, framing="varied")
    assert headshot == prompt(model, gender, framing="face")
    assert headshot is not None and varied is not None
    assert "head and shoulders" in headshot.positive and "crossed arms" not in headshot.positive
    assert "head and shoulders" not in varied.positive
    if model == "zimage_turbo":
        assert "portrait photograph" in varied.positive
    else:
        assert "crossed arms" in varied.positive
    assert "standing" in varied.positive
    with pytest.raises(ValueError, match="unknown portrait framing"):
        prompt(model, gender, framing="other")


def test_a_man_without_an_age_has_no_prompt() -> None:
    for model in MODEL_CHOICES:
        assert prompt(model, "man", age=None) is None
    with pytest.raises(ValueError, match="needs his sheet"):
        prompt("realvis", "man", man=None)
    with pytest.raises(ValueError, match="no gender"):
        prompt("realvis", "other")
    with pytest.raises(KeyError):
        prompt("flux", "woman")


def test_the_backdrop_keeps_clear_of_the_hair_drawn() -> None:
    assert shoot_hair(SHEET, None, 30) == SHEET.hair_colour
    man = ManSheet(
        look="northern european",
        skin="fair",
        hair_colour="blond",
        hair_style="side parting",
        facial_hair="none",
        eye_colour="blue",
        expression="cheerful",
        greying_from=40,
        glasses=False,
        base_seed=1,
    )
    assert shoot_hair(SHEET, man, 30) == shoot_hair(SHEET, man, None) == "blond"
    assert shoot_hair(SHEET, man, 52) == drawn(man, 52).hair_colour == "grey"
    shaved = replace(man, hair_style="shaved")
    assert shoot_hair(SHEET, shaved, 30) == ""
    assert set(MAN_HAIR_COLOUR) <= set(HAIR_FAMILIES)
    assert DEFAULT_BACKDROP.kind == "plain"


def test_the_same_inputs_give_the_same_prompt() -> None:
    again = sample_man_sheet("career", 7, 1, nation=765)
    assert again == MAN
    for model in MODEL_CHOICES:
        for gender in ("woman", "man"):
            assert prompt(model, gender) == prompt(model, gender, man=again)
    assert isinstance(SHEET, CharacterSheet)


def test_womens_fm_shades_use_the_selected_models_colour_words() -> None:
    sheet = replace(SHEET, hair_colour="red", hair_shade="russet auburn", skin="dark", skin_tone=12)
    for model in MODEL_CHOICES:
        result = prompt(model, "woman", sheet=sheet)
        assert result is not None
        assert "medium warm brown skin" in result.positive
        assert bool(result.negative) == IMAGE_MODELS[model].negative
        if model == "zimage_turbo":
            assert "dark-skinned" in result.positive and "russet auburn hair" in result.positive
            assert "brown hair" not in result.positive
        elif IMAGE_MODELS[model].photo:
            assert result.positive.startswith(
                "Professional studio headshot photograph of a 27-year-old dark-skinned woman, "
            )
            assert "She has medium warm brown skin, " in result.positive
            assert "russet auburn hair" in result.positive and "brown hair" not in result.positive
        else:
            assert result.positive.startswith("1girl, safe, solo, ")
            assert "brown hair, russet auburn hair" in result.positive
            assert "dark-skinned female" not in result.positive


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("prop", ["microphone", "lanyard"])
def test_studio_prompt_replaces_only_clothes_and_props(model, gender, prop):
    home = Kit(shirt=("white", "navy"))
    args = (home, "manager", 42, 1234, 1)
    ordinary = outfit_for(*args)
    assert outfit_for(*args, custom="") == ordinary
    custom = outfit_for(*args, custom="{club} 옷, {accent} 단추 {literal}.")
    assert custom.rank_tags() == {} and ordinary.rank_tags()
    assert "custom" in custom.describe()
    wear = dress(home, ordinary.role, ordinary.look, prop, ordinary.tone)
    shot_args = {"shot": ResolvedShot("upper", prop=prop)} if model == "zimage_turbo" else {}
    auto = prompt(model, gender, wear=wear, framing="varied", **shot_args)
    actual = prompt(
        model, gender, wear=replace(wear, custom=custom.custom), framing="varied", **shot_args
    )
    assert actual.negative == auto.negative
    expected = "white 옷, navy blue 단추 {literal}."
    if model == "zimage_turbo":
        from kitshot.core.zimage_kit import outfit_clothes_and_prop

        clothes, action = outfit_clothes_and_prop(wear, shot_args["shot"], woman=gender == "woman")
        positive = auto.positive.replace(
            clothes + ", fully clothed.",
            expected + f" {'He' if gender == 'man' else 'She'} is fully clothed.",
        )
        if action:
            positive = positive.replace(" " + action, "")
        assert "fully clothed." in actual.positive
    elif IMAGE_MODELS[model].photo:
        clothes = outfit_sentence(wear, woman=gender == "woman")
        positive = auto.positive.replace(clothes, expected.removesuffix("."))
        if prop in HELD_PROPS:
            positive = positive.replace(" " + prop_sentence(prop, woman=gender == "woman"), "")
        assert "fully clothed" in positive
    else:
        positive = auto.positive.replace(wear.words(), expected)
    assert actual.positive == positive
    assert actual.positive.count("옷") == 1


@pytest.mark.parametrize("staff", [True, False])
def test_gender_override_wins_over_global_setting_and_save(staff):
    style = StyleSettings("realvis")
    assert style.portrait_gender(staff_or_media=staff, female=False, override="woman") == "woman"
    assert style.portrait_gender(staff_or_media=staff, female=True, override="man") == "man"
    for override in (None, "unknown"):
        assert (
            style.portrait_gender(staff_or_media=staff, female=True, override=override) == "woman"
        )


@pytest.mark.parametrize("model_key", [*MODEL_CHOICES, "illustrated_prose"])
@pytest.mark.parametrize("gender", ["woman", "man"])
def test_v2_capability_dialects_preserve_every_wardrobe_role(model_key, gender):
    from kitshot.core.settings_values import ImageModel
    from kitshot.core.wardrobe import ROLES

    spec = (
        ImageModel("Illustrated prose", "fixture", False, True, True, dialect="sentences")
        if model_key == "illustrated_prose"
        else IMAGE_MODELS[model_key]
    )
    sheet = sample_sheet("dialects", 121, 1, palette_mode="free")
    man = sample_man_sheet("dialects", 121, 1, palette_mode="free")
    roles = {"player": KIT, "goalkeeper": replace(KIT, goalkeeper=True, gloves="blue")}
    roles.update({role: dress(KIT, role, next(iter(bank.looks))) for role, bank in ROLES.items()})
    for role, wear in roles.items():
        shot = ResolvedShot("bust", "side", "above", "three_quarter")
        result = portrait_prompt(
            spec,
            gender,
            sheet=sheet,
            man=man,
            wording="W02",
            age=17,
            wear=wear,
            pose="",
            shot=shot,
            framing="varied",
            backdrop=BACKDROP,
        )
        assert result is not None
        words = result.positive
        assert bool(result.negative) is spec.negative
        assert "looking at viewer" not in words and "Pose:" not in words
        if spec.dialect == "tags" and not spec.photo:
            # Role nouns are prose to Danbooru ("football", "staff"): the wear carries the role.
            assert "football" not in words and "staff member" not in words
        else:
            # A player is an athlete; a keeper's jersey says goalkeeper (FEAT-017).
            expected = {
                "medical": "physiotherapist",
                "player": "athlete",
                "agent": "sports talent agent",
                "intermediary": "sports talent agent",
            }.get(role, role)
            assert expected in words
        if role in {"agent", "intermediary"}:
            assert "sports talent agent" in words
            assert "intermediary" not in words
        if spec.dialect == "tags":
            assert words.startswith("1boy, safe, solo" if gender == "man" else "1girl, safe, solo")
            assert "safe" in words and ("teenage" if gender == "man" else "young girl") in words
            assert "looking to the side" in words and "chest up" in words
            assert (
                "soccer uniform" if role in ("player", "goalkeeper") else "long sleeves"
            ) in words
            assert "nsfw" in result.negative
        else:
            assert ("photograph" if spec.photo else "illustration") in words
            assert "17-year-old" in words and "fully clothed" in words and "only person" in words
            assert "just off camera" in words and "mid-chest" in words
            if not spec.photo:
                assert "realistic photo" not in words and "illustration" not in result.negative
        # Bound clause growth for every role, independently of availability of model tokenizers.
        assert len(words.split()) <= (
            280 if model_key == "zimage_turbo" else 140 if spec.dialect == "tags" else 220
        )


def _terms(text: str) -> frozenset[str]:
    return frozenset(text.split(", "))


_REALVIS_STYLE = _terms(
    "cartoon, anime, illustration, painting, drawing, 3d render, cgi, plastic skin, deformed, "
    "bad anatomy, asymmetric eyes, blurry, lowres"
)
_REALVIS_SAFETY = frozenset(
    {"nsfw", "nude", "topless", "underwear", "sleeveless", "tank top", "basketball jersey"}
)
_ANIMAGINE_QUALITY = _terms(
    "worst quality, low quality, low score, bad score, average score, lowres, "
    "bad anatomy, bad hands, error, missing finger, extra digits, fewer digits, blurry"
)
_ANIMAGINE_GUARDS = {
    "man": frozenset(
        {
            "1girl",
            "multiple boys",
            "2boys",
            "multiple views",
            "topless male",
            "pectorals",
            "abs",
            "bara",
        }
    ),
    "woman": frozenset(
        {
            "multiple girls",
            "2girls",
            "multiple views",
            "nipples",
            "underwear",
            "swimsuit",
            "bikini",
            "cleavage",
            "revealing clothes",
        }
    ),
}
_ANIMAGINE_SAFETY = _terms(
    "nsfw, explicit, sensitive, nude, nipples, underwear, swimsuit, bikini, cleavage, revealing clothes, "
    "lingerie, midriff, navel, see-through, sexually suggestive, large breasts"
)
_STAFF_KIT_GUARDS = frozenset({"soccer uniform", "jersey", "shorts"})
_FEMALE_ONLY_BANS = {"short", "tall", "muscular"}


@dataclass(frozen=True)
class NegativeBudgetCase:
    label: str
    negative: str
    required_first: frozenset[str]
    max_chunks: int = 2
    baseline_negative: str | None = None

    def first_required_prefix(self) -> str:
        terms = self.negative.split(", ")
        assert self.required_first <= set(terms), (self.label, self.required_first - set(terms))
        assert len(terms) == len(set(terms)), (self.label, terms)
        last = max(terms.index(term) for term in self.required_first)
        return ", ".join(terms[: last + 1])


def _negative_budget_cases(
    model: str, *, face_realism: str = "standard"
) -> Iterator[NegativeBudgetCase]:
    outfits = {
        "player": KIT,
        "coach": dress(KIT, "coach", "training vest"),
        "media": dress(KIT, "journalist", "press cardigan"),
    }
    clubs = {
        "elsewhere": None,
        "default": MyClubSettings(frozenset({"freckles", "muscular"})),
        "all bans": MyClubSettings(frozenset(BANNABLE)),
    }
    for gender, age, skin, role, club, framing in product(
        ("man", "woman"), (17, 18), (5, 10, 17), outfits, clubs, ("face", "varied")
    ):
        case = f"{gender}, {age}, skin {skin}, {role}, {club}, {framing}"
        man = sample_man_sheet("clip", 1, 1, palette_mode="stylized", fm_skin_tone=skin)
        sheet = sample_sheet("clip", 1, 1, palette_mode="stylized", fm_skin_tone=skin)
        if face_realism == "realistic":
            seed = next(
                s
                for s in range(100)
                if resolve_face_realism(
                    s, mode=face_realism, appearance_schema=2, photo=True
                ).active
            )
            man = replace(man, base_seed=seed)
            sheet = replace(sheet, base_seed=seed)
        shot = ResolvedShot("face" if framing == "face" else "upper")
        wear, my_club = outfits[role], clubs[club]
        result = prompt(
            model,
            gender,
            sheet=sheet,
            man=man,
            age=age,
            wording="W02" if age == 17 else "W06",
            wear=wear,
            my_club=my_club,
            shot=shot,
            framing=framing,
            face_realism=face_realism,
        )
        assert result is not None
        terms = set(result.negative.split(", "))
        assert "logo" not in terms, case
        bans = my_club.banned_traits if my_club else frozenset()
        if gender == "man":
            bans = bans - _FEMALE_ONLY_BANS
            assert not {"petite", "tall female", "muscular female"} & terms, case
        ban_words = {BANNABLE[trait].words for trait in bans}
        assert terms & {entry.words for entry in BANNABLE.values()} == ban_words, case
        staff = _STAFF_KIT_GUARDS if role != "player" else frozenset()
        if role == "media":
            staff |= {"sportswear"}
        assert terms & (_STAFF_KIT_GUARDS | {"sportswear"}) == staff, case
        youth = (
            {"adult", "mature male"} if gender == "man" else {"adult", "mature female", "breasts"}
        )
        if model == "realvis" and gender == "man":
            youth.add("mature face")
        assert terms & youth == (youth if age == 17 else set()), case

        first = set()
        baseline_negative = None
        if model == "realvis":
            first.update(_REALVIS_STYLE | _REALVIS_SAFETY | staff)
            if gender == "woman":
                first.update({"bikini", "cleavage"})
            elif club != "elsewhere":
                first.add("freckles")
                if club == "all bans" and age == 18 and skin == 5 and role == "player":
                    first.update(ban_words)
            if age == 17:
                first.update(youth)
            if skin == 17:
                first.update({"pale skin", "fair skin"})
            assert ("fair skin" in terms) == (skin == 17), case
            assert "multiple people" in terms, case
            if face_realism == "realistic":
                anti_beauty = {"glamour", "model", "airbrushed"} | (
                    {"handsome"} if gender == "man" else {"pretty", "makeup"}
                )
                if gender == "woman" and age == 17 and skin == 17 and staff and ban_words:
                    anti_beauty.remove("airbrushed")
                assert anti_beauty <= terms, case
                standard = prompt(
                    model,
                    gender,
                    sheet=sheet,
                    man=man,
                    age=age,
                    wear=wear,
                    my_club=my_club,
                    shot=shot,
                    framing=framing,
                    face_realism="standard",
                )
                # BUG-045 permits overflow of club bans for saturated combined cases.
                # The entire mandatory/conditional prefix is identical before anti-beauty.
                assert standard is not None
                negative = result.negative.split(", ")
                baseline_negative = standard.negative
                standard_terms = standard.negative.split(", ")
                prefix_end = standard_terms.index("multiple people")
                assert negative[:prefix_end] == standard_terms[:prefix_end], case
                assert negative[prefix_end : prefix_end + len(anti_beauty)] == [
                    term for term in negative if term in anti_beauty
                ], case
                assert [term for term in negative if term not in anti_beauty] == standard_terms, (
                    case
                )
                if _estimated_clip_tokens(", ".join(standard_terms[:prefix_end])) <= 75:
                    first.update(ban_words)
                if role == "player" and age == 18:
                    if club != "all bans":
                        first.add("glamour")
                    if skin == 5 and club == "elsewhere":
                        first.update(anti_beauty)

        else:
            first.update(_ANIMAGINE_QUALITY | _ANIMAGINE_GUARDS[gender])
            first.update({"nsfw", "explicit", "sensitive", "nude"})
            if skin == 17:
                first.add("pale skin")
            elif skin == 10:
                first.add("tanlines")
            assert ("tanlines" in terms) == (skin == 10), case
            assert _ANIMAGINE_SAFETY | {"username", "artist name"} <= terms, case
            assert not terms & {
                "questionable",
                "fair skin",
                "bare chest",
                "shirtless",
                "suggestive",
                "extreme close-up",
                "mature face",
            }, case
            prose = (
                photo_prompt(man, age, wear, shot=shot, photo=False, my_club=my_club)
                if gender == "man"
                else woman_photo.photo_prompt(
                    sheet, age, wear, shot=shot, photo=False, my_club=my_club
                )
            )
            assert prose.negative == result.negative, case
        assert ("pale skin" in terms) == (skin == 17), case
        base = (
            model == "realvis"
            and face_realism == "standard"
            and gender == "man"
            and age == 18
            and skin == 5
            and role == "player"
            and my_club is None
        )
        yield NegativeBudgetCase(
            case, result.negative, frozenset(first), 1 if base else 2, baseline_negative
        )

    for gender, framing in product(("man", "woman"), ("face", "varied")):
        result = manager_prompt.assemble(
            StyleSettings(model, framing=framing), gender, "brown hair", "navy coat"
        )
        turbo = manager_prompt.assemble(
            StyleSettings("zimage_turbo", framing=framing), gender, "brown hair", "navy coat"
        )
        assert turbo.negative == ""
        terms = set(result.negative.split(", "))
        first = _STAFF_KIT_GUARDS
        if model == "realvis":
            first |= _REALVIS_STYLE | _REALVIS_SAFETY | {"multiple people"}
            if gender == "woman":
                first |= {"bikini", "cleavage"}
            assert {"revealing clothes", "suggestive"} <= terms
        else:
            first |= (
                _ANIMAGINE_QUALITY
                | _ANIMAGINE_GUARDS[gender]
                | {"nsfw", "explicit", "sensitive", "nude"}
            )
            assert _ANIMAGINE_SAFETY <= terms
            assert ("close-up" in terms) is (framing == "face")
        assert "logo" not in terms
        yield NegativeBudgetCase(f"Studio {gender}, {framing}", result.negative, first)


def _estimated_clip_tokens(text: str) -> int:
    # Count each word, digit and separator, with observed subword allowances for this vocabulary.
    two = {
        "airbrushed",
        "asymmetric",
        "deformed",
        "hairband",
        "hairclip",
        "lowres",
        "navel",
        "suggestive",
        "tanlines",
        "watermark",
    }
    three = {"midriff", "pectorals"}
    return sum(
        1 + (part in two) + 2 * (part in three) for part in re.findall(r"[a-z]+|[^a-z\s]", text)
    )


@pytest.mark.parametrize(
    "model, face_realism",
    [("realvis", "standard"), ("animagine", "standard"), ("realvis", "realistic")],
)
def test_sdxl_negative_priorities_without_model_files(model: str, face_realism: str) -> None:
    for case in _negative_budget_cases(model, face_realism=face_realism):
        prefix = case.first_required_prefix()
        assert _estimated_clip_tokens(prefix) <= 75, (case.label, prefix)
        assert _estimated_clip_tokens(case.negative) <= 75 * case.max_chunks, (
            case.label,
            case.negative,
        )


@pytest.mark.parametrize(
    "model, face_realism",
    [("realvis", "standard"), ("animagine", "standard"), ("realvis", "realistic")],
)
def test_sdxl_negative_priorities_with_cached_clip(model: str, face_realism: str) -> None:
    from kitshot.render.renderer import _aligned_token_chunks, _content_ids

    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    repo = IMAGE_MODELS[model].repo
    tokenizers = []
    for folder in ("tokenizer", "tokenizer_2"):
        config = hub.try_to_load_from_cache(repo, f"{folder}/tokenizer_config.json")
        if not isinstance(config, str):
            pytest.skip(f"{model} {folder} is unavailable in the local Hugging Face cache")
        tokenizers.append(
            transformers.CLIPTokenizer.from_pretrained(
                str(Path(config).parent), local_files_only=True
            )
        )
    pipe = SimpleNamespace(tokenizer=tokenizers[0], tokenizer_2=tokenizers[1])
    for case in _negative_budget_cases(model, face_realism=face_realism):
        prefix = case.first_required_prefix()
        chunks = _aligned_token_chunks(pipe, case.negative)
        baseline_chunks = (
            _aligned_token_chunks(pipe, case.baseline_negative)
            if case.baseline_negative
            else ([], [])
        )
        for tokenizer, encoded, baseline in zip(tokenizers, chunks, baseline_chunks, strict=True):
            expected_prefix = _content_ids(tokenizer, prefix)
            assert encoded[0][: len(expected_prefix)] == expected_prefix, (case.label, prefix)
            assert len(encoded) <= case.max_chunks, (case.label, [len(chunk) for chunk in encoded])
            assert sum(map(len, encoded)) == _estimated_clip_tokens(case.negative), case.label
            if baseline:
                # Compare actual old and new first chunks. Saturated BUG-045 bans
                # may already overflow; the new block cannot move any more out.
                mandatory_prefix, _, _ = case.baseline_negative.partition(", multiple people")
                required_length = min(
                    len(_content_ids(tokenizer, mandatory_prefix)), len(baseline[0])
                )
                assert encoded[0][:required_length] == baseline[0][:required_length], case.label


@pytest.mark.parametrize("gender", ["man", "woman"])
def test_realism_routing_preserves_anime_legacy_and_standard_tier(gender: str) -> None:
    sheet = sample_sheet("realism", 1, 1, palette_mode="faithful")
    man = sample_man_sheet("realism", 1, 1, palette_mode="faithful")
    for mode in ("standard", "realistic"):
        assert prompt("animagine", gender, sheet=sheet, man=man, face_realism=mode) == prompt(
            "animagine", gender, sheet=sheet, man=man
        )
    for model in ("realvis", "zimage_turbo"):
        assert prompt(model, gender, face_realism="realistic") == prompt(model, gender)
        for seed in range(50):
            realism = resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True)
            assigned = replace(sheet, base_seed=seed)
            assigned_man = replace(man, base_seed=seed)
            for wear in (
                KIT,
                dress(KIT, "coach", "training vest"),
                dress(KIT, "journalist", "press cardigan"),
            ):
                args = {
                    "sheet": assigned,
                    "man": assigned_man,
                    "wear": wear,
                    "shot": ResolvedShot("face"),
                }
                result = prompt(model, gender, face_realism="realistic", **args)
                standard = prompt(model, gender, **args)
                assert result is not None and standard is not None
                assert (result == standard) is not realism.active
                if realism.active:
                    if model == "zimage_turbo":
                        assert result.positive.startswith("An unretouched editorial")
                        assert "85mm portrait lens" in result.positive
                    else:
                        assert result.positive.startswith("Unretouched team ID headshot")
                        assert "flat direct studio lighting" in result.positive
                    assert "fully clothed" in result.positive and "only person" in result.positive
                    assert ("no makeup" in result.positive) == (gender == "woman")
                    assert bool(result.negative) == (model == "realvis")
                    assert ("glamour" in result.negative) == (model == "realvis")


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("palette", [None, "faithful"])
@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize("mode", ["standard", "realistic"])
def test_zimage_recipe_routes_with_identity_first_prose(
    monkeypatch, gender, palette, framing, mode
):
    from kitshot.core import zimage_prompt

    sheet = sample_sheet("recipe", 7, 1, palette_mode=palette, nation=765)
    man = sample_man_sheet("recipe", 7, 1, palette_mode=palette)
    if palette:
        seed = next(
            n
            for n in range(100)
            if resolve_face_realism(n, mode="realistic", appearance_schema=2, photo=True).active
        )
        sheet = replace(sheet, base_seed=seed)
        man = replace(man, base_seed=seed)
    original = zimage_prompt.portrait_prompt
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(zimage_prompt, "portrait_prompt", record)
    inputs = {"sheet": sheet, "man": man, "framing": framing, "face_realism": mode}
    legacy = prompt("realvis", gender, **inputs)
    assert legacy is not None
    for nation in (None, 123):
        turbo = prompt("zimage_turbo", gender, **inputs, height_cm=193, strength=18, nation=nation)
        assert turbo is not None
        assert turbo.positive != legacy.positive and turbo.negative == ""
        assert "tall" in turbo.positive and "85mm portrait lens" in turbo.positive
        assert calls[-1]["height_cm"] == 193 and calls[-1]["strength"] == 18
        assert calls[-1]["nation"] == (
            765 if nation is None and palette and gender == "woman" else nation
        )
        assert calls[-1]["sheet"] is sheet
    assert len(calls) == 2
    prompt("animagine", gender, **inputs)
    assert len(calls) == 2
    assert zimage_prompt.PROMPT_RECIPE == "zimage_v2"
