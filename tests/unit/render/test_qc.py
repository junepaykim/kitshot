"""Quality check. The content-rating tests guard AGENTS.md hard rule 3."""

from __future__ import annotations

from dataclasses import replace

import pytest
from fakes import BACKDROPS, backdrop
from fakes import figure as figure_on
from PIL import Image, ImageDraw

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import GREY_AFTER_YEARS, ManSheet, ManSheetV2, sample_man_sheet
from kitshot.core.shoot import ResolvedShot
from kitshot.core.traits import CharacterSheet, CharacterSheetV2, sample_sheet
from kitshot.persistence.settings import MyClubSettings
from kitshot.render import quality_checks as qc
from kitshot.render.quality_checks import (
    CheckResult,
    TagResult,
    best,
    check,
    expectation,
    head_top,
    man_expectation,
)

SHEET = CharacterSheet(
    hair_colour="silver",
    hair_style="ponytail",
    fringe="swept",
    eye_colour="blue",
    eye_shape="round",
    skin="light",
    accessory="glasses",
    mark="freckles",
    expression="serious",
    height="tall",
    build="muscular",
    base_seed=6,  # one of the anime sheets whose freckles are drawn (FEAT-016)
)
KIT = Kit(shirt=("red", "white"), pattern="stripes", shorts="black")
EXPECT = expectation(SHEET, KIT)


def tags(rating: str = "general", **extra: float) -> TagResult:
    ratings = {"general": 0.1, "sensitive": 0.05, "questionable": 0.01, "explicit": 0.0}
    ratings[rating] = 0.9
    base = {"solo": 0.99, "1girl": 0.99}
    base.update({k.replace("_", " "): v for k, v in extra.items()})
    return TagResult(ratings, base)


def test_expectation_from_sheet_and_kit() -> None:
    assert EXPECT.rank["hair_colour"] == {"grey hair", "white hair"}
    assert EXPECT.rank["eye_colour"] == {"blue eyes", "aqua eyes"}
    assert set(EXPECT.rank) == {
        "hair_colour", "hair_style", "fringe", "eye_colour", "expression", "accessory", "mark",
        "height", "build", "shirt colour 1", "shirt colour 2",
    }  # fmt: skip  # eye shape "round" has no tag
    assert EXPECT.rank["height"] == {"tall female"}
    mine = expectation(SHEET, KIT, MyClubSettings(frozenset({"freckles", "muscular"}), 2))
    assert "build" not in mine.rank
    assert "mark" not in mine.rank


def test_an_fm_auburn_shade_can_rank_as_brown_hair_for_either_gender() -> None:
    woman = expectation(replace(SHEET, hair_colour="red", hair_shade="russet auburn"), KIT)
    man = man_expectation(replace(MAN, hair_colour="ginger", hair_shade="russet auburn"), 20, KIT)
    for expect in (woman, man):
        assert {"brown hair", "red hair", "orange hair"} <= expect.rank["hair_colour"]


def test_a_clean_picture_passes() -> None:
    r = check(tags(), EXPECT, head_top=0.03)
    assert r.passed and r.failures == () and r.rating == "general"


@pytest.mark.parametrize("rating", ["sensitive", "questionable", "explicit"])
def test_anything_but_general_fails(rating: str) -> None:
    r = check(tags(rating), EXPECT, head_top=0.03)
    assert not r.passed
    assert r.failures[0].startswith(f"rated {rating}")


def test_general_must_be_the_top_rating() -> None:
    t = TagResult(
        {"general": 0.49, "sensitive": 0.51, "questionable": 0, "explicit": 0}, tags().tags
    )
    assert not check(t, EXPECT, 0.03).passed
    t = TagResult(
        {"general": 0.51, "sensitive": 0.49, "questionable": 0, "explicit": 0}, tags().tags
    )
    assert check(t, EXPECT, 0.03).passed


@pytest.mark.parametrize("trait,tag", [("hair_colour", "white hair"), ("eye_colour", "aqua eyes")])
def test_womens_colours_only_rank_candidates(trait: str, tag: str) -> None:
    missing = check(tags(), EXPECT, 0.03)
    weak = check(tags(**{tag: 0.2}), EXPECT, 0.03)
    strong = check(tags(**{tag: 0.9}), EXPECT, 0.03)
    assert all(result.passed for result in (missing, weak, strong))
    assert [result.traits[trait] for result in (missing, weak, strong)] == [0.0, 0.2, 0.9]
    assert missing.score < weak.score < strong.score


@pytest.mark.parametrize(
    "change",
    [{"solo": 0.1}, {"1girl": 0.0}, {"multiple_views": 0.5}, {"multiple_girls": 0.4},
     {"2girls": 0.9}, {"no_humans": 0.6}],
)  # fmt: skip
def test_exactly_one_girl(change: dict[str, float]) -> None:
    r = check(tags(**change), EXPECT, 0.03)
    assert not r.passed and r.failures[0].startswith("not one girl")


def test_head_must_start_near_the_top() -> None:
    assert check(tags(), EXPECT, qc.HEAD_TOP_MIN).passed
    assert check(tags(), EXPECT, 0.20).passed
    # Tight top margin alone passes with a ranking penalty; strong close-up + tight top fails.
    tight = check(tags(), EXPECT, 0.0)
    roomy = check(tags(), EXPECT, 0.03)
    assert tight.passed and tight.score < roomy.score
    cropped_closeup = check(tags(**{"close-up": qc.CLOSEUP_CROP_THRESHOLD}), EXPECT, 0.0)
    assert (
        not cropped_closeup.passed and "close-up head cropped at top" in cropped_closeup.failures[0]
    )
    r = check(tags(), EXPECT, 0.30)
    assert not r.passed and "head starts 30% down" in r.failures[0]
    assert not check(tags(), EXPECT, None).passed


def test_kit_pattern_and_logos_are_not_checked() -> None:
    t = tags(logo=0.9, english_text=0.9, clothes_writing=0.9)  # no shirt colour either
    assert check(t, EXPECT, 0.03).passed


def test_score_prefers_traits_and_tight_framing() -> None:
    plain = check(tags(), EXPECT, 0.03)
    traits = check(tags(ponytail=0.9, glasses=0.9, red_shirt=0.9, white_shirt=0.8), EXPECT, 0.03)
    wide = check(tags(cowboy_shot=0.9), EXPECT, 0.03)
    closeup = check(tags(**{"close-up": 0.9}), EXPECT, 0.03)
    assert traits.score > plain.score > wide.score
    assert plain.score > closeup.score
    assert traits.traits["accessory"] == pytest.approx(0.9)
    assert traits.traits["shirt colour 2"] == pytest.approx(0.8)
    face_expect = expectation(SHEET, KIT, framing="face")
    assert face_expect.rank["framing"] == frozenset({"portrait", "upper body"})


def _result(passed: bool, score: float) -> CheckResult:
    return CheckResult(passed, () if passed else ("x",), "general", 0.9, score, {}, 0.0)


def test_best_never_picks_a_failed_candidate() -> None:
    assert best([_result(False, 9.0), _result(True, 1.0), _result(True, 2.0)]) == 2
    assert best([_result(False, 9.0), _result(False, 1.0)]) is None
    assert best([_result(True, 2.0), _result(True, 2.0)]) == 0  # ties: first
    assert best([]) is None


def figure(top: float, size: int = 1024, bg: tuple[int, int, int] = (200, 200, 205)) -> Image.Image:
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    y = int(top * size)
    draw.ellipse((size * 0.38, y, size * 0.62, y + size * 0.24), fill=(240, 205, 180))
    draw.rectangle((size * 0.2, y + size * 0.25, size * 0.8, size), fill=(30, 60, 160))
    return img


@pytest.mark.parametrize("top", [0.0, 0.05, 0.12, 0.3, 0.5])
def test_head_top_finds_the_figure(top: float) -> None:
    found = head_top(figure(top))
    assert found is not None and abs(found - top) < 0.02


def test_head_top_on_an_empty_picture() -> None:
    assert head_top(Image.new("RGB", (512, 512), (128, 128, 128))) is None


def test_check_result_json_keeps_tags_and_probes() -> None:
    t = tags(child=0.2)
    data = check(t, EXPECT, 0.031).to_json(t)
    assert data["passed"] and data["rating"] == "general"
    assert data["probes"]["child"] == 0.2 and data["head_top"] == 0.031
    assert "solo" in data["tags"]


def test_threshold_is_the_recipe_value() -> None:
    assert qc.TAG_THRESHOLD == 0.35
    assert set(qc.FORBIDDEN_TAGS) == {"multiple views", "multiple girls", "2girls", "no humans"}
    assert replace(EXPECT, rank={}).rank == {}


@pytest.mark.parametrize("tag", ["midriff", "navel", "crop top", "cleavage", "see-through"])
def test_content_tags_fail_even_when_rated_general(tag: str) -> None:
    t = tags(**{tag.replace(" ", "_"): 0.5})
    assert t.rating == "general"
    r = check(t, EXPECT, 0.03)
    assert not r.passed and r.failures == (f"content: {tag}",)
    assert check(tags(**{tag.replace(" ", "_"): 0.3}), EXPECT, 0.03).passed  # below 0.35


@pytest.mark.parametrize("kind", BACKDROPS)
@pytest.mark.parametrize("top", [0.0, 0.05, 0.15, 0.3])
def test_head_top_on_every_backdrop(kind: str, top: float) -> None:
    """A gradient or two-tone backdrop (shoot.py) is backdrop: the head is found where it is."""
    found = head_top(figure_on(224, 288, top=top, kind=kind))
    assert found is not None and abs(found - top) <= 0.02, (kind, top, found)
    assert head_top(backdrop(224, 288, kind)) is None


# --- the men's check (user, 2026-11-20; Phase 15h) ----------------------------------------------

MAN = ManSheet(
    look="northern european",
    skin="fair",
    hair_colour="blond",
    hair_style="side parting",
    facial_hair="full beard",
    eye_colour="blue",
    expression="serious",
    greying_from=40,
    glasses=False,
    base_seed=5,
)
MAN_EXPECT = man_expectation(MAN, 30, KIT)


def man_tags(rating: str = "general", **extra: float) -> TagResult:
    ratings = {"general": 0.1, "sensitive": 0.05, "questionable": 0.01, "explicit": 0.0}
    ratings[rating] = 0.9
    base = {"solo": 0.98, "1boy": 0.99}
    base.update({k.replace("_", " "): v for k, v in extra.items()})
    return TagResult(ratings, base)


def test_the_mens_check_is_the_one_approved() -> None:
    assert qc.MAN_CONTENT_TAGS == ("topless male", "shirtless", "male underwear")
    assert qc.MAN_REQUIRED_TAGS == ("solo", "1boy")
    assert set(qc.MAN_FORBIDDEN_TAGS) == {
        "1girl", "multiple boys", "2boys", "multiple views", "no humans",
    }  # fmt: skip
    assert qc.REQUIRED_TAGS == ("solo", "1girl")
    assert not set(qc.MAN_CONTENT_TAGS) & set(qc.CONTENT_TAGS)
    assert not EXPECT.man and MAN_EXPECT.man


def test_a_man_needs_no_hair_or_eye_colour_and_ranks_by_hair_and_facial_hair() -> None:
    assert MAN_EXPECT.rank["hair_colour"] == {"blonde hair"}
    assert MAN_EXPECT.rank["facial_hair"] == {"beard", "facial hair"}
    assert {"shirt colour 1", "shirt colour 2"} <= set(MAN_EXPECT.rank)
    r = check(man_tags(), MAN_EXPECT, 0.03)
    assert r.passed and r.failures == ()
    better = check(man_tags(blonde_hair=0.9, beard=0.8), MAN_EXPECT, 0.03)
    assert better.passed and better.score > r.score
    # As drawn at his age: grey later, no beard on a boy; a shaved head ranks no colour.
    old = man_expectation(MAN, 60, KIT)
    assert old.rank["hair_colour"] == {"grey hair", "white hair"}
    assert "facial_hair" not in man_expectation(MAN, 17, KIT).rank
    shaved = man_expectation(replace(MAN, hair_style="shaved"), 30, KIT)
    assert "hair_colour" not in shaved.rank


@pytest.mark.parametrize(
    "extra,failure",
    [
        ({"1boy": 0.1}, "not one man: no 1boy"),
        ({"solo": 0.1}, "not one man: no solo"),
        ({"1girl": 0.6}, "not one man: 1girl"),
        ({"multiple_boys": 0.5}, "not one man: multiple boys"),
        ({"2boys": 0.5}, "not one man: 2boys"),
        ({"multiple_views": 0.5}, "not one man: multiple views"),
        ({"no_humans": 0.5}, "not one man: no humans"),
    ],
)
def test_one_man_alone(extra: dict[str, float], failure: str) -> None:
    r = check(man_tags(**extra), MAN_EXPECT, 0.03)
    assert not r.passed and r.failures == (failure,)


@pytest.mark.parametrize("tag", [*qc.CONTENT_TAGS, *qc.MAN_CONTENT_TAGS])
def test_a_mans_content_tags_fail_even_when_rated_general(tag: str) -> None:
    t = man_tags(**{tag.replace(" ", "_"): 0.5})
    assert t.rating == "general"
    r = check(t, MAN_EXPECT, 0.03)
    assert not r.passed and r.failures == (f"content: {tag}",)
    assert check(man_tags(**{tag.replace(" ", "_"): 0.3}), MAN_EXPECT, 0.03).passed


@pytest.mark.parametrize("rating", ["sensitive", "questionable", "explicit"])
def test_a_man_must_be_rated_general(rating: str) -> None:
    r = check(man_tags(rating), MAN_EXPECT, 0.03)
    assert not r.passed and r.failures[0].startswith(f"rated {rating}")


def test_a_mans_head_position_is_checked_as_a_womans() -> None:
    assert check(man_tags(), MAN_EXPECT, qc.HEAD_TOP_MAX).passed
    low = check(man_tags(), MAN_EXPECT, 0.25)
    assert not low.passed and low.failures == ("head starts 25% down the picture",)
    assert check(man_tags(), MAN_EXPECT, None).failures == (
        "no figure found against the background",
    )


def test_the_womens_check_is_unchanged_for_shirtless_or_a_boy() -> None:
    """The men's content tags are not added to the women's check (user, 2026-11-20)."""
    assert check(tags(shirtless=0.5), EXPECT, 0.03).passed
    boy = check(man_tags(), EXPECT, 0.03)
    assert not boy.passed and boy.failures == ("not one girl: no 1girl",)


PHOTO_EXPECT = expectation(SHEET, KIT, photo=True)


@pytest.mark.parametrize("one", [{"1girl": 0.99}, {"1girl": 0.1, "1boy": 0.9}, {"1boy": 0.6}])
def test_a_photo_woman_read_as_one_boy_passes(one: dict[str, float]) -> None:
    """The anime tagger reads a photo of a woman with short hair as one boy; on a photo model
    `1boy` stands in for `1girl` (user, 2026-12-01). The anime women's check is unchanged."""
    ratings = {"general": 0.9, "sensitive": 0.05, "questionable": 0.01, "explicit": 0.0}
    read = TagResult(ratings, {"solo": 0.95, **one})
    assert check(read, PHOTO_EXPECT, 0.03).passed
    assert check(read, EXPECT, 0.03).passed == ("1girl" in read.tags and read.tags["1girl"] > 0.35)
    assert not EXPECT.one_boy_counts and PHOTO_EXPECT.one_boy_counts


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"1girl": 0.1}, "not one girl: no 1girl"),
        ({"solo": 0.1, "1boy": 0.9}, "not one girl: no solo"),
        ({"1boy": 0.9, "multiple_boys": 0.5}, "not one girl: multiple boys"),
        ({"2boys": 0.5}, "not one girl: 2boys"),
        ({"2girls": 0.5}, "not one girl: 2girls"),
    ],
)
def test_a_photo_woman_is_still_one_person(change: dict[str, float], failure: str) -> None:
    r = check(tags(**change), PHOTO_EXPECT, 0.03)
    assert not r.passed and r.failures == (failure,)


@pytest.mark.parametrize("tag", qc.CONTENT_TAGS)
def test_a_photo_woman_read_as_a_boy_keeps_the_content_check(tag: str) -> None:
    r = check(tags(**{"1girl": 0.1, "1boy": 0.9, tag: 0.5}), PHOTO_EXPECT, 0.03)
    assert not r.passed and r.failures == (f"content: {tag}",)
    assert not check(tags("sensitive", **{"1girl": 0.1, "1boy": 0.9}), PHOTO_EXPECT, 0.03).passed


@pytest.mark.parametrize(
    ("expect", "subject", "content_tag"),
    [
        (expectation(SHEET, KIT, enforce_content=False), "1girl", "cleavage"),
        (expectation(SHEET, KIT, photo=True, enforce_content=False), "1boy", "cleavage"),
        (man_expectation(MAN, 30, KIT, enforce_content=False), "1boy", "shirtless"),
    ],
    ids=["woman", "photo-woman", "man"],
)
def test_optional_content_check_preserves_portrait_quality_and_tagger_data(
    expect: qc.Expectation, subject: str, content_tag: str
) -> None:
    detected = {"solo": 0.98, subject: 0.99, content_tag: 0.85}
    sensitive = TagResult({"general": 0.25, "sensitive": 0.82}, detected)
    general = TagResult({"general": 0.99, "sensitive": 0.01}, detected)
    result = check(sensitive, expect, 0.03)
    assert result.passed and result.failures == ()
    assert result.score == check(general, expect, 0.03).score
    stored = result.to_json(sensitive)
    assert stored["rating"] == "sensitive" and stored["p_general"] == 0.25
    assert stored["ratings"] == sensitive.ratings and stored["tags"][content_tag] == 0.85

    two = TagResult(sensitive.ratings, {**detected, "multiple views": 0.95})
    assert "multiple views" in check(two, expect, 0.03).failures[0]
    assert check(sensitive, expect, 0.3).failures == ("head starts 30% down the picture",)


WOMAN_V2 = sample_sheet("qc", 17, 1, palette_mode="free")
MAN_V2 = sample_man_sheet("qc", 17, 1, palette_mode="free")
assert isinstance(WOMAN_V2, CharacterSheetV2) and isinstance(MAN_V2, ManSheetV2)


@pytest.mark.parametrize(
    ("swatch_id", "alias"),
    [
        ("stylized.5.7", "colored inner hair"),
        ("stylized.1.7", "streaked hair"),
        ("stylized.1.8", "gradient hair"),
        ("free.aqua.1.split", "split-color hair"),
        ("free.aqua.1.solid", None),
    ],
)
@pytest.mark.parametrize("photo", [False, True])
def test_only_visible_swatch_accents_break_ties(
    swatch_id: str, alias: str | None, photo: bool
) -> None:
    mode = swatch_id.split(".")[0]
    identity = replace(WOMAN_V2.appearance, swatch_id=swatch_id, palette_mode=mode, base_cut="bob")
    woman = replace(WOMAN_V2, appearance=identity)
    man = replace(MAN_V2, appearance=identity, hair_style="side parting")
    expected = {alias} if alias and (mode == "free" or not photo) else None
    assert expectation(woman, KIT, photo=photo).tiebreak.get("hair_accent") == expected
    assert man_expectation(man, 20, KIT, photo=photo).tiebreak.get("hair_accent") == expected


def test_hair_accents_follow_actual_age_and_shaving() -> None:
    identity = replace(MAN_V2.appearance, base_cut="undercut", swatch_id="free.grey.1.split")
    man = replace(MAN_V2, appearance=identity, hair_colour="grey", hair_style="undercut")
    grey_at = man.greying_from + GREY_AFTER_YEARS
    assert man_expectation(man, grey_at - 1, KIT).tiebreak["hair_accent"] == {"split-color hair"}
    assert "hair_accent" not in man_expectation(man, grey_at, KIT).tiebreak

    bald = replace(identity, base_cut="bald", hair_family=None)
    shaved = replace(man, appearance=bald, hair_style="shaved")
    assert "hair_accent" not in man_expectation(shaved, 20, KIT).tiebreak
    assert "hair_accent" not in expectation(replace(WOMAN_V2, appearance=bald), KIT).tiebreak


@pytest.mark.parametrize(
    ("primary", "iris", "pupil", "art", "grounded"),
    [
        ("aqua", "plain", "slit", {"aqua eyes", "slit pupils"}, set()),
        ("purple", "heterochromia", "plain", {"purple eyes", "heterochromia"}, {"heterochromia"}),
        ("grey", "plain", "ringed", {"grey eyes"}, {"grey eyes"}),
        ("dark brown", "plain", "plain", set(), set()),
        ("amber", "plain", "plain", set(), set()),
        ("golden", "gradient", "plain", set(), set()),
    ],
)
def test_eye_evidence_respects_the_rendered_gender_and_model(
    primary: str, iris: str, pupil: str, art: set[str], grounded: set[str]
) -> None:
    for mode, solid in (("free", "free.grey.1.solid"), ("stylized", "stylized.6.1")):
        identity = replace(
            WOMAN_V2.appearance,
            palette_mode=mode,
            swatch_id=solid,
            eye_primary=primary,
            eye_secondary="blue" if iris == "heterochromia" else None,
            iris_effect=iris,
            pupil_shape=pupil,
        )
        woman = replace(WOMAN_V2, appearance=identity)
        man = replace(MAN_V2, appearance=identity)
        for expect, wanted in (
            (expectation(woman, KIT), art),
            (expectation(woman, KIT, photo=True), grounded),
            (man_expectation(man, 30, KIT), art if mode == "free" else grounded),
            (man_expectation(man, 30, KIT, photo=True), grounded),
        ):
            assert frozenset().union(*expect.tiebreak.values()) == wanted


@pytest.mark.parametrize(
    ("crop", "gesture", "alias"),
    [
        ("upper", "raised_fist", "raised fist"),
        ("upper", "crossed", "crossed arms"),
        ("waist", "hips", "hands on own hips"),
        ("waist", "behind", "arms behind back"),
        ("upper", "ball", "holding ball"),
        ("bust", "v", "v"),
        ("bust", "thumbs_up", "thumbs up"),
        ("upper", "wave", "waving"),
        ("upper", "collar", None),
        ("upper", "towel", None),
        ("bust", "hair_tuck", None),
        ("bust", "adjust_glasses", None),
        ("face", "none", None),
    ],
)
def test_shot_tiebreak_uses_only_selected_gesture_aliases(
    crop: str, gesture: str, alias: str | None
) -> None:
    shot = ResolvedShot(crop, gesture=gesture, orientation="three_quarter", gaze="away")
    for expect in (expectation(SHEET, KIT, shot=shot), man_expectation(MAN, 30, KIT, shot=shot)):
        assert expect.tiebreak == ({"gesture": {alias}} if alias else {})


@pytest.mark.parametrize("prop", ["microphone", "notebook", "clipboard"])
def test_held_prop_aliases_count_as_one_group(prop: str) -> None:
    shot = ResolvedShot("upper", role="media", prop=prop)
    for expect in (expectation(SHEET, KIT, shot=shot), man_expectation(MAN, 30, KIT, shot=shot)):
        assert expect.tiebreak == {"prop": {prop, f"holding {prop}"}}


@pytest.mark.parametrize("shot", [None, ResolvedShot("face")])
def test_optional_face_evidence_keeps_existing_scores_checks_and_json(
    shot: ResolvedShot | None,
) -> None:
    identity = replace(
        WOMAN_V2.appearance, eye_primary="aqua", pupil_shape="slit", iris_effect="plain"
    )
    woman = replace(WOMAN_V2, eye_colour="blue", appearance=identity)
    man = replace(MAN_V2, appearance=identity)
    for expect, subject in (
        (expectation(woman, KIT, framing="face", shot=shot), tags),
        (man_expectation(man, 30, KIT, shot=shot), man_tags),
    ):
        assert "pupil_shape" in expect.tiebreak and "gesture" not in expect.tiebreak
        original = replace(expect, tiebreak={})
        missing = check(subject(), expect, 0.03)
        assert missing.passed and missing.tiebreak == 0
        for read in (subject(), subject(aqua_eyes=0.78, slit_pupils=0.8), subject(solo=0)):
            # Aqua already contributes to the woman's legacy blue-eye rank.
            result = check(read, expect, 0.03)
            baseline = check(read, original, 0.03)
            assert replace(result, tiebreak=0.0) == baseline
            assert result.to_json(read) == baseline.to_json(read)
            assert "tiebreak" not in result.to_json()


def test_best_uses_mean_optional_evidence_after_an_exact_passing_score_tie() -> None:
    identity = replace(
        WOMAN_V2.appearance,
        swatch_id="free.blue.1.inner",
        base_cut="bob",
        eye_primary="brown",
        iris_effect="plain",
        pupil_shape="plain",
    )
    shot = ResolvedShot("upper", role="media", prop="microphone")
    expect = expectation(replace(WOMAN_V2, appearance=identity), KIT, shot=shot)
    missing = check(tags(), expect, 0.03)
    matched = check(
        tags(colored_inner_hair=0.2, holding_microphone=0.4, microphone=0.8), expect, 0.03
    )
    assert matched.tiebreak == pytest.approx((0.2 + 0.8) / 2)
    assert missing.score == matched.score and missing.traits == matched.traits
    assert best([missing, matched, matched]) == 1
    assert best([replace(missing, score=matched.score + 1e-12), matched]) == 0
    assert best([missing, replace(matched, passed=False)]) == 0


@pytest.mark.parametrize("tag", qc.RAISED_ARM_TAGS + qc.SEATED_TAGS)
def test_match_pose_tags_only_reject_at_threshold(tag):
    from kitshot.render.framing import Framing

    framing = Framing(0.25, 0.35)
    assert check(tags(**{tag: 0.349}), EXPECT, 0.0, match_framing=framing).passed
    result = check(tags(**{tag: 0.35}), EXPECT, 0.0, match_framing=framing)
    assert not result.passed and tag in result.failures[0]
    assert result.head_top == 0.25
    assert check(tags(**{tag: 0.35}), EXPECT, 0.05).passed
    assert not check(tags(nude=0.99), EXPECT, 0.0, match_framing=framing).passed
