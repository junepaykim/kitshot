"""What my club's staff wear. The content tests here guard AGENTS.md hard rule 3."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

import pytest

from kitshot.core.age import WORDINGS
from kitshot.core.kit_values import BAG_PROPS, CROPS, Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import (
    CONTENT_NEGATIVE,
    CONTENT_POSITIVE,
    QUALITY,
    STAFF_NEGATIVE,
    STAFF_POSITIVE,
    YOUNG_NEGATIVE,
    build_prompt,
)
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.shoot import MEDIA_ROLE, pick_backdrop, shot_crop
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import POSE, CharacterSheet, sample_sheet
from kitshot.core.wardrobe import (
    _AGENT_LOOKS,
    HELD_PROPS,
    LOOKS,
    MEDIA_POSES,
    MEDIA_ROLES,
    PROPS,
    ROLES,
    Outfit,
    PreviousOutfit,
    Role,
    accent_colour,
    dress,
    media_pose,
    outfit_for,
    role_for,
    seniority,
    shot_role,
    staff_shot_for,
    track_jacket_words,
)
from kitshot.datasource.kits import load_kits
from kitshot.render.quality_checks import expectation

COLCHESTER = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
RED = Kit(shirt=("red",), shorts="white")
SHEET = CharacterSheet(
    hair_colour="black",
    hair_style="long",
    fringe="blunt",
    eye_colour="brown",
    eye_shape="gentle",
    skin="light",
    accessory="none",
    mark="none",
    expression="serious",
    height="average",
    build="average",
    base_seed=7,
)

# Words no staff look or prop may carry: they would show skin or put the playing kit back.
FORBIDDEN = (
    "short sleeves",
    "sleeveless",
    "unzipped",
    "unbuttoned",
    "open shirt",
    "crop",
    "tank top",
    "shorts",
    "skirt",
    "soccer",
    "jersey",
    "sleeves rolled up",
    *(t.strip() for t in CONTENT_NEGATIVE.split(",")),
)


@pytest.mark.parametrize(
    ("job", "role"),
    [
        # fmsave's named jobs (StaffJob), as staff_job() words them, and the human manager.
        ("coach", "coach"),
        ("chairperson", "director"),
        ("director", "director"),
        ("managing director", "director"),
        ("director of football", "director"),
        ("physio", "medical"),
        ("scout", "scout"),
        ("manager", "manager"),
        ("assistant manager", "manager"),
        ("goalkeeping coach", "coach"),
        ("chief doctor", "doctor"),
        ("head of sports science", "medical"),
        ("sports scientist", "medical"),
        ("head physio", "medical"),
        ("performance analyst", "analyst"),
        ("head of youth development", "coach"),
        ("technical director", "director"),
        ("manager (you)", "manager"),
        # Jobs fmsave does not name yet, matched by their words.
        ("chief scout", "scout"),
        ("recruitment analyst", "analyst"),
        ("loan manager", "director"),
        ("fitness coach", "coach"),
        ("club doctor", "doctor"),
        (None, "staff"),
        ("kit man", "staff"),
    ],
)
def test_role_for_each_job(job: str | None, role: str) -> None:
    assert role_for(job) == role


def test_seniority_from_title_and_age() -> None:
    assert seniority("head physio", 30) == "senior"
    assert seniority("chief doctor", None) == "senior"
    assert seniority("technical director", 33) == "senior"
    assert seniority("chairperson", 72) == "senior"
    assert seniority("coach", 50) == "senior"
    assert seniority("coach", 49) is None
    assert seniority("coach", 35) is None
    assert seniority("coach", 34) == "young"
    assert seniority(None, None) is None


def test_every_role_names_known_looks_and_props() -> None:
    for name, role in ROLES.items():
        assert set(role.looks) <= set(LOOKS), name
        assert set(role.props) <= set(PROPS), name
        assert all(w > 0 for w in (*role.looks.values(), *role.props.values())), name


def test_look_templates_are_consistent() -> None:
    for name, look in LOOKS.items():
        fields = set(re.findall(r"{(\w+)}", look.words))
        assert fields <= {"tone", "club", "accent", "jacket"}, name
        assert ("tone" in fields) == bool(look.tones), name
        assert not {"club", "accent"} <= fields, name  # one club colour per look
        assert bool(look.colour_on) == bool(fields & {"club", "accent"}), name
        assert look.lean in (None, "senior", "young"), name
        assert look.tags, name


def test_garment_capabilities_follow_each_ensemble_into_the_outfit() -> None:
    # Pockets, accessible collar, training attire. The blazer over a turtleneck
    # has pockets, but there is no shirt collar to straighten.
    groups = {
        (True, True, True): ("track jacket", "polo and jacket", "bench coat"),
        (False, True, True): ("half-zip", "polo shirt"),
        (True, False, True): ("hoodie and vest", "training vest"),
        (True, True, False): (
            "suit and tie",
            "three-piece suit",
            "open-collar blazer",
            "overcoat and suit",
            "blazer and shirt",
            "trench coat",
            "field jacket",
            "lab coat and tie",
            "lab coat and knit",
            "press trench coat",
            "double-breasted suit",
            "pinstripe suit",
            "monochrome suit",
            "corduroy jacket",
        ),
        (True, False, False): (
            "turtleneck and blazer",
            "monochrome turtleneck suit",
            "wool coat",
            "luxury suede jacket",
            "leather jacket and knit",
            "suede bomber",
            "casual checked blazer",
        ),
        (False, True, False): (
            "shirt and knit",
            "cardigan",
            "press cardigan",
            "knitted polo",
            "zip cardigan",
        ),
    }
    expected = {name: flags for flags, names in groups.items() for name in names}
    assert expected.keys() == LOOKS.keys()
    for name, look in LOOKS.items():
        outfit = dress(RED, "staff", name)
        assert (look.has_pockets, look.has_collar, look.training_attire) == expected[name]
        assert (outfit.has_pockets, outfit.has_collar, outfit.training_attire) == expected[name]
    plain = Outfit("staff", "custom", "none", "sweater", False)
    assert not any((plain.has_pockets, plain.has_collar, plain.training_attire))


@pytest.mark.parametrize(
    ("crop", "hidden"),
    [
        (
            "face",
            {"notebook", "clipboard", "microphone", "smartphone", "portfolio", "wristwatch"}
            | BAG_PROPS,
        ),
        ("bust", {"notebook", "clipboard", "portfolio", "wristwatch"} | BAG_PROPS),
        ("upper", {"wristwatch"}),
        ("waist", set()),
    ],
)
def test_outfit_words_include_only_frameable_props(crop: str, hidden: set[str]) -> None:
    base = dress(RED, "staff", "cardigan").text
    for prop, option in PROPS.items():
        outfit = dress(RED, "staff", "cardigan", prop)
        expected = base if prop in hidden or not option.words else f"{base}, {option.words}"
        assert outfit.words(crop=crop) == expected
        assert outfit.words(headshot=True, crop=crop) == expected
        custom = replace(outfit, custom="blue suit, wristwatch")
        assert custom.words(crop=crop) == custom.custom


def test_face_crop_removes_dress_length_and_respects_legacy_headshot() -> None:
    outfit = Outfit(
        "staff", "dress", "clipboard", "jacket, knee-length dress, holding clipboard", False
    )
    assert outfit.words(crop="face") == outfit.words(headshot=True) == "jacket"
    assert outfit.words(crop="waist") == outfit.words() == outfit.text


@pytest.mark.parametrize("crop", CROPS)
def test_manager_wristwatch_is_selected_and_ranked_only_at_the_waist(crop: str) -> None:
    # This manager's original prop draw selects the watch.
    args = (RED, "manager", 40, 5, 1)
    assert outfit_for(*args).prop == "wristwatch"
    outfit = outfit_for(*args, crop=crop)
    expected = "wristwatch" if crop == "waist" else "none"
    assert outfit.prop == expected
    assert ("wristwatch" in outfit.words()) == (crop == "waist")
    assert outfit.rank_tags().get("prop", frozenset()) == PROPS[expected].tags


def test_unknown_outfit_crops_are_rejected() -> None:
    with pytest.raises(ValueError, match="crop"):
        dress(RED, "staff", "cardigan").words(crop="wide")
    with pytest.raises(ValueError, match="crop"):
        outfit_for(RED, "journalist", 34, 4, 1, crop="")


@pytest.mark.parametrize("job", ["journalist", "press officer", "manager", "chief doctor"])
def test_outfit_substitutes_only_incompatible_props_before_dressing(job: str) -> None:
    for seed in range(64):
        original = outfit_for(RED, job, 40, seed, 2)
        for crop in CROPS:
            outfit = outfit_for(RED, job, 40, seed, 2, crop=crop)
            assert outfit == outfit_for(RED, job, 40, seed, 2, crop=crop)
            assert (outfit.look, outfit.tone) == (original.look, original.tone)
            if original.words(crop=crop) == original.text:
                assert outfit == original
            else:
                assert outfit.prop != original.prop
                assert PROPS[original.prop].words not in outfit.text
            assert outfit.prop in ROLES[outfit.role].props
            assert outfit.words(crop=crop) == outfit.text
            assert outfit.rank_tags().get("prop", frozenset()) == PROPS[outfit.prop].tags


def test_no_frameable_role_prop_falls_back_to_no_prop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ROLES, "journalist", Role({"press cardigan": 1}, {"notebook": 1}))
    outfit = outfit_for(RED, "journalist", 40, 7, 2, crop="bust")
    assert outfit.prop == "none" and "prop" not in outfit.rank_tags()


def test_no_look_or_prop_shows_skin_or_the_playing_kit() -> None:
    texts = [p.words for p in PROPS.values()]
    for name, look in LOOKS.items():
        for tone in look.tones or (None,):
            texts.append(dress(COLCHESTER, "staff", name, tone=tone).words())
    for text in texts:
        for word in FORBIDDEN:
            # At the start of a word: "crop" is a cropped top, not the "crop" in "microphone".
            assert not re.search(rf"\b{word}", text), (word, text)


def test_same_inputs_same_outfit_and_pictures_vary() -> None:
    a = outfit_for(COLCHESTER, "coach", 30, 1234, 1)
    assert a == outfit_for(COLCHESTER, "coach", 30, 1234, 1)
    looks = {outfit_for(COLCHESTER, "coach", 30, 1234, v).look for v in range(1, 30)}
    assert len(looks) >= 4


@pytest.mark.parametrize(
    "job",
    [
        "manager",
        "coach",
        "analyst",
        "director",
        "scout",
        "doctor",
        "physio",
        "journalist",
        "press officer",
        "personal assistant",
        None,
    ],
)
def test_seasonal_look_excludes_the_current_picture(job: str | None) -> None:
    for seed in range(20):
        original = outfit_for(RED, job, 45, seed, 3)
        previous = PreviousOutfit(3)
        for version in (5, 6, 8):
            chosen = outfit_for(RED, job, 45, seed, version, previous=previous)
            assert chosen.look != original.look
            assert chosen == outfit_for(RED, job, 45, seed, version, previous=previous)
            previous = PreviousOutfit(version, chosen.look, chosen.tone)
            original = chosen


def test_single_look_varies_its_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ROLES, "coach", Role({"field jacket": 1}, {"none": 1}))
    original = outfit_for(RED, "coach", 45, 18, 1)
    for version in range(2, 10):
        previous = PreviousOutfit(version - 1, original.look, original.tone)
        chosen = outfit_for(RED, "coach", 45, 18, version, previous=previous)
        assert chosen.tone != original.tone and chosen.look == original.look
        original = chosen


def test_roles_keep_to_their_looks() -> None:
    for seed in range(200):
        assert outfit_for(RED, "director of football", 60, seed, 1).sporty is False
        assert outfit_for(RED, "coach", 40, seed, 1).look in ROLES["coach"].looks
        doctor = outfit_for(RED, "chief doctor", 45, seed, 1)
        assert doctor.look in ROLES["doctor"].looks
        assert doctor.prop in ROLES["doctor"].props


def test_seniority_shifts_the_looks() -> None:
    def senior_share(age: int) -> float:
        looks = Counter(outfit_for(RED, "manager", age, seed, 1).look for seed in range(600))
        return sum(n for look, n in looks.items() if LOOKS[look].lean == "senior") / 600

    assert senior_share(60) > senior_share(40) + 0.1


def test_track_jacket_in_the_home_colours() -> None:
    assert track_jacket_words(COLCHESTER) == "blue and white track jacket"
    sleeves = Kit(shirt=("red", "white"), pattern="sleeves", shorts="white", trim="black")
    assert track_jacket_words(sleeves) == "red track jacket, white sleeves, black trim"
    hoops = Kit(shirt=("navy", "sky"), pattern="hoops", shorts="navy")
    assert track_jacket_words(hoops) == "navy blue and light blue track jacket"
    jacket = dress(COLCHESTER, "coach", "track jacket", "whistle")
    assert jacket.words() == "blue and white track jacket, whistle around neck"
    assert jacket.rank_tags() == {
        "outfit": frozenset({"track jacket"}),
        "jacket colour 1": frozenset({"blue jacket"}),
        "jacket colour 2": frozenset({"white jacket"}),
        "prop": frozenset({"whistle", "whistle around neck"}),
    }


def test_necktie_and_scarf_take_a_colour_that_shows() -> None:
    assert accent_colour(RED) == "red"
    assert accent_colour(Kit(shirt=("white", "red"), pattern="sleeves", shorts="red")) == "red"
    assert accent_colour(Kit(shirt=("white",), shorts="black", trim="black")) == "black"
    assert accent_colour(Kit(shirt=("white",), shorts="black")) == "navy"
    suit = dress(Kit(shirt=("white", "claret"), pattern="sleeves", shorts="white"), "director",
                 "suit and tie", tone="grey")  # fmt: skip
    assert suit.words() == "grey suit, white collared shirt, dark red necktie"
    assert suit.rank_tags()["club colour"] == frozenset({"red necktie"})


def test_fallback_club_is_dressed() -> None:
    kits = load_kits()
    home, source = kits.kit_for(999, goalkeeper=False)
    assert source == "fallback"
    for job in ("coach", "director", "chief doctor", None):
        assert outfit_for(home, job, 40, 5, 1).words()


def test_unknown_tone_is_an_error() -> None:
    with pytest.raises(ValueError):
        dress(RED, "director", "suit and tie", tone="pink")


@pytest.mark.parametrize("wording", sorted(WORDINGS))
def test_staff_prompts_keep_the_content_rule(wording: str) -> None:
    for name, look in LOOKS.items():
        for prop in PROPS:
            outfit = dress(RED, "staff", name, prop)
            p = build_prompt(SHEET, wording, outfit, "crossed")
            assert p.positive.startswith("1girl, safe, solo, ")
            assert p.positive.endswith(QUALITY)
            assert STAFF_POSITIVE in p.positive
            assert CONTENT_POSITIVE not in p.positive and "soccer" not in p.positive
            assert set(CONTENT_NEGATIVE.split(", ")) <= set(p.negative.split(", "))
            assert STAFF_NEGATIVE in p.negative
            assert (YOUNG_NEGATIVE in p.negative) == WORDINGS[wording].young
            # Sportswear is asked for in club sportswear and kept out of smart wear.
            assert ("sportswear" in p.positive) == look.sporty
            assert ("sportswear" in p.negative) == (not look.sporty)


@pytest.mark.parametrize(
    ("framing", "composition", "props_and_pose"),
    [
        (
            "face",
            "upper body, portrait, head and shoulders, centered composition, facing viewer, looking at viewer",
            "",
        ),
        ("varied", "upper body, looking at viewer, standing", "wristwatch, crossed arms, "),
    ],
)
def test_staff_prompt_order(framing: str, composition: str, props_and_pose: str) -> None:
    outfit = dress(RED, "director", "suit and tie", "wristwatch", tone="navy blue")
    p = build_prompt(SHEET, "W06", outfit, "crossed", framing=framing)
    assert p.positive == (
        f"1girl, safe, solo, young adult woman, {composition}, black hair, long hair, straight hair, "
        "blunt bangs, brown eyes, tareme, navy blue suit, white collared shirt, red necktie, "
        f"{props_and_pose}serious, closed mouth, simple background, grey background, long sleeves, "
        "masterpiece, high score, great score, absurdres"
    )
    assert set(
        f"{CONTENT_NEGATIVE}, {STAFF_NEGATIVE}, sportswear, multiple girls".split(", ")
    ) <= set(p.negative.split(", "))


def test_quality_check_ranks_on_the_outfit() -> None:
    outfit = dress(RED, "doctor", "lab coat and tie", "stethoscope")
    rank = expectation(SHEET, outfit).rank
    assert rank["outfit"] == frozenset({"lab coat"})
    assert rank["club colour"] == frozenset({"red necktie"})
    assert rank["prop"] == frozenset({"stethoscope"})
    assert "shirt colour 1" not in rank


# --- journalists and press officers (user, 2026-11-13) ----------------------------------------


def test_media_roles_from_their_titles() -> None:
    assert role_for("journalist") == "journalist"
    assert role_for("press officer") == "press officer"
    assert role_for("head physio") == "medical"  # staff jobs are unchanged


def test_journalists_wear_no_club_colours() -> None:
    for seed in range(300):
        outfit = outfit_for(RED, "journalist", 50, seed, 1)
        assert outfit.role == "journalist" and outfit.look in ROLES["journalist"].looks
        assert not re.search(r"\bred\b", outfit.words()), outfit.words()
        assert not outfit.sporty


def test_press_officers_wear_club_smart_wear() -> None:
    looks = {outfit_for(RED, "press officer", 30, seed, 1).look for seed in range(300)}
    assert looks == set(ROLES["press officer"].looks)
    colours = [outfit_for(RED, "press officer", 30, seed, 1).words() for seed in range(300)]
    assert any(re.search(r"\bred\b", words) for words in colours)


@pytest.mark.parametrize(
    "role", ["personal assistant", "player liaison officer", "supporter spokesperson"]
)
def test_support_role_wears_office_clothes_with_a_calm_pose(role: str) -> None:
    for seed in range(50):
        outfit = outfit_for(RED, role, 38, seed, 1)
        assert outfit.role == role
        assert outfit.look in ROLES["personal assistant"].looks
        assert not outfit.sporty and outfit.prop not in HELD_PROPS
        assert media_pose(outfit, seed, 1) in MEDIA_POSES


def test_a_prop_in_hand_means_no_arm_pose() -> None:
    for seed in range(300):
        outfit = outfit_for(RED, "journalist", 50, seed, 1)
        pose = media_pose(outfit, seed, 1)
        if outfit.prop in HELD_PROPS:
            assert pose == ""
        else:
            assert pose in MEDIA_POSES and pose in POSE
    props = {outfit_for(RED, "journalist", 50, seed, 1).prop for seed in range(300)}
    assert {"notebook", "microphone", "none"} <= props


@pytest.mark.parametrize("job", ["journalist", "press officer", "personal assistant"])
def test_resolved_shot_uses_the_same_frameable_prop_as_the_outfit(job: str) -> None:
    """FEAT-020: every media shot is the upper body, which frames each media prop as rolled."""
    observed = set()
    for seed in range(250):
        crop = shot_crop(seed, 1, framing="varied", role=shot_role(role_for(job)))
        assert crop == "upper"
        rolled = outfit_for(RED, job, 40, seed, 1)
        outfit = outfit_for(RED, job, 40, seed, 1, crop=crop)
        assert outfit.prop == rolled.prop
        shot = staff_shot_for(outfit, seed, 1, role="media", framing="varied")
        assert shot.crop == crop and shot.prop == outfit.prop
        if shot.prop in HELD_PROPS:
            assert shot.gesture == "none"
        observed.add(shot.prop)
    if job == "journalist":
        assert {"notebook", "microphone"} <= observed
    elif job == "press officer":
        assert "clipboard" in observed


def test_every_media_role_takes_the_media_shot() -> None:
    assert MEDIA_ROLES == {
        "journalist",
        "press officer",
        "personal assistant",
        "player liaison officer",
        "supporter spokesperson",
        "agent",
        "intermediary",
    }
    for job in MEDIA_ROLES:
        assert shot_role(role_for(job)) == "media"
    assert shot_role("manager", manager=True) == "manager"
    assert shot_role("coach") == shot_role("manager") == "staff"


def test_media_prompts_keep_the_content_rule() -> None:
    for seed in range(60):
        outfit = outfit_for(RED, "journalist", 50, seed, 1)
        for wording in ("W04", "W05", "W09"):
            p = build_prompt(SHEET, wording, outfit, media_pose(outfit, seed, 1))
            assert p.positive.startswith("1girl, safe, solo, ")
            assert STAFF_POSITIVE in p.positive and STAFF_NEGATIVE in p.negative
            assert set(CONTENT_NEGATIVE.split(", ")) <= set(p.negative.split(", "))
            assert "soccer" not in p.positive and ", ," not in p.positive


def test_media_backdrops_avoid_only_the_colours_the_clothes_show() -> None:
    """FEAT-020: a journalist's neutral clothes leave the club colours free; a press officer
    in club colours keeps clear of them; a grey or navy tone near the head is avoided."""
    blue = Kit(shirt=("blue", "white"))
    assert dress(blue, "journalist", "press cardigan", tone="beige").backdrop_families() == set()
    assert dress(blue, "journalist", "open-collar blazer", tone="grey").backdrop_families() == {
        "grey"
    }
    # Dark navy stands apart from grey and blue-grey (FEAT-020 follow-up).
    assert (
        dress(blue, "journalist", "turtleneck and blazer", tone="navy blue").backdrop_families()
        == set()
    )
    navy = Kit(shirt=("navy", "white"))
    assert dress(navy, "press officer", "polo shirt").backdrop_families() == {"white"}
    assert dress(blue, "press officer", "polo shirt").backdrop_families() == {"blue", "white"}
    assert dress(
        blue, "personal assistant", "blazer and shirt", tone="black"
    ).backdrop_families() == {
        "blue",
        "white",
        "black",
    }


def test_a_journalist_wears_a_press_pass_in_about_two_fifths_of_pictures() -> None:
    """FEAT-020 follow-up: the press pass is worn besides the prop, notebook or microphone
    included, so it is not one prop among the others."""
    outfits = [outfit_for(RED, "journalist", 40, seed, 1) for seed in range(4_000)]
    worn = [o for o in outfits if o.press_pass]
    assert 0.37 <= len(worn) / len(outfits) <= 0.43
    assert all(o.prop != "lanyard" for o in outfits)
    assert {"notebook", "microphone"} <= {o.prop for o in worn}
    for o in worn[:50]:
        assert "lanyard, id card" in o.words(crop="upper")
        assert dict(o.rank_tags())["press pass"] == PROPS["lanyard"].tags
    held = next(o for o in worn if o.prop == "notebook")
    assert held.text.endswith("lanyard, id card, holding notebook, holding pen")
    assert not any(
        o.press_pass for s in range(300) for o in [outfit_for(RED, "press officer", 40, s, 1)]
    )


# --- agents and intermediaries (FEAT-032) -----------------------------------------------------


@pytest.mark.parametrize("role", AGENT_ROLES)
def test_agent_look_weighting_by_group_and_seniority(role: str) -> None:
    def executive_share(group: str, age: int) -> float:
        looks = Counter(
            outfit_for(None, role, age, seed, 1, group=group).look for seed in range(600)
        )
        assert set(looks) == set(_AGENT_LOOKS)
        return sum(n for look, n in looks.items() if LOOKS[look].lean == "senior") / 600

    a_young = executive_share("a", 30)
    a_mid = executive_share("a", 45)
    a_senior = executive_share("a", 50)
    b_young = executive_share("b", 30)
    b_mid = executive_share("b", 45)
    b_senior = executive_share("b", 50)
    assert a_senior > a_mid > a_young > b_young
    assert b_senior > b_mid > b_young
    assert a_mid > 0.65 and b_mid < 0.35
    assert a_senior > 0.8 and b_young < 0.15


@pytest.mark.parametrize("role", AGENT_ROLES)
def test_agent_outfit_is_off_club_and_crop_safe(role: str) -> None:
    props = set()
    looks = set()
    for seed in range(250):
        upper = outfit_for(None, role, 50, seed, 2, group="a", crop="upper")
        assert upper == outfit_for(RED, role, 50, seed, 2, group="a", crop="upper")
        assert upper == outfit_for(COLCHESTER, role, 50, seed, 2, group="a", crop="upper")
        assert upper.home is None and upper.role == role and not upper.sporty
        assert not upper.press_pass and upper.look in _AGENT_LOOKS
        assert "club colour" not in upper.rank_tags()
        assert upper.words(crop="upper") == upper.text
        assert upper.rank_tags().get("prop", frozenset()) == PROPS[upper.prop].tags
        assert not any(
            word in upper.text for word in ("lanyard", "id card", "microphone", "notebook")
        )
        assert upper.backdrop_families()
        face = outfit_for(None, role, 50, seed, 2, group="a", crop="face")
        assert face.prop == "none" and "prop" not in face.rank_tags()
        assert (face.look, face.tone) == (upper.look, upper.tone)
        shot = staff_shot_for(upper, seed, 2, role=shot_role(upper.role), framing="varied")
        assert shot.crop == "upper" and shot.role == MEDIA_ROLE and shot.standing
        assert shot.prop == upper.prop
        if upper.prop in HELD_PROPS:
            assert shot.gesture == "none"
        elif upper.prop == "wristwatch":
            assert shot.gesture == "crossed"
        props.add(upper.prop)
        looks.add(upper.look)
    assert props == {"smartphone", "wristwatch", "portfolio", "none"}
    assert looks == set(_AGENT_LOOKS)
    with pytest.raises(ValueError, match="off-club"):
        dress(RED, role, "track jacket")
    with pytest.raises(ValueError, match="off-club"):
        dress(None, role, "wool coat", "lanyard")
    assert not dress(None, role, "wool coat", press_pass=True).press_pass


@pytest.mark.parametrize("model", IMAGE_MODELS)
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("role", AGENT_ROLES)
@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize("prop", ["smartphone", "wristwatch", "portfolio", "none"])
def test_agent_prompt_models_share_role_prop_and_content(
    model: str, gender: str, role: str, framing: str, prop: str
) -> None:
    sheet = sample_sheet("agent", 29, 1)
    man = sample_man_sheet("agent", 29, 1) if gender == "man" else None
    outfit = dress(None, role, "monochrome turtleneck suit", prop)
    shot = staff_shot_for(
        outfit, sheet.base_seed, 1, framing=framing, role=shot_role(role), model=model
    )
    backdrop = pick_backdrop(sheet.base_seed, 1, outfit.backdrop_families(), media=True, agent=True)
    prompt = portrait_prompt(
        model,
        gender,
        sheet=sheet,
        man=man,
        wording="W10",
        age=55,
        wear=outfit,
        pose=shot,
        backdrop=backdrop,
        framing=framing,
        shot=shot,
    )
    assert prompt is not None
    text = prompt.positive
    assert "sports talent agent" in text
    if model == "zimage_turbo":
        subject = "he" if gender == "man" else "she"
        poss = "his" if gender == "man" else "her"
        wardrobe = (
            f"{subject.capitalize()} wears a sleek tailored long-sleeved black wool suit jacket "
            "over a fine-knit black merino turtleneck sweater, fully clothed."
        )
        assert wardrobe in text
        if framing == "varied" and prop != "none":
            action = {
                "smartphone": (
                    f"In a relaxed upright posture, {subject} holds a sleek dark smartphone "
                    "naturally in one hand near waist-to-chest height."
                ),
                "portfolio": (
                    f"Standing naturally upright, {subject} holds a slim dark leather document "
                    f"portfolio cradled neatly against {poss} forearm at mid-chest level."
                ),
                "wristwatch": (
                    f"Standing with {poss} arms folded naturally across {poss} chest, {poss} tailored "
                    "jacket cuff pulls back slightly to show a refined metallic wristwatch on "
                    f"{poss} wrist."
                ),
            }[prop]
            assert f"{wardrobe} {action}" in text
    else:
        assert "black suit" in text or "black turtleneck sweater" in text
    assert "turtleneck" in text
    assert backdrop.colours[0] in text
    assert not any(
        word in text
        for word in ("soccer", "jersey", "lanyard", "id card", "notebook", "microphone", "whistle")
    )
    prop_word = {
        "smartphone": "smartphone",
        "portfolio": "portfolio",
        "wristwatch": "wristwatch",
    }.get(prop)
    if prop_word:
        assert text.count(prop_word) == (framing == "varied")
        if framing == "varied":
            if model == "animagine":
                assert text.index(prop_word) < text.index("black suit")
            else:
                assert text.index("fully clothed") < text.index(prop_word)
    if model == "animagine":
        assert "long sleeves" in text
        assert set(CONTENT_NEGATIVE.split(", ")) <= set(prompt.negative.split(", "))
        assert STAFF_NEGATIVE in prompt.negative and "sportswear" in prompt.negative
        assert text.startswith("1boy" if gender == "man" else "1girl")
    else:
        assert "fully clothed" in text and "long-sleeved" in text
        if model != "zimage_turbo" and framing == "varied" and prop in ("smartphone", "portfolio"):
            assert f"{'He' if gender == 'man' else 'She'} holds a " in text
        if model == "realvis":
            assert STAFF_NEGATIVE in prompt.negative and "sportswear" in prompt.negative
            assert "sleeveless, tank top, basketball jersey" in prompt.negative
        else:
            assert not prompt.negative
