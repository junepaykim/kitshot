"""A player's shoot: kit look, extra, pose and backdrop (shoot.py). No GPU.

The content-rule tests here guard AGENTS.md hard rule 3 for players' clothes and poses.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import date
from itertools import product
from math import sqrt

import pytest

from kitshot.core import man_prompt, woman_photo
from kitshot.core.age import WORDINGS
from kitshot.core.man_traits import HAIR_COLOUR as MAN_HAIR_COLOUR
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import CONTENT_NEGATIVE, CONTENT_POSITIVE, QUALITY, build_prompt
from kitshot.core.shoot import (
    AGENT_BACKDROP_WEIGHTS,
    ANGLES,
    ARMS,
    BACKDROP_COLOURS,
    BACKDROP_KINDS,
    DEFAULT_BACKDROP,
    EXTRAS,
    HAIR_FAMILIES,
    JACKET_ARMS,
    KEEPER_ARMS,
    LOOKS,
    MEDIA_BACKDROP_WEIGHTS,
    MEDIA_ROLE,
    STYLES,
    Backdrop,
    KitLook,
    Pose,
    clothes_families,
    favourite_style,
    gesture_weights,
    hair_avoid_families,
    pick_backdrop,
    resolve_shot,
    season_of,
    shoot_for,
    shot_crop,
    studio_shot,
)
from kitshot.core.swatch import _FREE_BANK, STYLIZED_SWATCHES, swatch_by_id
from kitshot.core.traits import HAIR_COLOUR, CharacterSheet, CharacterSheetV2, sample_sheet
from kitshot.core.wardrobe import dress, staff_shot_for
from kitshot.datasource.kits import COLOURS, Kit

COLCHESTER = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
KEEPER = Kit(shirt=("yellow",), goalkeeper=True)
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
    base_seed=1,
)
WINTER = date(2026, 12, 5)
SUMMER = date(2027, 7, 10)
SEEDS = range(800)


def shoots(kit: Kit = COLCHESTER, hair: str = "black", **kw: object) -> list:
    return [shoot_for(kit, hair, seed, 1, **kw) for seed in SEEDS]  # type: ignore[arg-type]


# --- content rule ------------------------------------------------------------------------------

# Winter wear is left out on purpose (user, 2026-11-12), and nothing may show skin.
FORBIDDEN = (
    "coat", "beanie", "hat", "cap", "scarf", "hood", "glove ", "sleeveless", "crop", "bare",
    "midriff", "navel", "cleavage", "swimsuit", "bikini", "underwear", "tank top", "unzipped",
    "shirt lift", "no shirt", "topless", "lying", "sitting", "from above",
)  # fmt: skip


def all_words() -> list[str]:
    kits = (COLCHESTER, KEEPER, RED, Kit(shirt=("red", "white"), pattern="sleeves", trim="black"))
    words = [KitLook(k, look, extra).words() for k in kits for look in LOOKS for extra in EXTRAS]
    words += [o.words for o in (*ARMS.values(), *ANGLES.values(), *BACKDROP_KINDS.values())]
    words += [c.words for c in BACKDROP_COLOURS.values()]
    return words


@pytest.mark.parametrize("words", all_words())
def test_no_word_weakens_the_content_rule(words: str) -> None:
    for term in FORBIDDEN:
        assert term not in f"{words} ", (term, words)
    for term in CONTENT_NEGATIVE.split(", "):
        assert term not in words.split(", "), (term, words)


@pytest.mark.parametrize("look", sorted(LOOKS))
def test_every_look_is_a_full_football_top(look: str) -> None:
    for kit in (COLCHESTER, KEEPER):
        words = KitLook(kit, look).words()
        assert "shirt" in words or "jacket" in words
        assert "sleeves" in words or "jacket" in words  # sleeved, or a long-sleeved jacket
        assert ("gloves" in words) == kit.goalkeeper


@pytest.mark.parametrize("wording", sorted(WORDINGS))
def test_player_prompts_keep_the_content_terms(wording: str) -> None:
    for seed in range(40):
        for kit in (COLCHESTER, KEEPER):
            shoot = shoot_for(kit, "black", seed, 1, age=31, game_date=WINTER)
            p = build_prompt(SHEET, wording, shoot.wear, shoot.pose, backdrop=shoot.backdrop)
            assert p.positive.startswith("1girl, safe, solo, ")
            assert CONTENT_POSITIVE in p.positive and p.positive.endswith(QUALITY)
            assert set(CONTENT_NEGATIVE.split(", ")) <= set(p.negative.split(", "))
            assert "simple background" in p.positive


# --- clothes -----------------------------------------------------------------------------------


def test_the_classic_looks_are_the_kit_words_of_before() -> None:
    assert KitLook(COLCHESTER, "short sleeves").words() == COLCHESTER.words()
    assert KitLook(KEEPER, "long sleeves").words() == KEEPER.words()


def test_look_words() -> None:
    assert KitLook(COLCHESTER, "layered sleeves", "armband").words() == (
        "vertical-striped shirt, blue shirt, white shirt, layered sleeves, blue shorts, armband"
    )
    assert KitLook(COLCHESTER, "collared shirt").words() == (
        "vertical-striped shirt, blue shirt, white shirt, collared shirt, short sleeves, blue shorts"
    )
    assert KitLook(KEEPER, "collared shirt").words() == (
        "goalkeeper, yellow shirt, collared shirt, long sleeves, black gloves"
    )
    # Training and warm-up tops: the jacket in the kit's colours, no shorts, no extra.
    assert KitLook(COLCHESTER, "track jacket").words() == (
        "blue and white track jacket, long sleeves"
    )
    assert KitLook(COLCHESTER, "open jacket").words() == (
        "blue and white track jacket, open jacket, vertical-striped shirt, blue shirt, white shirt"
    )
    assert KitLook(RED, "high collar").words() == "red track jacket, high collar, zipper"


def test_garments_allow_only_actions_supported_by_the_look() -> None:
    jackets = {"track jacket", "open jacket", "high collar"}
    assert {k for k, v in LOOKS.items() if v.has_pockets} == jackets
    assert {k for k, v in LOOKS.items() if v.training_attire} == jackets
    assert {k for k, v in LOOKS.items() if v.has_collar} == jackets | {"collared shirt"}


@pytest.mark.parametrize("crop", ["face", "bust", "upper", "waist"])
def test_crop_limits_visible_kit_and_extras(crop: str) -> None:
    assert ("shorts" in RED.words(crop=crop)) == (crop == "waist")
    for look, spec in LOOKS.items():
        for extra in ("armband", "wristband"):
            words = KitLook(RED, look, extra).words(crop=crop)
            assert ("shorts" in words) == (crop == "waist" and not spec.jacket)
            if not spec.jacket:
                visible = crop == "waist" or (crop == "upper" and extra == "armband")
                assert (extra in words) == visible
        for gesture in (
            "none",
            "chest",
            "chin",
            "cheek",
            "hair_tuck",
            "adjust_glasses",
            "v",
            "thumbs_up",
            "salute",
            "gloves",
            "raised_fist",
            "wave",
            "collar",
        ):
            gloves_in_frame = crop in ("upper", "waist") or (crop == "bust" and gesture != "none")
            for keeper in (KEEPER, KitLook(KEEPER, look)):
                words = keeper.words(crop=crop, gesture=gesture)
                assert "goalkeeper" in words and ("gloves" in words) == gloves_in_frame


@pytest.mark.parametrize("wear", [RED, KitLook(KEEPER, "high collar")])
def test_explicit_crop_takes_precedence_over_headshot(wear: Kit | KitLook) -> None:
    assert wear.words(crop="waist", headshot=True) == wear.words()
    assert wear.words(crop="face", headshot=False) == wear.words(headshot=True)
    with pytest.raises(ValueError):
        wear.words(crop="unknown")


def test_live_varied_prompt_frames_the_selected_arm_and_wrist_accessories() -> None:
    seen = set()
    for version in range(1, 401):
        extra = shoot_for(RED, "black", SHEET.base_seed, version).wear.extra
        if extra == "none":
            continue
        shoot = shoot_for(RED, "black", SHEET.base_seed, version, framing="varied")
        assert shoot.shot is not None
        crop = shoot.shot.crop
        seen.add((extra, crop))
        visible = crop == "waist" or (crop == "upper" and extra == "armband")
        prompt = build_prompt(
            SHEET, "W07", shoot.wear, shoot.pose, framing="varied", image_version=version
        )
        assert (extra in prompt.positive) == visible
        assert shoot.context()["extra"] == (extra if visible else "none")
    assert seen == set(product(("armband", "wristband"), ("bust", "upper", "waist")))


def test_rank_tags_follow_the_garment() -> None:
    assert KitLook(COLCHESTER, "short sleeves", "wristband").rank_tags() == {
        "shirt colour 1": frozenset({"blue shirt"}),
        "shirt colour 2": frozenset({"white shirt"}),
        "look": frozenset({"short sleeves"}),
        "extra": frozenset({"wristband"}),
    }
    jacket = KitLook(COLCHESTER, "track jacket").rank_tags()
    assert jacket["jacket colour 1"] == frozenset({"blue jacket"})
    assert jacket["look"] == frozenset({"track jacket"})
    assert "shirt colour 1" in KitLook(COLCHESTER, "open jacket").rank_tags()


def test_conditional_poses() -> None:
    for shoot in shoots() + shoots(KEEPER):
        if shoot.pose.arms in JACKET_ARMS:
            assert LOOKS[shoot.wear.look].jacket
        if shoot.pose.arms in KEEPER_ARMS:
            assert shoot.wear.kit.goalkeeper
    keepers = Counter(s.pose.arms for s in shoots(KEEPER))
    assert keepers["gloves"] > 50
    players = Counter(s.pose.arms for s in shoots())
    assert "gloves" not in players and players["pockets"] > 0


def test_extras_go_with_the_match_kit_and_armbands_to_seniors() -> None:
    for shoot in shoots(age=33):
        if LOOKS[shoot.wear.look].jacket:
            assert shoot.wear.extra == "none"
    assert all(s.wear.extra != "wristband" for s in shoots(KEEPER))
    young = Counter(s.wear.extra for s in shoots(age=21))
    senior = Counter(s.wear.extra for s in shoots(age=31))
    assert senior["armband"] > 2 * young["armband"] > 0
    assert young["none"] > 0.75 * len(SEEDS)  # extras stay rare


def test_season_shifts_the_looks() -> None:
    def share(game_date: date | None, looks: set[str]) -> float:
        drawn = shoots(game_date=game_date)
        return sum(s.wear.look in looks for s in drawn) / len(drawn)

    warm = {"long sleeves", "layered sleeves", "track jacket"}
    assert share(WINTER, warm) > share(None, warm) + 0.1
    assert share(SUMMER, {"short sleeves"}) > share(None, {"short sleeves"}) + 0.1
    assert [season_of(date(2026, m, 1)) for m in (1, 2, 3, 6, 8, 9, 11, 12)] == [
        "winter", "winter", "spring", "summer", "summer", "autumn", "winter", "winter",
    ]  # fmt: skip
    assert season_of(None) == "unknown"


def test_a_favourite_style_is_fixed_per_player_and_shows() -> None:
    styles = Counter(favourite_style(seed) for seed in SEEDS)
    assert set(styles) == set(STYLES) and styles["none"] == max(styles.values())
    jacket_fans = [seed for seed in SEEDS if favourite_style(seed) == "jacket"][:20]
    others = [seed for seed in SEEDS if favourite_style(seed) == "none"][:20]

    def jacket_share(seeds: list[int]) -> float:
        drawn = [shoot_for(COLCHESTER, "black", seed, v) for seed in seeds for v in range(1, 30)]
        return sum(s.wear.look in ("track jacket", "open jacket") for s in drawn) / len(drawn)

    assert jacket_share(jacket_fans) > 2 * jacket_share(others)
    # The same player keeps their style in every picture; the picture's look still changes.
    looks = {shoot_for(COLCHESTER, "black", 7, v).wear.look for v in range(1, 40)}
    assert {shoot_for(COLCHESTER, "black", 7, v).style for v in range(1, 40)} == {
        favourite_style(7)
    }
    assert len(looks) > 2


def test_same_inputs_same_shoot() -> None:
    a = shoot_for(COLCHESTER, "pink", 99, 3, age=30, game_date=WINTER)
    assert a == shoot_for(COLCHESTER, "pink", 99, 3, age=30, game_date=WINTER)
    assert len({shoot_for(COLCHESTER, "pink", 99, v) for v in range(1, 30)}) > 20


# --- pose ----------------------------------------------------------------------------------------


def test_front_is_the_most_common_angle_and_from_below_the_rarest() -> None:
    angles = Counter(s.pose.angle for s in shoots())
    assert angles.most_common(1)[0][0] == "front"
    assert angles["below"] == min(angles.values()) and angles["below"] < 0.1 * len(SEEDS)
    assert Pose("crossed", "side").words() == "crossed arms, from side"
    assert Pose("hips").words() == "hands on own hips"


# Membership here is the promised crop/action matrix. "behind" is drawn separately
# from this pool, against ordinary waist shots with free hands and a visible front.
GESTURES_BY_CROP = {
    "bust": {"none", "chest", "chin", "cheek", "hair_tuck", "adjust_glasses", "v",
             "thumbs_up", "salute"},
    "upper": {"none", "crossed", "chest", "raised_fist", "behind_head", "ball", "v",
              "thumbs_up", "wave", "collar", "towel", "gloves", "chin"},
    "waist": {"none", "hips", "pockets", "ball", "crossed", "gloves"},
}  # fmt: skip
PLAYER_ONLY = {"ball", "gloves", "salute", "wave", "behind_head", "raised_fist", "v",
               "thumbs_up", "cheek"}  # fmt: skip
REQUIRES = {
    "pockets": "has_pockets",
    "collar": "has_collar",
    "towel": "training_attire",
    "gloves": "has_gloves",
    "adjust_glasses": "wearing_glasses",
    "hair_tuck": "hair_tuckable",
}
MODES = ("faithful", "stylized", "free")
ROLES = ("player", "keeper", "manager", "staff", "studio")
"""Roles sharing the crop matrix; media have their own steady shot (FEAT-020, below)."""
MEDIA_FREE_HANDS = {"none", "crossed", "chest", "collar", "adjust_glasses"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("role", ROLES)
def test_gesture_pools_and_mode_weights(mode: str, role: str) -> None:
    capabilities = dict.fromkeys(REQUIRES.values(), True)
    weights = {
        "none": 8, "crossed": 8, "chest": 8, "hips": 8, "pockets": 8, "ball": 4, "gloves": 8,
        "chin": 4, "cheek": 4, "raised_fist": 4, "towel": 4, "collar": 4, "adjust_glasses": 4,
        "hair_tuck": 2, "behind_head": 2, "v": 1, "thumbs_up": 1,
    }  # fmt: skip
    if mode != "faithful":
        weights.update(chin=6, raised_fist=6, hair_tuck=6, v=6, thumbs_up=6, salute=4, wave=4)
    if role not in ("player", "keeper"):
        for key in PLAYER_ONLY:
            weights.pop(key, None)
    elif role == "player":
        del weights["gloves"]
    for crop, allowed in GESTURES_BY_CROP.items():
        pool = gesture_weights(crop, mode=mode, role=role, **capabilities)
        assert {g: opt.weight for g, opt in pool.items() if opt.weight} == {
            g: w for g, w in weights.items() if g in allowed
        }


def test_every_combination_of_capabilities_filters_the_gesture_pool() -> None:
    """Toggle flags independently to catch gating a gesture on the wrong garment or trait."""
    for role, mode in product(ROLES, MODES):
        excluded = set()
        if role != "keeper":
            excluded.update({"gloves"} if role == "player" else PLAYER_ONLY)
        if mode == "faithful":
            excluded.update(("salute", "wave"))
        for flags in product((False, True), repeat=len(REQUIRES)):
            capabilities = dict(zip(REQUIRES.values(), flags, strict=True))
            for crop, allowed in {"face": {"none"}, **GESTURES_BY_CROP}.items():
                weights = gesture_weights(crop, mode=mode, role=role, **capabilities)
                supported = {
                    key
                    for key in allowed - excluded
                    if key not in REQUIRES or capabilities[REQUIRES[key]]
                }
                assert {key for key, opt in weights.items() if opt.weight} == supported


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("role", ROLES)
def test_varied_shot_frequencies_and_eligibility(mode: str, role: str) -> None:
    """Measure against all shots except the waist quota, which excludes occupied hands and look-back."""
    n = 20_000
    crops: Counter[str] = Counter()
    gazes: Counter[str] = Counter()
    elevations: Counter[str] = Counter()
    orientations: Counter[str] = Counter()
    ordinary_postures: set[tuple[str, str]] = set()
    look_back_crops: set[str] = set()
    waist_eligible = behind = 0
    for seed in range(n):
        cap = {name: bool(seed & (1 << i)) for i, name in enumerate(REQUIRES.values())}
        # A full-sized microphone remains frameable in every varied crop.
        prop = "microphone" if role == "media" and seed % 3 == 0 else "none"
        shot = resolve_shot(seed, 1, framing="varied", role=role, mode=mode, prop=prop, **cap)
        crops[shot.crop] += 1
        gazes[shot.gaze] += 1
        elevations[shot.elevation] += 1
        orientations[shot.orientation] += 1
        assert shot.prop == prop
        if shot.orientation == "look_back":
            assert shot.gaze == "viewer" and shot.gesture == "none"
            look_back_crops.add(shot.crop)
        else:
            ordinary_postures.add((shot.lean, shot.tilt))
        if prop == "microphone":
            assert shot.gesture == "none"
        if shot.crop == "waist" and shot.orientation != "look_back" and prop == "none":
            waist_eligible += 1
            if shot.gesture == "behind":
                behind += 1
                continue
        assert shot.gesture in GESTURES_BY_CROP[shot.crop]
        if shot.gesture in REQUIRES:
            assert cap[REQUIRES[shot.gesture]]
        if shot.gesture in PLAYER_ONLY:
            assert role in ("player", "keeper")
        if shot.gesture == "gloves":
            assert role == "keeper"
        if mode == "faithful":
            assert shot.gesture not in ("salute", "wave")
    for category, expected, counts in (
        ("bust", 0.25, crops),
        ("upper", 0.50, crops),
        ("waist", 0.25, crops),
        ("below", 0.02, elevations),
        ("above", 0.05 if mode == "faithful" else 0.07, elevations),
        ("look_back", 0.16, orientations),
    ):
        error = sqrt(expected * (1 - expected) / n)
        assert counts[category] / n == pytest.approx(expected, abs=3 * error)
    # Every shot looks at the viewer (FEAT-016).
    assert gazes == {"viewer": n}
    assert set(orientations) == {"front", "three_quarter", "look_back"}
    assert look_back_crops == {"bust", "upper", "waist"}
    assert ordinary_postures == set(product(("none", "forward"), ("none", "head_tilt")))
    assert 0.15 <= orientations["look_back"] / n <= 0.17
    assert 0.05 <= behind / waist_eligible <= 0.10
    assert behind / waist_eligible == pytest.approx(
        0.07, abs=3 * sqrt(0.07 * 0.93 / waist_eligible)
    )


@pytest.mark.parametrize("mode", MODES)
def test_media_free_hands_keep_a_professional_press_posture(mode: str) -> None:
    """FEAT-020: no hand on the chin or hair tuck; glasses and collar only when worn."""
    for flags in product((False, True), repeat=len(REQUIRES)):
        capabilities = dict(zip(REQUIRES.values(), flags, strict=True))
        expected = {"none", "crossed", "chest"}
        expected |= {"collar"} if capabilities["has_collar"] else set()
        expected |= {"adjust_glasses"} if capabilities["wearing_glasses"] else set()
        for crop in ("bust", "upper", "waist"):
            pool = gesture_weights(crop, mode=mode, role=MEDIA_ROLE, **capabilities)
            assert set(pool) == expected


@pytest.mark.parametrize("model", [None, "animagine", "realvis", "zimage_turbo"])
@pytest.mark.parametrize("mode", MODES)
def test_varied_media_shots_are_steady_upper_body_standing(mode: str, model: str | None) -> None:
    """FEAT-020: always upper body at eye level, upright, never looking back; mild turns and
    a head tilt in about 15% of pictures."""
    n = 6_000
    orientations: Counter[str] = Counter()
    tilts = 0
    for seed in range(n):
        cap = {name: bool(seed & (1 << i)) for i, name in enumerate(REQUIRES.values())}
        prop = ("none", "notebook", "lanyard", "microphone")[seed % 4]
        assert shot_crop(seed, 1, framing="varied", role=MEDIA_ROLE) == "upper"
        shot = resolve_shot(
            seed, 1, framing="varied", role=MEDIA_ROLE, mode=mode, prop=prop, model=model, **cap
        )
        assert (shot.crop, shot.elevation, shot.lean, shot.gaze) == (
            "upper",
            "eye",
            "none",
            "viewer",
        )
        assert shot.prop == prop
        orientations[shot.orientation] += 1
        tilts += shot.tilt == "head_tilt"
        assert shot.gesture in MEDIA_FREE_HANDS
        if shot.gesture in REQUIRES:
            assert cap[REQUIRES[shot.gesture]]
        if prop in ("notebook", "microphone"):
            assert shot.gesture == "none"
        tags = shot.tag_words()
        assert tags.startswith("upper body, ")
        assert "looking at viewer, standing" in tags and "looking back" not in tags
        sentence = shot.sentence_words("she")
        assert sentence.startswith("The frame includes the standing upper body down to the waist.")
    turns = {"front", "three_quarter"}
    if model == "zimage_turbo":
        turns |= {"slight_left", "slight_right"}
    assert set(orientations) == turns
    assert tilts / n == pytest.approx(0.15, abs=3 * sqrt(0.15 * 0.85 / n))


def test_media_face_framing_is_unchanged() -> None:
    for seed in range(200):
        staff = resolve_shot(seed, 1, framing="face", role="staff", prop="lanyard")
        media = resolve_shot(seed, 1, framing="face", role=MEDIA_ROLE, prop="lanyard")
        assert media == replace(staff, role=MEDIA_ROLE) and not media.standing


def test_a_held_notebook_comes_with_a_pen() -> None:
    shot = resolve_shot(5, 1, framing="varied", role=MEDIA_ROLE, prop="notebook")
    assert "holding notebook, holding pen" in shot.tag_words()
    assert (
        "They hold an open notebook in one hand in front of their chest and a pen in the other."
        in shot.sentence_words()
    )
    assert "She holds an open notebook in one hand in front of her chest" in shot.sentence_words(
        "she"
    )


def test_held_props_are_described_in_the_active_voice() -> None:
    for prop, words in (
        ("microphone", "He holds a handheld microphone in one hand at chest height."),
        ("smartphone", "He holds a smartphone in one hand at chest height."),
        ("clipboard", "He holds a clipboard in one hand in front of his chest."),
    ):
        sentence = resolve_shot(5, 1, framing="varied", role=MEDIA_ROLE, prop=prop).sentence_words(
            "he"
        )
        assert words in sentence and " is held" not in sentence


def test_media_backdrops_are_cool_and_plain_or_gradient() -> None:
    warm = {"red", "orange", "yellow", "pink", "purple", "green"}
    kinds: Counter[str] = Counter()
    colours: Counter[str] = Counter()
    for avoid in (frozenset(), frozenset({"grey", "white"}), frozenset({"blue"})):
        for seed in range(3_000):
            backdrop = pick_backdrop(seed, 1, avoid, media=True)
            assert backdrop.kind in ("plain", "gradient") and len(backdrop.colours) == 1
            assert set(backdrop.colours) <= set(MEDIA_BACKDROP_WEIGHTS)
            assert not BACKDROP_COLOURS[backdrop.colours[0]].families & (avoid | warm)
            kinds[backdrop.kind] += 1
            colours[backdrop.colours[0]] += 1
            assert "two-tone" not in backdrop.words()
    assert {"plain", "gradient"} <= set(kinds)
    assert set(colours) == {"grey", "blue-grey"}
    assert colours["grey"] > colours["blue-grey"]
    # Grey and blue ruled out leave the neutral reserves: charcoal, then off-white.
    assert pick_backdrop(1, 1, frozenset({"grey", "blue"}), media=True) == Backdrop(
        "plain", ("charcoal",)
    )
    assert pick_backdrop(1, 1, frozenset({"grey", "blue", "black"}), media=True) == Backdrop(
        "plain", ("off-white",)
    )
    assert "steel blue" not in BACKDROP_COLOURS


def test_players_never_draw_the_media_only_backdrops() -> None:
    for seed in range(3_000):
        backdrop = pick_backdrop(seed, 1, frozenset())
        assert not {"blue-grey", "charcoal", "off-white"} & set(backdrop.colours)


def test_resolved_face_and_per_picture_determinism() -> None:
    varied = [resolve_shot(123, v, framing="varied") for v in range(1, 21)]
    assert varied == [resolve_shot(123, v, framing="varied") for v in range(1, 21)]
    assert len(set(varied)) > 1
    face = resolve_shot(123, 42, framing="face")
    expected = {
        "crop": "face",
        "gaze": "viewer",
        "elevation": "eye",
        "orientation": "front",
        "lean": "none",
        "tilt": "none",
        "gesture": "none",
    }
    assert expected.items() <= face.context().items()
    for shot in [*varied, face]:
        pose = shot.to_pose()
        assert pose.shot == shot
        assert pose.words() == shot.pose_tag_words()
        pose_tags = set(pose.words().split(", "))
        assert pose_tags.isdisjoint(
            {
                "chest up",
                "upper body",
                "waist up",
                "head and shoulders",
                "portrait",
                "looking at viewer",
                "looking to the side",
                "looking away",
            }
        )
        assert pose.describe() == f"{pose.arms}, {pose.angle}"
    assert Pose("crossed", "side").describe() == "crossed, side"


def test_studio_uses_the_same_per_picture_composition() -> None:
    for seed in range(30):
        for framing in ("face", "varied"):
            assert studio_shot(seed, 2, framing=framing) == resolve_shot(
                seed,
                2,
                framing=framing,
                role="studio",
            )


def test_pose_adapter_keeps_only_visible_posture_and_gesture_tags() -> None:
    neutral = resolve_shot(1, 1, framing="face")
    assert neutral.to_pose().words() == ""
    active = replace(
        neutral,
        crop="upper",
        gaze="side",
        elevation="above",
        orientation="three_quarter",
        lean="forward",
        tilt="head_tilt",
        gesture="crossed",
    )
    assert set(active.to_pose().words().split(", ")) == {
        "three-quarter view",
        "from above",
        "leaning forward",
        "head tilt",
        "crossed arms",
    }
    held = replace(neutral, crop="bust", gaze="away", prop="microphone")
    assert held.to_pose().words() == ""
    assert {"chest up", "looking away", "holding microphone"} <= set(held.tag_words().split(", "))


@pytest.mark.parametrize("prop", ["microphone", "notebook", "clipboard", "wristwatch"])
def test_held_props_preempt_arm_gestures_only_when_visible(prop: str) -> None:
    visible = {
        "face": set(),
        "bust": {"microphone"},
        "upper": {"microphone", "notebook", "clipboard"},
        "waist": {"microphone", "notebook", "clipboard", "wristwatch"},
    }
    for seed in range(100):
        for framing in ("face", "varied"):
            shot = resolve_shot(seed, 7, framing=framing, role="media", prop=prop)
            assert (shot.prop == prop) == (prop in visible[shot.crop])
            if shot.prop in {"microphone", "notebook", "clipboard"}:
                assert shot.gesture == "none"
                assert shot.prop in shot.tag_words() and shot.prop in shot.sentence_words()


BANNED_ACTIONS = (
    "pointing at viewer",
    "point at the viewer",
    "reaching towards viewer",
    "reach toward",
    "heart hands",
    "hand heart",
    "interlaced fingers",
    "interlace",
    "clasped hands",
    "clasp",
    "arms up",
    "arms overhead",
    "contrapposto",
)
GESTURE_TAGS = {
    "chest": "hand on own chest", "chin": "hand on own chin", "cheek": "finger to cheek",
    "hair_tuck": "hair tucking", "adjust_glasses": "adjusting eyewear", "v": "v",
    "thumbs_up": "thumbs up", "salute": "salute", "crossed": "crossed arms",
    "raised_fist": "raised fist", "behind_head": "", "ball": "soccer ball",
    "wave": "waving", "collar": "adjusting collar", "towel": "towel around neck",
    "gloves": "adjusting gloves", "hips": "hands on own hips", "pockets": "hands in pockets",
    "behind": "arms behind back",
}  # fmt: skip


@pytest.mark.parametrize(
    ("role", "prop"),
    [
        ("journalist", "none"),
        ("journalist", "microphone"),
        ("journalist", "notebook"),
        ("press officer", "clipboard"),
    ],
)
def test_live_builders_describe_crop_gaze_and_held_prop_once(role: str, prop: str) -> None:
    """Each builder describes the resolved shot once in its own dialect."""
    outfit = dress(RED, role, "open-collar blazer", prop)
    man = replace(sample_man_sheet("press", 42, 1), base_seed=SHEET.base_seed)
    gazes: set[str] = set()
    crop_tags = {"bust": "chest up", "upper": "upper body", "waist": "waist up"}
    gaze_tags = {
        "viewer": "looking at viewer",
        "side": "looking to the side",
        "away": "looking away",
    }
    direct_gaze = (
        "looking at viewer",
        "eyes meet the lens",
        "into the lens",
        "meets the viewer",
        "faces the camera",
    )
    for version in range(1, 151):
        shot = staff_shot_for(outfit, SHEET.base_seed, version, framing="varied", role="media")
        if shot.prop != prop:  # A notebook or clipboard is out of frame at bust height.
            continue
        gazes.add(shot.gaze)
        pose = shot.to_pose()
        illustration = build_prompt(
            SHEET, "W07", outfit, pose, framing="varied", image_version=version
        ).positive
        tags = illustration.split(", ")
        assert [tag for tag in tags if tag in crop_tags.values()] == [crop_tags[shot.crop]]
        assert [tag for tag in tags if tag in gaze_tags.values()] == [gaze_tags[shot.gaze]]
        if prop != "none":
            assert tags.count(f"holding {prop}") == 1

        man_prose = man_prompt.photo_prompt(
            man, 32, outfit, framing="varied", pose=pose, shot=shot, image_version=version
        ).positive
        woman_prose = woman_photo.photo_prompt(
            SHEET, 32, outfit, framing="varied", pose=pose, shot=shot, image_version=version
        ).positive
        for pronoun, prose in (("he", man_prose), ("she", woman_prose)):
            sentences = prose.removesuffix(".").split(". ")
            for sentence in shot.sentence_words(pronoun).removesuffix(".").split(". "):
                assert sentences.count(sentence) == 1
            if shot.gaze in ("side", "away"):
                for phrase in direct_gaze:
                    assert phrase not in prose.lower()

        for positive in (illustration, man_prose, woman_prose):
            words = positive.lower().replace("-", " ")
            if prop != "none":
                assert words.count(prop) == 1
            assert not any(term in words for term in BANNED_ACTIONS)
    assert gazes == {"viewer"}  # No off-camera gaze since FEAT-016.


@pytest.mark.parametrize(
    "gaze,gaze_tag",
    [
        ("viewer", "looking at viewer"),
        ("side", "looking to the side"),
        ("away", "looking away"),
    ],
)
def test_both_shot_dialects_describe_one_gaze_and_one_action(gaze: str, gaze_tag: str) -> None:
    base = resolve_shot(10, 1, framing="face")
    for crop, pool in GESTURES_BY_CROP.items():
        for gesture in pool | ({"behind"} if crop == "waist" else set()):
            shot = replace(base, crop=crop, gesture=gesture, gaze=gaze)
            tags = shot.tag_words().split(", ")
            assert tags.count(gaze_tag) == 1
            assert ("looking at viewer" in tags) == (gaze == "viewer")
            # behind_head draws no tag: Danbooru's "arms behind head" is a pin-up pose.
            expected = {GESTURE_TAGS[gesture]} - {""} if gesture != "none" else set()
            assert set(tags).intersection(GESTURE_TAGS.values()) - {""} == expected
            assert "arms behind head" not in tags
            prose = shot.sentence_words(pronoun="she").lower()
            assert prose and "{" not in prose and "}" not in prose
            assert all(
                term not in text for term in BANNED_ACTIONS for text in (", ".join(tags), prose)
            )
            if gaze != "viewer":
                assert not any(
                    term in prose
                    for term in (
                        "looks into the lens",
                        "meets the lens",
                        "meets the viewer",
                        "looking at viewer",
                        "looks directly at",
                    )
                )


@pytest.mark.parametrize("kit", [RED, KEEPER])
def test_shoot_carries_its_resolved_pose_and_serializes_it(kit: Kit) -> None:
    for seed in range(100):
        shoot = shoot_for(kit, "black", seed, 1, framing="varied", mode="free")
        assert shoot.shot is not None and shoot.pose.shot is shoot.shot
        garment = LOOKS[shoot.wear.look]
        assert shoot.shot == resolve_shot(
            seed,
            1,
            framing="varied",
            mode="free",
            role="keeper" if kit.goalkeeper else "player",
            has_pockets=garment.has_pockets,
            has_collar=garment.has_collar,
            training_attire=garment.training_attire,
            has_gloves=kit.goalkeeper,
        )
        record = shoot.context()
        assert record["arms"] == shoot.pose.arms and record["angle"] == shoot.pose.angle
        for field in (
            "crop",
            "gesture",
            "orientation",
            "gaze",
            "lean",
            "tilt",
            "elevation",
            "prop",
        ):
            assert record[field] == getattr(shoot.shot, field)


# --- backdrop ------------------------------------------------------------------------------------


def test_every_hair_colour_has_backdrop_families() -> None:
    """Every legacy name and painted v2 hue has a backdrop-avoidance mapping."""
    primary = set(HAIR_COLOUR) | set(MAN_HAIR_COLOUR) | {"aqua", "green", "purple", "white"}
    for name in primary:
        assert HAIR_FAMILIES[name]
    assert HAIR_FAMILIES["aqua"] == {"blue", "green"}
    assert HAIR_FAMILIES["purple"] == {"purple"}
    assert HAIR_FAMILIES["green"] == {"green"}
    assert HAIR_FAMILIES["white"] == HAIR_FAMILIES["grey"] == {"grey", "white"}


# A shade can blend with more than one backdrop family.
ACCENT_FAMILIES = {
    "grey white": {"pearl", "silver", "steel grey"},
    "green grey white": {"mint silver"},
    "yellow": {"cool blonde", "blonde", "honey", "flax", "pale gold", "wheat", "gold",
               "pearl blonde", "honey blonde"},
    "red orange": {"copper", "light copper", "ginger", "cinnamon"},
    "purple": {"violet", "purple", "lilac"},
    "blue": {"blue", "cool blue", "cobalt"},
    "blue purple": {"indigo"},
    "red purple": {"wine"},
    "brown orange": {"caramel"},
    "pink": {"dusty rose", "rose pink"},
}  # fmt: skip


def test_all_stylized_and_free_accents_join_the_painted_primary_family() -> None:
    """A two-tone swatch excludes every family in its primary and accent shades."""
    template = sample_sheet("backdrop", 11, 1, palette_mode="free")
    assert isinstance(template, CharacterSheetV2)
    swatches = [entry for row in STYLIZED_SWATCHES.values() for entry in row]
    for family in _FREE_BANK:
        swatches.append(swatch_by_id(f"free.{family}.1.split"))
    accents = {
        accent: set(keys.split()) for keys, shades in ACCENT_FAMILIES.items() for accent in shades
    }
    for entry in swatches:
        appearance = replace(
            template.appearance, hair_family=entry.family, swatch_id=entry.swatch_id
        )
        sheet = replace(template, appearance=appearance)
        avoid = hair_avoid_families(sheet.hair_colour, sheet)
        expected_accent = accents[entry.accent] if entry.accent else set()
        assert avoid == HAIR_FAMILIES[entry.family] | expected_accent, entry


def test_shaving_and_full_ageing_remove_an_assigned_accent() -> None:
    man = sample_man_sheet("backdrop", 11, 1, fm_hair_colour=5, palette_mode="stylized")
    assert man.appearance is not None
    entry = swatch_by_id("stylized.5.7")
    man = replace(
        man,
        hair_colour="black",
        appearance=replace(man.appearance, hair_family="black", swatch_id=entry.swatch_id),
    )
    assert "purple" in hair_avoid_families("black", SHEET, man)
    assert hair_avoid_families("", SHEET, man) == frozenset()
    assert hair_avoid_families("grey", SHEET, man) == HAIR_FAMILIES["grey"]


@pytest.mark.parametrize("hair", sorted(set(HAIR_COLOUR) | set(MAN_HAIR_COLOUR)))
@pytest.mark.parametrize(
    "kit",
    [COLCHESTER, KEEPER, RED, Kit(shirt=("amber",), trim="black", shorts="black"),
     Kit(shirt=("grey", "pink"), pattern="mixed")],
)  # fmt: skip
def test_the_backdrop_never_blends_with_the_clothes_or_hair(kit: Kit, hair: str) -> None:
    avoid = clothes_families(kit) | HAIR_FAMILIES[hair]
    kinds = Counter()
    for shoot in shoots(kit, hair):
        backdrop = shoot.backdrop
        kinds[backdrop.kind] += 1
        assert backdrop.colours and len(set(backdrop.colours)) == len(backdrop.colours)
        assert len(backdrop.colours) == (2 if backdrop.kind == "two-tone" else 1)
        for colour in backdrop.colours:
            assert not BACKDROP_COLOURS[colour].families & avoid, (colour, kit, hair)
    assert kinds["plain"] > kinds["gradient"] > kinds["two-tone"] > 0


def test_a_goalkeeper_backdrop_favours_the_club_colours() -> None:
    plain = Counter(c for s in shoots(KEEPER) for c in s.backdrop.colours)
    club = Counter(c for s in shoots(KEEPER, home=COLCHESTER) for c in s.backdrop.colours)
    assert club["blue"] > 2 * plain["blue"]
    # An outfield player in the same kit never gets it: it is the shirt's colour.
    assert all("blue" not in s.backdrop.colours for s in shoots(COLCHESTER, home=COLCHESTER))


def test_two_tone_hair_and_a_multicolour_kit_can_exhaust_the_usual_backdrops() -> None:
    kit = Kit(("amber", "red", "pink"), "stripes", trim="grey")
    hair = HAIR_FAMILIES["aqua"] | HAIR_FAMILIES["purple"]
    avoid = clothes_families(kit) | hair
    backdrop = pick_backdrop(21, 3, avoid)
    assert backdrop.kind == "plain"
    assert all(not BACKDROP_COLOURS[name].families & avoid for name in backdrop.colours)
    assert backdrop.colours[0] + " background" in backdrop.words()


def test_backdrop_words() -> None:
    assert DEFAULT_BACKDROP.words() == "simple background, grey background"
    assert Backdrop("gradient", ("blue",)).words() == (
        "simple background, gradient background, blue background"
    )
    assert Backdrop("two-tone", ("grey", "yellow")).words() == (
        "simple background, two-tone background, grey background, yellow background"
    )
    assert Backdrop("two-tone", ("grey", "yellow")).describe() == "two-tone grey and yellow"
    only_grey = pick_backdrop(1, 1, avoid=frozenset(COLOURS) - {"grey"})
    assert only_grey == DEFAULT_BACKDROP  # one colour left: never two-tone


def test_face_prompts_keep_the_default_grey_backdrop() -> None:
    staff = dress(RED, "coach", "track jacket", "whistle")
    for wear, clothing in ((RED, CONTENT_POSITIVE), (staff, "long sleeves, sportswear")):
        prompt = build_prompt(SHEET, "W07", wear, "crossed", framing="face")
        assert "upper body, portrait, head and shoulders" in prompt.positive
        assert "close-up" not in prompt.positive
        assert "close-up" in prompt.negative.split(", ")
        assert "extreme close-up" not in prompt.negative
        # Every portrait is a crop: Animagine drops "cropped" from its negative (FEAT-016).
        assert "cropped" not in prompt.negative
        assert "crossed arms" not in prompt.positive and "standing" not in prompt.positive
        assert f"simple background, grey background, {clothing}, {QUALITY}" in prompt.positive


@pytest.mark.parametrize(
    "avoid", [frozenset(), frozenset({"grey", "brown"}), frozenset({"black", "white"})]
)
def test_agent_backdrop_uses_the_warm_neutral_palette_only(avoid: frozenset[str]) -> None:
    for seed in range(80):
        backdrop = pick_backdrop(seed, 1, avoid, media=True, agent=True)
        assert backdrop.kind in {"plain", "gradient"}
        assert len(backdrop.colours) == 1
        colour = backdrop.colours[0]
        assert colour in AGENT_BACKDROP_WEIGHTS
        assert not BACKDROP_COLOURS[colour].families & avoid


@pytest.mark.parametrize("prop", ["portfolio", "wristwatch", "smartphone"])
def test_agent_media_shot_frames_held_and_worn_props(prop: str) -> None:
    for framing in ("face", "varied"):
        shot = resolve_shot(1, 1, role=MEDIA_ROLE, framing=framing, agent=True, prop=prop)
        assert shot.prop == (prop if framing == "varied" else "none")
        if prop != "wristwatch" and framing == "varied":
            assert shot.gesture == "none"
            assert prop in shot.tag_words()
            assert prop in shot.sentence_words("he")
            assert prop in shot.sentence_words("she")


@pytest.mark.parametrize(
    ("keeper", "expected"),
    [
        (False, [10, 4, 2, 2, 1, 1, 0]),
        (True, [2, 10, 1, 2, 0, 1, 0]),
    ],
)
def test_zimage_approved_look_weights(keeper: bool, expected: list[int]) -> None:
    from kitshot.core.shoot import look_weights

    for season in ("unknown", "winter", "summer"):
        weights = look_weights(keeper, "none", season, model="zimage_turbo")
        for name, base in zip(LOOKS, expected, strict=True):
            boost = (season == "winter" and name in {"long sleeves", "layered sleeves"}) or (
                season == "summer" and name == "short sleeves"
            )
            assert (weights[name].weight if name in weights else 0) == base * (2 if boost else 1)
    for model in (None, "realvis", "animagine"):
        assert look_weights(keeper, "jacket", "winter", model=model) == look_weights(
            keeper, "jacket", "winter"
        )


def test_zimage_shoot_match_first_and_legacy_selection() -> None:
    for kit in (COLCHESTER, KEEPER):
        for season in (WINTER, SUMMER):
            draws = shoots(kit, game_date=season, model="zimage_turbo")
            assert sum(not LOOKS[draw.wear.look].jacket for draw in draws) / len(draws) > 0.88
            assert all(draw.wear.look != "high collar" for draw in draws)
            assert all(
                draw.style == favourite_style(seed, model="zimage_turbo")
                for seed, draw in zip(SEEDS, draws, strict=True)
            )
            for model in ("realvis", "animagine"):
                assert shoots(kit, game_date=season, model=model) == shoots(kit, game_date=season)
    assert sum(favourite_style(s, model="zimage_turbo") == "jacket" for s in SEEDS) < sum(
        favourite_style(s) == "jacket" for s in SEEDS
    )
