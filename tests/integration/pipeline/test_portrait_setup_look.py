"""Pipeline selection of a picture's clothes, pose and backdrop across roles and framings."""

import hashlib
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from kitshot.core.face_structure import (
    FaceRealism,
    realism_structure_sentence,
    resolve_face_realism,
    structure_cues,
    structure_tables,
    structure_tags,
)
from kitshot.core.hair_catalog import BASE_CUTS
from kitshot.core.job_records import Career, Job
from kitshot.core.kit_values import ClubKits, GameShirt, Kit, KitTable, game_kits
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.prompt import drawn_appearance
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.core.shoot import (
    AGENT_BACKDROP_WEIGHTS,
    DEFAULT_BACKDROP,
    MEDIA_BACKDROP_WEIGHTS,
    MEDIA_ROLE,
    Backdrop,
    Pose,
    clothes_families,
    mirrored_picture,
    pick_backdrop,
    shoot_for,
    studio_shot,
)
from kitshot.core.traits import effective_palette_mode, pick_pose, sample_sheet
from kitshot.core.wardrobe import HELD_PROPS, Outfit, media_pose, outfit_for
from kitshot.core.zimage_anatomy import derive_female_look, select_combinatorial_anatomy
from kitshot.persistence.image_store import ImageStore
from kitshot.pipeline import portrait_setup
from kitshot.pipeline.portrait_setup import prepare_portrait, setup_portrait

HOME = Kit(shirt=("red",))
KITS = KitTable({}, ClubKits(HOME, Kit(shirt=("green",), goalkeeper=True)))
CAREER = Career(1, "club", "Club")
JOB = Job(
    id=1,
    unique_id=7,
    kind="initial",
    group="a",
    target_club_id=1,
    target_band="W06",
    name="Manager",
    at_my_club=True,
    goalkeeper=False,
    height_cm=None,
    strength=None,
    age=45,
    staff=True,
    staff_job=HUMAN_MANAGER_JOB,
)
SHEET = replace(sample_sheet("club", 7, 1), base_seed=1, hair_colour="blue", accessory="none")
MAN = replace(
    sample_man_sheet("club", 7, 1),
    base_seed=1,
    hair_style="crew cut",
    greying_from=33,
    glasses=False,
)


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize(
    ("staff_job", "media_role", "expected"),
    [
        (None, None, "realvis"),
        ("coach", None, "zimage_turbo"),
        ("manager", None, "zimage_turbo"),
        (HUMAN_MANAGER_JOB, None, "zimage_turbo"),
        (None, "personal assistant", "zimage_turbo"),
        (None, "press officer", "zimage_turbo"),
        (None, "journalist", "animagine"),
    ],
)
def test_mixed_role_preparation_matches_the_effective_single_model(
    conn, settings, tmp_path, gender, staff_job, media_role, expected
):
    mixed = replace(
        settings,
        style=replace(
            settings.style,
            model="realvis",
            staff_model="zimage_turbo",
            journalist_model="animagine",
            framing="varied",
        ),
    )
    single = replace(
        mixed,
        style=replace(mixed.style, model=expected, staff_model="same", journalist_model="same"),
    )
    job = replace(
        JOB,
        staff=staff_job is not None,
        staff_job=staff_job,
        media_role=media_role,
        gender_override=gender,
        traits_version=3,
        reserved_portrait_version=5,
    )
    mirror_seed = next(
        seed for seed in range(100) if mirrored_picture(seed, 5, model="zimage_turbo")
    )
    sheet = replace(SHEET, base_seed=mirror_seed)
    man = replace(MAN, base_seed=mirror_seed) if gender == "man" else None
    images = ImageStore(conn, tmp_path, CAREER)
    changes = conn.total_changes

    prepared = prepare_portrait(mixed, KITS, CAREER, images, job, sheet, man, gender)
    same_model = prepare_portrait(single, KITS, CAREER, images, job, sheet, man, gender)
    assert prepared == same_model
    assert conn.total_changes == changes
    assert prepared.model_key == expected and prepared.version == 5
    assert prepared.prompt is not None
    assert bool(prepared.prompt.negative) == IMAGE_MODELS[expected].negative
    assert prepared.mirrored() is (expected == "zimage_turbo")

    # A later change in settings does not change the recorded model for prepared work.
    changed = replace(
        mixed,
        style=replace(
            mixed.style, model="animagine", staff_model="realvis", journalist_model="same"
        ),
    )
    record = prepared.render_context(changed, job)
    assert record == same_model.render_context(single, job)
    assert record["capabilities"]["model"] == expected
    assert record["mirrored"] == prepared.mirrored()
    assert record["gender"] == gender
    if expected == "zimage_turbo":
        assert record["prompt_recipe"] == "zimage_v2"
    else:
        assert "prompt_recipe" not in record


@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("role", ["player", "keeper", "coach", "press officer", HUMAN_MANAGER_JOB])
def test_legacy_game_shirt_selection_matches_unmapped_template(
    conn, settings, tmp_path, model, gender, role
):
    # Slot 3 would exclude the grey backdrop for the player and coach, or favour it
    # for the keeper. These seeds also exercise a track jacket and a press officer's tie.
    colours = ((255, 255, 255), (200, 16, 46), (125, 125, 125))
    seed = 9 if role == "press officer" else 1
    sheet = replace(SHEET, base_seed=seed)
    man = replace(MAN, base_seed=seed, hair_style="shaved") if gender == "man" else None
    settings = replace(
        settings, style=replace(settings.style, model="zimage_turbo", framing="varied")
    )
    staff = role in ("coach", HUMAN_MANAGER_JOB)
    job = replace(
        JOB,
        unique_id=3,
        staff=staff,
        staff_job=role if staff else None,
        media_role="press officer" if role == "press officer" else None,
        goalkeeper=role == "keeper",
        admitted_model=model,
        reserved_portrait_version=1,
    )
    images = ImageStore(conn, tmp_path, CAREER)

    def prepare(style):
        club = game_kits(GameShirt(style, colours), None)
        kits = replace(KITS, game={1: club})
        return prepare_portrait(settings, kits, CAREER, images, job, sheet, man, gender)

    expected = prepare(0)
    assert expected.prompt is not None and expected.model_key == model
    if gender == "woman" and role in ("player", "coach", "press officer"):
        assert expected.setup.backdrop.colours == ("grey",)
    if role == HUMAN_MANAGER_JOB:
        assert "track jacket" in expected.outfit_prompt
    for style in (17, 18, 26, 27, 34, 40, 42, 50, 52, 54, 55):
        actual = prepare(style)
        assert actual.setup.backdrop == expected.setup.backdrop, style
        assert actual.setup.wear.rank_tags() == expected.setup.wear.rank_tags(), style
        assert actual.setup == expected.setup, style
        assert actual.prompt == expected.prompt, style
        assert actual.render_context(settings, job) == expected.render_context(settings, job), style


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("facts", [(187, 16, 45), (None, None, None)])
def test_player_preparation_passes_optional_prompt_facts(
    conn, settings, tmp_path, monkeypatch, gender, facts
):
    settings = replace(settings, style=replace(settings.style, model="zimage_turbo"))
    height_cm, strength, nation = facts
    job = replace(
        JOB,
        staff=False,
        staff_job=None,
        age=29,
        height_cm=height_cm,
        strength=strength,
        nation=nation,
    )
    sheet = sample_sheet("club", 7, 1, palette_mode="free", nation=12)
    man = sample_man_sheet("club", 7, 1, palette_mode="free")
    builder = Mock(wraps=portrait_setup.portrait_prompt)
    monkeypatch.setattr(portrait_setup, "portrait_prompt", builder)

    prepared = prepare_portrait(
        settings, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, sheet, man, gender
    )

    builder.assert_called_once()
    kwargs = builder.call_args.kwargs
    assert (kwargs["height_cm"], kwargs["strength"], kwargs["nation"]) == facts
    assert kwargs["sheet"] is prepared.sheet is sheet
    assert kwargs["man"] is prepared.man is man
    assert prepared.prompt is not None and prepared.prompt.negative == ""
    record = prepared.render_context(settings, job)
    assert record["prompt_recipe"] == "zimage_v2"
    assert record["effective"]["face_structure"]["words"] in prepared.prompt.positive
    assert kwargs["body"] == settings.body


@pytest.mark.parametrize("gender", ["man", "woman"])
def test_studio_changes_clothes_and_uses_override(conn, settings, tmp_path, gender):
    settings = replace(settings, style=replace(settings.style, model="realvis", framing="varied"))
    job = replace(JOB, gender_override=gender, female=gender == "man")
    assert job.portrait_gender(settings.style) == gender
    assert settings.style.portrait_gender(
        staff_or_media=True, female=False, override="invalid"
    ) == settings.style.portrait_gender(staff_or_media=True, female=False)
    args = (settings, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, SHEET, MAN, gender)
    auto = prepare_portrait(*args)
    result = prepare_portrait(*args, studio=StudioSettings(gender, "  은빛  단추 "))
    assert auto == prepare_portrait(*args, studio=StudioSettings(gender, ""))
    assert result.sheet == auto.sheet and result.man == auto.man
    assert result.setup.backdrop == auto.setup.backdrop and result.setup.pose == auto.setup.pose
    assert result.prompt.negative == auto.prompt.negative
    assert result.prompt.positive.count("은빛 단추") == 1
    assert (
        "He wears" if gender == "man" else "She wears"
    ) + " 은빛 단추, fully clothed." in result.prompt.positive


@pytest.mark.parametrize(
    "job", [replace(JOB, staff_job="coach"), replace(JOB, staff=False, staff_job=None)]
)
def test_only_manager_outfit_can_be_custom(settings, job):
    args = (settings, KITS, CAREER, job, SHEET, 1, MAN)
    assert setup_portrait(*args, studio_prompt="custom") == setup_portrait(*args)


@pytest.mark.parametrize("model", ["animagine", "realvis", "zimage_turbo"])
@pytest.mark.parametrize("gender", ["man", "woman"])
def test_explicit_studio_inputs_hide_no_save_age_or_skin_in_either_prompt(
    conn, settings, tmp_path, model, gender
):
    settings = replace(settings, style=replace(settings.style, model=model))
    images = ImageStore(conn, tmp_path, CAREER)
    studio = StudioSettings(gender=gender, appearance_prompt="", outfit_prompt="silver jacket")

    def prepared(age, tone):
        job = replace(JOB, age=age, fm_skin_tone=tone)
        return prepare_portrait(
            settings, KITS, CAREER, images, job, SHEET, MAN, gender, studio=studio
        ).prompt

    assert prepared(16, 1) == prepared(66, 19)


@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize("gender", ["woman", "man"])
@pytest.mark.parametrize(
    ("role", "job"),
    [
        ("player", replace(JOB, staff=False, staff_job=None)),
        ("keeper", replace(JOB, staff=False, staff_job=None, goalkeeper=True)),
        ("staff", replace(JOB, staff_job="first team coach")),
        ("manager", replace(JOB, staff_job="head coach")),
        ("media", replace(JOB, staff=False, staff_job=None, media_role="journalist")),
        ("studio", replace(JOB, drafts=3)),
    ],
)
def test_prepare_reuses_each_roles_resolved_shot(
    conn: sqlite3.Connection,
    settings: Settings,
    tmp_path: Path,
    framing: str,
    gender: str,
    role: str,
    job: Job,
) -> None:
    settings = replace(settings, style=replace(settings.style, framing=framing))
    images = ImageStore(conn, tmp_path, CAREER)
    man = MAN if gender == "man" else None
    prepared = prepare_portrait(settings, KITS, CAREER, images, job, SHEET, man, gender)
    assert prepared == prepare_portrait(settings, KITS, CAREER, images, job, SHEET, man, gender)
    assert prepared.prompt is not None
    setup = prepared.setup
    direct = setup_portrait(settings, KITS, CAREER, job, SHEET, prepared.version, man)
    shot = setup.shot
    assert shot is not None and shot == direct.shot and shot.role == role
    assert shot.mode == "faithful"  # Legacy sheets, independent of the current setting.
    if framing == "face":
        assert shot.crop == "face" and shot.gesture == "none"
        assert setup.pose == ""
    else:
        assert shot.crop in {"bust", "upper", "waist"}
        assert isinstance(setup.pose, Pose) and setup.pose.shot is shot
        assert setup == direct
    if role in {"player", "keeper"}:
        assert setup.shoot is not None and setup.shoot.shot is shot
        assert setup.shoot.pose.shot is shot
    else:
        assert setup.shoot is None
        assert isinstance(setup.wear, Outfit)
        if framing == "face" and not setup.wear.prop_in_headshot:
            assert shot.prop == "none"
        else:
            assert shot.prop == setup.wear.prop
        if shot.prop in HELD_PROPS:
            assert shot.gesture == "none"


@pytest.mark.parametrize(
    ("job", "expected_props"),
    [
        (
            replace(JOB, staff=False, staff_job=None, media_role="journalist"),
            {"microphone", "notebook", "none"},
        ),
        (replace(JOB, staff_job="director"), {"wristwatch", "none"}),
    ],
)
def test_face_staff_and_media_retain_legacy_outfit_and_pose(
    settings: Settings, job: Job, expected_props: set[str]
) -> None:
    settings = replace(settings, style=replace(settings.style, framing="face"))
    seen = set()
    for version in range(1, 33):
        legacy = outfit_for(
            HOME, job.media_role or job.staff_job, job.age, SHEET.base_seed, version
        )
        setup = setup_portrait(settings, KITS, CAREER, job, SHEET, version)
        assert setup.wear == legacy
        expected_pose = (
            media_pose(legacy, SHEET.base_seed, version)
            if job.media_role
            else pick_pose(SHEET.base_seed, version)
        )
        assert setup.pose == expected_pose
        assert setup.shot is not None
        if not legacy.prop_in_headshot:
            assert setup.shot.prop == "none" and legacy.prop not in setup.wear.words(headshot=True)
        else:
            assert setup.shot.prop == legacy.prop
        seen.add(legacy.prop)
    assert expected_props <= seen


def test_custom_studio_uses_the_helpers_default_garment_capabilities(settings: Settings) -> None:
    settings = replace(settings, style=replace(settings.style, framing="varied"))
    studio = StudioSettings(appearance_prompt="", outfit_prompt="a plain sweater")
    for version in range(1, 65):
        setup = setup_portrait(settings, KITS, CAREER, JOB, SHEET, version, studio=studio)
        assert setup.shot == studio_shot(SHEET.base_seed, version)


def test_face_keeps_the_legacy_player_backdrop_and_fixed_staff_backdrop(settings: Settings) -> None:
    settings = replace(settings, style=replace(settings.style, framing="face"))
    sheet = sample_sheet("club", 90, 1, palette_mode="free")
    assert sheet.swatch_id == "free.aqua.2.split"
    player = replace(JOB, staff=False, staff_job=None)
    coach = replace(JOB, staff_job="coach")
    for version in range(1, 33):
        legacy = shoot_for(HOME, sheet.hair_colour, sheet.base_seed, version, age=player.age)
        assert (
            setup_portrait(settings, KITS, CAREER, player, sheet, version).backdrop
            == legacy.backdrop
        )
        assert (
            setup_portrait(settings, KITS, CAREER, coach, sheet, version).backdrop
            == DEFAULT_BACKDROP
        )


def _expected_backdrop(setup, sheet, version: int, hair: set[str]) -> Backdrop:
    """Staff avoid the home kit; media avoid what their clothes show, in the cool palette."""
    if setup.shot.role == MEDIA_ROLE:
        avoid = setup.wear.backdrop_families() | hair
        backdrop = pick_backdrop(sheet.base_seed, version, avoid, media=True)
        assert set(backdrop.colours) <= set(MEDIA_BACKDROP_WEIGHTS)
        assert backdrop.kind != "two-tone"
        return backdrop
    return pick_backdrop(sheet.base_seed, version, clothes_families(HOME) | hair)


@pytest.mark.parametrize(
    "job",
    [
        replace(JOB, staff_job="coach"),
        replace(JOB, staff=False, staff_job=None, media_role="journalist"),
    ],
)
def test_legacy_staff_and_media_backdrops_follow_grey_and_shaved_hair(
    settings: Settings, job: Job
) -> None:
    settings = replace(settings, style=replace(settings.style, framing="varied"))
    for man, avoided in (
        (replace(MAN, hair_colour="black", greying_from=18), {"grey", "white"}),
        (replace(MAN, hair_style="shaved"), set()),
    ):
        for version in range(1, 33):
            setup = setup_portrait(settings, KITS, CAREER, job, SHEET, version, man)
            assert setup.backdrop == _expected_backdrop(setup, SHEET, version, avoided)


@pytest.mark.parametrize(
    "job",
    [
        replace(JOB, staff=False, staff_job=None),
        replace(JOB, staff_job="coach"),
        replace(JOB, staff=False, staff_job=None, media_role="journalist"),
    ],
    ids=("player", "staff", "media"),
)
@pytest.mark.parametrize(
    ("uid", "swatch", "gender", "age", "hair_families"),
    [
        (90, "free.aqua.2.split", "woman", 30, {"blue", "green", "purple"}),
        (38, "free.green.2.split", "woman", 30, {"green", "grey", "white"}),
        (108, "free.purple.2.split", "woman", 30, {"purple", "pink"}),
        (1585, "free.aqua.2.split", "man", 30, {"blue", "green", "purple"}),
        (23, "free.green.2.split", "man", 30, {"green", "grey", "white"}),
        (108, "free.purple.2.split", "man", 30, {"purple", "pink"}),
        # This man's aqua hair ages to grey at 63.
        (1585, "free.aqua.2.split", "man", 63, {"grey", "white"}),
        # This identity retains its assigned aqua swatch beneath a shaved cut.
        (241, "free.aqua.1.solid", "man", 70, set()),
    ],
)
def test_varied_backdrop_uses_only_visible_v2_hair_and_kit_families(
    settings: Settings,
    job: Job,
    uid: int,
    swatch: str,
    gender: str,
    age: int,
    hair_families: set[str],
) -> None:
    """All roles keep clear of the drawn swatch, its accent, or the fully grey hair."""
    settings = replace(settings, style=replace(settings.style, framing="varied"))
    job = replace(job, unique_id=uid, age=age)
    sheet = sample_sheet("club", uid, 1, palette_mode="free")
    man = sample_man_sheet("club", uid, 1, palette_mode="free") if gender == "man" else None
    assert (man or sheet).swatch_id == swatch
    for version in range(1, 33):
        setup = setup_portrait(settings, KITS, CAREER, job, sheet, version, man)
        assert setup.backdrop == _expected_backdrop(setup, sheet, version, hair_families)


def test_gestures_use_the_rendered_sheet_and_current_club_bans(settings: Settings) -> None:
    sheet = replace(SHEET, accessory="glasses", hair_style="long")
    man = replace(MAN, glasses=True, hair_style="crew cut")
    allowed = replace(settings, my_club=replace(settings.my_club, banned_traits=()))
    banned = replace(allowed, my_club=replace(allowed.my_club, banned_traits=("glasses",)))
    coach = replace(JOB, staff_job="coach")
    player = replace(JOB, staff=False, staff_job=None)

    def gestures(config: Settings, job: Job, male: bool) -> set[str]:
        config = replace(config, style=replace(config.style, framing="varied"))
        result = set()
        for version in range(1, 501):
            shot = setup_portrait(
                config, KITS, CAREER, job, sheet, version, man if male else None
            ).shot
            assert shot is not None
            result.add(shot.gesture)
        return result

    assert {"adjust_glasses", "hair_tuck"} <= gestures(allowed, player, False)
    assert "adjust_glasses" not in gestures(banned, player, False)
    assert "adjust_glasses" in gestures(banned, replace(player, at_my_club=False), False)
    assert not {"adjust_glasses", "hair_tuck"} & gestures(allowed, player, True)
    assert "adjust_glasses" in gestures(allowed, coach, True)
    assert "adjust_glasses" not in gestures(banned, coach, True)


def test_mode_comes_from_the_rendered_sheet(settings: Settings) -> None:
    job = replace(JOB, staff_job="coach")
    sheet = sample_sheet("club", 7, 1, palette_mode="free")
    man = sample_man_sheet("club", 7, 1, palette_mode="stylized")
    assert setup_portrait(settings, KITS, CAREER, job, sheet, 1).shot.mode == "free"
    assert setup_portrait(settings, KITS, CAREER, job, sheet, 1, man).shot.mode == "stylized"


@pytest.mark.parametrize(
    ("model", "eye", "pupils", "detail"),
    [
        # Danbooru has no round-pupils tag: the grounded slit pupil is dropped, not replaced.
        ("animagine", "grey eyes", "", "cowlick"),
        (
            "realvis",
            "grey with a violet undertone",
            "ordinary round pupils",
            "a small natural cowlick",
        ),
    ],
)
def test_render_context_records_applied_traits_and_replacements(
    conn, settings, tmp_path, model, eye, pupils, detail
):
    settings = replace(
        settings,
        style=replace(
            settings.style,
            model=model,
            framing="varied",
            palette_mode="free",
            face_realism="standard",
        ),
        my_club=replace(settings.my_club, round_eyes=1.0, banned_traits=("glasses",)),
    )
    job = replace(JOB, staff_job="coach", age=17)
    sheet = sample_sheet("club", 7, 1, palette_mode="stylized")
    man = sample_man_sheet("club", 7, 1, palette_mode="stylized", fm_hair_colour=15, fm_skin_tone=8)
    identity = replace(
        man.appearance,
        base_cut="undercut",
        texture="wavy",
        fringe="parted",
        hair_detail="ahoge",
        eye_primary="purple",
        eye_secondary=None,
        eye_shape="tsurime",
        sanpaku=True,
        pupil_shape="slit",
        iris_effect="plain",
        expression="composed",
    )
    man = replace(
        man,
        appearance=identity,
        glasses=True,
        hair_style="undercut",
        greying_from=40,
        facial_hair="short beard",
    )
    prepared = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        job,
        sheet,
        man,
        "man",
    )
    record = prepared.render_context(settings, job)
    assigned, effective, changes = (
        record["appearance"],
        record["effective"],
        record["substitutions"],
    )
    assert assigned["palette_mode"] == "stylized" and record["requested"]["palette_mode"] == "free"
    assert assigned["source_hair_code"] == 15 and assigned["source_skin_code"] == 8
    assert assigned["hair_origin"] == assigned["skin_origin"] == "fm"
    assert assigned["swatch_id"] == man.swatch_id and assigned["skin_step"] == man.skin_step
    assert assigned["hair_detail"] == "ahoge" and assigned["pupil_shape"] == "slit"
    assert effective["eye_features"]["eye_primary"] == changes["eye_primary"] == eye
    assert effective["eye_features"]["pupil_shape"] == changes["pupil_shape"] == pupils
    assert effective["hair_structure"]["hair_detail"] == changes["hair_detail"] == detail
    assert changes["eye_shape"] == "round" and changes["sanpaku"] is False
    assert assigned["glasses"] and changes["glasses"] is False
    assert changes["facial_hair"] == "none" and effective["facial_hair"] == "none"
    assert record["shot"]["gesture"] != "adjust_glasses"
    for words in (effective["skin"], effective["swatch"], effective["eyes"], detail):
        assert words and words in prepared.prompt.positive
    structure = effective["face_structure"]
    if IMAGE_MODELS[model].dialect == "tags":
        thick = structure_tags(man.base_seed, male=True)
        assert structure == ({"eyebrows": "thick"} if thick else {})
    else:
        assert structure == structure_cues(man.base_seed, male=True, age=17)
        tables = structure_tables(male=True)
        for axis, key in structure.items():
            assert tables[axis][key].words in prepared.prompt.positive


@pytest.mark.parametrize("bald", [True, False])
def test_render_context_explains_grey_or_hidden_swatch(conn, settings, tmp_path, bald):
    settings = replace(settings, style=replace(settings.style, model="animagine"))
    job = replace(JOB, staff_job="coach", age=65)
    sheet = sample_sheet("club", 7, 1, palette_mode="free")
    man = sample_man_sheet("club", 7, 1, palette_mode="free")
    identity = replace(
        man.appearance,
        base_cut="bald" if bald else "crew",
        texture="none" if bald else "curly",
        fringe="none" if bald else "short",
        hair_detail="none",
        swatch_id="free.aqua.2.split",
    )
    man = replace(
        man, appearance=identity, hair_style="shaved" if bald else "crew cut", greying_from=40
    )
    prepared = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        job,
        sheet,
        man,
        "man",
    )
    record = prepared.render_context(settings, job)
    assert record["appearance"]["swatch_id"] == "free.aqua.2.split"
    assert record["substitutions"]["swatch_id"] == (None if bald else "grey")
    assert record["effective"]["swatch"] == (None if bald else "grey hair")
    assert "aqua hair" not in prepared.prompt.positive
    assert ("grey hair" in prepared.prompt.positive) != bald


@pytest.mark.parametrize(
    ("gender", "mode", "model", "grounded", "uid"),
    [
        ("woman", "stylized", "animagine", False, 7),
        # uid 7's stylized man is bald, which leaves no hair to describe.
        ("man", "stylized", "animagine", True, 8),
        ("man", "free", "animagine", False, 7),
        ("woman", "free", "realvis", True, 7),
    ],
)
def test_automatic_studio_projects_rare_eyes_and_current_club_rounding(
    conn, settings, tmp_path, gender, mode, model, grounded, uid
):
    settings = replace(settings, style=replace(settings.style, model=model))
    woman = sample_sheet("club", uid, 1, palette_mode=mode)
    man = sample_man_sheet("club", uid, 1, palette_mode=mode)
    selected = woman if gender == "woman" else man
    identity = replace(
        selected.appearance,
        eye_shape="tsurime",
        sanpaku=True,
        iris_effect="gradient",
        pupil_shape="ringed",
        eye_secondary=None,
    )
    if gender == "woman":
        woman = replace(woman, appearance=identity)
    else:
        man = replace(man, appearance=identity)
    images = ImageStore(conn, tmp_path, CAREER)
    for share in (0.0, 1.0):
        current = replace(settings, my_club=replace(settings.my_club, round_eyes=share))
        prepared = prepare_portrait(current, KITS, CAREER, images, JOB, woman, man, gender)
        suggestion = prepared.appearance_prompt
        assert suggestion and len(suggestion) <= 300 and suggestion in prepared.prompt.positive
        gradient = "a subtle tonal gradient" if grounded else "irises shaded from light to dark"
        core, optional = suggestion.split(" She has " if gender == "woman" else " He has ")
        assert "The eyes are " in core and "hair" in core.lower()
        assert gradient in optional
        assert ("subtle limbal rings" if grounded else "concentric iris rings") in suggestion
        sanpaku = (
            "a sliver of white below the irises" if grounded else "white showing beneath each iris"
        )
        assert (sanpaku in suggestion) == (share == 0)


@pytest.mark.parametrize("appearance, outfit", [("", ""), ("freckles", "buttoned blazer")])
def test_v2_studio_render_context_records_only_the_authored_appearance_and_wardrobe(
    conn, settings, tmp_path, appearance, outfit
):
    sheet = sample_sheet("club", 7, 1, palette_mode="free")
    studio = StudioSettings(gender="woman", appearance_prompt=appearance, outfit_prompt=outfit)
    prepared = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        JOB,
        sheet,
        None,
        "woman",
        studio=studio,
    )
    record = prepared.render_context(settings, JOB)
    assert record["appearance"]["swatch_id"] == sheet.swatch_id
    assert record["effective"] == {"appearance_prompt": appearance, "outfit_prompt": outfit}
    assert record["substitutions"] == {}


@pytest.mark.parametrize("gender", ["woman", "man"])
@pytest.mark.parametrize("model", ["realvis", "zimage_turbo", "animagine"])
@pytest.mark.parametrize(
    ("staff_job", "media_role", "studio"),
    [
        (None, None, None),
        ("coach", None, None),
        (None, "journalist", None),
        (HUMAN_MANAGER_JOB, None, StudioSettings()),
        (HUMAN_MANAGER_JOB, None, StudioSettings(appearance_prompt="custom freckles")),
        (HUMAN_MANAGER_JOB, None, StudioSettings(appearance_prompt="")),
    ],
)
def test_render_context_uses_admitted_face_realism_and_actual_structure(
    conn, settings, tmp_path, gender, model, staff_job, media_role, studio
):
    mode = "realistic"
    seed = next(
        seed
        for seed in range(100)
        if resolve_face_realism(seed, mode=mode, appearance_schema=2, photo=True).active
    )
    sheet = replace(sample_sheet("club", 7, 1, palette_mode="faithful"), base_seed=seed)
    man = replace(sample_man_sheet("club", 7, 1, palette_mode="faithful"), base_seed=seed)
    settings = replace(
        settings, style=replace(settings.style, model="animagine", face_realism="standard")
    )
    job = replace(
        JOB,
        staff=staff_job is not None,
        staff_job=staff_job,
        media_role=media_role,
        admitted_model=model,
        admitted_face_realism=mode,
    )
    prepared = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        job,
        sheet,
        man,
        gender,
        studio=studio,
    )
    standard = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        replace(job, admitted_face_realism="standard"),
        sheet,
        man,
        gender,
        studio=studio,
    )
    record = prepared.render_context(settings, job)
    effective = record["effective"]
    assert record["face_realism"] == record["requested"]["face_realism"] == mode
    assert record["capabilities"]["model"] == model
    active = model != "animagine" and (studio is None or studio.appearance_prompt is None)
    assert ("face_realism" in effective) == active
    assert (prepared.prompt != standard.prompt) == active
    if active:
        from kitshot.core.man_traits import drawn

        realism = resolve_face_realism(seed, mode=mode, appearance_schema=2, photo=True)
        structure = realism_structure_sentence(
            realism,
            male=gender == "man",
            age=job.age,
            facial_hair=drawn(man, job.age).facial_hair if gender == "man" else "none",
        )
        assert effective["face_realism"] == {"tier": realism.tier, "archetype": realism.archetype}
        if model == "zimage_turbo":
            anatomy = prepared.zimage_anatomy
            assert anatomy is not None
            assert effective["face_structure"] == {
                **anatomy.axes,
                "words": portrait_setup.zimage_prompt.join_oxford(anatomy.cues),
            }
            assert all(cue in prepared.prompt.positive for cue in anatomy.cues)
            assert "An unretouched editorial" in prepared.prompt.positive
        else:
            assert effective["face_structure"] == {"words": structure}
            assert structure in prepared.prompt.positive
            assert "Unretouched team ID" in prepared.prompt.positive
        assert ("glamour" in prepared.prompt.negative) == (model == "realvis")
        assert ("no makeup" in prepared.prompt.positive) == (gender == "woman")
    if studio is not None and studio.appearance_prompt is not None:
        assert effective["appearance_prompt"] == studio.appearance_prompt
        assert "face_structure" not in effective


def test_a_media_shot_keeps_the_rolled_notebook_and_pen(conn, settings, tmp_path):
    """FEAT-020: the upper-body media shot frames the notebook, so nothing is replaced."""
    s = replace(settings, style=replace(settings.style, framing="varied", model="animagine"))
    job = replace(JOB, staff=False, staff_job=None, media_role="journalist")
    seed = next(
        n for n in range(1, 500) if outfit_for(HOME, "journalist", JOB.age, n, 1).prop == "notebook"
    )
    sheet = replace(SHEET, base_seed=seed)
    prepared = prepare_portrait(
        s, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, sheet, None, "woman"
    )
    record = prepared.render_context(s, job)
    assert record["requested"]["prop"] == "notebook"
    assert record["shot"]["crop"] == "upper" and record["shot"]["gesture"] == "none"
    assert record["shot"]["held_prop"] == "notebook"
    assert "prop" not in record["substitutions"]
    positive = prepared.prompt.positive
    assert "upper body" in positive and "looking at viewer, standing" in positive
    assert positive.count("holding notebook, holding pen") == 1


@pytest.mark.parametrize("staff_job", ["press officer", "personal assistant"])
def test_a_club_press_officer_or_assistant_takes_the_media_shot(
    settings: Settings, staff_job: str
) -> None:
    settings = replace(settings, style=replace(settings.style, framing="varied"))
    job = replace(JOB, staff_job=staff_job)
    shaved = replace(MAN, hair_style="shaved")  # no hair colour to avoid
    for version in range(1, 33):
        setup = setup_portrait(settings, KITS, CAREER, job, SHEET, version, shaved)
        assert setup.shot.role == MEDIA_ROLE and setup.shot.crop == "upper"
        assert setup.shot.orientation != "look_back"
        assert setup.backdrop == _expected_backdrop(setup, SHEET, version, set())


@pytest.mark.parametrize("model", ["animagine", "realvis", "zimage_turbo"])
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize(("role", "group", "age"), [("agent", "a", 54), ("intermediary", "b", 35)])
def test_agent_preparation_is_off_club_and_uses_media_style(
    conn, settings, tmp_path, monkeypatch, model, gender, framing, role, group, age
):
    def no_kit(*args, **kwargs):
        raise AssertionError("agents must not read club kit colours")

    monkeypatch.setattr(KitTable, "kit_for", no_kit)
    current = replace(
        settings,
        style=replace(
            settings.style,
            model="realvis" if model != "realvis" else "animagine",
            staff_model="animagine",
            journalist_model=model,
            player_gender="female" if gender == "man" else "male",
            staff_gender="male" if gender == "man" else "female",
            framing=framing,
            face_realism="realistic",
        ),
    )
    job = replace(
        JOB,
        media_role=role,
        group=group,
        age=age,
        target_band=None,
        at_my_club=False,
        target_club_id=None,
        staff=False,
        staff_job=None,
        reserved_portrait_version=7,
    )
    assert job.portrait_gender(current.style) == gender
    prepared = prepare_portrait(
        current, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, SHEET, MAN, gender
    )
    assert prepared.model_key == model and prepared.gender == gender
    assert prepared.face_realism == "realistic"
    assert prepared.setup.shot.role == MEDIA_ROLE
    crop = "upper" if framing == "varied" else "face"
    assert prepared.setup.shot.crop == crop
    outfit = prepared.setup.wear
    assert isinstance(outfit, Outfit) and outfit.role == role and outfit.home is None
    assert not outfit.press_pass and outfit.prop_visible(crop)
    assert outfit == outfit_for(None, role, age, SHEET.base_seed, 7, crop=crop, group=group)
    assert (
        prepared.setup.requested_prop
        == outfit_for(None, role, age, SHEET.base_seed, 7, group=group).prop
    )
    assert set(prepared.setup.backdrop.colours) <= set(AGENT_BACKDROP_WEIGHTS)
    assert prepared.prompt is not None
    words = prepared.prompt.positive.lower()
    assert "sports talent agent" in words
    assert "team id" not in words and "lanyard" not in words and "press pass" not in words


@pytest.mark.parametrize(
    "style,directional", [(5, False), (6, False), (19, False), (28, True), (43, True), (8, True)]
)
def test_zimage_keeper_game_shirt_direction_disables_mirroring(
    conn, settings, tmp_path, style, directional
):
    settings = replace(settings, style=replace(settings.style, model="zimage_turbo"))
    kit = Kit(
        ("green",),
        goalkeeper=True,
        game_shirt=GameShirt(style, ((255, 255, 255), (0, 128, 0), (0, 0, 0))),
    )
    kits = KitTable({}, ClubKits(HOME, kit))
    seed = next(seed for seed in range(100) if mirrored_picture(seed, 5, model="zimage_turbo"))
    sheet = replace(SHEET, base_seed=seed)
    job = replace(JOB, staff=False, staff_job=None, goalkeeper=True, reserved_portrait_version=5)
    prepared = prepare_portrait(
        settings, kits, CAREER, ImageStore(conn, tmp_path, CAREER), job, sheet, None, "woman"
    )
    assert prepared.mirrored() is not directional
    assert prepared.render_context(settings, job)["mirrored"] is not directional


# Recorded from the original preparation before sharing the selection. These hashes
# cover both prompt strings, the sheet seed and image version, and the entire
# render context (including requested/effective values and substitutions).
_REGIONAL_PREPARATION_FREEZE = {
    ("man", None, 135): "4bd5e6f6285cb9f31965444e4014201f095a3675621b802eb7f76346585113c9",
    ("man", None, 140): "2ce9d7435f387ef4f5cfac6a662dff74d21bbc5bae5f0ffdf0461fb168585de7",
    ("woman", None, 135): "25d8676a0f4dce15523245ddacce8a370fe80cdc3ea7304c0ab64b3af85a3f69",
    ("woman", None, 140): "7f6ba84fe232c34f8b93b22a6382c431d2c6ab73c2d749888f289f88637a6f67",
    ("man", "coach", 135): "4ed25d07c9600766e6fde8d31aa674f915d29264cd90deb0c3c3b1aae3f4ce24",
    ("man", "coach", 140): "efea9fbdca57299961c8de0af4c063b9629a951b3376bb6c717571429856928c",
    ("woman", "coach", 135): "9241ca0db92c32cb3902d67d722d3258bb87e401879e0d87012fa58eafc0bf64",
    ("woman", "coach", 140): "a4fe5c5863c8f6b0c83051355498ca744011530507b7b703a5a6f2575267e2e6",
    (
        "man",
        HUMAN_MANAGER_JOB,
        135,
    ): "8a5469bc47546f821fe7fde812fb471ff8256782e6560397148b1a05a4d285ae",
    (
        "man",
        HUMAN_MANAGER_JOB,
        140,
    ): "541ee67e943e814434bce6528689f9b719bdb17d9b95d7511ec33e8e790b1170",
    (
        "woman",
        HUMAN_MANAGER_JOB,
        135,
    ): "9723a19ba42eb350b2ff46227b9629cd67624b6e5e2b3f1f77128d40ba2864e3",
    (
        "woman",
        HUMAN_MANAGER_JOB,
        140,
    ): "dc75f19716a71920e38bed1b2a94dd0994350f74a4e3ca45ed6aa627d1984494",
}
_EXCEPTION_PREPARATION_FREEZE = {
    ("man", "legacy_player"): "734969c40387085692d02fcb7528fffbf61a521227fca3e72501e92eabbbe0fb",
    ("woman", "legacy_player"): "26384ead8f07ec9d8ce01e0c1ebdcbede912c9790156693baf9e033c9030ee11",
    ("man", "legacy_staff"): "5223dc143666b6b334a9e479d2c25512c451a30e01751928b5397f0eac89b979",
    ("woman", "legacy_staff"): "e4f4e24059da2a8bb701f9d4a8949a543a5faff277fd4a317afce795d2fc98b2",
    ("man", "legacy_studio"): "ba40ddf4bb13c08017a44dc3389f429a40fafa954b508975345c73388db45c29",
    ("woman", "legacy_studio"): "1794620a4805485e8ab5af707703a67f56d6fdedc9276f62de3b054ad632dd48",
    ("man", "missing_player"): "d22f1e2f2bc35ff7f2239ba4d20332960ee230cd8503c771a219c1477a02a88b",
    ("woman", "missing_player"): "3b3b3d6e141c67ffafa91a0eb7e05423b3b80f85e06906a0957260b9425cb69f",
    ("man", "missing_studio"): "26f44197d97ec92b3a2678dec6da7e9f7a750497e31db5d89540e5ad92846b9a",
    ("woman", "missing_studio"): "11922b6066e80e3c95027ba528355a9a71b90901da6b03820e40f36f13468e11",
    ("man", "authored_studio"): "94b738e380eb8e61d4eb9f339bdfcbdc6ba6a542bf1a5948b0bb37dbab14db1f",
    (
        "woman",
        "authored_studio",
    ): "f9ff296fdc4028d2f87e5fa4b05813d40ebec6d6c82f2e8e78d87cd2ac833e2e",
}


def _preparation_digest(prepared, settings, job):
    return hashlib.sha256(
        json.dumps(
            [
                prepared.prompt.positive if prepared.prompt else None,
                prepared.prompt.negative if prepared.prompt else None,
                prepared.sheet.base_seed,
                prepared.version,
                prepared.render_context(settings, job),
            ],
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def _anatomy_spies(monkeypatch):
    portrait = Mock(wraps=portrait_setup.zimage_prompt.portrait_anatomy)
    studio = Mock(wraps=portrait_setup.zimage_prompt.studio_anatomy)
    monkeypatch.setattr(portrait_setup.zimage_prompt, "portrait_anatomy", portrait)
    monkeypatch.setattr(portrait_setup.zimage_prompt, "studio_anatomy", studio)
    return portrait, studio


@pytest.mark.parametrize("look,nation", [("east asian", 135), ("southeast asian", 140)])
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("staff_job", [None, "coach", HUMAN_MANAGER_JOB])
def test_zimage_regional_render_structure(
    conn, settings, tmp_path, monkeypatch, look, nation, gender, staff_job
):
    sheet = sample_sheet("regional", 31, 1, palette_mode="faithful", nation=765, fm_skin_tone=5)
    man = replace(sample_man_sheet("regional", 31, 1, palette_mode="faithful"), look=look)
    seed = next(
        seed
        for seed in range(1000)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).tier
        == "characterful"
        and derive_female_look(
            seed, nation, skin_step=sheet.skin_step, palette_mode=effective_palette_mode(sheet)
        )
        == look
        and (
            gender == "man"
            or select_combinatorial_anatomy(
                seed, male=False, age=28, realism=FaceRealism("characterful")
            ).axes["brows"]
            == "very_thick"
        )
    )
    sheet = replace(sheet, base_seed=seed)
    man = replace(man, base_seed=seed)
    job = replace(
        JOB,
        age=28,
        nation=nation,
        staff=staff_job is not None,
        staff_job=staff_job,
        admitted_model="zimage_turbo",
        admitted_face_realism="realistic",
    )
    portrait, studio = _anatomy_spies(monkeypatch)
    narrative = Mock(wraps=portrait_setup.zimage_prompt._face_and_hair)
    realism = Mock(wraps=portrait_setup.zimage_prompt.resolve_face_realism)
    monkeypatch.setattr(portrait_setup.zimage_prompt, "_face_and_hair", narrative)
    monkeypatch.setattr(portrait_setup.zimage_prompt, "resolve_face_realism", realism)
    prepared = prepare_portrait(
        settings, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, sheet, man, gender
    )
    assert (
        _preparation_digest(prepared, settings, job)
        == _REGIONAL_PREPARATION_FREEZE[gender, staff_job, nation]
    )
    structure = prepared.render_context(settings, job)["effective"]["face_structure"]
    assert structure["brows"] in (
        {"thick_straight", "uneven_sparse"} if gender == "man" else {"thick_uneven"}
    )
    assert structure["words"] in prepared.prompt.positive
    assert structure == {
        **prepared.zimage_anatomy.axes,
        "words": portrait_setup.zimage_prompt.join_oxford(prepared.zimage_anatomy.cues),
    }
    narrative.assert_called_once()
    realism.assert_called_once()
    assert narrative.call_args.args[2] is prepared.realism
    assert narrative.call_args.args[3] is prepared.zimage_anatomy
    if staff_job == HUMAN_MANAGER_JOB:
        studio.assert_called_once()
        portrait.assert_not_called()
    else:
        portrait.assert_called_once()
        studio.assert_not_called()
    assert not any(
        term in structure["words"]
        for term in (
            "hooked",
            "aquiline",
            "high-bridged",
            "prominent brow ridge",
            "deep-set eyes",
        )
    )


def test_zimage_render_structure_uses_stored_companion_nation(
    conn, settings, tmp_path, monkeypatch
):
    nation = 135
    sheet = sample_sheet("regional", 31, 1, palette_mode="faithful", nation=nation, fm_skin_tone=5)
    seed = next(
        seed
        for seed in range(1000)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).tier
        == "characterful"
        and derive_female_look(
            seed, nation, skin_step=sheet.skin_step, palette_mode=effective_palette_mode(sheet)
        )
        == "east asian"
        and derive_female_look(
            seed, None, skin_step=sheet.skin_step, palette_mode=effective_palette_mode(sheet)
        )
        not in {"east asian", "southeast asian"}
        and select_combinatorial_anatomy(
            seed, male=False, age=28, realism=FaceRealism("characterful")
        ).axes["brows"]
        == "very_thick"
    )
    sheet = replace(sheet, base_seed=seed)
    assert sheet.companion_inputs.nation == nation
    job = replace(
        JOB,
        age=28,
        nation=None,
        staff=False,
        staff_job=None,
        admitted_model="zimage_turbo",
        admitted_face_realism="realistic",
    )
    portrait, studio = _anatomy_spies(monkeypatch)
    prepared = prepare_portrait(
        settings, KITS, CAREER, ImageStore(conn, tmp_path, CAREER), job, sheet, None, "woman"
    )
    assert (
        _preparation_digest(prepared, settings, job)
        == "71dd6e9af2f49a2b660fadf1859ee47d64178d4cca9aadf924bd6adad4a5f059"
    )
    portrait.assert_called_once()
    studio.assert_not_called()
    structure = prepared.render_context(settings, job)["effective"]["face_structure"]
    assert "East Asian" in prepared.prompt.positive
    assert structure["words"] in prepared.prompt.positive
    assert structure["brows"] == "thick_uneven"
    assert structure == {
        **prepared.zimage_anatomy.axes,
        "words": portrait_setup.zimage_prompt.join_oxford(prepared.zimage_anatomy.cues),
    }
    assert "fully clothed" in prepared.prompt.positive


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize(
    "case",
    [
        "legacy_player",
        "legacy_staff",
        "legacy_studio",
        "missing_player",
        "missing_studio",
        "authored_studio",
    ],
)
def test_zimage_preparation_exceptions(conn, settings, tmp_path, monkeypatch, gender, case):
    job = replace(
        JOB,
        age=None if case.startswith("missing") else 45,
        staff=not case.endswith("player"),
        staff_job=HUMAN_MANAGER_JOB
        if case.endswith("studio")
        else "coach"
        if case.endswith("staff")
        else None,
        admitted_model="zimage_turbo",
        admitted_face_realism="realistic",
    )
    legacy = case.startswith("legacy")
    sheet = SHEET if legacy else sample_sheet("club", 7, 1, palette_mode="faithful", nation=135)
    man = MAN if legacy else sample_man_sheet("club", 7, 1, palette_mode="faithful", nation=135)
    studio = (
        StudioSettings(gender=gender, appearance_prompt="small freckles", outfit_prompt="navy coat")
        if case == "authored_studio"
        else None
    )
    portrait, studio_anatomy = _anatomy_spies(monkeypatch)
    prepared = prepare_portrait(
        settings,
        KITS,
        CAREER,
        ImageStore(conn, tmp_path, CAREER),
        job,
        sheet,
        man,
        gender,
        studio=studio,
    )
    assert (
        _preparation_digest(prepared, settings, job) == _EXCEPTION_PREPARATION_FREEZE[gender, case]
    )
    if case in {"authored_studio", "missing_player"}:
        portrait.assert_not_called()
        studio_anatomy.assert_not_called()
        assert prepared.zimage_anatomy is None
        if case == "authored_studio":
            assert "small freckles" in prepared.prompt.positive
            assert "facial features include" not in prepared.prompt.positive
            assert "face_structure" not in prepared.render_context(settings, job)["effective"]
        else:
            assert prepared.prompt is None
    elif case.endswith("studio"):
        studio_anatomy.assert_called_once()
        portrait.assert_not_called()
    else:
        portrait.assert_called_once()
        studio_anatomy.assert_not_called()


@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize(
    "model,ready,role,mode",
    [
        ("zimage_turbo", True, "player", "match"),
        ("zimage_turbo", True, "keeper", "match"),
        ("zimage_turbo", True, "coach", "white_studio"),
        ("zimage_turbo", True, "journalist", "white_studio"),
        ("zimage_turbo", True, "agent", "white_studio"),
        ("zimage_turbo", False, "player", "studio"),
        ("zimage_turbo", False, "keeper", "studio"),
        ("zimage_turbo", False, "coach", "studio"),
        ("zimage_turbo", True, HUMAN_MANAGER_JOB, "studio"),
        ("realvis", True, "player", "studio"),
        ("animagine", True, "player", "studio"),
    ],
)
def test_classic_prompt_gate(conn, settings, tmp_path, gender, model, ready, role, mode):
    settings = replace(
        settings,
        style=replace(settings.style, model=model),
        picture=replace(settings.picture, background="gunzo"),
    )
    job = replace(
        JOB,
        staff=role in ("coach", HUMAN_MANAGER_JOB),
        staff_job=role if role in ("coach", HUMAN_MANAGER_JOB) else None,
        goalkeeper=role == "keeper",
        media_role=role if role in ("journalist", "agent") else None,
        reserved_portrait_version=7,
    )
    # Different subject seeds detect accidental selection from the other gender's sheet.
    sheet = replace(SHEET, base_seed=9)
    man = replace(MAN, base_seed=11)
    images = ImageStore(conn, tmp_path, CAREER)
    studio = (
        StudioSettings(gender=gender, outfit_prompt="navy coat")
        if role == HUMAN_MANAGER_JOB
        else None
    )
    portrait = prepare_portrait(
        settings,
        KITS,
        CAREER,
        images,
        job,
        sheet,
        man,
        gender,
        studio=studio,
        birefnet_ready=ready,
    )
    assert portrait.prompt_mode == mode
    assert portrait.prompt is not None
    assert ("candid match-action" in portrait.prompt.positive) is (mode == "match")
    assert ("pure-white studio backdrop" in portrait.prompt.positive) is (mode == "white_studio")
    standard = prepare_portrait(
        replace(settings, picture=replace(settings.picture, background="studio")),
        KITS,
        CAREER,
        images,
        job,
        sheet,
        man,
        gender,
        studio=studio,
        birefnet_ready=ready,
    )
    if mode == "match":
        expected_pose, expected_backdrop = (
            (
                "leaning slightly forward with shoulders angled and eyes fixed ahead",
                "sunlit pitch light on the face with softly blurred shaded stands",
            )
            if gender == "man"
            else (
                "looking toward the touchline with a focused expression",
                "diffused daylight with softly blurred bands of crowd colour",
            )
        )
        assert portrait.version == 7
        assert portrait.sheet is sheet and portrait.man is man
        assert portrait.pose_text() == expected_pose
        assert portrait.backdrop_text() == expected_backdrop
        text = portrait.prompt.positive
        assert expected_pose in text and expected_backdrop in text
        assert "match jersey" in text
        assert ("goalkeeper gloves" in text) == (role == "keeper")
        assert ("green" if role == "keeper" else "red") in text.split(" wears ", 1)[1].split(
            ", fully clothed.", 1
        )[0]
        for cue in (
            "fully clothed",
            "centered head and upper shoulders",
            "face clearly visible",
            "arms and hands below the face",
            "200–300mm telephoto lens",
            "sharp focus on the eyes",
            "out-of-focus background",
        ):
            assert cue in text
        assert text.endswith("is the only person in the picture.")
        assert standard.prompt is not None
        identity = standard.prompt.positive.split(". ", 1)[1].split(
            " He wears " if gender == "man" else " She wears ", 1
        )[0]
        assert identity in text
    elif mode == "studio":
        assert portrait.prompt == standard.prompt
        assert portrait.setup == standard.setup
        assert portrait.pose_text() == standard.pose_text()
        assert portrait.backdrop_text() == standard.backdrop_text()
    context = portrait.render_context(settings, job)
    assert (context["card_style"], context["prompt_mode"], context["crop_box"]) == (
        "classic",
        mode,
        None,
    )


@pytest.mark.parametrize("gender", ["woman", "man"])
def test_render_context_records_animagine_pompadour_substitution(conn, settings, tmp_path, gender):
    male = gender == "man"
    woman = sample_sheet("club", 7, 1, palette_mode="faithful")
    man = sample_man_sheet("club", 7, 1, palette_mode="faithful", nation=5)
    base = man if male else woman
    identity = replace(
        base.appearance,
        base_cut="pompadour",
        texture="straight",
        fringe="forehead",
        hair_detail="none",
    )
    kept_seed = next(
        s
        for s in range(100)
        if drawn_appearance(identity, photo=False, male=male, base_seed=s).base_cut == "pompadour"
    )
    replaced_seed = next(
        s
        for s in range(100)
        if drawn_appearance(identity, photo=False, male=male, base_seed=s).base_cut
        == "slicked back"
    )
    images = ImageStore(conn, tmp_path, CAREER)
    job = replace(JOB, staff=False, staff_job=None, age=25)
    anime_settings = replace(settings, style=replace(settings.style, model="animagine"))
    for seed, kept in ((kept_seed, True), (replaced_seed, False)):
        sheet_w = replace(woman, base_seed=seed, appearance=identity) if not male else woman
        sheet_m = replace(man, base_seed=seed, appearance=identity) if male else None
        prepared = prepare_portrait(
            anime_settings, KITS, CAREER, images, job, sheet_w, sheet_m, gender
        )
        record = prepared.render_context(anime_settings, job)
        assert record["appearance"]["base_cut"] == "pompadour"
        if kept:
            assert "pompadour" in prepared.prompt.positive
            assert "base_cut" not in record["substitutions"]
        else:
            assert "pompadour" not in prepared.prompt.positive
            assert "hair slicked back, short hair" in prepared.prompt.positive
            assert (
                record["effective"]["hair_structure"]["base_cut"] == "hair slicked back, short hair"
            )
            assert record["substitutions"]["base_cut"] == "hair slicked back, short hair"

    # Photo models keep the sheet's pompadour even on a seed that Animagine substitutes.
    sheet_w = replace(woman, base_seed=replaced_seed, appearance=identity) if not male else woman
    sheet_m = replace(man, base_seed=replaced_seed, appearance=identity) if male else None
    for model in ("realvis", "zimage_turbo"):
        photo_settings = replace(settings, style=replace(settings.style, model=model))
        prepared = prepare_portrait(
            photo_settings, KITS, CAREER, images, job, sheet_w, sheet_m, gender
        )
        record = prepared.render_context(photo_settings, job)
        assert BASE_CUTS["pompadour"].words.photo in prepared.prompt.positive
        assert "base_cut" not in record["substitutions"]
