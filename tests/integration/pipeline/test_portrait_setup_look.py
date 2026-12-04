"""Studio prompt preparation returns the setup and prompt used for drawing."""

from dataclasses import replace

import pytest

from kitshot.core.job_records import Career, Job
from kitshot.core.kit_values import ClubKits, Kit, KitTable
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.traits import sample_sheet
from kitshot.persistence.image_store import ImageStore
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
