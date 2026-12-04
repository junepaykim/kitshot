"""Manager Studio preparation returns the sheets used for setup and prompting."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from kitshot.core.job_records import Career, Job
from kitshot.core.kit_values import ClubKits, Kit, KitTable
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_studio import StudioLook
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import Settings
from kitshot.core.shoot import Backdrop, shoot_for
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


@pytest.mark.parametrize(("gender", "hair"), [("man", "shaved"), ("woman", "braid")])
def test_studio_prepares_the_selected_outfit_sheets_and_prompt(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path, gender: str, hair: str
) -> None:
    settings = replace(settings, style=replace(settings.style, model="realvis", framing="varied"))
    images = ImageStore(conn, tmp_path, CAREER)
    man = MAN if gender == "man" else None
    args = (settings, KITS, CAREER, images, JOB, SHEET, man, gender)
    ordinary = prepare_portrait(*args)
    assert ordinary == prepare_portrait(*args, look=None)
    assert ordinary.sheet == SHEET and ordinary.man == man and ordinary.look is None
    assert ordinary.setup.wear.look == "track jacket"
    assert ordinary.setup.backdrop == Backdrop("gradient", ("grey",))
    assert ordinary.prompt and "red club track jacket" in ordinary.prompt.positive
    assert prepare_portrait(*args, look=StudioLook()) == replace(ordinary, look=StudioLook())

    look = StudioLook("three-piece suit", True, "goatee", hair, "serious", "은빛 단추")
    result = prepare_portrait(*args, look=look)
    assert result == prepare_portrait(*args, look=StudioLook.from_json(look.to_json()))
    assert result.look == look
    assert result.setup == setup_portrait(settings, KITS, CAREER, JOB, SHEET, 1, man, look=look)
    assert result.setup.wear.look == "three-piece suit"
    assert result.prompt is not None
    for words in ("three-piece suit", "wears glasses.", "a serious expression", "은빛 단추."):
        assert words in result.prompt.positive
    if man is not None:
        assert result.man == replace(
            man, hair_style="shaved", glasses=True, facial_hair="goatee", expression="serious"
        )
        assert "a shaved head, a goatee" in result.prompt.positive
        assert result.setup.backdrop == Backdrop("gradient", ("green",))
    else:
        assert result.man is None
        assert result.sheet == replace(
            SHEET, hair_style="braid", accessory="glasses", expression="serious"
        )
        assert "blue hair in a single braid" in result.prompt.positive
        assert result.setup.backdrop == ordinary.setup.backdrop


def test_player_shoot_uses_the_overridden_hair_before_choosing_its_backdrop(
    settings: Settings,
) -> None:
    player = replace(JOB, staff=False, staff_job=None)
    args = (settings, KITS, CAREER, player, SHEET, 1, MAN)
    ordinary = setup_portrait(*args)
    shaved = setup_portrait(*args, look=StudioLook(hair_style="shaved", outfit="bench coat"))
    assert ordinary.shoot == shoot_for(HOME, "grey", 1, 1, home=HOME, age=45)
    assert shaved.shoot == shoot_for(HOME, "", 1, 1, home=HOME, age=45)
    assert shaved.backdrop != ordinary.backdrop
