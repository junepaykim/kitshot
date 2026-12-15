"""Pure role-to-model routing for settings and queue records."""

from dataclasses import replace

import pytest

from kitshot.core.job_records import Job
from kitshot.core.settings_values import (
    IMAGE_MODELS,
    MODEL_CHOICES,
    ROLE_MODEL_CHOICES,
    StyleSettings,
)


def test_model_choices_keep_the_renderer_keys_and_order() -> None:
    assert MODEL_CHOICES == ("realvis", "zimage_turbo", "animagine")
    assert ROLE_MODEL_CHOICES == ("same", "realvis", "zimage_turbo", "animagine")
    assert "same" not in IMAGE_MODELS


@pytest.mark.parametrize("primary", MODEL_CHOICES)
@pytest.mark.parametrize("staff", ROLE_MODEL_CHOICES)
@pytest.mark.parametrize("journalist", ROLE_MODEL_CHOICES)
def test_all_48_role_model_choices_resolve_in_role_order(
    primary: str, staff: str, journalist: str
) -> None:
    style = StyleSettings(primary, staff_model=staff, journalist_model=journalist)
    expected = (
        primary,
        primary if staff == "same" else staff,
        primary if journalist == "same" else journalist,
    )
    assert (style.model, style.staff_model, style.journalist_model) == (primary, staff, journalist)
    assert style.role_models() == expected
    assert style.active_models() == tuple(
        key for i, key in enumerate(expected) if key not in expected[:i]
    )
    assert len(style.active_models()) == len(set(expected))
    assert all(key in IMAGE_MODELS for key in style.active_models())


def test_inheritance_tracks_players_but_the_same_explicit_key_stays_pinned() -> None:
    style = StyleSettings("realvis", staff_model="same", journalist_model="realvis")
    assert style.role_models() == ("realvis", "realvis", "realvis")
    changed = replace(style, model="animagine")
    assert changed.role_models() == ("animagine", "animagine", "realvis")
    assert changed.active_models() == ("animagine", "realvis")
    assert (changed.staff_model, changed.journalist_model) == ("same", "realvis")


def test_style_preserves_existing_positional_arguments() -> None:
    style = StyleSettings("realvis", "female", "male", "varied", "free")
    assert (style.player_gender, style.staff_gender, style.framing, style.palette_mode) == (
        "female",
        "male",
        "varied",
        "free",
    )
    assert style.role_models() == ("realvis", "realvis", "realvis")


@pytest.mark.parametrize(
    ("staff", "staff_job", "media_role", "expected"),
    [
        (False, None, None, "realvis"),
        (True, None, None, "animagine"),
        (True, "manager (you)", None, "animagine"),
        (True, "manager", None, "animagine"),
        (True, "coach", None, "animagine"),
        (True, "scout", None, "animagine"),
        (True, "physio", None, "animagine"),
        (True, "director", None, "animagine"),
        (False, None, "personal assistant", "animagine"),
        (False, None, "press officer", "animagine"),
        (False, None, "player liaison officer", "animagine"),
        (False, None, "supporter spokesperson", "animagine"),
        (False, None, "journalist", "zimage_turbo"),
        (False, None, "external commentator", "zimage_turbo"),
        (False, None, "", "zimage_turbo"),
        (True, "coach", "journalist", "animagine"),
    ],
)
def test_role_routing_covers_staff_media_and_defensive_precedence(
    staff: bool, staff_job: str | None, media_role: str | None, expected: str
) -> None:
    style = StyleSettings("realvis", staff_model="animagine", journalist_model="zimage_turbo")
    job = Job(
        id=1,
        unique_id=1000,
        kind="initial",
        group="a",
        target_club_id=None,
        target_band=None,
        name="Person",
        at_my_club=True,
        goalkeeper=False,
        height_cm=None,
        strength=None,
        age=40,
        staff=staff,
        staff_job=staff_job,
        media_role=media_role,
    )
    assert style.model_for(staff=staff, media_role=media_role) == expected
    assert job.portrait_model(style) == expected
