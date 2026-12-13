"""FEAT-021 model choice and history presentation with plain posted values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from starlette.datastructures import FormData

from kitshot.core.settings_values import MODEL_CHOICES, ROLE_MODEL_CHOICES
from kitshot.i18n import LANGUAGES, Translator
from kitshot.web.forms import (
    change_lines,
    choice_name,
    choices_of,
    parse_settings_changes,
    parse_settings_form,
    setting_field,
    settings_sections,
)

PLAYER = "style.model"
STAFF = "style.staff_model"
JOURNALIST = "style.journalist_model"
OVERRIDES = (STAFF, JOURNALIST)
DEFAULTS = {PLAYER: "realvis", STAFF: "same", JOURNALIST: "same"}


@pytest.mark.parametrize(
    ("lang", "labels", "inherited", "live"),
    [
        (
            "en",
            ("Player model", "Staff model", "Journalist model"),
            "Same as players",
            "Same as players (Standard photo)",
        ),
        (
            "ko",
            ("선수 모델", "스태프 모델", "기자 모델"),
            "선수 모델과 동일",
            "선수 모델과 동일 (실사·표준)",
        ),
    ],
)
def test_role_model_fields_share_primary_choices_and_keep_neutral_defaults(
    lang: str, labels: tuple[str, ...], inherited: str, live: str
) -> None:
    t = Translator(lang)
    primary = setting_field(PLAYER, "realvis", "realvis", t)
    assert primary.kind == "choice" and primary.control == "segmented"
    assert primary.label == labels[0]
    assert tuple(value for value, _ in primary.choices) == MODEL_CHOICES
    for key, label in zip(OVERRIDES, labels[1:], strict=True):
        assert choice_name(key) == "model_override"
        assert choices_of(key, t) == (("same", inherited), *primary.choices)
        fd = setting_field(key, "realvis", "same", t, primary_model="realvis")
        assert fd.kind == "choice" and fd.control == "segmented"
        assert fd.label == label
        assert fd.choices == (("same", live), *primary.choices)
        assert fd.default_input == "same" and fd.default_text == inherited
        assert fd.text == "realvis" and fd.changed


@pytest.mark.parametrize("lang", LANGUAGES)
@pytest.mark.parametrize("primary", MODEL_CHOICES)
def test_role_model_section_labels_follow_the_current_player_model(lang: str, primary: str) -> None:
    t = Translator(lang)
    values = DEFAULTS | {PLAYER: primary, STAFF: "realvis"}
    [(_, _, _, fields)] = settings_sections(values, DEFAULTS, t)
    by_key = {fd.key: fd for fd in fields}
    live = t("settings.role_model.inherit", model=t(f"settings.short_model.{primary}"))
    assert by_key[STAFF].choices[0] == ("same", live)
    assert by_key[JOURNALIST].choices[0] == ("same", live)
    assert by_key[STAFF].text == "realvis"
    assert by_key[JOURNALIST].text == "same"


@pytest.mark.parametrize("player", MODEL_CHOICES)
@pytest.mark.parametrize("staff", ROLE_MODEL_CHOICES)
@pytest.mark.parametrize("journalist", ROLE_MODEL_CHOICES)
def test_role_model_forms_keep_every_raw_combination(
    player: str, staff: str, journalist: str
) -> None:
    posted = {PLAYER: player, STAFF: staff, JOURNALIST: journalist}
    assert parse_settings_form(FormData(posted), DEFAULTS) == (posted, {})
    assert parse_settings_changes(FormData(posted), DEFAULTS) == (posted, {})


def test_partial_role_model_save_posts_only_the_explicit_choice() -> None:
    assert parse_settings_changes(FormData({STAFF: "same"}), DEFAULTS) == ({STAFF: "same"}, {})
    assert parse_settings_changes(FormData({JOURNALIST: "realvis"}), DEFAULTS) == (
        {JOURNALIST: "realvis"},
        {},
    )


@pytest.mark.parametrize("lang", LANGUAGES)
@pytest.mark.parametrize("parse", [parse_settings_form, parse_settings_changes])
@pytest.mark.parametrize(
    ("key", "invalid", "allowed"),
    [
        (PLAYER, "same", MODEL_CHOICES),
        (STAFF, "unknown", ROLE_MODEL_CHOICES),
        (JOURNALIST, "unknown", ROLE_MODEL_CHOICES),
    ],
)
def test_role_model_forms_reject_invalid_choices_with_localized_errors(
    lang: str,
    parse: Callable[..., tuple[dict[str, Any], dict[str, str]]],
    key: str,
    invalid: str,
    allowed: tuple[str, ...],
) -> None:
    t = Translator(lang)
    _, errors = parse(FormData(DEFAULTS | {key: invalid}), DEFAULTS, t)
    assert errors == {key: t("settings.error.choice", choices=", ".join(allowed))}


@pytest.mark.parametrize("lang", LANGUAGES)
def test_role_model_history_distinguishes_inheritance_from_an_equal_explicit_choice(
    lang: str,
) -> None:
    t = Translator(lang)
    before = {STAFF: None, JOURNALIST: "realvis"}
    after = {STAFF: "realvis", JOURNALIST: "same"}
    inherited = t("settings.choice.model_override.same")
    pinned = t("settings.choice.model.realvis")
    lines = {line.key: line for line in change_lines(before, after, DEFAULTS, t)}
    assert (lines[STAFF].before, lines[STAFF].after) == (inherited, pinned)
    assert (lines[JOURNALIST].before, lines[JOURNALIST].after) == (pinned, inherited)
    assert lines[STAFF].label.endswith(t("settings.label.staff_model"))
    assert lines[JOURNALIST].label.endswith(t("settings.label.journalist_model"))
    [reset] = change_lines({STAFF: "realvis"}, {STAFF: None}, DEFAULTS, t)
    assert (reset.before, reset.after) == (pinned, inherited)
