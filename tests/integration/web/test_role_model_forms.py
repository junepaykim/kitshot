"""FEAT-021 model choice and history presentation with plain posted values."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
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
            "Same as players (Low-spec photo)",
        ),
        (
            "ko",
            ("선수 모델", "스태프 모델", "기자 모델"),
            "선수 모델과 동일",
            "선수 모델과 동일 (실사·저사양)",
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


@pytest.mark.parametrize(
    ("lang", "full_labels", "short_labels", "redraw", "slower"),
    [
        (
            "en",
            ("Photo (Z-Image-Turbo)", "Photo · Low-spec (RealVisXL)", "Anime (Animagine XL)"),
            ("Photo", "Low-spec photo", "Anime"),
            "does not support reference-face redraws",
            "slower than RealVisXL",
        ),
        (
            "ko",
            ("실사 (Z-Image-Turbo)", "실사·저사양 (RealVisXL)", "애니 (Animagine XL)"),
            ("실사", "실사·저사양", "애니"),
            "기존 얼굴을 참조하는 다시 그리기를 지원하지 않습니다",
            "RealVisXL보다 생성 시간이 길고",
        ),
    ],
)
def test_repositioned_model_labels_and_redraw_caveat(
    lang: str,
    full_labels: tuple[str, ...],
    short_labels: tuple[str, ...],
    redraw: str,
    slower: str,
) -> None:
    t = Translator(lang)
    assert MODEL_CHOICES == ("zimage_turbo", "realvis", "animagine")
    assert choices_of(PLAYER, t) == tuple(zip(MODEL_CHOICES, full_labels, strict=True))
    assert tuple(t(f"settings.short_model.{key}") for key in MODEL_CHOICES) == short_labels
    assert redraw in t("settings.note.style")
    assert slower in t("settings.note.style")


@pytest.mark.parametrize("lang", LANGUAGES)
def test_upgrade_offer_outside_closed_guide(tmp_path: Path, lang: str) -> None:
    from contextlib import closing

    from support.config import write_config

    from kitshot.persistence.settings import load_settings
    from kitshot.pipeline.settings_history import decide_model_onboarding, save
    from kitshot.setup.hardware import Hardware
    from kitshot.setup.models import DownloadStatus, ModelDownload, ModelsStatus, files_for
    from kitshot.web import guide
    from kitshot.web.context import AppContext
    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.presentation import create_templates, text_context

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    card = Hardware(
        "Synthetic Ampere", 16 * 2**30, capability="8.6", native_bf16=True, free_bytes=14 * 2**30
    )

    def provider(key: str) -> ModelsStatus:
        files = files_for(key)
        return ModelsStatus(key, tmp_path / "hub", files, (), 100 * 2**30)

    download = ModelDownload(["unused"])
    deps = AppDependencies(
        AppContext(path, config, hardware=lambda: card, models=provider, download=download)
    )
    assert deps.card.get() == card
    with closing(deps.connect()) as conn:
        conn.execute("UPDATE model_onboarding SET origin='upgrade' WHERE id=1")
        save(conn, {STAFF: "animagine"}, defaults_path=config)

    translator = Translator(lang)
    template = create_templates().env.get_template("_status.html")

    def render(*, running: bool = False) -> str:
        from dataclasses import replace

        with closing(deps.connect()) as conn:
            current = deps.settings_now(conn)
            context = guide.model_context(deps, conn, current)
            setup = deps.ctx.setup(current)
            if running:
                setup = replace(setup, download=DownloadStatus(running=True, model="zimage_turbo"))
                context["model_cancel_token"] = "synthetic-cancel"
            return template.render(
                **text_context(translator, current),
                **context,
                settings=current,
                guide=None,
                setup=setup,
                csrf_token="synthetic-csrf",
                careers=[],
            )

    page = render()
    assert 'id="setup"' not in page
    assert 'id="model-upgrade"' in page
    assert translator("model_choice.upgrade.title") in page
    assert translator("model_choice.upgrade.roles") in page
    assert translator("model_choice.reason.zimage_normal") in page
    assert translator("settings.note.style") in page
    assert translator("settings.choice.model.animagine") in page
    assert translator("settings.choice.model_override.same") in page
    assert 'name="action" value="preview"' in page
    assert 'name="action" value="select"' in page
    assert 'name="action" value="dismiss"' in page
    assert 'name="download_token" value=""' in page
    assert 'name="csrf_token" value="synthetic-csrf"' in page
    assert '<button class="primary" disabled data-download-label=' in page
    assert 'action="/setup/model-folder"' in page
    assert translator("model_choice.upgrade.low_space") in page

    page = render(running=True)
    assert 'name="action" value="cancel"' in page
    assert 'name="download_token" value="synthetic-cancel"' in page
    assert 'name="action" value="select"' not in page

    with closing(deps.connect()) as conn:
        decide_model_onboarding(conn, None, defaults_path=config)
    assert 'id="model-upgrade"' not in render()


def test_upgrade_preview_browser_actions() -> None:
    import shutil

    from support.paths import ROOT

    from kitshot.platform.procs import run_quiet

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise browser JavaScript")
    run_quiet(
        [
            node,
            Path(__file__).with_name("model_upgrade.cjs"),
            ROOT / "src/kitshot/web/static/app-settings.js",
        ],
        check=True,
        timeout=15,
    )
