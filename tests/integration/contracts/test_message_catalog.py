"""The English and Korean message catalogs hold the same texts, and every key the templates,
routes and settings use is in them (Phase 12a).

Invariant: a page in either language never shows a raw key or misses a value to fill in.
"""

from __future__ import annotations

import re
import string
from dataclasses import fields as dataclass_fields
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.core import kit_values, manager_studio, presets
from kitshot.core.classify import MY_CLUB_PARTS, WHERE_TEXT, WHO_TEXT, WHY_CODES, Why
from kitshot.core.cutoffs import SCOPES as LEAGUE_SCOPES
from kitshot.core.domain import JOB_KINDS
from kitshot.core.problems import KINDS as PROBLEM_KINDS
from kitshot.core.records import CLUB_CHANGE_NUMBERS, Personality
from kitshot.core.settings_values import (
    ASPECT_CHOICES,
    CUTOFF_MODES,
    CUTOFF_SCOPES,
    DETAIL_SIZES,
    FACE_REALISM_MODES,
    GENDER_CHOICES,
    GENERATION_GENDERS,
    LANGUAGE_CHOICES,
    MODEL_CHOICES,
    PALETTE_MODES,
    PICTURE_BACKGROUNDS,
    PORTRAIT_FRAMINGS,
    ROLE_MODEL_CHOICES,
    THEME_CHOICES,
)
from kitshot.core.traits import EXPRESSION_V2, LEANS, LEANS_V2, TRAIT_TABLES, EyeAppearance
from kitshot.core.whats_new import CATEGORIES as WHATS_NEW_CATEGORIES
from kitshot.i18n import LANGUAGES, Translator, catalog
from kitshot.persistence import club_queries
from kitshot.persistence.player_queries import SORTS
from kitshot.persistence.settings import load_defaults
from kitshot.pipeline.manual import REFUSALS
from kitshot.runtime.contracts import (
    SYNC_NUMBERS,
    WATCHER_REASONS,
    WATCHER_STATES,
    WORKER_REASONS,
)
from kitshot.setup.models import REPOS
from kitshot.web import presentation
from kitshot.web.filters import (
    GALLERY_SORTS,
    GROUP_FILTERS,
    LEAGUES,
    ORIGINS,
    PHOTO_FILTERS,
    PICTURE_FILTERS,
    ROLES,
    SCOPES,
    SHOWN,
    WHERE_FILTERS,
)
from kitshot.web.forms import INT_CHOICES, TABS, editable_keys, settings_sections
from kitshot.web.messages import CHECK_FAILURES, JOB_REASONS, why_chip, why_sentence
from kitshot.web.queries.kits import KIT_SOURCES
from kitshot.web.queries.players import SHOT_FIELDS
from kitshot.web.routes.storage import ACTIONS as STORAGE_ACTIONS

WEB = ROOT / "src" / "kitshot" / "web"
PLURAL = re.compile(r"\.(one|other)$")
# t("key" ...), tr("key" ...), t('key' ...) and the catalog keys handed to the script.
LITERAL_KEY = re.compile(r"""\btr?\(\s*["']([a-z_][a-z0-9_.\- ]*)["']""")
CONDITIONAL_KEY = re.compile(r"""\btr?\(\s*["']([a-z_][a-z0-9_.]*)["']\s+if\b""")
TERNARY_ELSE = re.compile(
    r"""\belse\s+["']((?:msg|player|players|status|dash|setup)\.[a-z0-9_.]+)["']"""
)
WORKER_STATES = (
    "starting", "idle", "paused", "waiting", "setup", "running", "error", "gpu-fault", "stopped",
    "restarting",
)  # fmt: skip


def base_keys(lang: str) -> dict[str, list[str]]:
    """Key without its plural form -> its texts."""
    keys: dict[str, list[str]] = {}
    for key, text in catalog(lang).items():
        keys.setdefault(PLURAL.sub("", key), []).append(text)
    return keys


def test_deferred_scripts_receive_all_literal_catalog_keys() -> None:
    # Script extraction must keep the page text payload complete for every consumer.
    literal = re.compile(r"""\btext\(\s*["']([a-z_][a-z0-9_.]+)["']""")
    available = set(presentation.JS_TEXTS)
    for script in (WEB / "static").glob("app-*.js"):
        keys = set(literal.findall(script.read_text(encoding="utf-8")))
        assert keys <= available, (script.name, keys - available)


def fields(text: str) -> set[str]:
    return {name.split(":")[0] for _, name, _, _ in string.Formatter().parse(text) if name}


def test_both_catalogs_have_the_same_keys_and_values_to_fill_in() -> None:
    en, ko = base_keys("en"), base_keys("ko")
    assert sorted(set(en) - set(ko)) == []
    assert sorted(set(ko) - set(en)) == []
    assert all("스탭" not in text for texts in ko.values() for text in texts)
    for key, texts in en.items():
        wanted = set().union(*(fields(t) for t in texts))
        for text in ko[key]:
            # Korean may leave out {count} where English needs it only to pick the form.
            assert fields(text) <= wanted, key
            assert fields(text) >= wanted - {"count"}, key


@pytest.mark.parametrize("lang", LANGUAGES)
def test_every_age_look_is_named(lang: str) -> None:
    """W01-W12 each have a name in both languages, all different (2026-11-29)."""
    from kitshot.core.age import WORDINGS

    texts = catalog(lang)
    names = [texts[f"band.{look}"] for look in WORDINGS]
    assert len(names) == 12 and len(set(names)) == 12
    assert not any(key.startswith("band.") and key[5:] not in WORDINGS for key in texts)


def test_every_text_formats() -> None:
    for lang in LANGUAGES:
        for key, text in catalog(lang).items():
            names = fields(text)
            text.format(**{n: 1 for n in names})  # no stray braces
            assert "{{" not in text, key


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_sync_eta_formats_start_time_without_the_old_thirty_second_estimate(lang: str) -> None:
    message = Translator(lang)("dash.sync.running", started="14:05")
    assert "14:05" in message
    assert "30" not in message and "half a minute" not in message


# Values that count something: shown with a thousands separator, "1,552" (Phase 17a). The
# durations ("{count} min") and the download sizes are worded by their own helpers.
COUNT_FIELDS = {"count", "current", "published", "picked", "mapped", "done", "failed", "before",
                "after", "page", "pages", "index", "files"}  # fmt: skip
NOT_COUNTS = ("dur.", "setup.models.progress")


def test_every_count_has_a_thousands_separator() -> None:
    for lang in LANGUAGES:
        for key, text in catalog(lang).items():
            if key.startswith(NOT_COUNTS):
                continue
            for _, name, spec, _ in string.Formatter().parse(text):
                if name in COUNT_FIELDS:
                    assert spec == ",", f"{lang} {key}: {{{name}}}"


@pytest.mark.parametrize(
    ("lang", "chip", "reason", "coverage"),
    [
        (
            "en",
            "Press-conference journalist",
            "A press-conference journalist covering my club's country",
            "press-conference journalists covering",
        ),
        (
            "ko",
            "기자회견 취재 기자",
            "내 구단 국가를 취재하는 기자회견 참석 기자",
            "내 구단 국가를 취재하는 기자회견 참석 기자",
        ),
    ],
)
def test_journalist_messages_describe_press_conference_coverage(
    lang: str, chip: str, reason: str, coverage: str
) -> None:
    t = Translator(lang)
    assert why_chip(Why("journalist"), t) == chip
    assert why_sentence(Why("journalist"), t) == reason
    assert t("player.journalist_local") == (reason.removeprefix("A ") if lang == "en" else reason)
    for key in (
        "settings.tip.media",
        "settings.field_tip.journalists",
    ):
        assert coverage in t.template(key), key


@pytest.mark.parametrize(
    ("lang", "expected"),
    [("en", "1,552</a> (1,203 in graphics pack)"), ("ko", "1,552장</a> (그래픽 팩에 1,203장)")],
)
def test_big_numbers_read_the_same_way_everywhere(lang: str, expected: str) -> None:
    t = presentation.HtmlText(Translator(lang))
    assert expected in t("dash.counts.pictures_value", current=1552, published=1203)
    num = presentation.create_templates().env.filters["num"]
    assert (num(1552), num(12), num("?")) == ("1,552", "12", "?")


def used_keys() -> set[str]:
    sources = [*(WEB / "templates").glob("*.html"), *WEB.rglob("*.py")]
    keys: set[str] = set()
    for path in sources:
        source = path.read_text(encoding="utf-8")
        keys.update(LITERAL_KEY.findall(source))
        keys.update(CONDITIONAL_KEY.findall(source))
        keys.update(TERNARY_ELSE.findall(source))
    return {k for k in keys if not k.endswith(".")}


def test_every_literal_key_is_in_the_catalog() -> None:
    known = set(base_keys("en"))
    used = used_keys()
    assert len(used) > 300  # the scan found the templates
    assert sorted(used - known) == []


def vocabulary_keys() -> list[str]:
    keys = [f"kind.{k}" for k in JOB_KINDS] + [f"tier.{n}" for n in range(6)]
    keys += [f"manager.preset.{p.id}" for p in manager_studio.BUILTIN_PRESETS]
    keys += [f"worker.state.{s}" for s in WORKER_STATES]
    keys += [f"side.{s}" for s in ("available", "deferred", "latest", "failed")]
    keys += [f"job_status.{s}" for s in ("queued", "running", "done", "failed", "cancelled")]
    keys += [f"players.league.{k}" for k in LEAGUES] + [f"players.origin.{k}" for k in ORIGINS]
    keys += [f"players.role.{k}" for k in ROLES] + [f"players.group.{k}" for k in GROUP_FILTERS]
    keys += [f"players.picture.{k}" for k in PICTURE_FILTERS]
    keys += [f"players.photo.{k}" for k in PHOTO_FILTERS] + [f"players.scope.{k}" for k in SCOPES]
    keys += [f"players.sort.{k}" for k in SORTS] + [f"players.shown.{k}" for k in SHOWN]
    # A player's reasons (Phase 17h): web/messages.py words them by code.
    built = {"part", "part_cut", "cut"}
    keys += [f"why.{c}" for c in WHY_CODES if c not in built and not Why(c).tracking]
    keys += [f"why.full.{c}" for c in WHY_CODES if c not in built]
    keys += ["why.full.cut", "why.full.cut_everywhere", "why.full.part_cut"]
    keys += [f"why.{kind}.{part}" for part in MY_CLUB_PARTS for kind in ("part", "full.part")]
    keys += [f"why.{kind}.{where}" for where in WHERE_TEXT for kind in ("where", "full.where")]
    keys += [f"why.who.{who}" for who in WHO_TEXT]
    keys += ["why.met", "why.met_full", "why.met_share"]
    keys += [f"settings.choice.detail_size.{k}" for k in DETAIL_SIZES]
    keys += [f"settings.choice.mode.{k}" for k in CUTOFF_MODES]
    keys += [f"settings.choice.scope.{k}" for k in CUTOFF_SCOPES]
    keys += [f"settings.choice.aspect.{k}" for k in ASPECT_CHOICES]
    keys += [f"settings.tab.{k}" for k in TABS]
    keys += ["settings.tip.media"]
    keys += [f"cutoffs.found.{k}" for k in LEAGUE_SCOPES]
    keys += [f"settings.choice.language.{k}" for k in LANGUAGE_CHOICES]
    keys += [f"settings.choice.theme.{k}" for k in THEME_CHOICES]
    keys += [f"settings.choice.model.{k}" for k in MODEL_CHOICES]
    keys += [
        "settings.choice.model_override.same",
        "settings.field_tip.staff_model",
        "settings.field_tip.journalist_model",
    ]
    keys += [
        f"player.agent_{kind}_clients"
        for kind in ("priority", "club", "league", "adjacent", "continental")
    ]
    keys += [f"model_role.{role}" for role in ("players", "staff", "journalists")]
    keys += [f"settings.choice.gender.{k}" for k in GENDER_CHOICES]
    keys += [f"settings.choice.generation_gender.{k}" for k in GENERATION_GENDERS]
    keys += [f"settings.choice.framing.{k}" for k in PORTRAIT_FRAMINGS]
    keys += [f"settings.choice.palette_mode.{k}" for k in PALETTE_MODES]
    keys += [f"settings.palette_tip.{k}" for k in PALETTE_MODES]
    keys += [f"settings.palette_help.{k}" for k in PALETTE_MODES]
    keys += [f"settings.choice.face_realism.{k}" for k in FACE_REALISM_MODES]
    keys += [f"settings.realism_help.{k}" for k in FACE_REALISM_MODES]
    keys += [f"settings.choice.background.{k}" for k in PICTURE_BACKGROUNDS]
    keys += [f"settings.short_model.{k}" for k in ROLE_MODEL_CHOICES]
    keys += [f"settings.choice.personality_weight.{k}" for k in INT_CHOICES["personality_weight"]]
    roles = (
        "journalist",
        "press officer",
        "personal assistant",
        "player liaison officer",
        "supporter spokesperson",
        "agent",
        "intermediary",
        "super_agent",
        "top_intermediary",
    )
    keys += [f"{namespace}.{role}" for namespace in ("tag.media", "gallery.role") for role in roles]
    keys += [f"dash.sync.trigger.{k}" for k in ("poller", "sync now", "command")]
    keys += [f"dash.sync.chip.{k}" for k in SYNC_NUMBERS if k not in CLUB_CHANGE_NUMBERS]
    keys += [f"dash.sync.club.{k}" for k in CLUB_CHANGE_NUMBERS]
    keys += [f"dash.worker.generate_now_why.{k}" for k in ("fm", "held", "both")]
    keys += [f"dash.worker.cpu.{k}" for k in ("finalize", "cutout", "publish")]
    keys += [f"worker.drawing.{k}" for k in JOB_KINDS]
    keys += ["kind.season_outfit", "worker.drawing.season_outfit"]
    keys += list(presentation.JS_TEXTS)
    keys += [f"worker.reason.{code}" for code in WORKER_REASONS]
    keys += [
        f"hardware.{problem}"
        for problem in (
            "unsupported_card",
            "small_card",
            "amd_unsupported_card",
            "amd_runtime",
            "amd_wrong_target",
        )
    ]
    keys += [f"worker.short.{code}" for code in WORKER_REASONS]
    keys += [f"worker.cause.{c}" for c in ("gpu", "crash", "spawn")]
    keys += [f"worker.then.{c}" for c in ("review", "queue")]
    keys += [f"whats_new.kind.{k}" for k in WHATS_NEW_CATEGORIES]
    keys += [f"log.watcher.{code}" for code in WATCHER_REASONS]
    keys += [f"log.watcher_state.{state.replace(' ', '_')}" for state in WATCHER_STATES]
    keys += [f"msg.folder_open.{k}" for k in ("unavailable", "missing", "failed")]
    keys += [
        f"dur.{k}" for k in ("seconds", "minutes", "hours", "hours_minutes", "minutes_seconds")
    ]
    keys += ["settings.field_tip.banned_traits", "settings.field_tip.fallback_min_unique_id"]
    keys += [
        f"settings.field_tip.{k}"
        for k in (
            "continental_competition_ids",
            "vae_tiling",
            "unet_cpu_offload",
            "tagger_keep_on_gpu",
            "sdxl_late_cfg_skip",
            "league_max_age",
            "max_age",
            "palette_mode",
        )
    ]
    # Phase 17k: a quiet line under a setting, a box's example and FM27's folders by name.
    keys += ["settings.hint.generate_while_fm_running"]
    keys += ["settings.placeholder.continental_competition_ids"]
    keys += [f"settings.folders.{k}" for k in ("user", "install")]
    keys += [f"term.{k}" for k in ("a", "b", "c", "tracked", "pinned")]
    keys += [f"problem.{part}.{kind}" for kind in PROBLEM_KINDS for part in ("cause", "do")]
    keys += [f"manual.refusal.{code}" for code in REFUSALS]
    keys += [
        f"manual.error.{code}"
        for code in (
            "no_player", "busy", "nothing_to_retry", "no_image", "already_current",
            "enable_manager_first", "draft_count", "failed_check", "file_missing", "career_changed", "no_current", "no_candidate",
            "candidate_failed", "already_picked", "candidate_missing", "picture_changed",
        )
    ]  # fmt: skip
    keys += [f"problem.link.{k}" for k in ("log", "autoconfig", "models", "settings")]
    keys += [f"models.repo.{repo}" for repo in REPOS]
    keys += [f"settings.storage.button.{action}" for action in STORAGE_ACTIONS]
    keys += [f"settings.basic.{kind}" for kind in presets.KINDS]
    keys += [f"settings.basic.reach_option.{name}" for name in presets.REACH_STEPS]
    keys += [f"settings.basic.quality_option.{name}" for name in presets.QUALITY]
    for name in (*presets.QUALITY, "none", "none_amd"):
        keys += [f"hardware.preset.{name}.title", f"hardware.preset.{name}.note"]
    keys += [f"gallery.where_option.{k}" for k in WHERE_FILTERS]
    keys += [f"gallery.sort.{k}" for k in GALLERY_SORTS]
    keys += [f"review.failure.{key}" for _, key in CHECK_FAILURES]
    # The player page (FEAT-002): job reasons, personality leans and attributes.
    keys += [f"job_reason.{key}" for _, key in JOB_REASONS]
    keys += [f"queue.scope.{scope}" for scope in ("all", "manual", "auto")]
    keys += [f"queue.{action}" for action in ("generate", "redraw", "prioritize")]
    keys += [f"expression.{lean.expression}" for lean in (*LEANS, *LEANS_V2)]
    keys += [f"expression.{lean.secondary}" for lean in LEANS_V2]
    keys += [f"expression.{name}" for name in EXPRESSION_V2]
    keys += [f"trait.{name}" for name in TRAIT_TABLES]
    keys += [f"trait.{field.name}" for field in dataclass_fields(EyeAppearance)]
    keys += [
        f"trait.{name}"
        for name in (
            "hair_family",
            "base_cut",
            "texture",
            "hair_detail",
            "look",
            "glasses",
            "facial_hair",
            "greying_from",
        )
    ]
    for axis, choices in SHOT_FIELDS.items():
        keys.append(f"shot.label.{axis}")
        keys += [f"shot.{axis}.{choice}" for choice in choices]
    keys += [f"personality_attr.{f.name}" for f in dataclass_fields(Personality)]
    keys += [f"club.tab.{k}" for k in club_queries.TABS]
    keys += [
        f"manager.status.{state}"
        for state in ("never", "empty", "history", "pending", "repair", "no_folder", "published")
    ]
    keys += [f"manager.plugin.{notice}" for notice in ("affected", "local")]
    keys += [f"portrait_plugin.done.{action}" for action in ("enable", "disable", "recheck")]
    keys += [
        f"portrait_plugin.{part}.{state}"
        for part in ("probe", "state")
        for state in (
            "pending",
            "checking",
            "assigned",
            "incompatible",
            "failed",
            "identity",
            "storage",
            "cache",
            "legacy",
        )
    ]
    keys += [
        f"manager.done.{action}"
        for action in (
            "generate",
            "enable",
            "keep",
            "unlock",
            "choose",
            "publish",
            "draw",
            "choose_draft",
            "import-portrait",
            "revert",
        )
    ]
    keys += [f"group.{k}" for k in ("a", "b", "c")]  # My Club group-picker labels.
    keys += [f"club.status.{k}" for k in club_queries.STATUS_FILTERS]
    keys += [f"club.origin.{k}" for k in club_queries.ORIGIN_FILTERS]
    keys += [f"club.sort.{k}" for k in club_queries.SORTS]
    keys += [f"club.kit_source.{k}" for k in KIT_SOURCES]
    keys += [f"club.kit_colour.{k}" for k in kit_values.COLOURS]
    keys += [f"club.kit_pattern.{k}" for k in kit_values.PATTERNS]
    keys += [f"club.kit_error.{k}" for k in kit_values.KIT_ERROR_CODES]
    return keys


@pytest.mark.parametrize("lang", sorted(LANGUAGES))
def test_every_key_built_from_a_value_is_in_the_catalog(lang: str) -> None:
    t = Translator(lang)
    assert [k for k in vocabulary_keys() if not t.has(k)] == []


@pytest.mark.parametrize("lang", sorted(LANGUAGES))
def test_every_setting_has_a_title_and_a_label(lang: str, tmp_path: Path) -> None:
    t = Translator(lang)
    defaults = load_defaults()
    sections = settings_sections(dict(defaults), defaults, t)
    shown = {f.key for _, _, _, fs in sections for f in fs}
    assert shown == set(editable_keys(defaults))
    for section, title, _, fs in sections:
        assert title != section, f"no title for {section}"
        for f in fs:
            assert "_" not in f.label or f.key.startswith("age."), f"no label for {f.key}"


@pytest.mark.parametrize("lang", LANGUAGES)
def test_role_model_messages_keep_their_placeholder_contract(lang: str) -> None:
    templates = base_keys(lang)
    expected_fields = {
        "manager.staff_model": {"model"},
        "msg.models.stale": set(),
        "msg.storage.in_use_roles": {"name", "roles"},
        "settings.role_model.title": set(),
        "settings.role_model.customized": {"count"},
        "settings.role_model.inherit": {"model"},
        "settings.role_model.staff_disabled": set(),
        "settings.role_model.press_officers_disabled": set(),
        "settings.role_model.journalists_disabled": set(),
        "settings.role_model.disabled_targets": set(),
        "settings.role_model.missing": {"models", "size"},
        "settings.role_model.dashboard": set(),
        "settings.storage.in_use_roles": {"roles"},
        "setup.banner.models_missing": {"models", "size"},
        "setup.models.missing": {"models", "size"},
        "setup.models.confirm_batch": {"size"},
    }
    for key, wanted in expected_fields.items():
        assert all(fields(text) == wanted for text in templates[key]), key


@pytest.mark.parametrize("lang", LANGUAGES)
def test_role_model_details_escape_values_and_keep_the_setup_link(lang: str) -> None:
    t = presentation.HtmlText(Translator(lang))
    unsafe = "<img src=x>"
    checks = {
        "manager.staff_model": {"model": unsafe},
        "msg.storage.in_use_roles": {"name": unsafe, "roles": unsafe},
        "settings.role_model.inherit": {"model": unsafe},
        "settings.role_model.missing": {"models": unsafe, "size": "6.9 GB"},
        "setup.banner.models_missing": {"models": unsafe, "size": "6.9 GB"},
    }
    for key, values in checks.items():
        result = t(key, **values)
        assert unsafe not in result, key
        assert "&lt;img src=x&gt;" in result, key
    assert '<a href="/#setup">' in t(
        "setup.banner.models_missing", **checks["setup.banner.models_missing"]
    )


@pytest.mark.parametrize(
    ("lang", "role_labels", "summary"),
    [
        ("en", ("Players", "Staff", "Journalists"), ("1 custom choice", "2 custom choices")),
        ("ko", ("선수", "스태프", "기자"), ("직접 선택 1개", "직접 선택 2개")),
    ],
)
def test_role_model_names_and_customized_summary(lang, role_labels, summary) -> None:
    t = Translator(lang)
    assert (
        tuple(t(f"model_role.{role}") for role in ("players", "staff", "journalists"))
        == role_labels
    )
    assert tuple(t("settings.role_model.customized", count=count) for count in (1, 2)) == summary
    tooltip = t("settings.field_tip.staff_model")
    for role in (
        ("personal assistants", "press officers") if lang == "en" else ("비서", "홍보 담당자")
    ):
        assert role in tooltip


@pytest.mark.parametrize("lang", LANGUAGES)
def test_save_problem_and_watcher_placeholders(lang: str) -> None:
    texts = base_keys(lang)
    expected = {
        "problem.cause.no_save_in": {"folders"},
        "problem.cause.no_save": set(),
        "problem.do.no_save": set(),
        "problem.cause.cloud_save": {"name"},
        "problem.cause.cloud_save_unnamed": set(),
        "problem.do.cloud_save_unnamed": set(),
        "log.watcher.no_save_in": {"folders"},
        "log.watcher.no_save": set(),
        "log.watcher.cloud_save": {"name"},
        "log.watcher.cloud_save_unnamed": set(),
    }
    for key, wanted in expected.items():
        assert all(fields(text) == wanted for text in texts[key]), key


@pytest.mark.parametrize(
    "lang,summary", [("en", "Other careers (1,234)"), ("ko", "다른 커리어 1,234개")]
)
def test_dashboard_disclosure_and_disabled_photo_count_format(lang: str, summary: str) -> None:
    t = Translator(lang)
    assert t("dash.sync.others", count=1234) == summary
    disabled = t("dash.counts.off_in_settings", count=1234)
    assert "1,234" in disabled
    assert "/players?origin=existing&amp;role=players&amp;photo=none" in disabled
