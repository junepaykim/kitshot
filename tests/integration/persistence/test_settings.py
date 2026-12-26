from __future__ import annotations

import json
import os
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import pytest

from kitshot.persistence import settings as settings_module
from kitshot.persistence.db import transaction
from kitshot.persistence.settings import (
    DEFAULTS_PATH,
    FOUND,
    NOT_SET,
    PROJECT_ROOT,
    SettingsError,
    build_settings,
    check_override,
    flatten,
    load_defaults,
    load_local,
    load_settings,
    merge_overrides,
    picture_background,
    read_overrides,
    reset_overrides,
    set_override,
    set_overrides,
)


def test_defaults_load_into_typed_settings() -> None:
    s = load_settings()
    assert s.cutoffs.scope == "all"
    assert s.cutoffs.everywhere["a_ca"] == 165
    assert s.cutoffs.my_club.academy_alumni is True
    assert s.staff.include_human_manager is True
    assert s.facepacks.ignore_at_my_club is False
    assert s.groups.c.published_long_edge == 512
    assert s.age.b == ((15, "W02"), (19, "W04"), (25, "W07"), (29, "W09"))
    assert (s.reference.enabled, s.reference.scale, s.reference.other_clubs) == (True, 0.1, False)
    assert s.my_club.banned_traits == frozenset({"freckles", "muscular"})
    assert (s.body.short_below_cm, s.body.tall_from_cm) == (174, 191)
    assert (s.body.slim_strength_at_most, s.body.muscular_strength_from) == (4, 14)
    assert s.personality.weight == 2
    assert s.my_club.round_eyes == 0.2
    assert s.age.a_my_club[0] == (15, "W01") and s.age.a_my_club[-1] == (34, "W10")
    assert s.eligibility.football == "men"
    assert s.eligibility.continental_competition_ids == frozenset()
    assert s.overridden == frozenset()


def test_old_defaults_support_scope_without_rewriting_cutoffs(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    older = config_file.read_text(encoding="utf-8").replace('scope = "all"\n', "")
    config_file.write_text(older, encoding="utf-8")
    cells = {"cutoffs.share.a_ca": 5.5, "cutoffs.manual.b_pa": 147, "cutoffs.everywhere.a_pa": "-"}
    assert set_overrides(conn, cells, config_file).cutoffs.scope == "all"
    for scope in ("my_club", "my_league", "all"):
        current = set_overrides(conn, {"cutoffs.scope": scope}, config_file)
        assert current.cutoffs.scope == scope
        assert {k: current.values[k] for k in cells} == cells
    with pytest.raises(SettingsError, match=r"cutoffs\.scope"):
        set_override(conn, "cutoffs.scope", "my_country", config_file)
    assert read_overrides(conn) == cells


def test_relative_data_dir_resolves_against_the_project() -> None:
    s = load_settings()
    assert s.paths.data_dir == PROJECT_ROOT / "data"
    assert s.paths.db_path == PROJECT_ROOT / "data" / "facegen.db"
    games = s.paths.games_dir
    assert games is None or games.name == "games"


def test_older_defaults_draw_my_manager_and_can_opt_out(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    older = config_file.read_text(encoding="utf-8").replace("include_human_manager = true\n", "")
    assert "include_human_manager" not in older
    config_file.write_text(older, encoding="utf-8")
    assert load_settings(conn, config_file).staff.include_human_manager is True
    set_override(conn, "staff.include_human_manager", False, config_file)
    assert load_settings(conn, config_file).staff.include_human_manager is False


def test_older_defaults_can_opt_in_to_unet_offload(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    older = config_file.read_text(encoding="utf-8").replace("unet_cpu_offload = false\n", "")
    config_file.write_text(older, encoding="utf-8")
    assert load_settings(conn, config_file).render.unet_cpu_offload is False
    set_override(conn, "render.unet_cpu_offload", True, config_file)
    assert load_settings(conn, config_file).render.unet_cpu_offload is True


def test_age_cutoffs_default_to_off_in_older_custom_configs(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    older = (
        config_file.read_text(encoding="utf-8")
        .replace('league_max_age = "-"\n', "")
        .replace('max_age = "-"\n', "")
    )
    config_file.write_text(older, encoding="utf-8")
    defaults = load_settings(conn, config_file).cutoffs
    assert defaults.league_max_age is defaults.everywhere_max_age is None
    settings = set_overrides(
        conn,
        {"cutoffs.league_max_age": 23, "cutoffs.everywhere.max_age": 21},
        config_file,
    )
    assert (settings.cutoffs.league_max_age, settings.cutoffs.everywhere_max_age) == (23, 21)


@pytest.mark.parametrize("option", ["tagger_keep_on_gpu", "sdxl_late_cfg_skip"])
def test_older_render_configs_accept_the_new_switches(
    config_file: Path, conn: sqlite3.Connection, option: str
) -> None:
    older = config_file.read_text(encoding="utf-8").replace(f"{option} = true\n", "")
    config_file.write_text(older, encoding="utf-8")
    assert getattr(load_settings(conn, config_file).render, option) is True
    set_override(conn, f"render.{option}", False, config_file)
    assert getattr(load_settings(conn, config_file).render, option) is False


@pytest.mark.parametrize("preset", ["low", "low_6gb"])
def test_old_quality_bundle_and_its_history_preserve_residency(
    conn: sqlite3.Connection, preset: str
) -> None:
    from kitshot.core.presets import QUALITY, current
    from kitshot.pipeline import settings_history as history

    key = "render.tagger_keep_on_gpu"
    # A pre-upgrade settings row and history entry contain only old, non-default values.
    defaults = load_defaults()
    old = {k: v for k, v in QUALITY[preset].items() if k != key and v != defaults[k]}
    _store(conn, old)
    conn.execute(
        "INSERT INTO settings_history (at, label, before, after) VALUES (?, ?, ?, ?)",
        ("2026-11-28", f"preset.quality.{preset}", json.dumps(dict.fromkeys(old)), json.dumps(old)),
    )
    assert current("quality", load_settings(conn).values, defaults) == preset
    assert key not in read_overrides(conn)
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is True
    assert history.redo(conn).settings.render.tagger_keep_on_gpu is False
    changed = history.save(conn, {"groups.a.candidates": 1})
    assert changed.settings.render.tagger_keep_on_gpu is False
    assert changed.entries[0].before[key] is None and changed.entries[0].after[key] is False
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is False
    assert key not in read_overrides(conn)
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is True
    assert history.redo(conn).settings.render.tagger_keep_on_gpu is False
    assert history.redo(conn).settings.render.tagger_keep_on_gpu is False
    assert history.undo(conn).settings.groups.a.candidates == 2

    assert history.save_defaults(conn).settings.render.tagger_keep_on_gpu is True
    assert read_overrides(conn) == {}
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is False
    changed = history.save(conn, {"render.sdxl_late_cfg_skip": False}).settings.render
    assert changed.sdxl_late_cfg_skip is False and changed.tagger_keep_on_gpu is False
    assert load_settings(conn).render.tagger_keep_on_gpu is False

    history.save(conn, {key: True})
    assert read_overrides(conn)[key] is True
    assert load_settings(conn).render.tagger_keep_on_gpu is True
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is False
    assert history.redo(conn).settings.render.tagger_keep_on_gpu is True
    assert history.save_defaults(conn).settings.render.tagger_keep_on_gpu is True
    assert read_overrides(conn) == {}
    assert history.undo(conn).settings.render.tagger_keep_on_gpu is True
    assert read_overrides(conn)[key] is True
    assert history.save(conn, {key: False}).settings.render.tagger_keep_on_gpu is False
    assert current("quality", load_settings(conn).values, defaults) == preset


@pytest.mark.parametrize("upgrade", ["medium", "high"])
@pytest.mark.parametrize("previous_override", [False, True])
def test_low_preset_leaves_residency_inheritable_on_a_shared_database(
    conn: sqlite3.Connection, upgrade: str, previous_override: bool
) -> None:
    from kitshot.core.presets import QUALITY
    from kitshot.pipeline import settings_history as history

    key = "render.tagger_keep_on_gpu"
    if previous_override:
        set_override(conn, key, False)
    applied = history.save(conn, QUALITY["low"], label="preset.quality.low").settings
    assert applied.render.tagger_keep_on_gpu is False
    assert key not in applied.overridden
    assert key not in read_overrides(conn)

    # An older installation updates only the preset keys it knows.
    defaults = load_defaults()
    legacy_keys = {k: v for k, v in QUALITY[upgrade].items() if k != key}
    _store(conn, {k: v if v != defaults[k] else None for k, v in legacy_keys.items()})
    assert load_settings(conn).render.tagger_keep_on_gpu is True


def test_unrelated_edit_keeps_explicit_tagger_override_on_low(conn: sqlite3.Connection) -> None:
    from kitshot.core.presets import QUALITY

    key = "render.tagger_keep_on_gpu"
    set_overrides(conn, QUALITY["low"])
    assert key in set_override(conn, key, False).overridden

    changed = set_overrides(conn, {"display.language": "ko"})
    assert key in changed.overridden
    assert read_overrides(conn)[key] is False

    # An older installation selects High without writing the tagger setting.
    _store(conn, {k: v for k, v in QUALITY["high"].items() if k != key})
    assert load_settings(conn).render.tagger_keep_on_gpu is False


def test_individual_quality_edits_to_low_keep_explicit_residency(conn: sqlite3.Connection) -> None:
    from kitshot.core.presets import QUALITY
    from kitshot.pipeline import settings_history as history

    tagger = "render.tagger_keep_on_gpu"
    history.save(conn, {tagger: False})
    assert not history.save(conn, {tagger: False}).changed
    for key in ("groups.a.candidates", "groups.a.detail_size", "render.vae_tiling"):
        edited = history.save(conn, {key: QUALITY["low"][key]})
        assert tagger in edited.settings.overridden
    assert read_overrides(conn)[tagger] is False

    # An older installation switches back to High using only the keys it knows.
    _store(conn, {k: v for k, v in QUALITY["high"].items() if k != tagger})
    upgraded = load_settings(conn)
    assert tagger in upgraded.overridden and upgraded.render.tagger_keep_on_gpu is False


@pytest.mark.parametrize("action", ["preset", "defaults"])
def test_reapplying_matching_settings_restores_residency_inheritance(
    conn: sqlite3.Connection, action: str
) -> None:
    from kitshot.core.presets import QUALITY
    from kitshot.pipeline import settings_history as history

    key = "render.tagger_keep_on_gpu"
    if action == "preset":
        set_overrides(conn, QUALITY["low"])
        set_override(conn, key, False)
        outcome = history.save(conn, QUALITY["low"], label="preset.quality.low")
    else:
        set_override(conn, key, True)
        outcome = history.save_defaults(conn)

    assert outcome.entries[0].keys == [key]
    assert key not in outcome.settings.overridden and key not in read_overrides(conn)
    restored = history.undo(conn).settings
    assert key in restored.overridden and restored.values[key] == outcome.settings.values[key]


@pytest.mark.parametrize("one_at_a_time", [False, True])
def test_new_custom_quality_edits_preserve_the_untouched_switch(
    conn: sqlite3.Connection, one_at_a_time: bool
) -> None:
    edits = {"groups.a.candidates": 2, "groups.a.detail_size": "off", "render.vae_tiling": True}
    if one_at_a_time:
        for key, value in edits.items():
            assert set_override(conn, key, value).render.tagger_keep_on_gpu is True
    else:
        assert set_overrides(conn, edits).render.tagger_keep_on_gpu is True
    assert read_overrides(conn)["render.tagger_keep_on_gpu"] is True
    assert load_settings(conn).render.tagger_keep_on_gpu is True


def _write_low_defaults(config_file: Path, setting: str = "") -> None:
    low = (
        config_file.read_text(encoding="utf-8")
        .replace("candidates = 3\n", "candidates = 2\n")
        .replace('detail_size = "x1.5"\n', 'detail_size = "off"\n')
        .replace("vae_tiling = false\n", "vae_tiling = true\n")
        .replace(
            "tagger_keep_on_gpu = true\n", f"tagger_keep_on_gpu = {setting}\n" if setting else ""
        )
    )
    config_file.write_text(low, encoding="utf-8")


@pytest.mark.parametrize("setting,expected", [("", False), ("true", True), ("false", False)])
def test_low_custom_defaults_inherit_only_a_missing_residency_setting(
    conn: sqlite3.Connection, config_file: Path, setting: str, expected: bool
) -> None:
    _write_low_defaults(config_file, setting)
    assert load_settings(conn, config_file).render.tagger_keep_on_gpu is expected
    changed = set_override(conn, "render.sdxl_late_cfg_skip", False, config_file)
    assert changed.render.tagger_keep_on_gpu is expected
    assert load_settings(conn, config_file).render == changed.render


@pytest.mark.parametrize("preset", ["medium", "high"])
def test_legacy_low_toml_infers_residency_from_the_saved_preset(
    config_file: Path, conn: sqlite3.Connection, preset: str
) -> None:
    from kitshot.core.presets import QUALITY

    key = "render.tagger_keep_on_gpu"
    _write_low_defaults(config_file)
    defaults = load_defaults(config_file)
    assert defaults[key] is False
    _store(conn, {k: v for k, v in QUALITY[preset].items() if k != key and v != defaults[k]})
    assert load_settings(conn, config_file).render.tagger_keep_on_gpu is True
    assert (
        set_overrides(conn, {"render.sdxl_late_cfg_skip": False}, config_file).values[key] is True
    )
    assert key not in read_overrides(conn)


def test_disabled_custom_residency_is_kept_on_an_old_medium_profile(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    text = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        text.replace("tagger_keep_on_gpu = true", "tagger_keep_on_gpu = false"), encoding="utf-8"
    )
    _store(conn, {"groups.a.detail_size": "smaller"})
    assert load_settings(conn, config_file).render.tagger_keep_on_gpu is False


# A staff table saved by hand before W11 and W12 (2026-11-29): W01-W10 only, the old ages.
LEGACY_STAFF = {
    "age.staff.mode": "manual",
    "age.staff.W03": 25, "age.staff.W04": 32, "age.staff.W05": 39, "age.staff.W06": 46,
    "age.staff.W07": 53, "age.staff.W08": 61, "age.staff.W09": 68, "age.staff.W10": 75,
}  # fmt: skip


def _store(conn: sqlite3.Connection, values: dict[str, Any]) -> None:
    from kitshot.persistence.settings_store import write_overrides

    write_overrides(conn, values, updated_at="2026-11-28T00:00:00+00:00")


def test_a_table_saved_with_only_w01_to_w10_still_loads(conn: sqlite3.Connection) -> None:
    """The newer looks a saved table cannot take are left out of it; its own ages stay, and
    nothing is written for the newer looks."""
    _store(conn, LEGACY_STAFF)
    s = load_settings(conn)
    assert s.age.staff[-1] == (75, "W10")
    assert {w for _, w in s.age.staff}.isdisjoint({"W11", "W12"})
    assert s.values["age.staff.W11"] == s.values["age.staff.W12"] == "-"
    assert not {"age.staff.W11", "age.staff.W12"} & set(read_overrides(conn))
    # The other tables keep the new defaults, W11 and W12 among them.
    assert s.age.media == load_settings().age.media
    # Saving another setting, or another age of the same table, still works.
    assert set_override(conn, "age.staff.W03", 26).age.staff[1] == (26, "W03")
    assert set_overrides(conn, {"age.b.W04": 20}).age.b[1] == (20, "W04")
    assert not {"age.staff.W11", "age.staff.W12"} & set(read_overrides(conn))
    # Choosing a first age for a newer look by hand stores it.
    after = set_overrides(conn, {"age.staff.W11": 80, "age.staff.W12": 90})
    assert after.age.staff[-2:] == ((80, "W11"), (90, "W12"))


def test_a_saved_table_keeps_a_newer_look_that_fits_above_its_ages(
    conn: sqlite3.Connection,
) -> None:
    _store(conn, LEGACY_STAFF | {"age.staff.W08": 55, "age.staff.W09": 57, "age.staff.W10": 60})
    assert load_settings(conn).age.staff[-3:] == ((60, "W10"), (66, "W11"), (71, "W12"))
    _store(conn, {"age.staff.W10": 68})  # W11's default 66 no longer fits, W12's 71 does
    assert load_settings(conn).age.staff[-2:] == ((68, "W10"), (71, "W12"))


def test_undo_back_to_a_table_saved_before_the_newer_looks(conn: sqlite3.Connection) -> None:
    from kitshot.pipeline import settings_history as history

    _store(conn, LEGACY_STAFF)
    before = load_settings(conn).age.staff
    history.save(conn, {"age.staff.W03": 27})
    assert load_settings(conn).age.staff[1] == (27, "W03")
    assert history.undo(conn).settings.age.staff == before
    assert history.redo(conn).settings.age.staff[1] == (27, "W03")


def test_older_custom_defaults_without_the_newer_looks_load(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    lines = config_file.read_text(encoding="utf-8").splitlines(keepends=True)
    older = "".join(line for line in lines if not line.startswith(("W11 ", "W12 ")))
    older = older.replace('to = "W12"', 'to = "W10"')
    config_file.write_text(older, encoding="utf-8")
    s = load_settings(conn, config_file)
    assert s.values["age.staff.W11"] == "-" and s.age.staff[-1][1] == "W10"
    assert set_override(conn, "age.staff.W11", 70, config_file).values["age.staff.W11"] == 70


@pytest.mark.parametrize("key", ["cutoffs.league_max_age", "cutoffs.everywhere.max_age"])
def test_age_cutoffs_require_whole_ages_in_range_or_off(conn: sqlite3.Connection, key: str) -> None:
    for invalid in (True, "23", 23.5, -1, 101):
        with pytest.raises(SettingsError):
            set_override(conn, key, invalid)
    for valid in (0, 100, "-"):
        assert set_override(conn, key, valid).values[key] == valid


# --- FM27's folders: config/local.toml, then found on this PC, then not set (Phase 8) ---------


@pytest.fixture
def pc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The standard defaults file and a local.toml of our own, on a system of our choice, with
    whatever detection finds in `found`."""
    defaults = tmp_path / "default.toml"
    defaults.write_text(DEFAULTS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    local = tmp_path / "local.toml"
    found: dict[str, Path | None] = {}
    asked: list[str] = []

    def detect(key: str) -> Path | None:
        asked.append(key)
        return found.get(key)

    monkeypatch.setattr(settings_module, "DEFAULTS_PATH", defaults)
    monkeypatch.setattr(settings_module, "LOCAL_PATH", local)
    monkeypatch.setattr(settings_module, "detect_folder", detect)
    monkeypatch.setattr(settings_module.platform_info, "current", lambda: "windows")
    return {"local": local, "found": found, "asked": asked, "monkeypatch": monkeypatch}


def test_no_local_file_and_nothing_found_leaves_the_folders_not_set(pc: dict[str, Any]) -> None:
    s = load_settings()
    assert s.paths.fm_user_dir is None and s.paths.fm_install_dir is None
    assert s.paths.games_dir is None and s.paths.graphics_dir is None
    assert s.paths.origins["paths.fm_user_dir"] == NOT_SET
    assert s.paths.describe("paths.fm_user_dir") == "not set, and not found on this PC"
    assert s.values["paths.fm_user_dir"] == ""
    assert pc["asked"] == ["paths.fm_user_dir", "paths.fm_install_dir", "paths.fm_cloud_dir"]
    assert s.paths.fm_cloud_dir is None and s.paths.save_dirs == ()


@pytest.mark.parametrize("legacy", [False, True])
def test_merge_reuses_defaults_and_the_current_overrides(
    pc: dict[str, Any], conn: sqlite3.Connection, legacy: bool
) -> None:
    source = settings_module.DEFAULTS_PATH
    if legacy:
        _write_low_defaults(source)
    local = pc["local"]
    local.write_text("[paths]\ndata_dir = 'test-data'\n", encoding="utf-8")
    stale = {"groups.z.removed": 3, "display.language": 7}
    raw = {**LEGACY_STAFF, **stale}
    _store(conn, raw)
    with pytest.warns(UserWarning, match="ignoring stored setting"):
        current = load_settings(conn, source)
    pc["asked"].clear()

    with pytest.warns(UserWarning, match="ignoring stored setting") as warnings:
        merged = merge_overrides(conn, {"display.theme": "dark"}, source)

    assert pc["asked"] == list(settings_module.DETECTED_KEYS)
    assert len(warnings) == len(stale)
    assert all(sum(repr(key) in str(warning.message) for warning in warnings) == 1 for key in stale)
    assert merged.values == dict(current.values) | {"display.theme": "dark"}
    assert merged.values["age.staff.W11"] == merged.values["age.staff.W12"] == "-"
    assert merged.render.tagger_keep_on_gpu is not legacy
    assert merged.overridden == frozenset({*LEGACY_STAFF, "display.theme"})
    assert merged.paths.origins == current.paths.origins
    assert merged.paths.origins["paths.data_dir"] == str(local)
    assert merged.defaults_path == current.defaults_path == source
    assert read_overrides(conn) == raw


def test_folders_found_on_this_pc(pc: dict[str, Any]) -> None:
    pc["found"].update(
        {"paths.fm_user_dir": Path("/found/FM27"), "paths.fm_install_dir": Path("/steam/FM27")}
    )
    s = load_settings()
    assert s.paths.fm_user_dir == Path("/found/FM27")
    assert s.paths.games_dir == Path("/found/FM27/games")
    assert s.paths.fm_install_dir == Path("/steam/FM27")
    assert s.paths.origins["paths.fm_user_dir"] == FOUND
    assert s.paths.describe("paths.fm_user_dir") == f"{Path('/found/FM27')} (found on this PC)"


def test_a_folder_in_local_toml_is_not_looked_for(pc: dict[str, Any]) -> None:
    pc["local"].write_text("[paths]\nfm_user_dir = 'D:\\FM27'\n", encoding="utf-8")
    pc["found"]["paths.fm_user_dir"] = Path("/elsewhere")
    s = load_settings()
    assert s.paths.fm_user_dir == Path("D:\\FM27")
    assert s.paths.origins["paths.fm_user_dir"] == "config/local.toml"
    assert pc["asked"] == ["paths.fm_install_dir", "paths.fm_cloud_dir"]


def test_the_cloud_folder_is_looked_for_unless_local_toml_sets_it(pc: dict[str, Any]) -> None:
    """FEAT-023: Steam's and Epic's cloud saves count beside the user folder's."""
    pc["found"].update(
        {"paths.fm_user_dir": Path("/docs/FM27"), "paths.fm_cloud_dir": Path("/local/FM27")}
    )
    s = load_settings()
    assert s.paths.save_dirs == (
        Path("/docs/FM27/games"),
        Path("/local/FM27/cloud/games"),
        Path("/local/FM27/epic_cloud/games"),
    )
    assert s.paths.origins["paths.fm_cloud_dir"] == FOUND
    pc["local"].write_text("[paths]\nfm_cloud_dir = 'E:\\Cloud'\n", encoding="utf-8")
    pc["asked"].clear()
    s = load_settings()
    assert s.paths.fm_cloud_dir == Path("E:\\Cloud")
    assert "paths.fm_cloud_dir" not in pc["asked"]


def test_a_windows_path_in_local_toml_works_from_wsl(pc: dict[str, Any]) -> None:
    pc["monkeypatch"].setattr(settings_module.platform_info, "current", lambda: "wsl")
    pc["local"].write_text(
        "[paths]\nfm_user_dir = 'C:\\Users\\me\\Documents\\Sports Interactive\\Football"
        " Manager 27'\n",
        encoding="utf-8",
    )
    s = load_settings()
    assert s.paths.fm_user_dir == Path(
        "/mnt/c/Users/me/Documents/Sports Interactive/Football Manager 27"
    )


def test_a_wsl_path_in_local_toml_on_windows_is_an_error_that_says_what_to_write(
    pc: dict[str, Any],
) -> None:
    pc["local"].write_text('[paths]\nfm_user_dir = "/mnt/c/Users/me/FM27"\n', encoding="utf-8")
    with pytest.raises(SettingsError, match=r"config/local.toml.*write it as 'C:\\Users"):
        load_settings()


def test_relative_data_dir_is_checked_against_discovered_fm_before_db_open(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.cli import main

    fm = tmp_path / "found-fm"
    config_file.with_name("local.toml").write_text(
        "[paths]\nfm_user_dir = ''\ndata_dir = 'found-fm/skins/state'\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings_module, "detect_folder", lambda key: fm)
    with pytest.raises(SettingsError, match=r"paths\.data_dir.*outside FM27"):
        main(["--config", str(config_file), "status"])
    assert not fm.exists()


@pytest.mark.parametrize(
    "leaf", ["facegen.db", "facegen.db.migrate.lock", "facegen.db-wal", "snapshots"]
)
def test_derived_data_path_cannot_link_into_fm(
    config_file: Path, tmp_path: Path, leaf: str
) -> None:
    from kitshot.cli import main

    data = tmp_path / "data"
    assert load_settings(defaults_path=config_file).paths.data_dir == data
    data.mkdir()
    dest = tmp_path / "fm" / "games" / "target"
    try:
        (data / leaf).symlink_to(dest, target_is_directory=leaf == "snapshots")
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    with pytest.raises(SettingsError, match=r"paths\.data_dir.*outside FM27"):
        main(["--config", str(config_file), "status"])
    assert list(data.iterdir()) == [data / leaf]
    assert not dest.parent.exists()


def test_a_windows_path_in_double_quotes_gets_a_hint(pc: dict[str, Any]) -> None:
    """TOML reads \\U in double quotes as an escape: the file cannot be read."""
    pc["local"].write_text('[paths]\nfm_user_dir = "C:\\Users\\me"\n', encoding="utf-8")
    with pytest.raises(SettingsError, match="single quotes"):
        load_settings()


def test_local_file_sets_this_pcs_paths(tmp_path: Path) -> None:
    defaults = load_defaults()
    assert load_local(defaults, tmp_path / "missing.toml") == {}
    local = tmp_path / "local.toml"
    local.write_text('[paths]\nfm_user_dir = "/mnt/c/Users/me/FM27"\n', encoding="utf-8")
    assert load_local(defaults, local) == {"paths.fm_user_dir": "/mnt/c/Users/me/FM27"}


def test_unchanged_toml_is_parsed_once_and_edits_take_effect(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_module._parsed_toml.cache_clear()
    local = config_file.with_name("local.toml")
    local.write_text("[paths]\nfm_user_dir = 'original'\n", encoding="utf-8")
    parse = settings_module.tomllib.loads
    parses = 0

    def counted(contents: str) -> dict[str, Any]:
        nonlocal parses
        parses += 1
        return parse(contents)

    monkeypatch.setattr(settings_module.tomllib, "loads", counted)
    first = load_defaults(config_file)
    first["eligibility.continental_competition_ids"].append(123)
    second = load_defaults(config_file)
    assert second["eligibility.continental_competition_ids"] == []
    assert second["paths.fm_user_dir"] == "original"
    assert parses == 2

    # A changed same-size file can have the original timestamp on a coarse clock or copy.
    stamp = config_file.stat()
    text = config_file.read_text(encoding="utf-8").replace(
        'background = "studio"', 'background = "cutout"'
    )
    config_file.write_text(text, encoding="utf-8")
    os.utime(config_file, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert config_file.stat().st_size == stamp.st_size
    stamp = local.stat()
    local.write_text("[paths]\nfm_user_dir = 'moved'\n", encoding="utf-8")
    os.utime(local, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    changed = load_defaults(config_file)
    assert changed["picture.background"] == "cutout"
    assert changed["paths.fm_user_dir"] == "moved"
    assert parses == 4
    local.unlink()
    assert load_defaults(config_file)["paths.fm_user_dir"] == (config_file.parent / "fm").as_posix()


def test_cached_toml_still_resolves_platform_and_detected_paths(pc: dict[str, Any]) -> None:
    pc["local"].write_text("[paths]\nfm_install_dir = 'C:\\FM27'\n", encoding="utf-8")
    assert load_defaults()["paths.fm_install_dir"] == r"C:\FM27"
    pc["found"]["paths.fm_user_dir"] = Path("/found/FM27")
    pc["monkeypatch"].setattr(settings_module.platform_info, "current", lambda: "wsl")
    changed = load_defaults()
    assert changed["paths.fm_install_dir"] == "/mnt/c/FM27"
    assert changed["paths.fm_user_dir"] == str(pc["found"]["paths.fm_user_dir"])


def test_saved_config_path_reloads_local_toml_beside_the_symlink(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    config = profile / "defaults.toml"
    try:
        config.symlink_to(config_file)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    data = profile / "data"
    (profile / "local.toml").write_text(
        f"[paths]\ndata_dir = '{data.as_posix()}'\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    settings = load_settings(defaults_path=config.relative_to(tmp_path))
    assert settings.defaults_path == config
    assert load_settings(defaults_path=settings.defaults_path).paths.data_dir == data


def test_config_reload_follows_parent_link_before_dotdot(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile"
    child = profile / "child"
    child.mkdir(parents=True)
    config = profile / config_file.name
    config.write_bytes(config_file.read_bytes())
    (profile / "local.toml").write_text(
        f"[paths]\ndata_dir = '{profile.as_posix()}/data'\n", encoding="utf-8"
    )
    link = tmp_path / "link"
    try:
        link.symlink_to(child, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    monkeypatch.chdir(tmp_path)
    source = Path("link") / ".." / config.name
    settings = load_settings(defaults_path=source)
    # Match the OS's own traversal even on systems that normalize '..' on open.
    assert settings.defaults_path.is_absolute() and settings.defaults_path.samefile(source)
    assert (
        load_settings(defaults_path=settings.defaults_path).paths.data_dir
        == settings.paths.data_dir
    )


@pytest.mark.parametrize(
    "text",
    [
        "[groups.a]\ncandidates = 1\n",  # not a path
        '[paths]\nsomewhere = "x"\n',  # not a key of the defaults
        "[paths]\nfm_user_dir = 3\n",  # not text
    ],
)
def test_local_file_refuses_anything_but_paths(tmp_path: Path, text: str) -> None:
    defaults = load_defaults()
    local = tmp_path / "local.toml"
    local.write_text(text, encoding="utf-8")
    with pytest.raises(SettingsError):
        load_local(defaults, local)


def test_flatten() -> None:
    assert flatten({"a": {"b": 1, "c": {"d": [2]}}, "e": True}) == {
        "a.b": 1,
        "a.c.d": [2],
        "e": True,
    }


def test_override_changes_one_value(conn: sqlite3.Connection) -> None:
    result = set_override(conn, "cutoffs.everywhere.a_ca", 150)
    assert result.cutoffs.everywhere["a_ca"] == 150
    again = load_settings(conn)
    assert again.cutoffs.everywhere["a_ca"] == 150
    assert again.cutoffs.everywhere["a_pa"] == 180
    assert again.overridden == frozenset({"cutoffs.everywhere.a_ca"})


def test_a_single_override_stores_an_explicit_default(conn: sqlite3.Connection) -> None:
    result = set_override(conn, "cutoffs.everywhere.a_ca", 165)
    assert result.overridden == frozenset({"cutoffs.everywhere.a_ca"})
    assert read_overrides(conn) == {"cutoffs.everywhere.a_ca": 165}
    assert load_settings(conn).overridden == result.overridden

    set_overrides(conn, {"cutoffs.everywhere.a_ca": 165})
    assert read_overrides(conn) == {}


def test_override_writes_leave_the_transaction_to_the_caller(conn: sqlite3.Connection) -> None:
    set_overrides(conn, {"cutoffs.everywhere.a_ca": 150, "cutoffs.everywhere.a_pa": 160})
    before = list(conn.execute("SELECT * FROM settings ORDER BY key"))

    with transaction(conn, rollback=True):
        set_override(conn, "staff.enabled", False)
        set_overrides(conn, {"cutoffs.everywhere.a_ca": 165, "cutoffs.everywhere.a_pa": 170})
        assert read_overrides(conn) == {"staff.enabled": False, "cutoffs.everywhere.a_pa": 170}

    assert list(conn.execute("SELECT * FROM settings ORDER BY key")) == before


def test_override_of_a_list(conn: sqlite3.Connection) -> None:
    set_override(conn, "eligibility.continental_competition_ids", [1301385, 1301388])
    assert load_settings(conn).eligibility.continental_competition_ids == {1301385, 1301388}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("groups.a.nonsense", 1),  # unknown
        ("cutoffs.everywhere.a_ca", "150"),  # string for int
        ("cutoffs.everywhere.a_ca", True),  # bool is not an int here
        ("cutoffs.everywhere.a_ca", 150.5),  # a number, not a share
        ("cutoffs.share.a_ca", "6"),  # string for a share
        ("cutoffs.share.a_ca", "off"),  # only "-" switches a cell off
        ("groups.a.detail_size", 1),  # int for text
        ("render.vae_tiling", 1),  # int for bool
        ("render.unet_cpu_offload", 1),
        ("render.tagger_keep_on_gpu", 1),
        ("render.sdxl_late_cfg_skip", "true"),
        ("eligibility.continental_competition_ids", [1, "2"]),
        ("paths.data_dir", "/tmp/elsewhere"),  # paths are fixed
    ],
)
def test_bad_overrides_are_refused(conn: sqlite3.Connection, key: str, value: object) -> None:
    with pytest.raises(SettingsError):
        set_override(conn, key, value)
    assert conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cutoffs.everywhere.a_ca", 201),
        ("cutoffs.everywhere.a_ca", 0),  # at least 1
        ("cutoffs.share.a_ca", 0.05),  # at least 0.1
        ("cutoffs.share.a_ca", 6.25),  # one decimal
        ("cutoffs.share.b_ca", 101),
        ("cutoffs.manual.b_ca", 300),
        ("cutoffs.mode", "sometimes"),
        ("cutoffs.my_club.youth", "d"),
        ("picture.aspect", "16:9"),
        ("age.staff.mode", "spread"),
        ("groups.b.candidates", 0),
        ("groups.c.published_long_edge", 10),
        ("age.b.W04", 15),  # first ages must rise from W02 (15) to W04
        ("age.b.W07", 30),  # past W09 (29)
        ("age.a_my_club.W01", -1),
        ("age.c.W02", "15"),  # must be a whole number
        ("reference.scale", 0),
        ("reference.scale", 1.5),
        ("my_club.banned_traits", [1, 2]),  # text, not numbers
        ("my_club.banned_traits", ["Freckles"]),  # lower case
        ("ui.port", 0),
    ],
)
def test_out_of_range_overrides_are_refused(
    conn: sqlite3.Connection, key: str, value: object
) -> None:
    with pytest.raises(SettingsError):
        set_override(conn, key, value)
    assert load_settings(conn).overridden == frozenset()


def test_stale_stored_override_is_skipped_with_a_warning(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, 'now')",
        ("groups.z.removed", json.dumps(3)),
    )
    with pytest.warns(UserWarning, match="ignoring stored setting"):
        s = load_settings(conn)
    assert s.overridden == frozenset()


def test_reset_overrides(conn: sqlite3.Connection) -> None:
    set_override(conn, "cutoffs.everywhere.a_ca", 150)
    set_override(conn, "cutoffs.everywhere.a_pa", 160)
    reset_overrides(conn, ["cutoffs.everywhere.a_ca"])
    assert load_settings(conn).overridden == frozenset({"cutoffs.everywhere.a_pa"})
    reset_overrides(conn)
    assert load_settings(conn).cutoffs.everywhere["a_pa"] == 180


def test_check_override_returns_the_value() -> None:
    defaults = load_defaults()
    assert check_override("schedule.poll_seconds", 30, defaults) == 30


def test_build_settings_with_custom_defaults_file(tmp_path: Path) -> None:
    # UTF-8 both ways: the defaults hold Korean text, which a Korean Windows's own code page
    # (cp949) cannot read as written.
    text = (PROJECT_ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    custom = tmp_path / "custom.toml"
    custom.write_text(
        text.replace('data_dir = "data"', f'data_dir = "{tmp_path.as_posix()}/d"'), encoding="utf-8"
    )
    s = load_settings(defaults_path=custom)
    assert s.paths.data_dir == tmp_path / "d"
    assert build_settings(dict(s.values)).paths.data_dir == tmp_path / "d"


def test_the_content_rule_is_not_a_setting() -> None:
    keys = " ".join(load_defaults())
    for word in ("nsfw", "content", "rating", "negative", "wardrobe", "safe"):
        assert word not in keys


def test_text_list_override(conn: sqlite3.Connection) -> None:
    s = set_override(conn, "my_club.banned_traits", ["freckles", "mole"])
    assert s.my_club.banned_traits == frozenset({"freckles", "mole"})
    s = set_override(conn, "my_club.banned_traits", [])
    assert s.my_club.banned_traits == frozenset()


def test_reference_can_be_switched_off(conn: sqlite3.Connection) -> None:
    s = set_override(conn, "reference.enabled", False)
    assert s.reference.enabled is False
    assert set_override(conn, "reference.scale", 0.2).reference.scale == 0.2


def test_banned_traits_must_be_sheet_traits(conn: sqlite3.Connection) -> None:
    """Free text in the negative prompt could weaken the content rule (AGENTS.md rule 3)."""
    for bad in (["shirt"], ["freckles", "clothes"]):
        with pytest.raises(SettingsError):
            set_override(conn, "my_club.banned_traits", bad)
    s = set_override(conn, "my_club.banned_traits", ["glasses", "mole"])
    assert s.my_club.banned_traits == frozenset({"glasses", "mole"})


def test_body_thresholds_are_checked(conn: sqlite3.Connection) -> None:
    with pytest.raises(SettingsError):
        set_override(conn, "body.short_below_cm", 200)  # above tall_from_cm
    with pytest.raises(SettingsError):
        set_override(conn, "body.slim_strength_at_most", 14)  # not below muscular
    s = set_override(conn, "body.tall_from_cm", 193)
    assert s.body.tall_from_cm == 193


def test_round_eyes_share_is_checked(conn: sqlite3.Connection) -> None:
    for bad in (-0.1, 1.5):
        with pytest.raises(SettingsError):
            set_override(conn, "my_club.round_eyes", bad)
    assert set_override(conn, "my_club.round_eyes", 0).my_club.round_eyes == 0.0
    assert set_override(conn, "my_club.round_eyes", 0.35).my_club.round_eyes == 0.35


def test_personality_weight_is_checked(conn: sqlite3.Connection) -> None:
    for bad in (-1, 11):
        with pytest.raises(SettingsError):
            set_override(conn, "personality.weight", bad)
    assert set_override(conn, "personality.weight", 0).personality.weight == 0


def test_several_overrides_are_checked_together(conn: sqlite3.Connection) -> None:
    from kitshot.persistence.settings import set_overrides

    # Each alone would put short_below_cm above tall_from_cm; together they are fine.
    s = set_overrides(conn, {"body.short_below_cm": 195, "body.tall_from_cm": 200})
    assert (s.body.short_below_cm, s.body.tall_from_cm) == (195, 200)
    with pytest.raises(SettingsError):
        set_overrides(conn, {"cutoffs.everywhere.a_ca": 150, "groups.b.candidates": 0})
    # Nothing of a refused batch is stored.
    assert load_settings(conn).cutoffs.everywhere["a_ca"] == 165


def test_entering_the_default_again_clears_the_override(conn: sqlite3.Connection) -> None:
    from kitshot.persistence.settings import merge_overrides, set_overrides

    set_overrides(conn, {"cutoffs.everywhere.a_ca": 150, "cutoffs.everywhere.a_pa": 160})
    assert merge_overrides(conn, {"cutoffs.everywhere.a_ca": 165}).overridden == {
        "cutoffs.everywhere.a_pa"
    }
    s = set_overrides(conn, {"cutoffs.everywhere.a_ca": 165})
    assert s.overridden == frozenset({"cutoffs.everywhere.a_pa"})
    assert load_settings(conn).overridden == frozenset({"cutoffs.everywhere.a_pa"})


def test_where_the_ui_listens_is_not_a_ui_setting(conn: sqlite3.Connection) -> None:
    """A browser must not be able to open the tool to the network."""
    from kitshot.persistence.settings import is_fixed

    for key, value in (("ui.host", "0.0.0.0"), ("ui.port", 9000)):
        assert is_fixed(key)
        with pytest.raises(SettingsError, match="defaults file"):
            set_override(conn, key, value)


def test_published_sizes() -> None:
    assert load_settings().groups.published_sizes() == {"a": 1024, "b": 768, "c": 512}


def test_auto_groups(conn: sqlite3.Connection) -> None:
    # Phase 4 switched groups B and C on.
    assert load_settings().schedule.auto_groups == frozenset({"a", "b", "c"})
    assert set_override(conn, "schedule.auto_groups", ["a"]).schedule.auto_groups == {"a"}
    assert set_override(conn, "schedule.auto_groups", []).schedule.auto_groups == frozenset()
    with pytest.raises(SettingsError):
        set_override(conn, "schedule.auto_groups", ["d"])


# --- Phase 10: the detail pass's size, VAE tiling, the local file beside --config -------------


def test_the_detail_pass_size_and_vae_tiling_defaults() -> None:
    s = load_settings()
    assert s.groups.a.detail_size() == (1344, 1728)
    assert s.groups.a.detail_size("1:1") == (1536, 1536)
    assert s.groups.b.detail_size() is None and s.groups.c.detail_size("1:1") is None
    assert s.render.vae_tiling is False
    assert s.render.unet_cpu_offload is False
    assert s.render.tagger_keep_on_gpu is True
    assert s.render.sdxl_late_cfg_skip is True
    assert "groups.a.detail_pass" not in s.values


@pytest.mark.parametrize(
    ("text", "size", "square"),
    [("x1.5", (1344, 1728), (1536, 1536)), ("smaller", (1152, 1472), (1280, 1280)),
     ("off", None, None)],
)  # fmt: skip
def test_each_detail_size(
    conn: sqlite3.Connection, text: str, size: object, square: object
) -> None:
    """Phase 16g: named by scale and resolved per picture shape."""
    for group in ("a", "b", "c"):
        spec = getattr(set_override(conn, f"groups.{group}.detail_size", text).groups, group)
        assert spec.detail_size("3:4") == size
        assert spec.detail_size("1:1") == square


@pytest.mark.parametrize("text", ["1536x1536", "1344x1728", "X1.5", "", "on"])
def test_a_detail_size_outside_the_choices_is_refused(conn: sqlite3.Connection, text: str) -> None:
    with pytest.raises(SettingsError, match="must be one of x1.5, smaller, off"):
        set_override(conn, "groups.a.detail_size", text)
    assert conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0] == 0


def test_the_cutoff_cells_take_a_share_a_number_or_off(conn: sqlite3.Connection) -> None:
    """Phase 16: shares 0.1-100 with one decimal, numbers 1-200, "-" off."""
    s = set_overrides(
        conn,
        {
            "cutoffs.share.a_ca": 12.5,
            "cutoffs.share.b_ca": 30,  # a whole share is stored as given
            "cutoffs.share.c_ca": "-",
            "cutoffs.share.c_pa": 10.0,
            "cutoffs.manual.a_ca": 99,
            "cutoffs.everywhere.a_pa": "-",
            "cutoffs.mode": "manual",
            "cutoffs.my_club.loans": "c",
            "picture.aspect": "1:1",
        },
    )
    assert s.cutoffs.share["a_ca"] == 12.5 and s.cutoffs.share["b_ca"] == 30.0
    assert s.cutoffs.share["c_ca"] is None and s.cutoffs.share["c_pa"] == 10.0
    assert s.cutoffs.manual["a_ca"] == 99 and s.cutoffs.everywhere["a_pa"] is None
    assert s.cutoffs.mode == "manual" and s.cutoffs.my_club.loans == "c"
    assert s.picture.aspect == "1:1"
    assert load_settings(conn).cutoffs == s.cutoffs


def test_an_explicit_defaults_file_takes_the_local_file_beside_it(tmp_path: Path) -> None:
    from kitshot.persistence.settings import local_label, local_path

    config = tmp_path / "test.toml"
    config.write_text(DEFAULTS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    assert local_path(config) == tmp_path / "local.toml"
    assert local_path() == settings_module.LOCAL_PATH
    assert load_settings(defaults_path=config).paths.fm_user_dir is None
    (tmp_path / "local.toml").write_text(
        f"[paths]\nfm_user_dir = '{tmp_path / 'FM27'}'\n", encoding="utf-8"
    )
    s = load_settings(defaults_path=config)
    assert s.paths.fm_user_dir == tmp_path / "FM27"
    assert (
        s.paths.origins["paths.fm_user_dir"] == local_label(config) == str(tmp_path / "local.toml")
    )


# --- Phase 12: every age table offers all ten wordings; "-" leaves one out -------------------


def test_a_left_out_wording_is_skipped_and_can_be_switched_on(conn: sqlite3.Connection) -> None:
    before = load_settings(conn).age.b
    assert [w for _, w in before] == ["W02", "W04", "W07", "W09"]
    after = set_override(conn, "age.b.W03", 17).age.b  # between W02 (15) and W04 (19)
    assert after[:3] == ((15, "W02"), (17, "W03"), (19, "W04"))
    assert set_override(conn, "age.b.W03", "-").age.b == before  # left out again


def test_my_club_tiers_accept_manual_only_and_keep_defaults(conn: sqlite3.Connection) -> None:
    defaults = load_settings(conn).cutoffs.my_club
    assert (defaults.first_team, defaults.youth, defaults.loans) == ("a", "b", "b")
    assert set_override(conn, "cutoffs.my_club.first_team", "-").cutoffs.my_club.first_team == "-"
    assert set_override(conn, "cutoffs.my_club.youth", "-").cutoffs.my_club.youth == "-"
    assert set_override(conn, "cutoffs.my_club.loans", "-").cutoffs.my_club.loans == "-"


def test_my_clubs_table_has_w06_back(conn: sqlite3.Connection) -> None:
    """User, 2026-11-17: W05 from 24 and W06 at 26 at my club; W06 was unused there."""
    table = {w: first for first, w in load_settings(conn).age.a_my_club}
    assert (table["W04"], table["W05"], table["W06"], table["W07"]) == (22, 24, 26, 27)


@pytest.mark.parametrize("value", ["15", "skip", 15.0, None, True])
def test_a_wording_takes_a_whole_number_or_a_dash_only(
    conn: sqlite3.Connection, value: object
) -> None:
    with pytest.raises(SettingsError):
        set_override(conn, "age.c.W02", value)


def test_a_table_needs_one_wording(conn: sqlite3.Connection) -> None:
    with pytest.raises(SettingsError, match="at least one wording"):
        set_overrides(conn, {"age.c.W03": "-", "age.c.W06": "-", "age.c.W08": "-"})


# --- Portrait settings ---------------------------------------------------------------------


def test_default_portraits_follow_the_save_and_use_a_studio_headshot() -> None:
    s = load_settings()
    assert (s.style.model, s.style.player_gender, s.style.staff_gender) == (
        "realvis",
        "in_game",
        "in_game",
    )
    assert (s.style.framing, s.picture.background) == ("face", "studio")
    assert (s.style.staff_model, s.style.journalist_model) == ("same", "same")
    assert s.style.role_models() == ("realvis", "realvis", "realvis")
    assert s.style.active_models() == ("realvis",)
    assert s.style.face_realism == s.values["style.face_realism"] == "realistic"
    assert (
        tomllib.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))["style"]["face_realism"]
        == "realistic"
    )
    assert "style.gender" not in s.values


def test_old_custom_portrait_defaults_inherit_the_primary_model(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    text = config_file.read_text(encoding="utf-8")
    text = (
        text.replace('staff_model = "same"\n', "")
        .replace('journalist_model = "same"\n', "")
        .replace('player_gender = "female"\n', 'gender = "woman"\n')
        .replace('staff_gender = "female"\n', "")
    )
    config_file.write_text(text, encoding="utf-8")
    settings = load_settings(conn, config_file)
    assert (settings.style.staff_model, settings.style.journalist_model) == ("same", "same")
    assert settings.style.role_models() == ("animagine", "animagine", "animagine")
    assert (settings.style.player_gender, settings.style.staff_gender) == ("female", "female")
    assert read_overrides(conn) == {}

    changed = set_override(conn, "style.model", "zimage_turbo", config_file)
    assert changed.style.role_models() == ("zimage_turbo", "zimage_turbo", "zimage_turbo")
    assert load_settings(conn, config_file).style == changed.style
    assert read_overrides(conn) == {"style.model": "zimage_turbo"}


def test_face_realism_defaults_in_legacy_configs_and_preserves_existing_settings(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    key = "style.face_realism"
    text = config_file.read_text(encoding="utf-8").replace('face_realism = "realistic"\n', "")
    config_file.write_text(text, encoding="utf-8")
    _store(conn, {"style.model": "zimage_turbo"})
    assert load_settings(conn, config_file).style.face_realism == "realistic"
    assert load_defaults(config_file)[key] == "realistic"
    assert read_overrides(conn) == {"style.model": "zimage_turbo"}

    assert set_overrides(conn, {key: "standard"}, config_file).style.face_realism == "standard"
    assert load_settings(conn, config_file).style.face_realism == "standard"
    assert read_overrides(conn) == {"style.model": "zimage_turbo", key: "standard"}
    assert set_overrides(conn, {key: "realistic"}, config_file).style.face_realism == "realistic"
    assert read_overrides(conn) == {"style.model": "zimage_turbo"}

    config_file.write_text(
        text.replace("\n[style]\n", '\n[style]\nface_realism = "standard"\n'), encoding="utf-8"
    )
    assert load_settings(conn, config_file).style.face_realism == "standard"
    assert set_overrides(conn, {key: "realistic"}, config_file).style.face_realism == "realistic"
    assert read_overrides(conn) == {"style.model": "zimage_turbo", key: "realistic"}


@pytest.mark.parametrize("invalid", ["unknown", "Realistic", "", True, None, 1])
def test_invalid_face_realism_is_rejected_atomically(
    conn: sqlite3.Connection, invalid: object
) -> None:
    from kitshot.pipeline import settings_history as history

    key = "style.face_realism"
    before = {"style.model": "zimage_turbo"}
    set_overrides(conn, before)
    with pytest.raises(SettingsError, match=key):
        set_overrides(conn, {key: invalid, "display.theme": "light"})
    with pytest.raises(SettingsError, match=key):
        history.save(conn, {key: invalid, "display.theme": "light"})
    assert read_overrides(conn) == before
    assert history.entries(conn) == []

    conn.execute(
        "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, 'now')",
        (key, json.dumps(invalid)),
    )
    with pytest.raises(SettingsError, match=key):
        load_settings(conn)


def test_face_realism_changes_only_settings_and_their_history(conn: sqlite3.Connection) -> None:
    from factories import NEWGEN, player, snapshot

    from kitshot.pipeline import settings_history as history
    from kitshot.pipeline.sync import run_sync

    run_sync(conn, snapshot([player(NEWGEN)]), load_settings(conn), save_file="career.fm")
    key = "style.face_realism"
    tables: set[str] = set()
    accesses = (
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE,
    )

    def track_access(action: int, table: str | None, *unused: object) -> int:
        if action in accesses and table:
            tables.add(table)
        return sqlite3.SQLITE_OK

    conn.set_authorizer(track_access)
    try:
        saved = history.save(conn, {key: "standard"}, convert=True)
        (entry,) = saved.entries
        assert saved.settings.style.face_realism == "standard"
        assert entry.display_before == {key: "realistic"}
        assert entry.display_after == {key: "standard"}
        assert saved.report is None
        undone = history.undo(conn)
        assert undone.settings.style.face_realism == "realistic" and undone.report is None
        redone = history.redo(conn)
        assert redone.settings.style.face_realism == "standard" and redone.report is None
        reset = history.save_defaults(conn)
        assert reset.settings.style.face_realism == "realistic" and reset.report is None
        assert key not in read_overrides(conn)
        assert history.undo(conn).settings.style.face_realism == "standard"
        assert history.redo(conn).settings.style.face_realism == "realistic"
    finally:
        conn.set_authorizer(None)

    # Any roster scan, job, identity or publication mutation would access another table.
    assert tables == {"settings", "settings_history", "settings_history_values"}


def test_disabled_targets_keep_models_configured_in_toml_and_db(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    text = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        text.replace('staff_model = "same"', 'staff_model = "realvis"'), encoding="utf-8"
    )
    s = set_overrides(
        conn,
        {
            "staff.enabled": False,
            "media.press_officers": False,
            "media.journalists": False,
            "style.journalist_model": "zimage_turbo",
        },
        config_file,
    )
    assert not s.staff.enabled
    assert not s.media.press_officers and not s.media.journalists
    assert s.style.active_models() == ("animagine", "realvis", "zimage_turbo")
    assert load_settings(conn, config_file).style.role_models() == s.style.active_models()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("style.model", "same"),
        ("style.staff_model", "unknown"),
        ("style.staff_model", "Same"),
        ("style.staff_model", None),
        ("style.journalist_model", "unknown"),
        ("style.journalist_model", "birefnet_lite_matting"),
        ("style.journalist_model", False),
    ],
)
def test_role_model_settings_reject_invalid_edits_atomically(
    conn: sqlite3.Connection, key: str, value: object
) -> None:
    before = {"style.staff_model": "animagine"}
    set_overrides(conn, before)
    with pytest.raises(SettingsError, match=key):
        set_overrides(conn, {"style.model": "zimage_turbo", key: value, "display.theme": "light"})
    assert read_overrides(conn) == before
    assert load_settings(conn).style.role_models() == ("realvis", "animagine", "realvis")


@pytest.mark.parametrize(
    ("configured", "expected"), [("", "studio"), ('background = "cutout"', "cutout")]
)
def test_picture_background_inherits_defaults_and_reads_new_overrides(
    config_file: Path, conn: sqlite3.Connection, configured: str, expected: str
) -> None:
    text = config_file.read_text(encoding="utf-8").replace('background = "studio"', configured)
    config_file.write_text(text, encoding="utf-8")
    assert (
        picture_background(conn, config_file)
        == load_settings(conn, config_file).picture.background
        == expected
    )
    override = "cutout" if expected == "studio" else "studio"
    _store(conn, {"picture.background": override})
    assert (
        picture_background(conn, config_file)
        == load_settings(conn, config_file).picture.background
        == override
    )


def test_picture_background_uses_the_settings_type_warning_and_fallback(
    conn: sqlite3.Connection,
) -> None:
    _store(conn, {"picture.background": True})
    with pytest.warns(UserWarning, match="ignoring stored setting") as normal:
        expected = load_settings(conn).picture.background
    with pytest.warns(UserWarning) as background:
        assert picture_background(conn) == expected == "studio"
    assert str(background[0].message) == str(normal[0].message)


def test_picture_background_rejects_an_unknown_choice(conn: sqlite3.Connection) -> None:
    _store(conn, {"picture.background": "watercolour"})
    with pytest.raises(SettingsError, match="picture.background") as normal:
        load_settings(conn)
    with pytest.raises(SettingsError) as background:
        picture_background(conn)
    assert str(background.value) == str(normal.value)


def test_picture_background_needs_only_its_own_setting(
    tmp_path: Path, conn: sqlite3.Connection
) -> None:
    defaults = tmp_path / "default.toml"
    defaults.write_text('[picture]\nbackground = "cutout"\n', encoding="utf-8")
    defaults.with_name("local.toml").write_text("[broken", encoding="utf-8")
    conn.execute("INSERT INTO settings (key,value,updated_at) VALUES ('old','invalid JSON','')")
    assert picture_background(conn, defaults) == "cutout"


@pytest.mark.parametrize("model", ["animagine", "realvis", "zimage_turbo"])
@pytest.mark.parametrize("gender", ["female", "male", "in_game"])
def test_each_model_and_gender_can_be_chosen(
    conn: sqlite3.Connection, model: str, gender: str
) -> None:
    s = set_overrides(conn, {"style.model": model, "style.player_gender": gender})
    assert (s.style.model, s.style.player_gender, s.style.staff_gender) == (
        model,
        gender,
        "in_game",
    )
    assert load_settings(conn).style == s.style
    changed = {"style.model"} if model != "realvis" else set()
    changed |= {"style.player_gender"} if gender != "in_game" else set()
    assert s.overridden == frozenset(changed)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("style.model", "flux"),
        ("style.model", "RealVis"),  # keys are exact
        ("style.model", "RealVisXL V5.0"),  # the label is not the key
        ("style.model", ""),
        ("style.model", 1),
        ("style.model", None),
        ("style.staff_gender", "other"),
        ("style.player_gender", "Male"),
        ("style.player_gender", ["female", "male"]),
        ("style.framing", "landscape"),
        ("picture.background", "transparent"),
    ],
)
def test_a_style_outside_the_choices_is_refused(
    conn: sqlite3.Connection, key: str, value: object
) -> None:
    with pytest.raises(SettingsError):
        set_override(conn, key, value)
    assert conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0] == 0


def test_a_style_change_is_one_transaction(conn: sqlite3.Connection) -> None:
    """Model and gender are saved together or not at all: a bad gender keeps the model."""
    with pytest.raises(SettingsError):
        set_overrides(conn, {"style.model": "animagine", "style.player_gender": "other"})
    assert load_settings(conn).style.model == "realvis"
    assert conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0] == 0


def test_older_configs_keep_the_my_club_photo_override_without_the_all_club_one(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    """BUG-020: an older custom defaults file has no `ignore_everywhere`; a saved
    `ignore_at_my_club = true` keeps working at my club and does not reach other clubs."""
    assert load_settings(conn, config_file).facepacks.ignore_everywhere is False
    older = config_file.read_text(encoding="utf-8").replace("ignore_everywhere = false\n", "")
    assert "ignore_everywhere" not in older
    config_file.write_text(older, encoding="utf-8")
    set_override(conn, "facepacks.ignore_at_my_club", True, config_file)
    s = load_settings(conn, config_file)
    assert s.facepacks.ignore_at_my_club is True and s.facepacks.ignore_everywhere is False
    assert s.values["facepacks.ignore_everywhere"] is False
    assert not s.existing_candidates  # `no_photo.enabled` is off by default
    s = set_override(conn, "facepacks.ignore_everywhere", True, config_file)
    assert s.facepacks.ignore_everywhere is True and s.existing_candidates


def test_agent_setting_defaults_validation_undo_and_redo(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    from kitshot.pipeline import settings_history

    text = config_file.read_text(encoding="utf-8")
    older = text.replace("agents = true" + chr(10), "")
    assert older != text
    config_file.write_text(older, encoding="utf-8")
    assert load_settings(conn, config_file).media.agents is True
    assert "media.agents" not in read_overrides(conn)
    with pytest.raises(SettingsError, match=r"media\.agents"):
        set_override(conn, "media.agents", "false", config_file)
    changed = settings_history.save(conn, {"media.agents": False}, defaults_path=config_file)
    assert changed.settings.media.agents is False
    assert read_overrides(conn)["media.agents"] is False
    assert changed.entries[0].before["media.agents"] is None
    assert changed.entries[0].after["media.agents"] is False
    assert settings_history.undo(conn, defaults_path=config_file).settings.media.agents is True
    assert "media.agents" not in read_overrides(conn)
    assert settings_history.redo(conn, defaults_path=config_file).settings.media.agents is False
    assert read_overrides(conn)["media.agents"] is False
    assert (
        settings_history.save_defaults(conn, defaults_path=config_file).settings.media.agents
        is True
    )
    assert "media.agents" not in read_overrides(conn)
