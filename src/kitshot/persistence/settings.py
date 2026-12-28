"""Settings: defaults from config/default.toml, overrides from the state database.

Read settings only through `load_settings`. The UI saves through `settings_history`.
The fixed content rule in docs/spec/portraits.md#content-rule has no setting here.
"""

from __future__ import annotations

import json
import sqlite3
import tomllib
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from kitshot.core.age import AGE_LIMITS, NOT_USED, TABLES, WORDINGS, spread_table
from kitshot.core.body import BodyThresholds
from kitshot.core.cutoffs import LEAGUE_CELLS, OFF, OTHER_CELLS
from kitshot.core.presets import QUALITY
from kitshot.core.settings_values import (
    AGE_MODES,
    ASPECT_CHOICES,
    CANDIDATE_RANGE,
    CUTOFF_MODES,
    CUTOFF_SCOPES,
    DETAIL_SIZES,
    EDGE_RANGE,
    FACE_REALISM_MODES,
    FOOTBALL_CHOICES,
    FOUND,
    GENERATION_GENDERS,
    GROUP_NAMES,
    LANGUAGE_CHOICES,
    MODEL_CHOICES,
    MY_CLUB_TIER_CHOICES,
    NOT_SET,
    PALETTE_MODES,
    PICTURE_BACKGROUNDS,
    PORTRAIT_FRAMINGS,
    ROLE_MODEL_CHOICES,
    THEME_CHOICES,
    UI,
    AgeSettings,
    AgeSpread,
    CutoffSettings,
    DisplaySettings,
    Eligibility,
    FacepackSettings,
    Groups,
    GroupSpec,
    MediaSettings,
    MyClubSettings,
    MyClubTiers,
    Newgen,
    NoPhotoSettings,
    NotificationSettings,
    OutfitSettings,
    Paths,
    PersonalitySettings,
    PictureSettings,
    ReferenceSettings,
    RenderSettings,
    Schedule,
    Settings,
    StaffSettings,
    StyleSettings,
    UpdateSettings,
)
from kitshot.core.traits import BANNABLE
from kitshot.locations import CONFIG_DIR, PROJECT_ROOT
from kitshot.persistence.db import check_database_path, transaction
from kitshot.persistence.settings_store import write_overrides
from kitshot.platform import fm_paths, platform_info

DEFAULTS_PATH = CONFIG_DIR / "default.toml"
LOCAL_PATH = CONFIG_DIR / "local.toml"
"""This PC's own folders, laid over the defaults' `[paths]`. Optional and not in git, so the
repository holds no Windows user name. The first-run setup writes FM27's folder here."""
LOCAL_NAME = "local.toml"

# Keys the UI may not override: where things live on disk, and where the web UI listens (a
# browser must not be able to open the tool to the network; AGENTS.md hard rule 6).
_FIXED_PREFIXES = ("paths.", "ui.")

SKIP_WORDING = NOT_USED
"""An age table's value for a wording it does not use (Phase 12, user 2026-11-17)."""
SPREAD_KEYS = frozenset({"mode", "from", "to", "start", "end"})
"""Each age table's keys for its auto mode, beside the looks (staff Phase 16f, all Phase 17l)."""
NEWER_LOOKS = ("W11", "W12")
"""Looks added after W01-W10 (2026-11-29): tables saved before them have no first age for them."""
_CUTOFF_AGE_KEYS = ("cutoffs.league_max_age", "cutoffs.everywhere.max_age")
_TAGGER = "render.tagger_keep_on_gpu"
_LEGACY_QUALITY_KEYS = (
    "groups.a.candidates",
    "groups.a.detail_size",
    "render.vae_tiling",
    "render.unet_cpu_offload",
)
CELL_PREFIXES = ("cutoffs.share.", "cutoffs.manual.", "cutoffs.everywhere.")
"""Cutoff cells: a share or a number, or OFF ("-") to switch the cell off (Phase 16)."""

CLOUD_DIR_KEY = "paths.fm_cloud_dir"
"""FM27's folder in Local AppData, for cloud saves (FEAT-023)."""
DETECTED_KEYS = ("paths.fm_user_dir", "paths.fm_install_dir", CLOUD_DIR_KEY)
"""Folders that are looked for on this PC (fm_paths.py) when no file sets them."""
MODEL_CACHE_KEY = "paths.model_cache_dir"
"""The folder for downloaded model files (FEAT-015): set by the user or empty, never looked
for."""


class SettingsError(ValueError):
    """A setting is unknown, has the wrong type, or is out of range."""


def folder_not_set_message(kind: platform_info.Kind | None = None) -> str:
    """What to tell the user when FM27's user folder is neither set nor found."""
    kind = kind or platform_info.current()
    example = (
        "/home/you/Football Manager 27"
        if kind == "linux"
        else r"C:\Users\you\Documents\Sports Interactive\Football Manager 27"
    )
    return (
        "FM27's folder is not set and was not found on this PC (it is the folder that holds"
        " FM27's games and graphics folders). Put it in config/local.toml as"
        f" [paths] fm_user_dir = '{example}', in single quotes, then start Kitshot again."
    )


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Turn nested tables into dotted keys: {"groups": {"a": {"x": 1}}} -> {"groups.a.x": 1}."""
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


@lru_cache(maxsize=16)
def _parsed_toml(contents: bytes) -> dict[str, Any]:
    return flatten(tomllib.loads(contents.decode("utf-8")))


def _toml_values(path: Path) -> dict[str, Any]:
    # Reading the small files keeps errors and same-timestamp edits visible. Each caller
    # owns its dictionary and TOML arrays.
    return deepcopy(_parsed_toml(path.read_bytes()))


def detect_folder(key: str) -> Path | None:
    """FM27's user or install folder on this PC (fm_paths.py), by setting key; the tests
    replace it."""
    if key == "paths.fm_user_dir":
        return fm_paths.detect_user_dir()
    if key == CLOUD_DIR_KEY:
        return fm_paths.detect_cloud_dir()
    return fm_paths.detect_install_dir()


def local_path(defaults_path: Path | None = None) -> Path:
    """The local file laid over a defaults file: config/local.toml for the standard defaults,
    and for a defaults file given explicitly (`--config`, the tests) the local.toml beside it."""
    return LOCAL_PATH if defaults_path is None else defaults_path.with_name(LOCAL_NAME)


def local_label(defaults_path: Path | None = None) -> str:
    """How the local file is named to the user: "config/local.toml", or its full path."""
    return f"config/{LOCAL_PATH.name}" if defaults_path is None else str(local_path(defaults_path))


def load_defaults(path: Path | None = None) -> dict[str, Any]:
    """The defaults file as dotted keys.

    The local file (`local_path`: config/local.toml, or the local.toml beside a defaults file
    given explicitly), if present, is laid over it. FM27's folders that neither sets (an empty
    value) are looked for on this PC (fm_paths.py); one not found stays empty, "not set".
    """
    return _load_defaults(path)[0]


def _tagger_default(values: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> bool:
    """Older quality presets had no residency switch. Inherit their memory budget.

    Pass defaults only if TOML set the switch. An explicit opt-out applies to every
    preset, and an unchanged custom defaults bundle keeps an explicit opt-in on Low.
    """
    if defaults is not None and (
        not defaults[_TAGGER] or all(values.get(k) == defaults[k] for k in _LEGACY_QUALITY_KEYS)
    ):
        return defaults[_TAGGER]
    return not any(
        all(values.get(k) == QUALITY[name][k] for k in _LEGACY_QUALITY_KEYS)
        for name in ("low", "low_6gb")
    )


def _load_defaults(
    path: Path | None, *, detect: bool = True
) -> tuple[dict[str, Any], dict[str, str], bool]:
    """Defaults as dotted keys, folder origins, and whether TOML specified tagger residency.
    `detect=False` leaves FM27's unset folders empty instead of looking for them."""
    source = path or DEFAULTS_PATH
    values = _toml_values(source)
    # Older custom defaults files have no model folder (FEAT-015); local.toml may still set it.
    values.setdefault(MODEL_CACHE_KEY, "")
    # Older custom defaults files have no cloud folder either (FEAT-023): it is looked for.
    values.setdefault(CLOUD_DIR_KEY, "")
    # Older custom defaults used a single forced gender.
    legacy_gender = values.pop("style.gender", None)
    if legacy_gender not in (None, "man", "woman"):
        raise SettingsError("setting 'style.gender' in the legacy defaults must be man or woman")
    legacy_choice = {"man": "male", "woman": "female", None: "in_game"}[legacy_gender]
    values.setdefault("style.player_gender", legacy_choice)
    values.setdefault("style.staff_gender", legacy_choice)
    values.setdefault("style.framing", "face")
    values.setdefault("style.palette_mode", "faithful")
    values.setdefault("style.face_realism", "realistic")
    values.setdefault("style.staff_model", "same")
    values.setdefault("style.journalist_model", "same")
    values.setdefault("picture.background", "studio")
    # Custom defaults from older installations can predate these switches.
    for key in _CUTOFF_AGE_KEYS:
        values.setdefault(key, OFF)
    values.setdefault("cutoffs.scope", "all")
    legacy_mens_only = values.pop("eligibility.mens_football_only", True)
    values.setdefault("eligibility.football", "men" if legacy_mens_only is not False else "all")
    values.setdefault("staff.include_human_manager", True)
    values.setdefault("media.agents", True)
    values.setdefault("outfits.seasonal", False)
    values.setdefault("facepacks.ignore_at_my_club", False)
    # Older custom defaults predate the all-club override (BUG-020): it stays off, whatever
    # ignore_at_my_club says.
    values.setdefault("facepacks.ignore_everywhere", False)
    values.setdefault("render.unet_cpu_offload", False)
    explicit_tagger = _TAGGER in values
    values.setdefault(_TAGGER, _tagger_default(values))
    values.setdefault("render.sdxl_late_cfg_skip", True)
    for name in TABLES:
        for look in NEWER_LOOKS:
            values.setdefault(f"age.{name}.{look}", SKIP_WORDING)
    named = f"config/{source.name}" if path is None else str(source)
    origins = {k: named for k in values if k.startswith("paths.") and values[k]}
    local = load_local(values, local_path(path))
    values.update(local)
    origins.update({k: local_label(path) for k, v in local.items() if v})
    kind = platform_info.current()
    for key in [k for k in values if k.startswith("paths.")]:
        if not isinstance(values[key], str):
            raise SettingsError(f"{key} needs a str, got {type(values[key]).__name__}")
        try:
            values[key] = fm_paths.native_path(values[key], kind)
        except fm_paths.PathStyleError as exc:
            raise SettingsError(f"{origins.get(key, source.name)}, {key}: {exc}") from exc
    if not values[MODEL_CACHE_KEY]:
        origins[MODEL_CACHE_KEY] = NOT_SET
    for key in DETECTED_KEYS if detect else ():
        if key in values and not values[key]:
            folder = detect_folder(key)
            values[key] = str(folder) if folder is not None else ""
            origins[key] = FOUND if folder is not None else NOT_SET
    return values, origins, explicit_tagger


TOML_PATH_HINT = (
    "Write a Windows path in single quotes, which keep backslashes as they are:"
    " fm_user_dir = 'C:\\Users\\you\\Documents\\Sports Interactive\\Football Manager 27'"
)


def load_local(defaults: Mapping[str, Any], path: Path = LOCAL_PATH) -> dict[str, Any]:
    """config/local.toml as dotted keys, or nothing if there is none.

    It may set only `[paths]` keys that the defaults have, each as text.
    """
    if not path.is_file():
        return {}
    try:
        local = _toml_values(path)
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"{path.name} cannot be read: {exc}. {TOML_PATH_HINT}") from exc
    for key, value in local.items():
        if not key.startswith("paths.") or key not in defaults:
            raise SettingsError(f"{path.name} may only set the defaults' [paths] keys, not {key!r}")
        if not isinstance(value, str):
            raise SettingsError(f"{path.name}: {key!r} needs a str, got {type(value).__name__}")
    return local


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_override(key: str, value: Any, defaults: Mapping[str, Any]) -> Any:
    """Return value if it may override key, else raise SettingsError.

    The value must have the same type as the default. A list holds the same kind of item
    as its default: text if the default holds text, otherwise whole numbers.
    """
    if key not in defaults:
        raise SettingsError(f"unknown setting {key!r}")
    if key.startswith(_FIXED_PREFIXES):
        raise SettingsError(f"setting {key!r} can only be changed in the defaults file")
    default = defaults[key]
    if is_age_wording(key):
        ok = _is_int(value) or value == SKIP_WORDING
    elif is_cutoff_max_age(key):
        ok = _is_int(value) or value == OFF
    elif is_cut_cell(key):
        share = key.startswith("cutoffs.share.")
        ok = _is_int(value) or (share and isinstance(value, float)) or value == OFF
    elif isinstance(default, bool):
        ok = isinstance(value, bool)
    elif _is_int(default):
        ok = _is_int(value)
    elif isinstance(default, float):
        ok = _is_int(value) or isinstance(value, float)
    elif isinstance(default, str):
        ok = isinstance(value, str)
    elif isinstance(default, list):
        item_ok = (
            (lambda v: isinstance(v, str)) if default and isinstance(default[0], str) else _is_int
        )
        ok = isinstance(value, list) and all(item_ok(v) for v in value)
    else:
        ok = False
    if not ok:
        raise SettingsError(
            f"setting {key!r} needs a {type(default).__name__}, got {type(value).__name__}"
        )
    return value


def _range(key: str, value: int, low: int, high: int) -> int:
    if not low <= value <= high:
        raise SettingsError(f"setting {key!r} must be between {low} and {high}, got {value}")
    return value


def _one_of(values: Mapping[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = values[key]
    if value not in choices:
        raise SettingsError(f"setting {key!r} must be one of {', '.join(choices)}, got {value!r}")
    return value


def load_paths(defaults_path: Path | None = None) -> Paths:
    """Resolve the fixed paths before opening a database for its saved settings."""
    defaults, origins, _ = _load_defaults(defaults_path)
    return _build_paths(defaults, origins)


def load_model_cache_dir(defaults_path: Path | None = None, *, check: bool = True) -> Path | None:
    """Only the model folder (FEAT-015), read again on each call: the running app asks it
    whenever it starts a process or checks the files. FM27's folder is looked for only when a
    model folder is set, to refuse one inside it (hard rules 1 and 2) unless `check` is False."""
    values, _, _ = _load_defaults(defaults_path, detect=False)
    folder = _model_cache_dir(values)
    if folder is not None and check:
        text = values.get("paths.fm_user_dir") or ""
        fm = Path(text) if text else detect_folder("paths.fm_user_dir")
        try:
            fm_paths.require_outside_fm(fm, folder)
        except fm_paths.UnsafeOutputPath as exc:
            raise SettingsError(f"{MODEL_CACHE_KEY}: {exc}") from exc
    return folder


def _model_cache_dir(v: Mapping[str, Any]) -> Path | None:
    text = v.get(MODEL_CACHE_KEY) or ""
    if not text:
        return None
    folder = Path(text)
    return folder if folder.is_absolute() else PROJECT_ROOT / folder


def _build_paths(v: Mapping[str, Any], origins: Mapping[str, str] | None) -> Paths:
    data_dir = Path(v["paths.data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    paths = Paths(
        fm_user_dir=Path(v["paths.fm_user_dir"]) if v["paths.fm_user_dir"] else None,
        data_dir=data_dir,
        fm_install_dir=Path(v["paths.fm_install_dir"]) if v["paths.fm_install_dir"] else None,
        origins=dict(origins or {}),
        model_cache_dir=_model_cache_dir(v),
        fm_cloud_dir=Path(v[CLOUD_DIR_KEY]) if v.get(CLOUD_DIR_KEY) else None,
    )
    try:
        check_database_path(paths.db_path, paths.fm_user_dir, paths.snapshots_dir)
    except fm_paths.UnsafeOutputPath as exc:
        raise SettingsError(f"paths.data_dir: {exc}") from exc
    if paths.model_cache_dir is not None:
        try:  # hard rules 1 and 2: never inside FM27's folder, even when set by hand
            fm_paths.require_outside_fm(paths.fm_user_dir, paths.model_cache_dir)
        except fm_paths.UnsafeOutputPath as exc:
            raise SettingsError(f"{MODEL_CACHE_KEY}: {exc}") from exc
    return paths


def build_settings(
    values: Mapping[str, Any],
    overridden: frozenset[str] = frozenset(),
    origins: Mapping[str, str] | None = None,
    *,
    defaults_path: Path | None = None,
) -> Settings:
    """Build and range-check a Settings from dotted keys. `origins` says where each folder in
    `[paths]` came from (`_load_defaults`)."""
    v = values
    one_of = partial(_one_of, v)

    def edge(key: str) -> int:
        return _range(key, v[key], *EDGE_RANGE)

    def candidates(key: str) -> int:
        return _range(key, v[key], *CANDIDATE_RANGE)

    def detail(key: str) -> str:
        return one_of(key, tuple(DETAIL_SIZES))

    def group(name: str) -> GroupSpec:
        return GroupSpec(
            published_long_edge=edge(f"groups.{name}.published_long_edge"),
            candidates=candidates(f"groups.{name}.candidates"),
            detail=detail(f"groups.{name}.detail_size"),
        )

    def share(key: str) -> float | None:
        value = v[key]
        if value == OFF:
            return None
        if not (_is_int(value) or isinstance(value, float)):
            raise SettingsError(f"setting {key!r} needs a share or {OFF!r}")
        tenths = float(value) * 10
        if not 1 <= tenths <= 1000 or abs(tenths - round(tenths)) > 1e-6:
            raise SettingsError(
                f"setting {key!r} must be a share from 0.1 to 100 with one decimal, got {value}"
            )
        return round(tenths) / 10

    def number(key: str, limits: tuple[int, int] = (1, 200)) -> int | None:
        value = v[key]
        if value == OFF:
            return None
        if not _is_int(value):
            raise SettingsError(f"setting {key!r} needs a whole number or {OFF!r}")
        return _range(key, value, *limits)

    def age_table(name: str) -> tuple[tuple[int, str], ...]:
        prefix = f"age.{name}."
        rows = sorted(
            (k.removeprefix(prefix), v[k])
            for k in v
            if k.startswith(prefix)
            and v[k] != SKIP_WORDING
            and k.removeprefix(prefix) not in SPREAD_KEYS
        )
        if not rows:
            raise SettingsError(f"age.{name} needs at least one wording")
        for wording, first_age in rows:
            if wording not in WORDINGS:
                raise SettingsError(f"unknown age wording {prefix}{wording}")
            if not _is_int(first_age):
                raise SettingsError(f"setting {prefix}{wording!r} needs an int or {SKIP_WORDING!r}")
            _range(prefix + wording, first_age, 0, 100)
        firsts = [first_age for _, first_age in rows]
        if firsts != sorted(set(firsts)):
            raise SettingsError(
                f"age.{name}: first ages must rise strictly from the youngest wording to the oldest"
            )
        return tuple((first_age, wording) for wording, first_age in rows)

    # Every table keeps its looks (Custom) and, in auto mode, is the spread instead (Phase 17l).
    tables = {name: age_table(name) for name in TABLES}
    spreads: dict[str, AgeSpread] = {}
    looks = tuple(WORDINGS)
    for name in TABLES:
        prefix = f"age.{name}."
        if one_of(prefix + "mode", AGE_MODES) != "auto":
            continue
        spread = AgeSpread(
            first=one_of(prefix + "from", looks),
            last=one_of(prefix + "to", looks),
            start=_range(prefix + "start", v[prefix + "start"], 0, 100),
            end=_range(prefix + "end", v[prefix + "end"], 0, 100),
        )
        try:
            tables[name] = spread_table(spread.first, spread.last, spread.start, spread.end)
        except ValueError as exc:
            raise SettingsError(f"age.{name}: {exc}") from exc
        spreads[name] = spread
    age = AgeSettings(**tables, spreads=spreads)

    scale = v["reference.scale"]
    if not 0 < scale <= 1:
        raise SettingsError(f"setting 'reference.scale' must be above 0 and at most 1, got {scale}")
    round_eyes = v["my_club.round_eyes"]
    if not 0 <= round_eyes <= 1:
        raise SettingsError(
            f"setting 'my_club.round_eyes' must be between 0 and 1, got {round_eyes}"
        )
    banned = v["my_club.banned_traits"]
    if any(not isinstance(x, str) or not x.strip() or x != x.strip().lower() for x in banned):
        raise SettingsError("my_club.banned_traits holds lower-case trait names, e.g. 'freckles'")
    # Only sheet traits: anything else would put free text into the negative prompt.
    unknown = sorted(set(banned) - BANNABLE.keys())
    if unknown:
        raise SettingsError(
            f"my_club.banned_traits: unknown traits {unknown}; choose from {sorted(BANNABLE)}"
        )

    auto_groups = v["schedule.auto_groups"]
    if any(g not in GROUP_NAMES for g in auto_groups):
        raise SettingsError(f"schedule.auto_groups lists groups from {list(GROUP_NAMES)}")
    auto_groups = frozenset(auto_groups)

    body = BodyThresholds(
        short_below_cm=_range("body.short_below_cm", v["body.short_below_cm"], 100, 250),
        tall_from_cm=_range("body.tall_from_cm", v["body.tall_from_cm"], 100, 250),
        slim_strength_at_most=_range(
            "body.slim_strength_at_most", v["body.slim_strength_at_most"], 0, 20
        ),
        muscular_strength_from=_range(
            "body.muscular_strength_from", v["body.muscular_strength_from"], 1, 21
        ),
    )
    if body.short_below_cm > body.tall_from_cm:
        raise SettingsError("body.short_below_cm must not be above body.tall_from_cm")
    if body.slim_strength_at_most >= body.muscular_strength_from:
        raise SettingsError("body.slim_strength_at_most must be below body.muscular_strength_from")

    return Settings(
        paths=_build_paths(v, origins),
        eligibility=Eligibility(
            football=one_of("eligibility.football", FOOTBALL_CHOICES),
            continental_competition_ids=frozenset(v["eligibility.continental_competition_ids"]),
            loaned_out_at_my_club=v["eligibility.loaned_out_at_my_club"],
        ),
        newgen=Newgen(fallback_min_unique_id=v["newgen.fallback_min_unique_id"]),
        groups=Groups(a=group("a"), b=group("b"), c=group("c")),
        cutoffs=CutoffSettings(
            mode=one_of("cutoffs.mode", CUTOFF_MODES),
            scope=one_of("cutoffs.scope", CUTOFF_SCOPES),
            light_above=v["cutoffs.light_above"],
            light_below=v["cutoffs.light_below"],
            my_club=MyClubTiers(
                first_team=one_of("cutoffs.my_club.first_team", MY_CLUB_TIER_CHOICES),
                youth=one_of("cutoffs.my_club.youth", MY_CLUB_TIER_CHOICES),
                loans=one_of("cutoffs.my_club.loans", MY_CLUB_TIER_CHOICES),
                academy_alumni=v["cutoffs.my_club.academy_alumni"],
            ),
            share={c: share(f"cutoffs.share.{c}") for c in (*LEAGUE_CELLS, *OTHER_CELLS)},
            manual={c: number(f"cutoffs.manual.{c}") for c in LEAGUE_CELLS},
            everywhere={c: number(f"cutoffs.everywhere.{c}") for c in LEAGUE_CELLS},
            league_max_age=number("cutoffs.league_max_age", AGE_LIMITS),
            everywhere_max_age=number("cutoffs.everywhere.max_age", AGE_LIMITS),
        ),
        staff=StaffSettings(
            enabled=v["staff.enabled"], include_human_manager=v["staff.include_human_manager"]
        ),
        outfits=OutfitSettings(seasonal=v["outfits.seasonal"]),
        no_photo=NoPhotoSettings(enabled=v["no_photo.enabled"]),
        facepacks=FacepackSettings(
            ignore_at_my_club=v["facepacks.ignore_at_my_club"],
            ignore_everywhere=v["facepacks.ignore_everywhere"],
        ),
        media=MediaSettings(
            journalists=v["media.journalists"],
            press_officers=v["media.press_officers"],
            agents=v["media.agents"],
        ),
        age=age,
        reference=ReferenceSettings(
            enabled=v["reference.enabled"],
            scale=float(scale),
            other_clubs=v["reference.other_clubs"],
        ),
        my_club=MyClubSettings(
            banned_traits=frozenset(banned),
            round_eyes=float(round_eyes),
        ),
        body=body,
        personality=PersonalitySettings(
            weight=_range("personality.weight", v["personality.weight"], 0, 10)
        ),
        schedule=Schedule(
            poll_seconds=_range("schedule.poll_seconds", v["schedule.poll_seconds"], 5, 86400),
            generate_while_fm_running=v["schedule.generate_while_fm_running"],
            auto_groups=auto_groups,
        ),
        render=RenderSettings(
            vae_tiling=v["render.vae_tiling"],
            unet_cpu_offload=v["render.unet_cpu_offload"],
            tagger_keep_on_gpu=v["render.tagger_keep_on_gpu"],
            sdxl_late_cfg_skip=v["render.sdxl_late_cfg_skip"],
        ),
        picture=PictureSettings(
            aspect=one_of("picture.aspect", ASPECT_CHOICES),
            background=one_of("picture.background", PICTURE_BACKGROUNDS),
        ),
        style=StyleSettings(
            model=one_of("style.model", MODEL_CHOICES),
            player_gender=one_of("style.player_gender", GENERATION_GENDERS),
            staff_gender=one_of("style.staff_gender", GENERATION_GENDERS),
            framing=one_of("style.framing", PORTRAIT_FRAMINGS),
            palette_mode=one_of("style.palette_mode", PALETTE_MODES),
            face_realism=one_of("style.face_realism", FACE_REALISM_MODES),
            staff_model=one_of("style.staff_model", ROLE_MODEL_CHOICES),
            journalist_model=one_of("style.journalist_model", ROLE_MODEL_CHOICES),
        ),
        display=DisplaySettings(
            language=one_of("display.language", LANGUAGE_CHOICES),
            theme=one_of("display.theme", THEME_CHOICES),
            hide_abilities=v["display.hide_abilities"],
        ),
        notifications=NotificationSettings(new_pictures=v["notifications.new_pictures"]),
        updates=UpdateSettings(
            check=v["updates.check"], show_whats_new=v["updates.show_whats_new"]
        ),
        ui=UI(
            host=v["ui.host"],
            port=_range("ui.port", v["ui.port"], 1, 65535),
            report_url=v.get("ui.report_url", ""),
        ),
        values=dict(values),
        overridden=overridden,
        defaults_path=defaults_path,
    )


def read_overrides(conn: sqlite3.Connection) -> dict[str, Any]:
    """Raw overrides from the settings table, without checks."""
    return {
        key: json.loads(value) for key, value in conn.execute("SELECT key, value FROM settings")
    }


@dataclass(frozen=True, slots=True)
class ModelOnboarding:
    """Installation-wide origin and one-time model decision, independent of settings history."""

    origin: str
    decision: str

    @property
    def pending(self) -> bool:
        return self.decision == "pending"


def read_model_onboarding(conn: sqlite3.Connection) -> ModelOnboarding:
    """Read the durable onboarding record without changing settings or consuming an offer."""
    row = conn.execute("SELECT origin, decision FROM model_onboarding WHERE id = 1").fetchone()
    return ModelOnboarding(*row)


def finish_model_onboarding(conn: sqlite3.Connection, *, accepted: bool) -> bool:
    """Consume a pending decision inside the caller's write transaction, at most once."""
    result = conn.execute(
        "UPDATE model_onboarding SET decision = ? WHERE id = 1 AND decision = 'pending'",
        ("accepted" if accepted else "dismissed",),
    )
    return result.rowcount == 1


def picture_background(conn: sqlite3.Connection, defaults_path: Path | None = None) -> str:
    """Read the background for a picture request, including a saved override."""
    key = "picture.background"
    source = defaults_path or DEFAULTS_PATH
    # The value is an immutable string, so we can skip deep-copying the whole defaults table.
    values = {key: _parsed_toml(source.read_bytes()).get(key, "studio")}
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is not None:
        try:
            values[key] = check_override(key, json.loads(row[0]), values)
        except SettingsError as exc:
            warnings.warn(f"ignoring stored setting: {exc}", stacklevel=2)
    return _one_of(values, key, PICTURE_BACKGROUNDS)


@dataclass(frozen=True, slots=True)
class SettingsInputs:
    """The defaults and stored rows captured for one settings operation."""

    defaults: dict[str, Any]
    origins: dict[str, str]
    explicit_tagger: bool
    raw_overrides: dict[str, Any]
    defaults_path: Path

    def merged_values(self) -> tuple[dict[str, Any], frozenset[str], dict[str, str]]:
        """Merge accepted overrides with the defaults before range and cross-field checks."""
        merged = dict(self.defaults)
        overridden: set[str] = set()
        for key, value in self.raw_overrides.items():
            try:
                merged[key] = check_override(key, value, self.defaults)
            except SettingsError as exc:
                if key in ("style.palette_mode", "style.face_realism"):
                    raise  # An invalid appearance policy must not silently fall back.
                warnings.warn(f"ignoring stored setting: {exc}", stacklevel=2)
                continue
            overridden.add(key)
        if _TAGGER not in overridden:
            merged[_TAGGER] = _tagger_default(
                merged, self.defaults if self.explicit_tagger else None
            )
        _fit_newer_looks(merged, overridden)
        return merged, frozenset(overridden), self.origins

    def build(self) -> Settings:
        """Validate the effective settings from the captured inputs."""
        return build_settings(*self.merged_values(), defaults_path=self.defaults_path)

    def plan_overrides(
        self,
        changes: Mapping[str, Any],
        *,
        current: Settings | None = None,
        keep_defaults: bool = False,
        keep_keys: frozenset[str] = frozenset(),
    ) -> tuple[Settings, dict[str, Any]]:
        """Validate an edit and return the settings and rows to write.

        If supplied, current must have been built from these inputs.
        """
        defaults = self.defaults
        for key, value in changes.items():
            check_override(key, value, defaults)
        if current is None:
            current = self.build()
        merged = {**current.values, **changes}
        overridden = set(current.overridden) | set(changes)
        if not keep_defaults:
            overridden -= {
                k
                for k, v in changes.items()
                if k not in keep_keys and v == defaults[k] and type(v) is type(defaults[k])
            }
        if merged[_TAGGER] != _tagger_default(merged, defaults if self.explicit_tagger else None):
            # An edit can cross an old preset boundary. Preserve the switch the user sees
            # unless they changed it too, even when that means storing the TOML default.
            overridden.add(_TAGGER)
        elif not keep_defaults and _TAGGER in changes:
            overridden.discard(_TAGGER)
        write_keys = changes.keys() | (current.overridden ^ overridden)
        writes = {key: merged[key] if key in overridden else None for key in write_keys}
        applied = build_settings(
            merged, frozenset(overridden), self.origins, defaults_path=self.defaults_path
        )
        return applied, writes


def read_settings_inputs(
    conn: sqlite3.Connection | None = None, defaults_path: Path | None = None
) -> SettingsInputs:
    """Read defaults, folder origins, tagger metadata and raw overrides once."""
    source = defaults_path or DEFAULTS_PATH
    defaults, origins, explicit_tagger = _load_defaults(defaults_path)
    raw_overrides = read_overrides(conn) if conn is not None else {}
    # Resolve directory links before '..', but keep local.toml beside a linked TOML.
    return SettingsInputs(
        defaults, origins, explicit_tagger, raw_overrides, source.parent.resolve() / source.name
    )


def load_settings_values(
    conn: sqlite3.Connection | None = None, defaults_path: Path | None = None
) -> tuple[dict[str, Any], frozenset[str], dict[str, str]]:
    """Return merged values, overridden keys and path origins for build_settings.

    Skip stale keys and types. Range and cross-field checks happen in build_settings,
    so history can still describe a combination made invalid by a changed defaults file.
    """
    return read_settings_inputs(conn, defaults_path).merged_values()


def load_settings(
    conn: sqlite3.Connection | None = None, defaults_path: Path | None = None
) -> Settings:
    """Load and validate defaults plus any database overrides."""
    return read_settings_inputs(conn, defaults_path).build()


def _fit_newer_looks(values: dict[str, Any], overridden: set[str]) -> None:
    """Leave out (SKIP_WORDING) each newer look a table saved before it existed cannot take.

    A table customised with only W01-W10 keeps its own ages; a default first age for W11 or
    W12 that is not above them would stop the ages rising and refuse every setting, so that
    look is not used in that table. Nothing is stored: a saved table stays as it was.
    """
    for name in TABLES:
        keys = [f"age.{name}.{look}" for look in WORDINGS]
        if not overridden.intersection(keys):
            continue
        highest: int | None = None
        for look, key in zip(WORDINGS, keys, strict=True):
            value = values.get(key, SKIP_WORDING)
            if not _is_int(value):
                continue
            newer = look in NEWER_LOOKS and key not in overridden
            if newer and highest is not None and value <= highest:
                values[key] = SKIP_WORDING
            else:
                highest = value if highest is None else max(highest, value)


def load_saved_settings(defaults_path: Path | None = None) -> Settings:
    """The settings with the overrides saved so far, for commands that otherwise run without
    the database (`kitshot models`, `kitshot launch`). It is never created here: before
    Kitshot's first start there is none, and the defaults alone apply."""
    from kitshot.persistence import db

    settings = load_settings(defaults_path=defaults_path)
    if not settings.paths.db_path.is_file():
        return settings
    conn = db.connect(settings.paths.db_path)
    try:
        return load_settings(conn, defaults_path)
    finally:
        conn.close()


def set_override(
    conn: sqlite3.Connection, key: str, value: Any, defaults_path: Path | None = None
) -> Settings:
    """Check and store one override; return the settings it produces.

    The whole result is range-checked before anything is written, so an override that
    would leave the settings invalid is refused.
    """
    return _save_overrides(conn, {key: value}, defaults_path, keep_defaults=True)


def is_age_wording(key: str) -> bool:
    """An age table's first age for a wording ("age.b.W04"): a whole number, or SKIP_WORDING."""
    return key.startswith("age.") and key.rpartition(".")[2] in WORDINGS


def is_cutoff_max_age(key: str) -> bool:
    """A cutoff age cap: a whole number, or OFF to allow all ages."""
    return key in _CUTOFF_AGE_KEYS


def is_cut_cell(key: str) -> bool:
    """A cutoff cell ("cutoffs.share.a_ca"): a share or a number, or OFF to switch it off."""
    return key.startswith(CELL_PREFIXES) and not is_cutoff_max_age(key)


def is_fixed(key: str) -> bool:
    """Whether a key can only be changed in the defaults file, not from the UI."""
    return key.startswith(_FIXED_PREFIXES)


def merge_overrides(
    conn: sqlite3.Connection, changes: Mapping[str, Any], defaults_path: Path | None = None
) -> Settings:
    """The validated settings that storing the changes together would give."""
    settings, _ = read_settings_inputs(conn, defaults_path).plan_overrides(changes)
    return settings


def _save_overrides(
    conn: sqlite3.Connection,
    changes: Mapping[str, Any],
    defaults_path: Path | None,
    keep_defaults: bool,
) -> Settings:
    with nullcontext() if conn.in_transaction else transaction(conn):
        inputs = read_settings_inputs(conn, defaults_path)
        result, writes = inputs.plan_overrides(changes, keep_defaults=keep_defaults)
        write_overrides(conn, writes, updated_at=datetime.now(UTC).isoformat())
        if "style.model" in changes:
            finish_model_onboarding(conn, accepted=False)
    return result


def set_overrides(
    conn: sqlite3.Connection, changes: Mapping[str, Any], defaults_path: Path | None = None
) -> Settings:
    """Check and store several overrides at once (the settings page); return the result.

    Nothing is written unless every change is valid. A value equal to its default removes
    the override, so "reset" is just entering the default again.
    """
    return _save_overrides(conn, changes, defaults_path, keep_defaults=False)


def reset_overrides(conn: sqlite3.Connection, keys: list[str] | None = None) -> None:
    """Remove overrides, all of them or only the given keys."""
    with nullcontext() if conn.in_transaction else transaction(conn):
        if keys is None:
            conn.execute("DELETE FROM settings")
        else:
            conn.executemany("DELETE FROM settings WHERE key = ?", [(k,) for k in keys])
        if keys is None or "style.model" in keys:
            finish_model_onboarding(conn, accepted=False)
