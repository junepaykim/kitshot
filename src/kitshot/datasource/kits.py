"""Load fixed kit colours from configuration, FM27's database and local/bundled catalogs.

The user's My Club kits (data/custom-kits.json, custom_kits.py) win; then installed home
kit packs for outfield players, then config/kits.toml;
then FM27's own kits, read from the game's database on this PC
(game_kits.py); then the newer catalog estimate, the older catalog for missing clubs, and the
neutral fallback. Unknown report dates put the bundle first. Probe reports come from
scripts/spikes/kit_colour_probe.py; scripts/build_kit_catalog.py bundles only club IDs and
colour names, never game images or asset names. Nothing of FM27's database is bundled.

The vocabulary prevents free-text prompt injection and keeps player clothes football kit.
FM27's kits give the home shirt's colours and pattern and the goalkeeper's shirt colour, not
the shorts. Estimates contain shirt colours only: no known pattern or shorts, and goalkeeper
colours that contrast with the home shirt. Staff use home colours through the wardrobe.
Shirt-colour tags rank candidates only; they cannot fail QC.
"""

from __future__ import annotations

import json
import logging
import threading
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from kitshot.core import kit_values as _kit_values
from kitshot.core.kit_values import (
    ClubKits,
    GameShirt,
    Kit,
    KitError,
    KitSource,
    KitTable,
    PackShirt,
    _colour,
    colour_name,
    estimated_kits,
    game_kits,
    parse_kits,
)
from kitshot.datasource.custom_kits import custom_club_kit, custom_stamp, load_custom_kits
from kitshot.datasource.game_kits import (
    CACHE_NAME,
    Database,
    find_database,
    load_game_club_kit,
    load_game_kits,
    selected_game_shirts,
)
from kitshot.locations import CONFIG_DIR

logger = logging.getLogger(__name__)

KITS_PATH = CONFIG_DIR / "kits.toml"
CATALOG_REPORT = Path("kit-colour-probe") / "report.json"
"""The kit catalog, relative to the data folder: the colour probe's output."""
BUNDLE_NAME = "kit_catalog.json"
"""The bundled catalog, in the package's data folder (src/kitshot/data/)."""
BUNDLE_FORMAT = 1


def catalog_kit(row: Mapping[str, Any]) -> Kit | None:
    """The home kit for one row of the colour probe's report; None if it gives no colour."""
    if row.get("status") != "estimated":
        return None
    primary = (row.get("primary") or {}).get("name")
    secondary = (row.get("secondary") or {}).get("name")
    kits = estimated_kits(primary, secondary)
    return kits.home if kits is not None else None


def _report_rows(report: Mapping[str, Any]) -> list[Any]:
    results = report.get("results")
    if not isinstance(results, list):
        raise KitError("kit catalog: no 'results' list")
    return results


def _catalog_clubs(rows: list[Any], *, only: frozenset[int] | None = None) -> dict[int, ClubKits]:
    clubs: dict[int, ClubKits] = {}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("kind") != "home":
            continue
        club_id = row.get("club_id")
        if not isinstance(club_id, int) or row.get("status") != "estimated":
            continue
        if only is not None and club_id not in only:
            continue
        primary, secondary = row.get("primary"), row.get("secondary")
        if not isinstance(primary, Mapping) or not isinstance(primary.get("name"), str):
            continue
        second = secondary.get("name") if isinstance(secondary, Mapping) else None
        kits = estimated_kits(primary["name"], second if isinstance(second, str) else None)
        if kits is not None:
            clubs[club_id] = kits
    return clubs


def parse_catalog(report: Mapping[str, Any]) -> dict[int, ClubKits]:
    """Club ID to kits, from the colour probe's report: the home rows with an estimate."""
    return _catalog_clubs(_report_rows(report))


def report_made(report: Mapping[str, Any], modified: float | None = None) -> datetime | None:
    """When the probe made a report, to the second: its summary's `generated`, or else the
    file's time (`modified`, seconds since the epoch), for reports from before the probe wrote
    it. Whole seconds, as the bundle records it: the report a bundle was built from is not
    newer than the bundle."""
    summary = report.get("summary")
    generated = summary.get("generated") if isinstance(summary, Mapping) else None
    made: datetime | None = None
    if isinstance(generated, str):
        try:
            made = datetime.fromisoformat(generated)
        except ValueError:
            made = None
    if made is None and modified is not None:
        made = datetime.fromtimestamp(modified, UTC)
    if made is None:
        return None
    return (made if made.tzinfo else made.replace(tzinfo=UTC)).replace(microsecond=0)


@dataclass(frozen=True, slots=True)
class Bundle:
    """The bundled catalog: estimated home-shirt colours per club, and where they came from."""

    clubs: Mapping[int, ClubKits]
    made: datetime
    """When the probe made the report the bundle was built from."""
    catalog_sha256: str
    """The FM27 kit catalog the probe read (catalog_info.bin), so a refresh can tell."""
    probe_version: int


def _bundle_data(
    data: Mapping[str, Any], *, only: int | None = None
) -> tuple[dict[int, list[str]], datetime, str, int]:
    """Validate the whole shipped catalog, retaining the requested shirts."""
    if data.get("format") != BUNDLE_FORMAT:
        raise KitError(f"bundled kit catalog: format {data.get('format')!r}, not {BUNDLE_FORMAT}")
    source = data.get("source")
    clubs_data = data.get("clubs")
    if not isinstance(source, Mapping) or not isinstance(clubs_data, Mapping):
        raise KitError("bundled kit catalog: needs 'source' and 'clubs'")
    try:
        made = datetime.fromisoformat(str(source["made"]))
        catalog_sha256 = str(source["catalog_sha256"])
        probe_version = int(source["probe_version"])
    except (KeyError, TypeError, ValueError) as exc:
        raise KitError(f"bundled kit catalog: bad 'source': {exc}") from exc
    shirts: dict[int, list[str]] = {}
    for key, shirt in clubs_data.items():
        where = f"bundled kit catalog: club {key}"
        if not str(key).isdigit():
            raise KitError(f"{where}: club keys are the game's unique club IDs")
        if (
            not isinstance(shirt, list)
            or not 1 <= len(shirt) <= 2
            or not all(isinstance(colour, str) for colour in shirt)
            or len(set(shirt)) < len(shirt)
        ):
            raise KitError(f"{where}: needs one or two different colours")
        for colour in shirt:
            _colour(where, colour)
        club_id = int(key)
        if only is None or club_id == only:
            shirts[club_id] = shirt
    return shirts, made if made.tzinfo else made.replace(tzinfo=UTC), catalog_sha256, probe_version


def _bundled_kit(shirt: list[str]) -> ClubKits:
    kits = estimated_kits(*shirt)
    assert kits is not None
    return kits


def parse_bundle(data: Mapping[str, Any]) -> Bundle:
    """Build every club's kit for the worker from the validated bundle."""
    shirts, made, digest, version = _bundle_data(data)
    return Bundle(
        {club: _bundled_kit(shirt) for club, shirt in shirts.items()}, made, digest, version
    )


def _read_bundle() -> Mapping[str, Any]:
    try:
        text = resources.files("kitshot").joinpath("data", BUNDLE_NAME).read_text("utf-8")
        data = json.loads(text)
    except (OSError, ValueError) as exc:
        raise KitError(f"bundled kit catalog: {exc}") from exc
    if not isinstance(data, Mapping):
        raise KitError("bundled kit catalog: not a JSON object")
    return data


def load_bundle() -> Bundle:
    """The bundled catalog, from inside the installed package."""
    return parse_bundle(_read_bundle())


def catalog_path(data_dir: Path) -> Path:
    return data_dir / CATALOG_REPORT


def _read_report(catalog: Path) -> tuple[list[Any], datetime | None]:
    try:
        report = json.loads(catalog.read_text(encoding="utf-8"))
        modified = catalog.stat().st_mtime
    except (OSError, ValueError) as exc:
        raise KitError(f"kit catalog {catalog}: {exc}") from exc
    if not isinstance(report, Mapping):
        raise KitError(f"kit catalog {catalog}: not a JSON object")
    return _report_rows(report), report_made(report, modified)


def with_estimates(
    table: KitTable,
    *,
    report: Mapping[int, ClubKits] | None = None,
    made: datetime | None = None,
    bundle: Bundle | None = None,
) -> KitTable:
    """The table with a probe report's and the bundle's estimates. The report, made at `made`,
    goes first when the probe made it after the bundle's report: a refresh after an FM27 update, say. A report
    of unknown age, or the very report the bundle was built from, comes after the bundle."""
    first = report is not None and bundle is not None and made is not None and made > bundle.made
    return replace(
        table,
        catalog=report or {},
        bundled=bundle.clubs if bundle is not None else {},
        report_first=first,
    )


def load_kits(
    path: Path | None = None,
    *,
    data_dir: Path | None = None,
    install_dir: Path | None = None,
    bundled: bool = True,
    graphics_dir: Path | None = None,
) -> KitTable:
    """The user's My Club kits in `data_dir`, home kit packs in `graphics_dir`,
    config/kits.toml (or `path`), FM27's own kits
    when `install_dir` holds a database this version reads (cached in `data_dir`), the kit
    catalog if the colour probe has written one in `data_dir`, and the bundled catalog (unless
    `bundled` is false).

    No probe report means the bundle alone; a club in none of them gets the fallback kit. An
    unreadable database is left out with a warning in the log, never an error: the other
    sources still apply.
    """
    table = _read_table(path or KITS_PATH)
    if data_dir is not None:
        table = replace(table, custom=load_custom_kits(data_dir))
    game = load_game_kits(install_dir, data_dir) if install_dir is not None else None
    if game is not None:
        table = replace(table, game=game.kits())
    table = with_pack_kits(table, graphics_dir, data_dir)
    bundle = load_bundle() if bundled else None
    catalog = catalog_path(data_dir) if data_dir is not None else None
    if catalog is None or not catalog.is_file():
        return with_estimates(table, bundle=bundle)
    rows, made = _read_report(catalog)
    return with_estimates(
        table,
        report=_catalog_clubs(rows),
        made=made,
        bundle=bundle,
    )


def _pack_kit(shirt: PackShirt) -> Kit:
    colours = tuple(
        dict.fromkeys(colour_name(rgb) for rgb in (shirt.body_rgb, *shirt.pattern_rgbs))
    )
    pattern = shirt.pattern if len(colours) >= _kit_values.PATTERNS[shirt.pattern][0] else "plain"
    return Kit(
        shirt=colours if pattern != "plain" else colours[:1],
        pattern=pattern,
        trim=colour_name(shirt.collar_rgb) if shirt.collar_rgb is not None else None,
        pack_shirt=shirt,
    )


def load_pack_kits(
    graphics_dir: Path | None,
    data_dir: Path | None,
    *,
    hints: Mapping[int, GameShirt] | None = None,
    only: frozenset[int] | None = None,
) -> dict[int, Kit]:
    """Read only the requested pack shirts and project them into the legacy vocabulary."""
    if graphics_dir is None or only == frozenset():
        return {}
    from kitshot.datasource import kit_pack_reader, kit_packs

    try:
        if not graphics_dir.is_dir():
            return {}
        shirts = kit_packs.load_pack_shirts(
            graphics_dir,
            data_dir,
            extract=kit_pack_reader.extract_pack_shirt,
            encode=kit_pack_reader.encode_pack_shirt,
            decode=kit_pack_reader.decode_pack_shirt,
            extractor_version=kit_pack_reader.EXTRACTOR_VERSION,
            hints=hints,
            only=only,
        )
    except OSError:
        logger.warning("Could not read external kit packs")
        return {}
    return {club: _pack_kit(shirt) for club, shirt in shirts.items()}


def with_pack_kits(table: KitTable, graphics_dir: Path | None, data_dir: Path | None) -> KitTable:
    """Overlay cached pack metadata without rebuilding the legacy kit sources."""
    if graphics_dir is None:
        return table
    hints = {
        club: kits.home.game_shirt
        for club, kits in table.game.items()
        if kits.home.game_shirt is not None
    }
    packs = load_pack_kits(graphics_dir, data_dir, hints=hints)
    packs = {club: kit for club, kit in packs.items() if club not in table.custom}
    return table if packs == table.packs else replace(table, packs=packs)


def selected_pack_kits(
    clubs: set[int],
    *,
    graphics_dir: Path | None,
    data_dir: Path,
    install_dir: Path | None,
) -> dict[int, Kit]:
    """Resolve candidate home shirts, batching FM database hints on the first pack match."""
    if graphics_dir is None or not clubs:
        return {}
    only = frozenset(clubs.difference(load_custom_kits(data_dir)))

    @lru_cache(maxsize=1)
    def resolve() -> dict[int, GameShirt]:
        shirts = selected_game_shirts(only, find_database(install_dir), data_dir)
        return {club: pair[0] for club, pair in shirts.items()}

    class Hints(Mapping[int, GameShirt]):
        def __getitem__(self, key: int) -> GameShirt:
            return resolve()[key]

        def __iter__(self) -> Iterator[int]:
            return iter(resolve())

        def __len__(self) -> int:
            return len(resolve())

    return load_pack_kits(graphics_dir, data_dir, only=only, hints=Hints())


def _read_table(path: Path) -> KitTable:
    with path.open("rb") as f:
        try:
            return parse_kits(tomllib.load(f))
        except (AttributeError, TypeError, UnicodeDecodeError) as exc:
            raise KitError(f"kit table {path}: {exc}") from exc


def validate_kit_config() -> None:
    """Report an invalid user configuration at startup, before starting any workers."""
    try:
        _read_table(KITS_PATH)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise KitError(f"kit table {KITS_PATH}: {exc}") from exc


def _file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


@dataclass(frozen=True, slots=True)
class KitInputs:
    data_dir: Path
    install_dir: Path | None
    database: Database | None
    table_path: Path
    table_stamp: tuple[int, int] | None
    catalog_stamp: tuple[int, int] | None
    custom_stamp: tuple[int, int, int] | None = None
    """data/custom-kits.json: a My Club kit saved or reset reloads the worker's kits."""
    graphics_dir: Path | None = None


def kit_inputs(
    data_dir: Path, install_dir: Path | None, graphics_dir: Path | None = None
) -> KitInputs:
    return KitInputs(
        data_dir,
        install_dir,
        find_database(install_dir),
        KITS_PATH,
        _file_stamp(KITS_PATH),
        _file_stamp(catalog_path(data_dir)),
        custom_stamp(data_dir),
        graphics_dir,
    )


_estimate_lock = threading.Lock()


@lru_cache(maxsize=1)
def _bundle_clubs() -> frozenset[int]:
    shirts, *_ = _bundle_data(_read_bundle())
    return frozenset(shirts)


@lru_cache(maxsize=8)
def _report_ranks(clubs: frozenset[int], path: Path, _stamp: tuple[int, int]) -> frozenset[int]:
    rows, _ = _read_report(path)
    return frozenset(_catalog_clubs(rows, only=clubs))


@lru_cache(maxsize=2)
def _kits_for_inputs(inputs: KitInputs, _game_cache_stamp: tuple[int, int] | None) -> KitTable:
    return load_kits(data_dir=inputs.data_dir, install_dir=inputs.install_dir)


def current_kits(
    data_dir: Path, install_dir: Path | None, graphics_dir: Path | None = None
) -> KitTable:
    """Reuse unchanged base kit sources and resolve optional packs from their incremental cache."""
    inputs = kit_inputs(data_dir, install_dir)
    stamp = _file_stamp(data_dir / CACHE_NAME) if inputs.database is not None else None
    return with_pack_kits(_kits_for_inputs(inputs, stamp), graphics_dir, data_dir)


def club_kit_ranks(
    clubs: set[int], *, data_dir: Path, install_dir: Path | None, graphics_dir: Path | None = None
) -> dict[int, int]:
    """Available non-fallback ranks for just the clubs in the query."""
    if not clubs:
        return {}
    ranks = dict.fromkeys(clubs.intersection(load_custom_kits(data_dir)), 2)
    ranks.update(
        dict.fromkeys(
            selected_pack_kits(
                clubs, graphics_dir=graphics_dir, data_dir=data_dir, install_dir=install_dir
            ),
            2,
        )
    )
    try:
        table = _club_table(KITS_PATH, _file_stamp(KITS_PATH))
        ranks.update(dict.fromkeys(clubs.intersection(table.clubs), 2))
    except (KitError, tomllib.TOMLDecodeError, OSError):
        pass
    missing = frozenset(clubs.difference(ranks))
    if missing:
        shirts = selected_game_shirts(missing, find_database(install_dir), data_dir)
        ranks.update(dict.fromkeys(shirts, 2))
    missing = frozenset(clubs.difference(ranks))
    if missing:
        # Both estimates rank one. Once one answers, the other cannot improve it.
        with _estimate_lock:
            try:
                ranks.update(dict.fromkeys(missing.intersection(_bundle_clubs()), 1))
            except KitError:
                pass
            missing = frozenset(missing.difference(ranks))
            catalog = catalog_path(data_dir)
            if missing and (stamp := _file_stamp(catalog)) is not None:
                try:
                    ranks.update(dict.fromkeys(_report_ranks(missing, catalog, stamp), 1))
                except KitError:
                    pass
    return ranks


@lru_cache(maxsize=8)
def _club_table(path: Path, _stamp: tuple[int, int] | None) -> KitTable:
    return _read_table(path)


@lru_cache(maxsize=8)
def _club_estimate(
    club_id: int, catalog: Path, _stamp: tuple[int, int] | None
) -> tuple[ClubKits, KitSource] | None:
    shirts, bundle_made, _, _ = _bundle_data(_read_bundle(), only=club_id)
    if catalog.is_file():
        rows, made = _read_report(catalog)
        if club_id not in shirts or (made is not None and made > bundle_made):
            club = _catalog_clubs(rows, only=frozenset({club_id})).get(club_id)
            if club is not None:
                return club, "catalog"
    if club_id in shirts:
        return _bundled_kit(shirts[club_id]), "bundled"
    return None


def load_club_kit(
    club_id: int | None,
    *,
    data_dir: Path,
    install_dir: Path | None,
    prepare_worker_cache: bool = True,
    graphics_dir: Path | None = None,
) -> tuple[ClubKits, KitSource]:
    """Repeat roster requests reuse the colours until a local kit source changes."""
    custom = custom_club_kit(data_dir, club_id)
    if custom is not None:
        return custom, "custom"
    table = _club_table(KITS_PATH, _file_stamp(KITS_PATH))
    if club_id is None:
        return table.fallback, "fallback"
    packs = selected_pack_kits(
        {club_id},
        graphics_dir=graphics_dir,
        data_dir=data_dir,
        install_dir=install_dir,
    )
    base, source = _legacy_club_kit(
        club_id,
        table,
        data_dir,
        install_dir,
        prepare_worker_cache,
    )
    if club_id in packs:
        return replace(base, home=packs[club_id]), "pack"
    return base, source


def _legacy_club_kit(
    club_id: int,
    table: KitTable,
    data_dir: Path,
    install_dir: Path | None,
    prepare_worker_cache: bool,
) -> tuple[ClubKits, KitSource]:
    if club_id in table.clubs:
        return table.clubs[club_id], "table"
    if prepare_worker_cache:
        game = load_game_club_kit(club_id, install_dir, data_dir)
    else:
        selected = selected_game_shirts(frozenset({club_id}), find_database(install_dir), data_dir)
        game = game_kits(*selected[club_id]) if club_id in selected else None
    if game is not None:
        return game, "game"
    catalog = catalog_path(data_dir)
    with _estimate_lock:
        return _club_estimate(club_id, catalog, _file_stamp(catalog)) or (
            table.fallback,
            "fallback",
        )
