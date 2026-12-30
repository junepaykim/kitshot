from __future__ import annotations

import importlib.util
import json
import os
from datetime import UTC, datetime, timedelta
from importlib import resources
from pathlib import Path
from unittest.mock import Mock

import pytest
from support import game_db
from support.paths import ROOT

from kitshot.core.kit_values import (
    COLOURS,
    KEEPER_COLOURS,
    PATTERNS,
    GameShirt,
    Kit,
    KitError,
    families,
    keeper_colour,
    parse_kits,
)
from kitshot.core.prompt import CONTENT_NEGATIVE
from kitshot.datasource import game_kits as game_reader
from kitshot.datasource import kits as kit_sources
from kitshot.datasource.kits import (
    BUNDLE_NAME,
    CATALOG_REPORT,
    Bundle,
    catalog_kit,
    load_bundle,
    load_kits,
    parse_bundle,
    parse_catalog,
    report_made,
    with_estimates,
)

UNKNOWN_CLUB = 987654321
"""An ID in no kit source: not in the table or the bundle."""


@pytest.fixture
def synthetic_kit_install(tmp_path: Path) -> Path:
    install = tmp_path / "fm"
    game_db.install(
        install,
        [
            game_db.Club(
                UNKNOWN_CLUB,
                kits=(
                    game_db.Entry(("FF0000", "0000FF", "FFFFFF"), style=24),
                    game_db.Entry(("FFFFFF", "00FF00", "000000"), style=12, wearer=0),
                ),
            ),
            game_db.Club(
                UNKNOWN_CLUB + 1,
                kits=(game_db.Entry(("FF0000", "0000FF", "FFFFFF"), style=255),),
            ),
        ],
    )
    return install


def test_game_cache_keeps_the_existing_raw_shirt_format(
    tmp_path: Path, synthetic_kit_install: Path
) -> None:
    found = game_reader.load_game_kits(synthetic_kit_install, tmp_path)
    assert found is not None
    cache = tmp_path / game_reader.CACHE_NAME
    payload = json.loads(cache.read_text(encoding="utf-8"))
    assert payload["reader"] == 1
    assert payload["clubs"] == {
        str(UNKNOWN_CLUB): [[24, "FF0000", "0000FF", "FFFFFF"], [12, "FFFFFF", "00FF00", "000000"]],
        str(UNKNOWN_CLUB + 1): [[255, "FF0000", "0000FF", "FFFFFF"], None],
    }
    restored = game_reader.read_cache(cache, found.database)
    assert restored is not None
    assert restored.shirts == found.shirts


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("lookup", ["worker", "single", "targeted"])
def test_game_kit_lookups_preserve_raw_shirts(
    tmp_path: Path,
    synthetic_kit_install: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached: bool,
    lookup: str,
) -> None:
    data = tmp_path / "data"
    install = synthetic_kit_install
    if cached:
        assert game_reader.load_game_kits(install, data) is not None
        monkeypatch.setattr(
            game_reader, "read_tables", Mock(side_effect=AssertionError("cache was bypassed"))
        )

    if lookup == "worker":
        table = load_kits(data_dir=data, install_dir=install, bundled=False)
        home, home_source = table.kit_for(UNKNOWN_CLUB, False)
        keeper, keeper_source = table.kit_for(UNKNOWN_CLUB, True)
        unknown, unknown_source = table.kit_for(UNKNOWN_CLUB + 1, False)
        estimated_keeper, estimated_source = table.kit_for(UNKNOWN_CLUB + 1, True)
    else:
        club, source = kit_sources.load_club_kit(
            UNKNOWN_CLUB,
            data_dir=data,
            install_dir=install,
            prepare_worker_cache=lookup == "single",
        )
        other, other_source = kit_sources.load_club_kit(
            UNKNOWN_CLUB + 1,
            data_dir=data,
            install_dir=install,
            prepare_worker_cache=lookup == "single",
        )
        home, keeper = club.home, club.goalkeeper
        unknown, estimated_keeper = other.home, other.goalkeeper
        home_source = keeper_source = source
        unknown_source = estimated_source = other_source

    assert (home_source, keeper_source, unknown_source, estimated_source) == ("game",) * 4
    assert home.signature() == "home|blue+red+white|stripes|trim=|shorts="
    assert keeper.signature() == "gk|green|plain|trim=|gloves="
    assert keeper.words() == "goalkeeper, green shirt, long sleeves, black gloves"
    assert unknown.signature() == "home|blue+red|mixed|trim=|shorts="
    assert home.game_shirt == GameShirt(24, ((255, 0, 0), (0, 0, 255), (255, 255, 255)))
    assert home.game_pattern == "stripes"
    assert keeper.game_shirt == GameShirt(12, ((255, 255, 255), (0, 255, 0), (0, 0, 0)))
    assert keeper.game_pattern == "pinstripes"
    assert unknown.game_shirt == GameShirt(255, ((255, 0, 0), (0, 0, 255), (255, 255, 255)))
    assert unknown.game_pattern == "mixed"
    assert estimated_keeper.game_shirt is None
    assert estimated_keeper.game_pattern is None


def table(**clubs: dict) -> dict:
    return {
        "fallback": {"home": {"shirt": ["white"], "shorts": "black"}, "goalkeeper": {"shirt": ["green"]}},
        "clubs": clubs,
    }  # fmt: skip


def test_kit_words_per_pattern() -> None:
    def home(**kw: object) -> str:
        return Kit(**kw).words()  # type: ignore[arg-type]

    assert home(shirt=("red",), shorts="white") == "red shirt, short sleeves, white shorts"
    assert (
        home(shirt=("blue", "white"), pattern="stripes", shorts="blue")
        == "vertical-striped shirt, blue shirt, white shirt, short sleeves, blue shorts"
    )
    assert (
        home(shirt=("yellow", "green"), pattern="hoops", shorts="green")
        == "yellow and green horizontal-striped shirt, short sleeves, green shorts"
    )
    assert (
        home(shirt=("claret", "sky"), pattern="sleeves", shorts="white")
        == "dark red shirt, light blue sleeves, short sleeves, white shorts"
    )
    assert (
        home(shirt=("white",), trim="navy", shorts="navy")
        == "white shirt, navy blue trim, short sleeves, navy blue shorts"
    )


def test_goalkeeper_kit_words_match_the_bake_off() -> None:
    gk = Kit(shirt=("green",), goalkeeper=True)
    assert gk.words() == "goalkeeper, green shirt, long sleeves, black gloves"
    gk = Kit(shirt=("purple",), gloves="grey", goalkeeper=True)
    assert gk.words() == "goalkeeper, purple shirt, long sleeves, grey gloves"


def test_unknown_club_gets_the_fallback() -> None:
    kits = parse_kits(
        table(**{"636": {"home": {"shirt": ["blue"], "shorts": "blue"},
                         "goalkeeper": {"shirt": ["yellow"]}}})
    )  # fmt: skip
    kit, source = kits.kit_for(636, goalkeeper=False)
    assert source == "table" and kit.shirt == ("blue",) and not kit.goalkeeper
    kit, source = kits.kit_for(636, goalkeeper=True)
    assert source == "table" and kit.shirt == ("yellow",) and kit.goalkeeper
    kit, source = kits.kit_for(999, goalkeeper=False)
    assert source == "fallback" and kit.shirt == ("white",)
    kit, source = kits.kit_for(None, goalkeeper=True)
    assert source == "fallback" and kit.goalkeeper


def test_club_lookup_reuses_colours_until_a_source_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table_path = tmp_path / "kits.toml"
    table_path.write_text((ROOT / "config" / "kits.toml").read_text(), encoding="utf-8")
    monkeypatch.setattr(kit_sources, "KITS_PATH", table_path)
    read_table = Mock(wraps=kit_sources._read_table)
    bundle = Mock(wraps=kit_sources._read_bundle)
    monkeypatch.setattr(kit_sources, "_read_table", read_table)
    monkeypatch.setattr(kit_sources, "_read_bundle", bundle)

    def lookup():
        return kit_sources.load_club_kit(
            UNKNOWN_CLUB, data_dir=tmp_path, install_dir=tmp_path / "fm"
        )

    assert lookup()[1] == "fallback"
    assert lookup()[0].home.shirt == ("white",)
    assert read_table.call_count == bundle.call_count == 1
    catalog = tmp_path / CATALOG_REPORT
    catalog.parent.mkdir()
    catalog.write_text(json.dumps({"results": [estimate(UNKNOWN_CLUB, "sky")]}), encoding="utf-8")
    assert lookup()[0].home.shirt == ("sky",)
    assert lookup()[1] == "catalog"
    assert read_table.call_count == 1 and bundle.call_count == 2
    game_db.install(
        tmp_path / "fm",
        [game_db.Club(UNKNOWN_CLUB, kits=(game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF")),))],
    )
    assert lookup()[1] == "game"
    assert read_table.call_count == 1 and bundle.call_count == 2
    with table_path.open("a", encoding="utf-8") as table_file:
        table_file.write(
            f'\n[clubs.{UNKNOWN_CLUB}]\nhome = {{ shirt = ["purple"], shorts = "black" }}\n'
            'goalkeeper = { shirt = ["yellow"] }\n'
        )
    shirts, source = lookup()
    assert (shirts.home.shirt, shirts.goalkeeper.shirt, source) == (
        ("purple",),
        ("yellow",),
        "table",
    )
    assert read_table.call_count == bundle.call_count == 2


@pytest.mark.parametrize(("club_id", "source"), [(None, "fallback"), (688, "table")])
def test_single_club_table_and_fallback_skip_the_game_and_estimates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    club_id: int | None,
    source: str,
) -> None:
    def unexpected(*args):
        pytest.fail(f"unnecessary source lookup for {club_id}: {args}")

    monkeypatch.setattr(kit_sources, "selected_game_shirts", unexpected)
    monkeypatch.setattr(kit_sources, "load_game_club_kit", unexpected)
    monkeypatch.setattr(kit_sources, "catalog_path", unexpected)
    monkeypatch.setattr(kit_sources, "_read_bundle", unexpected)
    kits, where = kit_sources.load_club_kit(club_id, data_dir=tmp_path, install_dir=tmp_path)
    assert kits.home.shirt == (("white",) if club_id is None else ("black", "white"))
    assert where == source


@pytest.mark.parametrize(
    "bad",
    [
        {"home": {"shirt": ["gold"], "shorts": "black"}, "goalkeeper": {"shirt": ["green"]}},
        {"home": {"shirt": ["red"]}, "goalkeeper": {"shirt": ["green"]}},  # no shorts
        {"home": {"shirt": ["red"], "pattern": "stripes", "shorts": "red"},
         "goalkeeper": {"shirt": ["green"]}},  # stripes need two colours
        {"home": {"shirt": ["red", "white"], "shorts": "red"},
         "goalkeeper": {"shirt": ["green"]}},  # plain takes one
        {"home": {"shirt": ["red"], "shorts": "red", "words": "anything"},
         "goalkeeper": {"shirt": ["green"]}},  # no free text
        {"home": {"shirt": ["red"], "shorts": "red"}},  # no goalkeeper kit
    ],
)  # fmt: skip
def test_bad_entries_are_refused(bad: dict) -> None:
    with pytest.raises(KitError):
        parse_kits(table(**{"636": bad}))


def test_club_keys_are_ids() -> None:
    entry = {"home": {"shirt": ["red"], "shorts": "red"}, "goalkeeper": {"shirt": ["green"]}}
    with pytest.raises(KitError):
        parse_kits(table(colchester=entry))
    with pytest.raises(KitError):
        parse_kits({"clubs": {}})  # no fallback


def test_colour_words_are_plain_colours() -> None:
    """Kits can only add colour and garment words to a prompt (content rule)."""
    for colour in COLOURS.values():
        assert all(part.isalpha() for part in colour.words.split()), colour
        assert colour.words not in CONTENT_NEGATIVE


def test_the_shipped_table_holds_the_kits_checked_by_eye() -> None:
    """Arsenal, Newcastle and Celtic, checked on FM27's images; the League Two drafts from memory
    were removed (user, 2026-11-24) so FM27's own kits apply to those clubs."""
    kits = load_kits(ROOT / "config" / "kits.toml")
    assert set(kits.clubs) == {602, 688, 1569}
    newcastle, source = kits.kit_for(688, goalkeeper=False)
    assert source == "table"
    assert newcastle.pattern == "stripes" and set(newcastle.shirt) == {"black", "white"}
    _, source = kits.kit_for(636, goalkeeper=False)  # Colchester: no longer in the table
    assert source == "bundled"
    for club in kits.clubs.values():
        assert club.goalkeeper.goalkeeper and not club.home.goalkeeper
        assert club.home.words() and club.goalkeeper.words()


def test_rank_tags_name_each_shirt_colour() -> None:
    kit = Kit(shirt=("blue", "white"), pattern="stripes", shorts="blue")
    assert kit.rank_tags() == {
        "shirt colour 1": frozenset({"blue shirt"}),
        "shirt colour 2": frozenset({"white shirt"}),
    }


# --- the kit catalog (colours estimated from FM27's kit images) --------------------------------


def estimate(club_id: int, primary: str | None, secondary: str | None = None, **row: object):
    def colour(name: str | None) -> dict | None:
        return None if name is None else {"name": name, "hex": "#000000", "rgb": [0, 0, 0]}

    return {
        "club_id": club_id,
        "kind": "home",
        "status": "estimated",
        "primary": colour(primary),
        "secondary": colour(secondary),
        **row,
    }


REPORT = {
    "summary": {},
    "results": [
        estimate(602, "red", "white"),
        estimate(679, "sky"),
        estimate(1569, "white", "green"),
        estimate(688, "black", "white", kind="away"),  # only home kits are used
        {"key": "kit2d_1708_home", "club_id": 1708, "kind": "home", "status": "not_in_catalog",
         "primary": None, "secondary": None},
        estimate(7, "gold"),  # a name outside the vocabulary: unusable, never guessed
        estimate(8, "blue", "blue"),  # the same name twice is one colour
    ],
}  # fmt: skip


def test_catalog_rows_become_kits_without_a_pattern() -> None:
    clubs = parse_catalog(REPORT)
    assert set(clubs) == {602, 679, 1569, 8}
    arsenal = clubs[602].home
    # Two colours, no layout: the probe does not say whether they are stripes or sleeves.
    assert arsenal.shirt == ("red", "white") and arsenal.pattern == "mixed"
    assert arsenal.words() == "red and white shirt, short sleeves"  # shorts unknown
    assert arsenal.describe() == "red and white"
    assert clubs[679].home == Kit(shirt=("sky",))
    assert clubs[8].home == Kit(shirt=("blue",))
    for club in clubs.values():
        assert club.goalkeeper.goalkeeper and len(club.goalkeeper.shirt) == 1


def test_catalog_skips_what_it_cannot_use() -> None:
    assert catalog_kit({"status": "not_in_catalog", "primary": None}) is None
    assert catalog_kit({"status": "insufficient_shirt_pixels", "primary": None}) is None
    assert catalog_kit(estimate(1, None)) is None
    with pytest.raises(KitError):
        parse_catalog({"summary": {}})


def test_catalog_goalkeepers_contrast_with_the_home_shirt() -> None:
    assert keeper_colour(Kit(shirt=("red",))) == "green"
    assert keeper_colour(Kit(shirt=("white", "green"), pattern="mixed")) == "yellow"
    assert keeper_colour(Kit(shirt=("green", "yellow"), pattern="mixed")) == "orange"
    # Amber is both orange and yellow.
    assert keeper_colour(Kit(shirt=("green", "amber"), pattern="mixed")) == "purple"
    assert set(KEEPER_COLOURS) <= set(COLOURS)


def write_report(data_dir: Path, *rows: dict, generated: str | None = None) -> Path:
    """A probe report where the worker looks for it: data/kit-colour-probe/report.json."""
    path = data_dir / CATALOG_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"generated": generated} if generated else {}
    path.write_text(json.dumps({"summary": summary, "results": list(rows)}))
    return path


def test_bulk_ranks_reuse_sources_and_keep_readable_kits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = tmp_path / "fm"
    game_db.install(install, game_db.CLUBS)
    report = write_report(tmp_path, estimate(UNKNOWN_CLUB, "sky"))
    club_ids = {688, 679, 1708, UNKNOWN_CLUB, *range(30)}
    worker = load_kits(data_dir=tmp_path, install_dir=install)
    ranks = {"table": 2, "game": 2, "catalog": 1, "bundled": 1, "fallback": 0}
    expected = {club: ranks[worker.kit_for(club, False)[1]] for club in club_ids}
    game = Mock(wraps=kit_sources.load_game_kits)
    monkeypatch.setattr(kit_sources, "load_game_kits", game)

    def lookup(clubs: set[int]) -> dict[int, int]:
        return kit_sources.club_kit_ranks(clubs, data_dir=tmp_path, install_dir=install)

    assert lookup(club_ids) == {club: rank for club, rank in expected.items() if rank}
    for club, rank in expected.items():
        assert lookup({club}).get(club, 0) == rank
    game.assert_not_called()
    report.write_text("broken", encoding="utf-8")
    assert UNKNOWN_CLUB not in lookup(club_ids)
    assert lookup({1708}) == {1708: 2}
    assert lookup({679}) == {679: expected[679]}
    broken_table = tmp_path / "kits.toml"
    broken_table.write_text("broken", encoding="utf-8")
    monkeypatch.setattr(kit_sources, "KITS_PATH", broken_table)
    assert lookup({1708}) == {1708: 2}


def test_targeted_ranks_resolve_only_unanswered_clubs_and_retry_report(tmp_path, monkeypatch):
    report = write_report(tmp_path, *(estimate(90000 + i, "red") for i in range(3000)))
    convert = Mock(wraps=kit_sources.estimated_kits)
    monkeypatch.setattr(kit_sources, "estimated_kits", convert)

    def ranks():
        return kit_sources.club_kit_ranks(
            {688, 679, 90050, UNKNOWN_CLUB}, data_dir=tmp_path, install_dir=None
        )

    with monkeypatch.context() as transient:
        transient.setattr(kit_sources, "_read_report", Mock(side_effect=KitError("interrupted")))
        assert ranks() == {688: 2, 679: 1}
    assert ranks() == ranks() == {688: 2, 679: 1, 90050: 1}
    assert convert.call_count == 1
    report.unlink()
    assert ranks() == {688: 2, 679: 1}


def test_the_table_comes_before_the_catalog(tmp_path: Path) -> None:
    write_report(tmp_path, estimate(688, "red"), estimate(602, "red"))
    kits = load_kits(ROOT / "config" / "kits.toml", data_dir=tmp_path, bundled=False)
    newcastle, source = kits.kit_for(688, goalkeeper=False)
    assert source == "table" and newcastle.pattern == "stripes"
    _, source = kits.kit_for(602, goalkeeper=False)
    assert source == "table"  # hand-written: verified against FM27's image
    other = tmp_path / "other"
    write_report(other, estimate(679, "sky"))
    kits = load_kits(data_dir=other, bundled=False)
    city, source = kits.kit_for(679, goalkeeper=False)
    assert source == "catalog" and city.shirt == ("sky",)
    keeper, source = kits.kit_for(679, goalkeeper=True)
    assert source == "catalog" and keeper.goalkeeper and keeper.shirt == ("green",)
    _, source = kits.kit_for(UNKNOWN_CLUB, goalkeeper=False)
    assert source == "fallback"


def test_no_catalog_file_means_the_bundle_alone(tmp_path: Path) -> None:
    kits = load_kits(data_dir=tmp_path)
    assert kits.catalog == {} and len(kits.bundled) > 800
    assert load_kits(data_dir=tmp_path, bundled=False).bundled == {}
    broken = tmp_path / CATALOG_REPORT
    broken.parent.mkdir()
    broken.write_text("{not json")
    with pytest.raises(KitError):
        load_kits(data_dir=tmp_path)


# --- the bundled catalog (src/kitshot/data/kit_catalog.json) -----------------------------------


def test_a_club_in_the_table_in_the_bundle_or_in_neither(tmp_path: Path) -> None:
    """On a PC that never ran the probe: the table first, then the bundle, then the fallback."""
    kits = load_kits(data_dir=tmp_path)
    newcastle, source = kits.kit_for(688, goalkeeper=False)  # in both: the table wins
    assert source == "table" and newcastle.pattern == "stripes"
    assert 688 in kits.bundled
    city, source = kits.kit_for(679, goalkeeper=False)  # Manchester City: the bundle only
    assert source == "bundled" and city.shirt == ("sky",) and city.shorts is None
    keeper, source = kits.kit_for(679, goalkeeper=True)
    assert source == "bundled" and keeper.goalkeeper and keeper.shirt == ("green",)
    _, source = kits.kit_for(UNKNOWN_CLUB, goalkeeper=False)  # in no source
    assert source == "fallback"
    # FM27 ships no kit image for Barcelona: without the game's database (test_game_kits.py),
    # it has no kit either.
    assert kits.kit_for(1708, goalkeeper=False)[1] == "fallback"
    assert kits.kit_for(None, goalkeeper=False) == (kits.fallback.home, "fallback")


def test_a_newer_local_report_comes_before_the_bundle(tmp_path: Path) -> None:
    bundle = load_bundle()
    after = (bundle.made + timedelta(days=30)).isoformat()
    write_report(tmp_path, estimate(679, "red", "white"), generated=after)
    kits = load_kits(data_dir=tmp_path)
    assert kits.report_first
    city, source = kits.kit_for(679, goalkeeper=False)
    assert source == "catalog" and city.shirt == ("red", "white")
    # A report for one club does not hide the bundle's other clubs.
    _, source = kits.kit_for(602, goalkeeper=False)
    assert source == "table"
    _, source = kits.kit_for(992, goalkeeper=False)  # Ajax: in the bundle only
    assert source == "bundled"


@pytest.mark.parametrize("days", [-1, 0, 1])
def test_single_club_estimates_match_the_worker_across_catalog_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, days: int
) -> None:
    generated = (load_bundle().made + timedelta(days=days)).isoformat()
    write_report(tmp_path, estimate(679, "red"), estimate(9, "purple"), generated=generated)
    worker = load_kits(data_dir=tmp_path)
    convert = Mock(wraps=kit_sources.estimated_kits)
    monkeypatch.setattr(kit_sources, "estimated_kits", convert)
    # An overlap, a bundle-only club, a report-only club and a club in neither.
    for club_id in (679, 992, 9, UNKNOWN_CLUB):
        kits, source = kit_sources.load_club_kit(club_id, data_dir=tmp_path, install_dir=None)
        assert (kits.home, source) == worker.kit_for(club_id, goalkeeper=False)
        assert (kits.goalkeeper, source) == worker.kit_for(club_id, goalkeeper=True)
        assert convert.call_count == int(source != "fallback")
        convert.reset_mock()


@pytest.mark.parametrize("contents", ["{broken", "[]", "{}"])
def test_single_club_reports_a_broken_estimate_catalog_only_when_needed(
    tmp_path: Path,
    contents: str,
) -> None:
    report = write_report(tmp_path)
    report.write_text(contents, encoding="utf-8")
    game_db.install(tmp_path / "fm", game_db.CLUBS)
    assert (
        kit_sources.load_club_kit(1708, data_dir=tmp_path, install_dir=tmp_path / "fm")[1] == "game"
    )
    with pytest.raises(KitError, match="kit catalog"):
        kit_sources.load_club_kit(UNKNOWN_CLUB, data_dir=tmp_path, install_dir=tmp_path / "fm")


def test_an_older_local_report_comes_after_the_bundle(tmp_path: Path) -> None:
    bundle = load_bundle()
    before = (bundle.made - timedelta(days=30)).isoformat()
    write_report(tmp_path, estimate(679, "red"), estimate(9, "purple"), generated=before)
    kits = load_kits(data_dir=tmp_path)
    assert not kits.report_first
    assert kits.kit_for(679, goalkeeper=False)[1] == "bundled"
    # It still covers a club the bundle lacks.
    nine, source = kits.kit_for(9, goalkeeper=False)
    assert source == "catalog" and nine.shirt == ("purple",)


def test_the_report_a_bundle_was_built_from_is_not_newer(tmp_path: Path) -> None:
    """A report without `generated` dates from its file; to the second, as the bundle does."""
    bundle = load_bundle()
    path = write_report(tmp_path, estimate(679, "red"))
    same = bundle.made.timestamp() + 0.48
    os.utime(path, (same, same))
    assert report_made(json.loads(path.read_text()), path.stat().st_mtime) == bundle.made
    assert not load_kits(data_dir=tmp_path).report_first
    later = same + 1
    os.utime(path, (later, later))
    assert load_kits(data_dir=tmp_path).report_first
    assert report_made({"summary": {}}) is None
    assert report_made({"summary": {"generated": "2026-11-20T10:00:00"}}) == datetime(
        2026, 11, 20, 10, tzinfo=UTC
    )


def test_with_estimates_without_a_bundle_or_a_date() -> None:
    kits_table = parse_kits(table())
    report = parse_catalog({"results": [estimate(679, "sky")]})
    kits = with_estimates(kits_table, report=report)
    assert kits.kit_for(679, goalkeeper=False)[1] == "catalog" and not kits.report_first
    bundle = Bundle(clubs=report, made=datetime(2026, 11, 13, tzinfo=UTC), catalog_sha256="0" * 64,
                    probe_version=1)  # fmt: skip
    kits = with_estimates(kits_table, report={}, bundle=bundle)
    assert kits.kit_for(679, goalkeeper=False)[1] == "bundled"


def test_the_bundled_file_parses_and_every_row_is_a_known_colour() -> None:
    raw = json.loads(
        resources.files("kitshot").joinpath("data", BUNDLE_NAME).read_text(encoding="utf-8")
    )
    # Only our own estimates leave the PC: no texture names, GUIDs, bundles or images.
    assert set(raw) == {"about", "format", "source", "clubs"}
    assert set(raw["source"]) == {"catalog_sha256", "probe_version", "made"}
    assert len(raw["source"]["catalog_sha256"]) == 64
    assert len(raw["clubs"]) > 800
    for key, shirt in raw["clubs"].items():
        assert key.isdigit() and int(key) > 0
        assert isinstance(shirt, list) and 1 <= len(shirt) <= 2 and len(set(shirt)) == len(shirt)
        assert all(colour in COLOURS for colour in shirt), (key, shirt)
    bundle = load_bundle()
    assert len(bundle.clubs) == len(raw["clubs"])
    assert bundle.made.tzinfo is not None and bundle.probe_version >= 1
    for club in bundle.clubs.values():
        assert club.home.pattern in ("plain", "mixed") and club.home.shorts is None
        assert club.goalkeeper.goalkeeper and club.home.words() and club.goalkeeper.words()
        assert not COLOURS[club.goalkeeper.shirt[0]].families & families(club.home.shirt) or (
            club.goalkeeper.shirt[0] == KEEPER_COLOURS[0]
        )


def test_parse_bundle_refuses_what_it_cannot_draw() -> None:
    good = {"format": 1, "source": {"catalog_sha256": "0" * 64, "probe_version": 1,
                                    "made": "2026-11-13T07:24:21Z"},
            "clubs": {"1": ["red"], "2": ["white", "blue"]}}  # fmt: skip
    bundle = parse_bundle(good)
    assert bundle.clubs[1].home == Kit(shirt=("red",))
    assert bundle.clubs[2].home == Kit(shirt=("white", "blue"), pattern="mixed")
    assert bundle.made == datetime(2026, 11, 13, 7, 24, 21, tzinfo=UTC)
    for clubs in ({"1": ["gold"]}, {"1": []}, {"1": ["red", "red"]}, {"x": ["red"]},
                  {"1": ["red", "white", "blue"]}, {"1": "red"}):  # fmt: skip
        with pytest.raises(KitError):
            parse_bundle({**good, "clubs": clubs})
    with pytest.raises(KitError):
        parse_bundle({**good, "format": 2})
    with pytest.raises(KitError):
        parse_bundle({**good, "source": {"made": "yesterday"}})


def build_script():
    spec = importlib.util.spec_from_file_location(
        "build_kit_catalog", ROOT / "scripts" / "build_kit_catalog.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_build_script_keeps_only_colour_names() -> None:
    build = build_script()
    report = {
        "summary": {"catalog_sha256": "a" * 64, "kinds": {"home": 4},
                    "generated": "2026-12-01T09:30:00+00:00", "probe_version": 2},
        "results": [
            {**estimate(602, "red", "white"), "guid": "d" * 32, "texture_name": "arsenal home",
             "bundle": "kits2d-eng.bundle"},
            estimate(679, "sky"),
            estimate(7, "gold"),  # not in the vocabulary: left out, as the worker would
            {"key": "kit2d_1708_home", "club_id": 1708, "kind": "home",
             "status": "not_in_catalog", "primary": None, "secondary": None},
            estimate(688, "black", "white", kind="away"),
        ],
    }  # fmt: skip
    bundle = build.reduce(report)
    assert bundle["clubs"] == {602: ("red", "white"), 679: ("sky",)}
    assert bundle["source"] == {
        "catalog_sha256": "a" * 64,
        "probe_version": 2,
        "made": "2026-12-01T09:30:00Z",
    }
    text = build.dumps(bundle)
    assert "arsenal" not in text and "d" * 32 not in text and "kits2d" not in text
    assert '    "602": ["red", "white"],\n' in text
    parsed = parse_bundle(json.loads(text))
    assert dict(parsed.clubs) == parse_catalog(report)
    # A probe run for a few clubs is not the whole game: refused.
    with pytest.raises(KitError, match="--all-home"):
        build.reduce({**report, "summary": {**report["summary"], "kinds": {"home": 832}}})
    with pytest.raises(KitError):
        build.reduce({**report, "summary": {"kinds": {"home": 4}}})  # no catalog hash


def test_the_build_script_rebuilds_the_shipped_bundle_from_its_own_output(tmp_path: Path) -> None:
    """The shipped bundle is in the build script's layout (one club per line, sorted)."""
    build = build_script()
    shipped = resources.files("kitshot").joinpath("data", BUNDLE_NAME).read_text(encoding="utf-8")
    data = json.loads(shipped)
    clubs = {int(k): tuple(v) for k, v in data["clubs"].items()}
    assert list(clubs) == sorted(clubs)
    assert build.dumps({**data, "clubs": clubs}) == shipped


def test_mixed_is_allowed_in_the_table_too() -> None:
    assert PATTERNS["mixed"]
    kits = parse_kits(
        table(**{"992": {"home": {"shirt": ["red", "white"], "pattern": "mixed",
                                  "shorts": "white"},
                         "goalkeeper": {"shirt": ["green"]}}})
    )  # fmt: skip
    assert kits.clubs[992].home.words() == "red and white shirt, short sleeves, white shorts"


def test_shirt_and_jacket_words() -> None:
    kit = Kit(shirt=("red", "white"), pattern="sleeves", shorts="white", trim="black")
    assert kit.shirt_words() == "red shirt, white sleeves, black trim"
    assert kit.jacket_words() == "red track jacket, white sleeves, black trim"
    assert kit.shirt_tag_groups("jacket") == (
        frozenset({"red jacket"}),
        frozenset({"white jacket"}),
    )
    assert kit.colours() == ("red", "white", "black")
