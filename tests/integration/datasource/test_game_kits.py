"""FM27's kits from a made-up install folder: which database is read, the cache in the data
folder, and their place among the kit sources (the table first, the estimates after)."""

from __future__ import annotations

import errno
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from support import game_db
from support.game_db import CLUBS, Club, Entry
from support.paths import ROOT

from kitshot.core.kit_values import Kit
from kitshot.datasource import game_kits
from kitshot.datasource.game_kits import (
    CACHE_NAME,
    READER_VERSION,
    find_database,
    load_game_club_kit,
    load_game_kits,
)
from kitshot.datasource.kits import load_club_kit, load_kits

UNKNOWN_CLUB = 987654321
"""An ID in no kit source: not in the table, the bundle or the made-up database."""


def refuse(path: Path) -> bytes:
    raise AssertionError(f"read {path} again instead of using the cache")


def test_the_newest_database_of_this_game_is_found(tmp_path: Path) -> None:
    game_db.install(tmp_path, CLUBS, folder="2620")  # an older game's database
    assert find_database(tmp_path) is None
    game_db.install(tmp_path, CLUBS, folder="2700")
    newer = game_db.install(tmp_path, CLUBS, folder="2710")
    db = find_database(tmp_path)
    assert db is not None and db.path == newer and db.version == "27.1.0"
    assert find_database(tmp_path / "nowhere") is None
    assert find_database(None) is None


@pytest.mark.parametrize(
    "remove_database", [False, True], ids=["no-candidates", "removed-database"]
)
def test_discovery_rechecks_a_miss_with_unchanged_root_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remove_database: bool,
) -> None:
    existing = game_db.install(tmp_path, CLUBS, folder="2700" if remove_database else "2620")
    root = tmp_path / game_kits.DB_DIR
    stat = Path.stat
    stamp = root.stat()
    monkeypatch.setattr(
        Path, "stat", lambda path, **kw: stamp if path == root else stat(path, **kw)
    )

    if remove_database:
        assert find_database(tmp_path).path == existing
        existing.unlink()
    assert find_database(tmp_path) is None

    latest = game_db.install(tmp_path, CLUBS, folder="2710")
    recovered = find_database(tmp_path)
    assert recovered is not None and recovered.path == latest and recovered.version == "27.1.0"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", lambda path: pytest.fail(f"rescanned {path}"))
        patch.setattr(Path, "read_text", lambda path, **kw: pytest.fail(f"reread {path}"))
        assert find_database(tmp_path) == recovered


def test_the_folder_name_stands_in_for_an_unreadable_version(tmp_path: Path) -> None:
    path = game_db.install(tmp_path, CLUBS)
    path.with_name("2700_fm.xml").unlink()
    db = find_database(tmp_path)
    assert db is not None and db.version == "2700"


def test_warm_discovery_avoids_scans_and_xml_reads_and_follows_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = game_db.install(tmp_path, CLUBS)
    original = find_database(tmp_path)
    assert original is not None
    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", lambda path: pytest.fail(f"rescanned {path}"))
        patch.setattr(Path, "read_text", lambda path, **kw: pytest.fail(f"reread {path}"))
        assert find_database(tmp_path) == original
        db_file.write_bytes(b"replacement")
        changed = find_database(tmp_path)
        assert changed is not None and changed.size == len(b"replacement")
    xml = db_file.with_name("2700_fm.xml")
    changed_xml = xml.read_text(encoding="utf-8").replace("27.0.0", "27.0.1")
    mtime = xml.stat().st_mtime_ns
    xml.write_text(changed_xml, encoding="utf-8")
    os.utime(xml, ns=(mtime, mtime + 1_000_000))
    changed = find_database(tmp_path)
    assert changed is not None and changed.version == "27.0.1"
    newer = game_db.install(tmp_path, CLUBS, folder="2710")
    changed = find_database(tmp_path)
    assert changed is not None and changed.path == newer
    newer.unlink()
    assert find_database(tmp_path).path == db_file
    newer.write_bytes(b"new database")
    assert find_database(tmp_path).path == newer


def test_kits_are_read_once_and_kept_in_the_data_folder(tmp_path: Path) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    path = game_db.install(install, CLUBS)
    first = load_game_kits(install, data)
    assert first is not None and set(first.shirts) == {1708, 1736}
    cache = json.loads((data / CACHE_NAME).read_text(encoding="utf-8"))
    assert cache["reader"] == READER_VERSION and cache["database"]["size"] == path.stat().st_size
    assert cache["clubs"]["1708"][0] == [24, "BD1952", "19316B", "0042BD"]
    again = load_game_kits(install, data, read=refuse)
    assert again is not None and again.shirts == first.shirts and again.sha256 == first.sha256


def test_a_changed_database_is_read_again(tmp_path: Path) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    path = game_db.install(install, CLUBS)
    load_game_kits(install, data)
    game_db.install(install, [Club(42, kits=(Entry(("FFFFFF", "00843A", "FFFFFF")),))])
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    changed = load_game_kits(install, data)
    assert changed is not None and set(changed.shirts) == {42}


def test_a_cache_from_another_reader_version_is_not_used(tmp_path: Path) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    load_game_kits(install, data)
    cache = data / CACHE_NAME
    old = json.loads(cache.read_text(encoding="utf-8"))
    old["reader"] = READER_VERSION - 1
    cache.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(AssertionError, match="read"):
        load_game_kits(install, data, read=refuse)
    cache.write_text("{broken", encoding="utf-8")
    assert load_game_kits(install, data) is not None


def test_targeted_cold_game_reads_share_one_index_and_retry_failures(tmp_path, monkeypatch):
    install = tmp_path / "fm"
    entry = Entry(("FFFFFF", "FFFFFF", "FFFFFF"))
    game_db.install(install, [*CLUBS, *(Club(i, kits=(entry,)) for i in range(10000, 12000))])
    database = find_database(install)
    lookup = lambda ids: game_kits.selected_game_shirts(frozenset(ids), database, tmp_path)
    decode = Mock(wraps=game_kits._row_shirts)
    monkeypatch.setattr(game_kits, "_row_shirts", decode)
    read = game_kits.read_tables
    with monkeypatch.context() as error:
        error.setattr(game_kits, "read_tables", Mock(side_effect=OSError("transient")))
        assert lookup([1708]) == {}
    read = Mock(wraps=read)
    monkeypatch.setattr(game_kits, "read_tables", read)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lookup, [[1708, UNKNOWN_CLUB]] * 4))
    assert all(list(result) == [1708] for result in results)
    assert lookup([1736]).keys() == {1736}
    assert read.call_count == 1 and decode.call_count == 2
    assert not (tmp_path / CACHE_NAME).exists()

    # The worker's later JSON becomes authoritative, including a confirmed missing club.
    full = load_game_kits(install, tmp_path)
    assert full is not None
    cache = tmp_path / CACHE_NAME
    payload = json.loads(cache.read_text())
    payload["clubs"].pop("1708")
    cache.write_text(json.dumps(payload))
    assert lookup([1708, 1736]) == {1736: full.shirts[1736]}
    cache.unlink()
    assert lookup([1708]) == {1708: full.shirts[1708]}


def test_targeted_game_read_rejects_damage_after_requested_club(tmp_path):
    tables = game_db.tables(CLUBS)
    tables.extra = tables.extra[:-1]
    game_db.install(tmp_path, game_db.database(tables))
    assert (
        game_kits.selected_game_shirts(frozenset({1708}), find_database(tmp_path), tmp_path) == {}
    )


def test_single_club_rebuild_writes_the_worker_cache_and_converts_only_one_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    convert = Mock(wraps=game_kits.game_kits)
    monkeypatch.setattr(game_kits, "game_kits", convert)
    monkeypatch.setattr(game_kits.GameKits, "kits", lambda self: pytest.fail("converted all clubs"))
    kits, source = load_club_kit(1708, data_dir=data, install_dir=install)
    assert kits.home.shirt == ("navy", "red", "blue") and source == "game"
    assert convert.call_count == 1
    worker = load_game_kits(install, data, read=refuse)
    assert worker is not None and set(worker.shirts) == {1708, 1736}
    with monkeypatch.context() as patch:
        patch.setattr(game_kits, "read_cache_club", lambda *args, **kw: pytest.fail("reread JSON"))
        assert load_game_club_kit(1708, install, data, read=refuse) == kits
    assert convert.call_count == 1
    assert load_game_club_kit(UNKNOWN_CLUB, install, data, read=refuse) is None
    assert convert.call_count == 1
    assert load_game_club_kit(1708, install, data, read=refuse) == kits
    assert convert.call_count == 1
    (data / CACHE_NAME).unlink()
    assert load_club_kit(1708, data_dir=data, install_dir=install) == (kits, "game")
    assert load_game_kits(install, data, read=refuse) == worker


def test_recent_clubs_share_a_bounded_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    load_game_kits(install, data)
    reader = Mock(wraps=game_kits.read_cache_club)
    monkeypatch.setattr(game_kits, "read_cache_club", reader)

    def lookup(club: int):
        return load_game_club_kit(club, install, data, read=refuse)

    first, second = lookup(1708), lookup(1736)
    assert first is not None and second is not None
    for absent_id in range(6):
        assert lookup(absent_id) is None
    assert reader.call_count == 8
    assert lookup(1708) == first
    assert lookup(5) is None
    assert reader.call_count == 8
    assert lookup(UNKNOWN_CLUB) is None
    assert lookup(1708) == first
    assert reader.call_count == 9
    assert lookup(1736) == second
    assert reader.call_count == 10


def test_club_lookup_reuses_kit_after_disk_cache_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    monkeypatch.setattr(game_kits, "write_cache", Mock(side_effect=OSError("disk full")))
    with caplog.at_level(logging.WARNING, logger="kitshot"):
        kit = load_game_club_kit(1708, install, data)
    assert "Could not keep FM27's kits" in caplog.text
    assert kit is not None and kit.home.shirt == ("navy", "red", "blue")
    assert not (data / CACHE_NAME).exists()
    assert load_game_club_kit(1708, install, data, read=refuse) == kit


def test_write_cache_closes_temp_descriptor_when_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    worker = load_game_kits(install, None)
    assert worker is not None
    descriptors: list[int] = []

    def fail_open(fd: int, *args, **kwargs):
        descriptors.append(fd)
        raise OSError("fdopen failed")

    monkeypatch.setattr(os, "fdopen", fail_open)
    with pytest.raises(OSError, match="fdopen failed"):
        game_kits.write_cache(data / CACHE_NAME, worker)
    assert len(descriptors) == 1 and not list(data.iterdir())
    with pytest.raises(OSError) as raised:
        os.fstat(descriptors[0])
    assert raised.value.errno == errno.EBADF


def test_concurrent_single_and_full_catalog_rebuilds_publish_complete_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    replace = os.replace
    ready = threading.Barrier(2)
    sources = []

    def together(source: str, destination: Path) -> None:
        sources.append(source)
        ready.wait(timeout=5)
        replace(source, destination)

    monkeypatch.setattr(os, "replace", together)
    with ThreadPoolExecutor(max_workers=2) as threads:
        worker_result = threads.submit(load_game_kits, install, data)
        club_result = threads.submit(load_game_club_kit, 1708, install, data)
        worker, club = worker_result.result(), club_result.result()
    assert worker is not None and club == worker.kits()[1708]
    assert len(set(sources)) == 2
    assert list(data.iterdir()) == [data / CACHE_NAME]
    assert load_game_kits(install, data, read=refuse) == worker


@pytest.mark.parametrize(
    "damage",
    [
        lambda cache: cache.pop("sha256"),
        lambda cache: cache.update(sha256="invalid digest"),
        lambda cache: cache.update(clubs=[]),
        lambda cache: cache.update(reader=READER_VERSION - 1),
        lambda cache: cache["database"].update(size=0),
        lambda cache: cache["clubs"].update({"1708": None}),
        lambda cache: cache["clubs"]["1708"][0].__setitem__(1, "invalid colour"),
    ],
    ids=["missing-digest", "digest", "clubs", "reader", "database", "null-shirt", "colour"],
)
def test_invalid_single_club_cache_is_replaced_from_the_database(tmp_path: Path, damage) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    worker = load_game_kits(install, data)
    assert worker is not None
    path = data / CACHE_NAME
    good = json.loads(path.read_text(encoding="utf-8"))
    broken = json.loads(path.read_text(encoding="utf-8"))
    damage(broken)
    path.write_text(json.dumps(broken), encoding="utf-8")
    read_db = Mock(wraps=Path.read_bytes)
    result = load_game_club_kit(1708, install, data, read=read_db)
    assert result == worker.kits()[1708]
    read_db.assert_called_once_with(worker.database.path)
    assert json.loads(path.read_text(encoding="utf-8")) == good


def test_club_kit_rechecks_the_cache_and_database_on_change(tmp_path: Path) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, CLUBS)
    load_game_kits(install, data)
    before = load_game_club_kit(1708, install, data)
    cache = data / CACHE_NAME
    cache.write_text("{broken", encoding="utf-8")
    assert load_game_club_kit(1708, install, data) == before
    assert json.loads(cache.read_text(encoding="utf-8"))["clubs"]["1708"]
    game_db.install(install, [game_db.REAL_MADRID])
    assert load_game_club_kit(1708, install, data) is None
    game_db.install(install, CLUBS, folder="2710")
    assert load_game_club_kit(1708, install, data) == before


def test_an_unreadable_database_is_left_out_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    install, data = tmp_path / "fm", tmp_path / "data"
    game_db.install(install, game_db.database(CLUBS)[:-40])
    with caplog.at_level(logging.WARNING, logger="kitshot"):
        assert load_game_kits(install, data) is None
        caplog.clear()
        assert load_club_kit(679, install_dir=install, data_dir=data)[1] == "bundled"
    assert "could not be read" in caplog.text
    assert not (data / CACHE_NAME).exists()


# --- among the other kit sources ------------------------------------------------------------


def test_barcelona_and_real_madrid_get_fm27s_kits(tmp_path: Path) -> None:
    """Neither has a kit image in FM27, so before the database they drew the fallback kit."""
    install = tmp_path / "fm"
    game_db.install(install, CLUBS)
    kits = load_kits(data_dir=tmp_path / "data", install_dir=install)
    barca, source = kits.kit_for(1708, goalkeeper=False)
    assert source == "game"
    assert barca.shirt == ("navy", "red", "blue") and barca.pattern == "stripes"
    assert barca.shorts is None
    keeper, source = kits.kit_for(1708, goalkeeper=True)
    assert source == "game" and keeper.goalkeeper and keeper.shirt == ("orange",)
    real, _ = kits.kit_for(1736, goalkeeper=False)
    assert real.shirt == ("white",) and real.trim == "pink"
    real_keeper, _ = kits.kit_for(1736, goalkeeper=True)  # none in the database: a contrast
    assert real_keeper.shirt == ("green",)


def test_the_table_comes_before_fm27s_kits_and_the_bundle_after(tmp_path: Path) -> None:
    install = tmp_path / "fm"
    red = (Entry(("FFFFFF", "C50021", "FFFFFF")),)
    stripes = (Entry(("FFFFFF", "214284", "E6C521"), style=3),)
    # Newcastle is in the table; Manchester City and Colchester in the bundle as well.
    clubs = [Club(688, kits=red), Club(679, kits=red), Club(636, kits=stripes)]
    game_db.install(install, clubs)
    kits = load_kits(ROOT / "config" / "kits.toml", data_dir=tmp_path, install_dir=install)
    newcastle, source = kits.kit_for(688, goalkeeper=False)
    assert source == "table" and newcastle.pattern == "stripes"
    city, source = kits.kit_for(679, goalkeeper=False)
    assert source == "game" and city.shirt == ("red",) and city.trim == "white"
    colchester, source = kits.kit_for(636, goalkeeper=False)  # its draft left the table
    assert source == "game" and colchester == Kit(shirt=("blue", "white"), pattern="stripes")
    _, source = kits.kit_for(728, goalkeeper=False)  # Tottenham: the bundle alone
    assert source == "bundled"
    assert kits.kit_for(UNKNOWN_CLUB, goalkeeper=False) == (kits.fallback.home, "fallback")


def test_without_a_readable_database_the_other_sources_still_apply(tmp_path: Path) -> None:
    install = tmp_path / "fm"
    game_db.install(install, b"not a database")
    kits = load_kits(data_dir=tmp_path, install_dir=install)
    assert kits.game == {}
    _, source = kits.kit_for(679, goalkeeper=False)
    assert source == "bundled"
    _, source = kits.kit_for(1708, goalkeeper=False)
    assert source == "fallback"
    assert load_kits(data_dir=tmp_path).game == {}  # no install folder: not looked for
