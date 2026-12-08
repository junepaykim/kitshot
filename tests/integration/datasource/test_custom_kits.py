"""My Club kits (data/custom-kits.json): storage, validation and precedence (FEAT-019)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from support import game_db
from support.paths import ROOT

from kitshot.core import man_prompt
from kitshot.core.kit_values import (
    KIT_ERROR_CODES,
    ClubKits,
    Kit,
    KitError,
    KitTable,
    parse_custom_kit,
    parse_kit,
)
from kitshot.datasource import custom_kits
from kitshot.datasource import kits as kit_sources
from kitshot.datasource.custom_kits import (
    BAD_NAME,
    CUSTOM_KITS_NAME,
    custom_club_kit,
    load_custom_kits,
    read_custom_kits,
    remove_custom_kit,
    save_custom_kit,
)
from kitshot.datasource.kits import kit_inputs, load_club_kit, load_kits

NEWCASTLE = 688
"""In config/kits.toml and the bundle."""
CITY = 679
"""In the bundle only."""
GAME_CLUB = 4242
"""Installed in a fake FM27 database below."""

SASH = ClubKits(
    home=Kit(shirt=("purple", "yellow"), pattern="sash", trim="white", shorts="black"),
    goalkeeper=Kit(shirt=("orange", "black"), pattern="hoops", gloves="white", goalkeeper=True),
)


def test_save_read_reset_round_trip(tmp_path: Path) -> None:
    assert load_custom_kits(tmp_path) == {}
    assert save_custom_kit(tmp_path, NEWCASTLE, SASH) is True
    assert save_custom_kit(tmp_path, NEWCASTLE, SASH) is False  # the same kit again
    path = tmp_path / CUSTOM_KITS_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == 1
    assert data["clubs"][str(NEWCASTLE)]["home"] == {
        "shirt": ["purple", "yellow"],
        "pattern": "sash",
        "trim": "white",
        "shorts": "black",
    }
    assert read_custom_kits(path) == {NEWCASTLE: SASH}
    assert custom_club_kit(tmp_path, NEWCASTLE) == SASH
    assert custom_club_kit(tmp_path, CITY) is None
    save_custom_kit(tmp_path, CITY, SASH)
    assert remove_custom_kit(tmp_path, NEWCASTLE) is True
    assert remove_custom_kit(tmp_path, NEWCASTLE) is False
    assert load_custom_kits(tmp_path) == {CITY: SASH}
    assert remove_custom_kit(tmp_path, CITY) is True
    assert not path.exists()  # nothing left to keep


def test_custom_kits_come_before_every_other_source(tmp_path: Path) -> None:
    install = tmp_path / "fm"
    game_db.install(
        install, [game_db.Club(GAME_CLUB, kits=(game_db.Entry(("FFFFFF", "FF0000", "FFFFFF")),))]
    )
    clubs = (NEWCASTLE, CITY, GAME_CLUB, None)
    before = load_kits(ROOT / "config" / "kits.toml", data_dir=tmp_path, install_dir=install)
    assert [before.kit_for(c, False)[1] for c in clubs] == ["table", "bundled", "game", "fallback"]
    for club in (NEWCASTLE, CITY, GAME_CLUB):
        save_custom_kit(tmp_path, club, SASH)

    table = load_kits(ROOT / "config" / "kits.toml", data_dir=tmp_path, install_dir=install)
    for club in (NEWCASTLE, CITY, GAME_CLUB):
        assert table.kit_for(club, False) == (SASH.home, "custom")
        assert table.kit_for(club, True) == (SASH.goalkeeper, "custom")
        assert load_club_kit(club, data_dir=tmp_path, install_dir=install) == (SASH, "custom")
    assert table.kit_for(None, False)[1] == "fallback"
    assert load_club_kit(None, data_dir=tmp_path, install_dir=install)[1] == "fallback"
    assert kit_sources.club_kit_ranks({CITY}, data_dir=tmp_path, install_dir=install) == {CITY: 2}

    remove_custom_kit(tmp_path, CITY)
    assert load_club_kit(CITY, data_dir=tmp_path, install_dir=install)[1] == "bundled"
    reloaded = load_kits(data_dir=tmp_path, install_dir=install)
    assert reloaded.kit_for(CITY, False)[1] == "bundled"
    assert reloaded.kit_for(NEWCASTLE, False)[1] == "custom"


def test_saving_and_resetting_changes_the_worker_inputs(tmp_path: Path) -> None:
    first = kit_inputs(tmp_path, None)
    save_custom_kit(tmp_path, NEWCASTLE, SASH)
    saved = kit_inputs(tmp_path, None)
    assert saved != first
    changed = ClubKits(home=SASH.home, goalkeeper=Kit(shirt=("green",), goalkeeper=True))
    save_custom_kit(tmp_path, NEWCASTLE, changed)
    edited = kit_inputs(tmp_path, None)
    assert edited != saved
    assert load_custom_kits(tmp_path) == {NEWCASTLE: changed}  # not the cached first save
    remove_custom_kit(tmp_path, NEWCASTLE)
    assert kit_inputs(tmp_path, None) == first


@pytest.mark.parametrize(
    ("home", "code"),
    [
        ({"shirt": ["red", "rainbow"], "pattern": "stripes"}, "colour"),
        ({"shirt": ["red"], "pattern": "zigzag"}, "pattern"),
        ({"shirt": ["red"], "pattern": "stripes"}, "count"),
        ({"shirt": ["red", "white", "blue"], "pattern": "hoops"}, "count"),
        ({"shirt": ["red", "white"], "pattern": "plain"}, "count"),
        ({"shirt": ["red", "red"], "pattern": "hoops"}, "duplicate"),
        ({"shirt": [], "pattern": "plain"}, "shirt"),
        ({"shirt": ["red"], "logo": "crest"}, "keys"),
        ({"shirt": ["red"], "shorts": "tartan"}, "colour"),
    ],
)
def test_bad_custom_kits_are_refused_without_touching_the_file(
    tmp_path: Path, home: dict, code: str
) -> None:
    save_custom_kit(tmp_path, NEWCASTLE, SASH)
    before = (tmp_path / CUSTOM_KITS_NAME).read_bytes()
    with pytest.raises(KitError) as refused:
        parse_custom_kit({"home": home, "goalkeeper": {"shirt": ["green"]}})
    assert refused.value.code == code and code in KIT_ERROR_CODES
    assert (tmp_path / CUSTOM_KITS_NAME).read_bytes() == before
    assert load_custom_kits(tmp_path) == {NEWCASTLE: SASH}


def test_custom_home_kits_may_leave_the_shorts_unknown() -> None:
    kits = parse_custom_kit({"home": {"shirt": ["red"]}, "goalkeeper": {"shirt": ["green"]}})
    assert kits.home.shorts is None
    with pytest.raises(KitError) as refused:  # config/kits.toml still needs them
        parse_kit("table", {"shirt": ["red"]}, goalkeeper=False)
    assert refused.value.code == "shorts"


def test_an_unreadable_file_is_left_out_and_kept_aside_on_save(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / CUSTOM_KITS_NAME
    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="kitshot"):
        assert load_custom_kits(tmp_path) == {}
        assert load_kits(data_dir=tmp_path).custom == {}
    assert "My Club kits are not used" in caplog.text
    save_custom_kit(tmp_path, NEWCASTLE, SASH)
    assert (tmp_path / BAD_NAME).read_text(encoding="utf-8") == "{not json"
    assert load_custom_kits(tmp_path) == {NEWCASTLE: SASH}


def test_a_failed_write_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_custom_kit(tmp_path, NEWCASTLE, SASH)
    before = (tmp_path / CUSTOM_KITS_NAME).read_bytes()

    def broken(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(custom_kits.os, "replace", broken)
    with pytest.raises(OSError):
        save_custom_kit(tmp_path, CITY, SASH)
    assert (tmp_path / CUSTOM_KITS_NAME).read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_signatures_tell_designs_apart() -> None:
    home, keeper = SASH.signatures()
    assert home != keeper and home.startswith("home|") and keeper.startswith("gk|")
    for other in (
        Kit(shirt=("purple", "yellow"), pattern="band", trim="white", shorts="black"),
        Kit(shirt=("purple", "yellow"), pattern="sash", shorts="black"),
        Kit(shirt=("purple", "yellow"), pattern="sash", trim="white"),
        Kit(shirt=("yellow", "purple"), pattern="sash", trim="white", shorts="black"),
    ):
        assert other.signature() != home
    table = KitTable(clubs={}, fallback=SASH, custom={NEWCASTLE: SASH})
    assert table.signature_for(NEWCASTLE, True) == keeper


def test_both_prompt_dialects_describe_the_custom_kit() -> None:
    table = KitTable(clubs={}, fallback=ClubKits(Kit(("white",)), Kit(("green",), goalkeeper=True)))
    table = KitTable(clubs={}, fallback=table.fallback, custom={NEWCASTLE: SASH})
    home, source = table.kit_for(NEWCASTLE, False)
    keeper, _ = table.kit_for(NEWCASTLE, True)
    assert source == "custom"
    assert home.shirt_words() == "purple shirt, yellow diagonal sash, white collar"
    assert home.words(crop="waist").endswith("black shorts")
    assert "orange and black horizontal-striped shirt" in keeper.words(crop="upper")
    assert "white gloves" in keeper.words(crop="upper")
    photo = man_prompt.shirt_sentence(home)
    assert "purple" in photo and "yellow" in photo and "sash" in photo and "white collar" in photo
    photo_keeper = man_prompt.shirt_sentence(keeper)
    assert "goalkeeper jersey" in photo_keeper and "orange" in photo_keeper
