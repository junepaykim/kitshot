"""The real adapter's bounded person decoder, sync and search on made-up save bytes."""

from __future__ import annotations

import re
import struct
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import fmsave
import pytest
from fmsave._layouts import PlayerRecordLayout, find_layout
from fmsave.models.players import Ability, Personality, Player
from fmsave.readers.names import NamePools, PoolIndex
from fmsave.readers.player_scan import closing_person_header
from support.fmsave import coded
from support.web import client_for

from kitshot.datasource import editor_players, fmsave_source
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync

BUILD = "27.2.1+2536568"
TODAY = date(2026, 7, 13)
LAYOUT = find_layout(PlayerRecordLayout, "game_db", 4000, BUILD).layout
PLAYERS = (200_003_281, 2_006_810_555, 2_007_952_891, 200_003_292)
OPENINGS = (200_003_280, 2_006_400_201, 2_007_430_002, 2_008_002_301)
RANDOMS = (34_030, 521_341_183, 1_639_432_102, 45_031)
NAMES = ("Native One", "Ada Editor", "Leo Editor", "Native Two")
BIRTHDAYS = (date(2001, 2, 3), date(2009, 3, 12), date(2007, 5, 6), date(2002, 5, 6))
PERSONALITY = Personality(*range(5, 13))


def raw_player(index: int, *, fixed: bool = False) -> Player:
    known = index in (0, 3) or fixed
    full_name = NAMES[index]
    first, last = full_name.split()
    birthday = BIRTHDAYS[index]
    values = {field.name: None for field in fields(Player)}
    values.update(
        uid=OPENINGS[index],
        unique_id=PLAYERS[index] if known else None,
        name=full_name if known else None,
        first_name=first if known else None,
        last_name=last if known else None,
        full_name=full_name if known else None,
        age=TODAY.year - birthday.year if known else None,
        birth_date=birthday if known else None,
        nation_id=7 if known else None,
        personality=PERSONALITY if known else None,
        ability=Ability(62 + index, 140 + index, None),
        club_uid=11 if index == 2 else 10,
        team_slot=0,
        height_cm=175 + index,
        natural_positions=("STC",),
        home_grown_club_uids=(),
        on_loan=False,
    )
    return Player(**values)


class Context:
    def __init__(self) -> None:
        self.db = bytearray(5500)
        self.borrows = 0
        self.records = NS(
            layout=LAYOUT,
            record_offsets=[256, 1100, 2200, 4000],
            pindexes=[11, 302, 406, 500],
            uids=list(OPENINGS),
            ambiguous_positions=frozenset(),
            position_by_uid={uid: index for index, uid in enumerate(OPENINGS)},
            position_by_pindex={ordinal: i for i, ordinal in enumerate([11, 302, 406, 500])},
        )

        # The person decoder resolves real indexed UTF-8 names from the bytes.
        cursor = 0

        def pool(pool_name: str, names: list[str]) -> PoolIndex:
            nonlocal cursor
            offsets = array("Q")
            for name in names:
                data = name.encode("utf-8")
                offsets.append(cursor)
                struct.pack_into("<I", self.db, cursor, len(data))
                cursor += 4
                self.db[cursor : cursor + len(data)] = data
                cursor += len(data)
            return PoolIndex(offsets, len(offsets), "Synthetic.fm", pool_name)

        self.pools = NamePools(
            pool("first names", ["Native", "Ada", "Leo", "Native"]),
            pool("surnames", ["One", "Editor", "Editor", "Two"]),
            pool("common names", []),
            cursor,
        )
        self.closing = [660, 1720, 2875, 4400]
        for index, start in enumerate(self.records.record_offsets):
            ordinal = self.records.pindexes[index]
            self.header(start - 19, ordinal, OPENINGS[index], 322_012, 2)
            self.person(index, start + 233)
            at = self.closing[index]
            length = 38 if index % 2 else 112
            kind = 7 if length == 38 else 8
            self.header(
                at,
                ordinal + 1,
                PLAYERS[index],
                RANDOMS[index] if index in (1, 2) else PLAYERS[index],
                kind,
            )
            self.header(at + length, ordinal + 2, 2_010_004_001, 2_010_004_001, kind)
            self.header(at + 2 * length, ordinal + 3, 2_010_004_021, 2_010_004_021, kind)

    def header(self, at: int, ordinal: int, uid: int, random_id: int, kind: int) -> None:
        struct.pack_into("<IIIB", self.db, at, ordinal, uid, random_id, kind)

    def person(self, index: int, at: int) -> None:
        # Names, trait bytes, birth date, nation, and personality fields per FM27's
        # person-block schema. All other data uses empty/default values.
        struct.pack_into("<QIBIBIBI", self.db, at - 8, 0, index, 0, index, 0, 0xFFFFFFFF, 0, 0)
        birthday = BIRTHDAYS[index]
        birth = at + 19
        struct.pack_into("<HH", self.db, birth, birthday.timetuple().tm_yday, birthday.year)
        struct.pack_into("<H", self.db, birth + 14, 7)
        self.db[birth + 22 : birth + 30] = bytes(range(5, 13))

    @contextmanager
    def section(self, name: str) -> Iterator[bytes]:
        assert name == "game_db"
        self.borrows += 1
        try:
            yield bytes(self.db)
        finally:
            self.borrows -= 1

    def player_records(self) -> Any:
        assert self.borrows
        return self.records

    def name_pools(self) -> NamePools:
        return self.pools

    def club_index(self) -> NS:
        return NS()


class Save:
    def __init__(self, context: Context, rows: tuple[Player, ...]) -> None:
        self._context = context
        self.rows = rows
        self.closed = False
        self.info = NS(
            game="FM27",
            build=BUILD,
            section_schemas={"game_db": 4000},
            known_build=False,
            game_date=TODAY,
            save_name="Synthetic",
            file_name="Synthetic.fm",
        )

    def players(self) -> tuple[Player, ...]:
        assert self._context.borrows
        return self.rows

    def clubs(self) -> list[NS]:
        return [
            NS(uid=10, unique_id=1000, name="Home", gender=coded("MEN"), nation_id=7),
            NS(uid=11, unique_id=1001, name="Away", gender=coded("MEN"), nation_id=7),
        ]

    def nations(self) -> list[NS]:
        return [NS(nation_id=7, database_id=1651)]

    def managed_clubs(self) -> list[NS]:
        return [NS(club_uid=10, manager_staff_uid=None)]

    def competitions(self) -> list:
        return []

    def fixtures(self) -> list:
        assert not self._context.borrows
        return []

    def league_tables(self) -> list:
        return []

    def staff(self) -> list:
        return []

    def close(self) -> None:
        assert not self._context.borrows
        self.closed = True


@pytest.fixture
def context() -> Context:
    return Context()


@pytest.fixture
def load(monkeypatch, context: Context):
    # Keep the real two-pass adapter, real person decoder, identity/appearance
    # conversion and all sync/search logic. The unrelated optional byte readers
    # need a full game DB, so supply empty results for them.
    monkeypatch.setattr(fmsave_source, "read_league_rules", lambda save: None)
    monkeypatch.setattr(fmsave_source.staff_squads, "read_team_types", lambda *args: {})
    monkeypatch.setattr(fmsave_source, "read_people", lambda *args: ((), {}, {}, (), None, None))
    monkeypatch.setattr(fmsave, "__version__", "0.25.0")

    def read(rows: tuple[Player, ...]):
        saves: list[Save] = []

        def opening(path: Path) -> Save:
            assert not context.borrows
            saves.append(Save(context, rows))
            return saves[-1]

        monkeypatch.setattr(fmsave, "open", opening)
        snapshot = fmsave_source.FmsaveDataSource().load(Path("Synthetic.fm"))
        assert len(saves) == 2 and all(s.closed for s in saves)
        return snapshot

    return read


def test_editor_players_through_sync_and_everyone_search(context, load, config_file):
    raw = tuple(raw_player(i) for i in range(len(PLAYERS)))
    # Existing duplicate handling (the first record with a native ID wins).
    rows = (*raw, replace(raw[0], name="Wrong duplicate"))
    for i in (1, 2):
        offset = context.records.record_offsets[i]
        assert (
            closing_person_header(
                bytes(context.db),
                context.records.pindexes[i],
                offset + LAYOUT.decode_extent,
                context.records.record_offsets[i + 1],
                OPENINGS[i],
                OPENINGS[i + 1],
                allocated_uid_minimum=LAYOUT.allocated_uid_minimum,
            )
            is None
        )
    snapshot = load(rows)
    assert snapshot.meta.skipped_players == 1
    assert len(snapshot.players) == 4
    for i, player in enumerate(snapshot.players):
        assert (player.unique_id, player.name, player.birth_date) == (
            PLAYERS[i],
            NAMES[i],
            BIRTHDAYS[i],
        )
        assert (player.ca, player.pa, player.club_id) == (
            62 + i,
            140 + i,
            1001 if i == 2 else 1000,
        )
        assert player.personality is not None and player.personality.adaptability == 5
    assert rows[1].unique_id is None and rows[1].name is None

    settings = load_settings(defaults_path=config_file)
    with db.connect(settings.paths.db_path) as conn:
        run_sync(conn, snapshot, settings, save_file="Synthetic.fm")

        def search(query: str) -> list[int]:
            with client_for(config_file, settings.paths.db_path) as client:
                response = client.get("/players", params={"q": query, "shown": "everyone"})
                assert response.status_code == 200
                return [
                    int(uid)
                    for uid in re.findall(
                        r'<td class="col-name"><a href="/players/(\d+)">', response.text
                    )
                ]

        for i in (1, 2):
            assert search(NAMES[i]) == search(str(PLAYERS[i])) == [PLAYERS[i]]
            assert search(str(OPENINGS[i])) == search(str(RANDOMS[i])) == []
        assert search("Native One") == [PLAYERS[0]]
        assert search("Wrong duplicate") == []
        conn.execute(
            "INSERT INTO images (career_id, unique_id, version, reason, group_name, club_id,"
            " age_band, model, prompt, negative_prompt, seed, is_current, created_at)"
            " VALUES (1, ?, 1, 'initial', 'a', 1000, '20s', 'model', 'prompt', 'negative', 1, 1, 'now')",
            (PLAYERS[1],),
        )
        before = conn.execute("SELECT * FROM images").fetchall()
        run_sync(conn, load(rows), settings, save_file="Synthetic.fm")
        assert conn.execute("SELECT * FROM images").fetchall() == before
        assert conn.execute("SELECT COUNT(*) FROM players WHERE present=1").fetchone()[0] == 4
        assert search(NAMES[1]) == [PLAYERS[1]]


@pytest.mark.parametrize(
    "failure", ["native_conflict", "recovery_conflict", "ambiguous_person", "truncated_person"]
)
def test_failed_recovery_preserves_native_neighbors_and_skip_counts(context, load, failure):
    raw = tuple(raw_player(i) for i in range(len(PLAYERS)))
    if failure in ("native_conflict", "recovery_conflict"):
        if failure == "native_conflict":
            # A native player already claims the otherwise recoverable Unique ID.
            raw = (replace(raw[0], unique_id=PLAYERS[1]), *raw[1:])
        else:
            context.header(context.closing[1], 303, PLAYERS[2], RANDOMS[1], 7)
    elif failure == "ambiguous_person":
        context.person(1, context.records.record_offsets[1] + 340)
    else:
        # Claim relations extending through the closing header.
        birth = context.records.record_offsets[1] + 233 + 19
        context.db[birth + 38 : birth + 40] = b"\x01\xff"
    snapshot = load(raw)
    recovered = {p.unique_id: p.name for p in snapshot.players}
    assert recovered[raw[0].unique_id] == NAMES[0]
    assert recovered[PLAYERS[3]] == NAMES[3]
    assert NAMES[1] not in recovered.values()
    assert (NAMES[2] in recovered.values()) is (failure != "recovery_conflict")
    assert snapshot.meta.skipped_players == (2 if failure == "recovery_conflict" else 1)


def test_fixed_reader_bypasses_fallback_and_matches_native_only(context, load, monkeypatch):
    broken = tuple(raw_player(i) for i in range(len(PLAYERS)))
    fixed = tuple(raw_player(i, fixed=True) for i in range(len(PLAYERS)))
    recovered = load(broken)
    assert recovered == load(fixed)
    native_only = editor_players.recover_players
    assert (
        native_only(Save(context, fixed), fixed, "0.25.0", fmsave_source._editor_person_decoder)
        is fixed
    )
    for version in ("0.23.0", "0.26.0"):
        assert (
            native_only(
                Save(context, broken), broken, version, fmsave_source._editor_person_decoder
            )
            is broken
        )
    unverified = Save(context, broken)
    unverified.info.build = "27.2.2+1234567"
    assert native_only(unverified, broken, "0.25.0", fmsave_source._editor_person_decoder) is broken
    unverified.info.build = BUILD
    unverified.info.section_schemas = {"game_db": 3999}
    assert native_only(unverified, broken, "0.25.0", fmsave_source._editor_person_decoder) is broken
    monkeypatch.setattr(editor_players, "recover_players", lambda save, players, *_: players)
    assert load(fixed) == recovered
    ordinary = (fixed[0], fixed[3])
    baseline = load(ordinary)
    monkeypatch.setattr(editor_players, "recover_players", native_only)
    assert load(ordinary) == baseline


def test_duplicate_missing_raw_uid_cannot_create_recovery(load):
    raw = tuple(raw_player(i) for i in range(len(PLAYERS)))
    snapshot = load((*raw, raw[1]))
    assert {p.unique_id for p in snapshot.players} == {PLAYERS[0], PLAYERS[2], PLAYERS[3]}
    assert snapshot.meta.skipped_players == 2
