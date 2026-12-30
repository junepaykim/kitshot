"""The fmsave adapter's conversions, with stand-in records shaped like fmsave's.

The real-save check lives in tests/opt_in/test_real_save.py.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from support.fmsave import UID_MAP, coded, fm_staff

from kitshot.core.records import Appointment, Gender, OutletRecord, Personality
from kitshot.datasource.fmsave_source import (
    FmsaveDataSource,
    club_gender,
    competition_key,
    convert_clubs,
    convert_fixtures,
    convert_league_tables,
    convert_player,
    convert_players,
    convert_staff,
    is_unknown_build_warning,
    staff_job,
)


def fm_club(uid: int, unique_id: int | None, gender: str | None = "MEN", nation: int = 1) -> NS:
    return NS(
        uid=uid,
        unique_id=unique_id,
        name=f"Club {uid}",
        gender=coded(gender) if gender else None,
        nation_id=nation,
    )


def fm_player(unique_id: int | None, **kw: object) -> NS:
    base: dict[str, object] = {
        "uid": 1,
        "unique_id": unique_id,
        "name": "Ana Lima",
        "full_name": "Ana Lima",
        "legal_name": None,
        "birth_date": date(2008, 5, 20),
        "age": 17,
        "height_cm": 172,
        "ability": NS(current=95, potential=160, potential_range_code=None),
        "club_uid": 10,
        "on_loan": False,
        "loan_parent_club_uid": None,
        "loan_start": None,
        "home_grown_club_uids": (10, None, 99),
        "club_join_date": date(2025, 7, 1),
        "natural_positions": ("MC", "DM"),
        "attributes": NS(strength=11),
    }
    base.update(kw)
    return NS(**base)


def test_competition_key_prefers_the_database_id() -> None:
    assert competition_key(1301385, 7) == 1301385
    assert competition_key(None, 7) == -8
    assert competition_key(None, 0) == -1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (coded("MEN"), Gender.MEN),
        (coded("WOMEN"), Gender.WOMEN),
        (coded("UNKNOWN"), Gender.UNKNOWN),
        (None, Gender.UNKNOWN),
    ],
)
def test_club_gender(value: NS | None, expected: Gender) -> None:
    assert club_gender(value) is expected


def test_clubs_are_keyed_on_their_stable_unique_id() -> None:
    records, uid_map = convert_clubs([fm_club(10, 1010), fm_club(11, None, "WOMEN")])
    assert uid_map == {10: 1010, 11: 11}  # falls back to the uid without a unique ID
    assert records[1010].gender is Gender.MEN
    assert records[11].gender is Gender.WOMEN
    assert records[1010].nation_id == 1


@pytest.mark.parametrize(
    ("opening_uid", "unique_id", "recovered"),
    [
        (2_000_000_000, 1_999_999_999, True),
        (2_002_000_123, 42, True),
        (2_002_000_123, 2_000_000_000, False),
        (1_999_999_998, 1_999_999_999, False),
    ],
)
def test_recovered_database_id_uses_both_headers(
    opening_uid: int, unique_id: int, recovered: bool
) -> None:
    player = convert_player(fm_player(unique_id, uid=opening_uid), UID_MAP, None)
    (staff,) = convert_staff([fm_staff(unique_id, uid=opening_uid)], UID_MAP, 10, None)
    for person in (player, staff):
        assert person.unique_id == unique_id
        assert person.recovered_database_id is recovered


def test_player_conversion() -> None:
    p = convert_player(fm_player(2_002_070_000), UID_MAP, date(2026, 3, 1))
    assert p.unique_id == 2_002_070_000
    assert (p.ca, p.pa, p.height_cm, p.strength) == (95, 160, 172, 11)
    assert p.club_id == 1010
    assert p.loan_parent_club_id is None
    assert p.home_grown_club_ids == (1010,)  # None and unknown clubs dropped
    assert not p.is_goalkeeper


def test_personality_is_read_when_the_save_has_one() -> None:
    values = {
        "adaptability": 14,
        "ambition": 15,
        "loyalty": 9,
        "pressure": 7,
        "professionalism": 18,
        "sportsmanship": 12,
        "temperament": 3,
        "controversy": 11,
    }
    p = convert_player(fm_player(1, personality=NS(**values)), UID_MAP, None)
    assert p.personality == Personality(**values)
    assert convert_player(fm_player(1, personality=None), UID_MAP, None).personality is None
    assert convert_player(fm_player(1), UID_MAP, None).personality is None  # no field at all


def test_arrival_is_the_loan_start_while_on_loan() -> None:
    loanee = fm_player(
        1,
        on_loan=True,
        club_uid=11,
        loan_parent_club_uid=10,
        loan_start=date(2026, 7, 13),
        club_join_date=date(2022, 8, 5),  # when they joined the parent club
    )
    assert convert_player(loanee, UID_MAP, None).club_join_date == date(2026, 7, 13)
    permanent = fm_player(1, loan_start=date(2026, 7, 13))  # not on loan: ignored
    assert convert_player(permanent, UID_MAP, None).club_join_date == date(2025, 7, 1)


def test_loan_parent_only_while_on_loan() -> None:
    on = convert_player(
        fm_player(1, club_uid=11, on_loan=True, loan_parent_club_uid=10), UID_MAP, None
    )
    assert (on.club_id, on.loan_parent_club_id) == (1011, 1010)
    off = convert_player(fm_player(1, on_loan=None, loan_parent_club_uid=10), UID_MAP, None)
    assert off.loan_parent_club_id is None


def test_free_agent_and_unknown_club() -> None:
    assert convert_player(fm_player(1, club_uid=None), UID_MAP, None).club_id is None
    assert convert_player(fm_player(1, club_uid=555), UID_MAP, None).club_id is None


def test_goalkeeper_from_best_natural_position() -> None:
    assert convert_player(fm_player(1, natural_positions=("GK",)), UID_MAP, None).is_goalkeeper
    assert not convert_player(fm_player(1, natural_positions=()), UID_MAP, None).is_goalkeeper


def test_age_falls_back_to_the_birth_date() -> None:
    p = fm_player(1, age=None, birth_date=date(2008, 5, 20))
    assert convert_player(p, UID_MAP, date(2026, 5, 19)).age == 17
    assert convert_player(p, UID_MAP, date(2026, 5, 20)).age == 18
    assert convert_player(p, UID_MAP, None).age is None


def test_name_fallbacks() -> None:
    assert convert_player(fm_player(1, name=None), UID_MAP, None).name == "Ana Lima"
    nameless = fm_player(7, name=None, full_name=None, legal_name=None)
    assert convert_player(nameless, UID_MAP, None).name == "Player 7"


def test_unknown_potential_stays_unknown() -> None:
    p = fm_player(1, ability=NS(current=80, potential=None, potential_range_code=-9))
    assert convert_player(p, UID_MAP, None).pa is None


def test_players_without_or_with_repeated_unique_ids_are_skipped() -> None:
    players, skipped = convert_players(
        [fm_player(1), fm_player(None), fm_player(2), fm_player(1, name="Copy")], UID_MAP, None
    )
    assert [p.unique_id for p in players] == [1, 2]
    assert players[0].name == "Ana Lima"
    assert skipped == 2


def test_league_tables_keep_first_team_rows() -> None:
    table = NS(
        competition_id=30,
        rows=(
            NS(club_uid=10, team_slot=0),
            NS(club_uid=11, team_slot=None),
            NS(club_uid=12, team_slot=1),  # a reserve team
            NS(club_uid=None, team_slot=0),
            NS(club_uid=555, team_slot=0),  # unknown club
        ),
    )
    unlinked = NS(competition_id=None, rows=(NS(club_uid=10, team_slot=0),))
    out = convert_league_tables([table, unlinked], UID_MAP, {30: 40})
    assert out[0].competition_id == 40
    assert out[0].club_ids == (1010, 1011)
    assert out[1].competition_id is None


def fixture(
    comp: int | None,
    season: int | None,
    home: int,
    away: int,
    slots=(0, 0),
    day: date | None = None,
) -> NS:
    return NS(
        competition_id=comp,
        date=day,
        season_start_year=season,
        home_club_uid=home,
        away_club_uid=away,
        home_team_slot=slots[0],
        away_team_slot=slots[1],
        is_neutral_venue=None,
    )


def test_fixtures_count_first_team_games_in_the_latest_season() -> None:
    fixtures = [
        fixture(6601, 2025, 10, 11),  # last season: ignored
        fixture(6601, 2026, 10, 11),
        fixture(6601, 2026, 11, 10),
        fixture(6601, 2026, 10, 12, slots=(0, 1)),  # reserve side does not count
        fixture(7233, None, 10, 12),  # no season stored
        fixture(None, 2026, 10, 11),  # no competition
        fixture(9999, 2026, 10, 11),  # competition not in the table
    ]
    out, seasons, _ = convert_fixtures(fixtures, UID_MAP, {6601: 2000132563, 7233: 2000315308})
    assert out == {2000132563: {1010: 3, 1011: 2}, 2000315308: {1010: 1, 1012: 1}}
    # The season the counts are from; none where the fixtures store none.
    assert seasons == {2000132563: 2026}


@pytest.mark.parametrize(
    ("game_date", "edition", "uefa_counts"),
    [
        (date(2027, 6, 30), 2026, {1010: 1, 1011: 1}),
        (date(2027, 7, 1), 2027, {1011: 1, 1012: 1}),
        (None, None, {}),
    ],
)
def test_uefa_fixtures_use_the_save_edition_before_discarding_other_seasons(
    game_date: date | None, edition: int | None, uefa_counts: dict[int, int]
) -> None:
    ucl, league = 1301394, 11
    fixtures = [
        fixture(7, 2026, 10, 11),
        fixture(7, 2027, 11, 12),
        fixture(7, None, 10, 12),
        fixture(8, 2026, 10, 11),
        fixture(8, 2027, 11, 12),
    ]
    counts, years, _ = convert_fixtures(fixtures, UID_MAP, {7: ucl, 8: league}, game_date)
    assert counts.get(ucl, {}) == uefa_counts
    assert years.get(ucl) == edition
    assert counts[league] == {1011: 1, 1012: 1} and years[league] == 2027


def test_staff_job_in_words() -> None:
    assert staff_job(NS(label=NS(name="DIRECTOR_OF_FOOTBALL"), raw=10)) == "director of football"
    assert staff_job(NS(label=NS(name="UNKNOWN"), raw=99)) is None
    assert staff_job(None) is None


def test_convert_staff_keeps_one_club_and_each_person_once() -> None:
    staff = convert_staff(
        [
            fm_staff(3001, team_slot=1),
            fm_staff(3002, club_uid=11),  # another club: not read
            fm_staff(3001, name="Repeat", job=coded("CHIEF_SCOUT"), team_slot=0),
            fm_staff(3001, club_uid=11, job=coded("CHAIRPERSON"), team_slot=0),
            fm_staff(None),  # no unique ID
            fm_staff(
                3003,
                is_human_manager=True,
                ability=None,
                age=None,
                birth_date=date(1977, 8, 1),
                job=NS(label=NS(name="MANAGER"), raw=16),
            ),
        ],
        UID_MAP,
        10,
        date(2026, 7, 13),
    )
    assert [s.unique_id for s in staff] == [3001, 3003]
    coach, me = staff
    assert (coach.club_id, coach.job, coach.ca, coach.pa) == (1010, "assistant manager", 55, 70)
    assert coach.club_join_date == date(2025, 6, 1) and coach.name == "Rhys Morris"
    assert coach.team_slot == 1
    assert coach.appointments == (
        Appointment("assistant manager", 1),
        Appointment("chief scout", 0),
    )
    assert me.team_slot is None and me.appointments == (Appointment("manager", None),)
    assert me.is_human_manager and me.ca is None and me.pa is None
    assert me.age == 48  # from the birth date when the save has no age


# --- load(): how fmsave's errors and warnings reach the report ---------------------------------


class FakePool:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.entry_count = len(names)

    def name_at(self, buffer: bytes, index: int) -> str | None:
        return self.names[index] if 0 <= index < len(self.names) else None


class FakeContext:
    """fmsave's internals that datasource/people.py borrows, over support.people's bytes."""

    def name_pools(self) -> NS:
        from support.people import FIRST, SURNAMES

        return NS(
            first_names=FakePool(FIRST),
            surnames=FakePool(SURNAMES),
            common_names=FakePool([]),
            end_offset=0,
        )

    @contextmanager
    def section(self, name: str) -> Iterator[bytes]:
        from support.people import db

        yield {"game_db": db, "manager_manager": bytes}[name]()

    def club_index(self) -> NS:
        return NS(uid_by_club_index={12666: 10, 99: 11})


class FakeSave:
    """Stands in for fmsave.Save: one club, one player, and readers that can fail."""

    def __init__(
        self,
        *,
        known_build: bool = True,
        fail: Exception | None = None,
        staff_fail: Exception | None = None,
        people: bool = False,
        nations_fail: Exception | None = None,
    ) -> None:
        if people:
            self._context = FakeContext()
        self.info = NS(
            game="FM27",
            build="27.0.0+2486695" if known_build else "27.1.0+2600000",
            known_build=known_build,
            game_date=date(2026, 7, 13),
            save_name="Career",
            file_name="Career.fm",
        )
        self._fail = fail
        self._staff_fail = staff_fail
        self._nations_fail = nations_fail
        self.closed = False

    def nations(self) -> list[NS]:
        if self._nations_fail is not None:
            raise self._nations_fail
        return [NS(nation_id=i, database_id=d) for i, d in ((7, 1651), (139, 765), (140, 769))]

    def clubs(self) -> list[NS]:
        return [fm_club(10, 1010)]

    def players(self) -> list[NS]:
        if self._fail is not None:
            raise self._fail
        return [fm_player(2_002_100_000, nation_id=7)]

    def managed_clubs(self) -> list[NS]:
        return [NS(club_uid=10)]

    def competitions(self) -> list[NS]:
        return []

    def league_tables(self) -> list[NS]:
        return []

    def fixtures(self) -> list[NS]:
        return []

    def staff(self) -> list[NS]:
        if self._staff_fail is not None:
            raise self._staff_fail
        return [
            fm_staff(3001, first_name="Emma", nation_id=139),
            fm_staff(3002, club_uid=11),
            fm_staff(3003, first_name="Jake", nation_id=99),  # a nation the table lacks
        ]

    def close(self) -> None:
        self.closed = True


def _patch_open(monkeypatch: pytest.MonkeyPatch, result: FakeSave | Exception) -> None:
    import fmsave

    def fake_open(path: Path) -> FakeSave:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(fmsave, "open", fake_open)


def test_load_reads_and_closes_the_save(monkeypatch: pytest.MonkeyPatch) -> None:
    save = FakeSave()
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert [p.unique_id for p in snap.players] == [2_002_100_000]
    assert [s.unique_id for s in snap.staff] == [3001, 3003]  # my club's staff only
    assert snap.staff_read and snap.competitions_read
    assert snap.meta.known_build and save.closed
    assert not any("not one fmsave" in w for w in snap.meta.warnings)


def test_squad_reader_failure_preserves_staff_and_marks_team_type_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kitshot.datasource import staff_squads

    def unavailable(*_args: object) -> None:
        raise ValueError("unavailable team table")

    save = FakeSave()
    _patch_open(monkeypatch, save)
    monkeypatch.setattr(staff_squads, "read_team_types", unavailable)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.staff_read and [s.unique_id for s in snap.staff] == [3001, 3003]
    assert all(a.team_type is None for s in snap.staff for a in s.appointments)
    assert any("staff squad types unavailable" in w for w in snap.meta.warnings)


@pytest.mark.parametrize("build", ["27.2.0+2531741", "27.2.1+2536568"])
def test_load_keeps_independent_appearance_fields_by_local_uid(
    monkeypatch: pytest.MonkeyPatch,
    build: str,
) -> None:
    from contextlib import nullcontext
    from struct import pack

    birth_date = date(2008, 2, 29)
    personality = Personality(*range(1, 9))

    def person(uid: int, ordinal: int, hair: int, skin: int) -> bytes:
        body = bytearray(30)
        body[:4] = pack("<HH", 60, 2008)
        body[6], body[8], body[14] = hair, skin, 7
        body[22:30] = bytes(range(1, 9))
        return body + pack("<III", ordinal, uid, uid)

    first = person(4001, 12, 17, 4)
    second = person(4002, 13, 255, 0)
    records = NS(position_by_uid={1: 0, 2: 1}, pindexes=[11, 12], record_offsets=[0, len(first)])
    save = FakeSave(people=True)
    save.info.build = build
    save.info.section_schemas = {"game_db": 4000}
    save._context.player_records = lambda: records
    monkeypatch.setattr(save._context, "section", lambda _: nullcontext(first + second))
    _patch_open(monkeypatch, save)
    fields = {"birth_date": birth_date, "nation_id": 7, "personality": personality}
    monkeypatch.setattr(
        save,
        "players",
        lambda: [fm_player(4002, uid=2, **fields), fm_player(4001, uid=1, **fields)],
    )
    players = FmsaveDataSource().load(Path("Career.fm")).players
    assert [(p.unique_id, p.fm_hair_colour, p.fm_skin_tone) for p in players] == [
        (4002, None, 0),
        (4001, 17, 4),
    ]


def test_reader_selects_managers_from_the_snapshots_domestic_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save = FakeSave()
    monkeypatch.setattr(save, "clubs", lambda: [fm_club(uid, cid) for uid, cid in UID_MAP.items()])
    monkeypatch.setattr(save, "competitions", lambda: [NS(id=7, database_id=11)])
    monkeypatch.setattr(save, "fixtures", lambda: [fixture(7, 2026, 10, 11)])
    monkeypatch.setattr(
        save,
        "staff",
        lambda: [fm_staff(uid, club_uid=uid, job=coded("MANAGER"), team_slot=0) for uid in UID_MAP],
    )
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.domestic.competition_ids == {11}
    assert snap.domestic.club_ids == {1010, 1011} == {s.club_id for s in snap.staff}
    # Callers building a different snapshot from these records get its own membership.
    changed = replace(snap, fixture_counts={11: {1010: 1, 1012: 1}})
    assert changed.domestic.club_ids == {1010, 1012}


def _league_save(monkeypatch: pytest.MonkeyPatch) -> FakeSave:
    """My club (1010) and 1011 in competition 7 (editor ID 11), with a manager at each club."""
    save = FakeSave()
    monkeypatch.setattr(save, "clubs", lambda: [fm_club(uid, cid) for uid, cid in UID_MAP.items()])
    monkeypatch.setattr(save, "competitions", lambda: [NS(id=7, database_id=11)])
    monkeypatch.setattr(save, "fixtures", lambda: [fixture(7, 2026, 10, 11)])
    rows = (NS(club_uid=10, team_slot=0), NS(club_uid=11, team_slot=0))
    monkeypatch.setattr(save, "league_tables", lambda: [NS(competition_id=7, rows=rows)])
    monkeypatch.setattr(
        save,
        "staff",
        lambda: [fm_staff(uid, club_uid=uid, job=coded("MANAGER"), team_slot=0) for uid in UID_MAP],
    )
    return save


def test_the_leagues_are_let_go_of_before_the_people_are_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fmsave keeps every table it reads until the save closes, so one opening held the
    fixtures while the players and staff were read (user, 2026-11-24: 2.54 GiB at most for a
    378 MiB save, 1.86 GiB in two). A first opening reads the leagues and is closed before a
    second reads the people; each reader runs once, and both halves reach the snapshot."""
    import fmsave

    events: list[str] = []
    readers = ("nations", "clubs", "players", "managed_clubs")
    readers += ("competitions", "fixtures", "league_tables", "staff", "close")

    def logged(name: str, n: int, real: Callable[[], Any]) -> Callable[[], Any]:
        def reader() -> Any:
            events.append(f"{name} {n}")
            return real()

        return reader

    def fake_open(path: Path) -> FakeSave:
        n = sum(e.startswith("open") for e in events) + 1
        events.append(f"open {n}")
        save = _league_save(monkeypatch)
        for name in readers:
            setattr(save, name, logged(name, n, getattr(save, name)))
        return save

    monkeypatch.setattr(fmsave, "open", fake_open)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    first = [
        "open 1",
        "clubs 1",
        "managed_clubs 1",
        "competitions 1",
        "fixtures 1",
        "league_tables 1",
        "close 1",
    ]
    second = ["open 2", "nations 2", "players 2", "staff 2", "close 2"]
    assert events == first + second
    assert snap.fixture_counts == {11: {1010: 1, 1011: 1}} and snap.league_tables
    assert snap.domestic.club_ids == {1010, 1011} == {s.club_id for s in snap.staff}
    assert [p.unique_id for p in snap.players] == [2_002_100_000]


def test_snapshot_bounds_select_my_first_team_in_each_competitions_latest_season(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save = _league_save(monkeypatch)
    monkeypatch.setattr(
        save, "competitions", lambda: [NS(id=i, database_id=i + 100) for i in (7, 8, 9)]
    )
    first, last = date(2026, 8, 12), date(2027, 5, 10)
    other = date(2027, 6, 30)
    monkeypatch.setattr(
        save,
        "fixtures",
        lambda: [
            fixture(7, 2026, 11, 10, day=last),
            fixture(7, 2025, 10, 11, day=date(2025, 6, 1)),
            fixture(7, 2026, 10, 11, day=first),
            fixture(7, 2026, 10, 11),  # undated
            fixture(7, 2026, 11, 10, slots=(0, 1), day=other),
            fixture(7, 2026, 11, 12, day=other),
            fixture(8, 2026, 10, 12, day=other),
            fixture(9, 2025, 10, 12, day=first),
            fixture(9, 2026, 11, 12, day=last),  # no managed fixtures in the selected season
        ],
    )
    _patch_open(monkeypatch, save)
    assert FmsaveDataSource().load(Path("Career.fm")).fixture_bounds == {
        107: (first, last),
        108: (other, other),
    }


def _fail(message: str):  # type: ignore[no-untyped-def]
    import fmsave

    def reader() -> list[NS]:
        raise fmsave.ReaderCheckError(message)

    return reader


def test_failing_league_tables_still_leave_the_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    save = _league_save(monkeypatch)
    monkeypatch.setattr(save, "league_tables", _fail("league tables: checks failed"))
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.competitions_read and snap.league_tables == ()
    assert snap.fixture_counts == {11: {1010: 1, 1011: 1}}
    assert snap.domestic.club_ids == {1010, 1011} == {s.club_id for s in snap.staff}
    assert any("league tables unavailable" in w for w in snap.meta.warnings)


@pytest.mark.parametrize("reader", ["competitions", "fixtures"])
def test_unread_competitions_leave_no_league_and_say_so(
    monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    save = _league_save(monkeypatch)
    monkeypatch.setattr(save, reader, _fail(f"{reader}: checks failed"))
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    # Neither half of what was read stands in for the rest: the sync keeps what it stored.
    assert not snap.competitions_read
    assert (snap.league_tables, snap.fixture_counts, snap.fixture_seasons) == ((), {}, {})
    assert snap.domestic.club_ids == frozenset()
    assert [s.club_id for s in snap.staff] == [1010]  # my club's staff only
    assert snap.staff_read and snap.players
    assert any("stay as the last sync read them" in w for w in snap.meta.warnings)


def test_a_failing_staff_reader_leaves_the_staff_as_they_were(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fmsave

    save = FakeSave(staff_fail=fmsave.ReaderCheckError("staff: checks failed"))
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.players and snap.staff == () and not snap.staff_read
    assert any("staff data unavailable" in w for w in snap.meta.warnings)


def test_an_unknown_build_that_reads_cleanly_is_only_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """BUG-018: an unverified build that reads cleanly shows no Dashboard warning; the notice,
    and fmsave's own, go to the log for bug reports."""
    import warnings

    import fmsave
    from support.people import db, manager_contacts

    save = FakeSave(known_build=False, people=True)
    players = save.players

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        yield {
            "game_db": db(),
            "manager_manager": manager_contacts(2002071000, 2002070998, 2002070999),
        }[name]

    def warn_then_read() -> list[NS]:
        warnings.warn(fmsave.UnknownBuildWarning("Career.fm: FM27 build is unverified"))
        return players()

    monkeypatch.setattr(save, "players", warn_then_read)
    monkeypatch.setattr(save._context, "section", section)
    _patch_open(monkeypatch, save)
    with caplog.at_level(logging.WARNING, logger="kitshot"):
        snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.support_contacts_read
    assert snap.meta.warnings == ()
    assert not snap.meta.known_build and snap.players
    logged = [r.getMessage() for r in caplog.records if r.name == "kitshot"]
    assert any(
        m.startswith(
            f"FM27 build 27.1.0+2600000 is not one fmsave {fmsave.__version__} was made for"
        )
        for m in logged
    )
    assert "fmsave: Career.fm: FM27 build is unverified" in logged


def test_reader_warnings_on_an_unknown_build_still_reach_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the unverified-build notice is held back: fmsave's other warnings and the
    adapter's own reader notes stay in the warnings the Dashboard shows."""
    import warnings

    import fmsave

    save = FakeSave(known_build=False, nations_fail=fmsave.ReaderCheckError("nations: bad"))
    players = save.players

    class UnknownBuildWarning(UserWarning):
        pass

    def warn_then_read() -> list[NS]:
        warnings.warn(fmsave.UnknownBuildWarning("build is unverified"))
        warnings.warn(UnknownBuildWarning("foreign build warning"))
        warnings.warn(fmsave.ReaderCheckWarning("players: advisory check failed"))
        warnings.warn("something else", UserWarning)
        return players()

    monkeypatch.setattr(save, "players", warn_then_read)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert any(w.startswith("nations unavailable") for w in snap.meta.warnings)
    assert "players: advisory check failed" in snap.meta.warnings
    assert "foreign build warning" in snap.meta.warnings
    assert "something else" in snap.meta.warnings
    assert not any("unverified" in w or "not one fmsave" in w for w in snap.meta.warnings)


def test_unknown_build_warnings_are_matched_by_class() -> None:
    import fmsave

    class UnknownBuildWarning(UserWarning):
        pass

    class DerivedBuildWarning(fmsave.UnknownBuildWarning):
        pass

    assert is_unknown_build_warning(fmsave.UnknownBuildWarning, fmsave)
    assert is_unknown_build_warning(DerivedBuildWarning, fmsave)
    assert not is_unknown_build_warning(UnknownBuildWarning, fmsave)
    assert not is_unknown_build_warning(fmsave.ReaderCheckWarning, fmsave)
    assert not is_unknown_build_warning(UserWarning, fmsave)


def test_a_reader_refusing_the_build_makes_the_save_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fmsave

    from kitshot.datasource.base import UnsupportedSaveError

    save = FakeSave(
        known_build=False, fail=fmsave.UnsupportedGameError("players: section schema differs")
    )
    _patch_open(monkeypatch, save)
    with pytest.raises(UnsupportedSaveError) as info:
        FmsaveDataSource().load(Path("Career.fm"))
    assert info.value.build == "27.1.0+2600000"
    assert info.value.reader == f"fmsave {fmsave.__version__}"
    assert "FM27 build 27.1.0+2600000 cannot be read" in str(info.value)
    assert "section schema differs" in str(info.value)
    assert save.closed


def test_a_failed_layout_check_on_an_unknown_build_makes_the_save_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FM27 27.1.0 with fmsave 0.11.0 (research.md section 17): the reader's checks refuse the
    club table. The page should say the build cannot be read yet, not "unexpected error"."""
    import fmsave

    from kitshot.datasource.base import UnsupportedSaveError

    message = "section 'game_db': club table framing is invalid or ambiguous"
    save = FakeSave(known_build=False, fail=fmsave.ReaderCheckError(message))
    _patch_open(monkeypatch, save)
    with pytest.raises(UnsupportedSaveError) as info:
        FmsaveDataSource().load(Path("Career.fm"))
    assert info.value.build == "27.1.0+2600000"
    assert "FM27 build 27.1.0+2600000 cannot be read" in str(info.value)
    assert "club table framing" in str(info.value) and save.closed


def test_a_save_from_another_game_is_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    import fmsave

    from kitshot.datasource.base import SaveReadError, UnsupportedSaveError

    _patch_open(monkeypatch, fmsave.UnsupportedGameError("Career.fm is an FM25 save"))
    with pytest.raises(UnsupportedSaveError, match="FM25"):
        FmsaveDataSource().load(Path("Career.fm"))
    _patch_open(monkeypatch, fmsave.CorruptSaveError("truncated"))
    with pytest.raises(SaveReadError, match="truncated"):
        FmsaveDataSource().load(Path("Career.fm"))
    damaged = FakeSave(fail=fmsave.ReaderCheckError("players: checks failed"))
    _patch_open(monkeypatch, damaged)
    with pytest.raises(SaveReadError, match="checks failed"):
        FmsaveDataSource().load(Path("Career.fm"))
    assert damaged.closed


def test_team_slot_is_read() -> None:
    assert convert_player(fm_player(1, team_slot=2), UID_MAP, None).team_slot == 2
    assert convert_player(fm_player(1), UID_MAP, None).team_slot is None


def test_journalists_press_officers_and_genders(monkeypatch: pytest.MonkeyPatch) -> None:
    save = FakeSave(people=True)
    monkeypatch.setattr(save, "clubs", lambda: [fm_club(10, 1010), fm_club(11, None)])
    monkeypatch.setattr(
        save, "competitions", lambda: [NS(id=7, database_id=825), NS(id=8, database_id=None)]
    )
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.media_read
    assert snap.outlets_read and snap.outlets == (
        OutletRecord(7500, (825, -9), (1010,), (2002097913,), True, (42, 45), 0, True),
        OutletRecord(7501, (), (), (2002097940,), False, (42, 45), 0),
    )
    assert [(m.unique_id, m.role, m.nation_id, m.club_id, m.female) for m in snap.media] == [
        (2002097913, "journalist", 139, None, False),
        (2002097940, "journalist", 140, None, True),
        (2002071000, "press officer", 139, 1010, True),
        (2002078001, "personal assistant", 139, 1010, False),
    ]
    assert snap.media[2].name == "Lauren Rouse"
    assert snap.media[3].name == "Sam Youngs"
    jake = snap.media[0]
    assert (jake.name, jake.age, jake.birth_date) == ("Jake Diaz", 55, date(1970, 10, 24))
    # My club's staff: Emma is a woman's name, Jake a man's.
    assert [(s.unique_id, s.female) for s in snap.staff] == [(3001, True), (3003, False)]
    # Nations as the game's database IDs (Phase 15f): 139 is England's here, 140 France's.
    assert [m.nation for m in snap.media] == [765, 769, 765, 765]
    assert [s.nation for s in snap.staff] == [765, None]
    assert [p.nation for p in snap.players] == [1651]


@pytest.mark.parametrize("case", ["complete", "missing", "ambiguous", "unreadable", "unnamed"])
def test_support_contact_read_preserves_other_people(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from support.people import club_person, db, manager_contacts

    from kitshot.datasource.people import MISSING

    save = FakeSave(people=True)
    liaison, spokesperson, officer = 2002071000, 2002070998, 2002070999
    raw = db() + bytes(300)
    hits = manager_contacts(liaison, spokesperson, officer)
    if case == "unnamed":
        raw = raw.replace(
            club_person(liaison, 12666, 54, 0, 0),
            club_person(liaison, 12666, 54, MISSING, 0),
        )
        original_pools = save._context.name_pools

        def pools() -> NS:
            result = original_pools()
            result.surnames.names = ["", *result.surnames.names[1:]]
            return result

        monkeypatch.setattr(save._context, "name_pools", pools)
    elif case == "missing":
        hits = hits[:-1]
    elif case == "ambiguous":
        raw += b"".join(
            club_person(uid, 12666, role, 0, 1) for uid, role in [(201, 54), (202, 56), (203, 52)]
        ) + bytes(300)
        hits += manager_contacts(201, 202, 203, gap=122)

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        if name == "manager_manager" and case == "unreadable":
            raise ValueError("fixture section unavailable")
        yield {"game_db": raw, "manager_manager": hits}[name]

    monkeypatch.setattr(save._context, "section", section)
    monkeypatch.setattr(save, "clubs", lambda: [fm_club(10, 1010), fm_club(11, None)])
    monkeypatch.setattr(save, "competitions", lambda: [NS(id=7, database_id=825)])
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))

    assert snap.media_read and snap.outlets_read
    assert [m.unique_id for m in snap.media if m.role == "journalist"] == [2002097913, 2002097940]
    assert any(m.role == "press officer" and m.unique_id == officer + 1 for m in snap.media)
    assert any(m.role == "personal assistant" and m.unique_id == 2002078001 for m in snap.media)
    assert [s.female for s in snap.staff] == [True, False]
    assert snap.support_contacts_read is (case == "complete")
    contacts = [
        m for m in snap.media if m.role in ("player liaison officer", "supporter spokesperson")
    ]
    assert any("club support contacts unavailable" in w for w in snap.meta.warnings) is (
        case != "complete"
    )
    if case == "complete":
        assert [(m.role, m.unique_id, m.name, m.club_id, m.female) for m in contacts] == [
            ("player liaison officer", liaison + 1, "Jake Diaz", 1010, False),
            ("supporter spokesperson", spokesperson + 1, "Sam Rouse", 1010, False),
        ]
    else:
        assert contacts == []


def test_outlets_read_independently_of_competitions(monkeypatch: pytest.MonkeyPatch) -> None:
    save = FakeSave(people=True)
    monkeypatch.setattr(save, "competitions", _fail("competitions: checks failed"))
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.media_read and not snap.competitions_read and snap.outlets_read
    assert snap.outlets[0].competitions == ()
    assert snap.outlets[0].clubs == (1010,)
    assert snap.outlets[0].nations == (42, 45)
    assert snap.outlets[0].unresolved_coverage


@pytest.mark.parametrize(
    "coverage", ["worldwide", "unmapped_club", "unmapped_comp", "unequal_pair"]
)
def test_worldwide_outlets_retain_unresolved_coverage(
    monkeypatch: pytest.MonkeyPatch, coverage: str
) -> None:
    from support.people import db, outlet, u32

    from kitshot.core.journalists import press_conference_journalists

    clubs = (999,) if coverage in ("unmapped_club", "unequal_pair") else ()
    competitions = (999,) if coverage == "unmapped_comp" else ()
    row = outlet(1, (280940,), clubs=clubs, competitions=competitions, nations=(), scope=6)
    if coverage == "unequal_pair":
        row = row.replace(u32(999) * 2, u32(999) + u32(998))
    raw = db().replace(outlet(1, (280940,), mapc=0), row)
    save = FakeSave(people=True)

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        yield {"game_db": raw, "manager_manager": b""}[name]

    monkeypatch.setattr(save._context, "section", section)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.outlets_read
    converted = snap.outlets[1]
    assert converted == OutletRecord(
        7501, (), (), (2002097940,), True, (), 6, coverage != "worldwide"
    )
    selected = press_conference_journalists((converted,), 1, {1010}, {825})
    assert selected == ({2002097940} if coverage == "worldwide" else set())


def test_an_unknown_outlet_reporter_preserves_media_and_reports_the_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from support.people import db, outlet

    save = FakeSave(people=True)
    raw = db().replace(outlet(1, (280940,), mapc=0), outlet(1, (280940, 9999), mapc=0))

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        yield {"game_db": raw, "manager_manager": b""}[name]

    monkeypatch.setattr(save._context, "section", section)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.media_read and len(snap.media) == 4
    assert not snap.outlets_read and not snap.outlets
    assert any("media outlets unreadable" in w for w in snap.meta.warnings)


def test_without_a_managed_club_the_assistant_is_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    save = FakeSave(people=True)
    monkeypatch.setattr(save, "managed_clubs", list)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.media_read and snap.support_contacts_read and snap.managed_club_id is None
    assert [m.role for m in snap.media] == ["journalist", "journalist"]


def test_without_the_nation_table_nobody_has_a_nation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Men's looks then come from the world's mix; the sync goes on."""
    import fmsave

    _patch_open(monkeypatch, FakeSave(people=True, nations_fail=fmsave.FmsaveError("no table")))
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.players and snap.staff and snap.media
    assert {r.nation for r in (*snap.players, *snap.staff, *snap.media)} == {None}
    assert {c.nation for c in snap.clubs.values()} == {None}
    assert snap.clubs[1010].nation_id == 1
    assert any("nations unavailable" in w for w in snap.meta.warnings)


def test_a_nation_is_its_database_id() -> None:
    nations = {7: 1651}
    assert convert_player(fm_player(1, nation_id=7), UID_MAP, None, nations).nation == 1651
    assert convert_player(fm_player(1, nation_id=8), UID_MAP, None, nations).nation is None
    assert convert_player(fm_player(1, nation_id=None), UID_MAP, None, nations).nation is None
    assert convert_player(fm_player(1), UID_MAP, None).nation is None  # no table, no field


def test_the_saves_league_rules_are_read_or_their_absence_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_open(monkeypatch, FakeSave(people=True))
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.competition_rules is not None  # these bytes hold no division list
    assert snap.competition_rules.division_lists == ()
    _patch_open(monkeypatch, FakeSave())  # no fmsave internals to borrow
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.competition_rules is None and snap.players
    assert any("league levels unavailable" in w for w in snap.meta.warnings)


def test_without_the_people_reader_the_sync_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_open(monkeypatch, FakeSave())  # no fmsave internals to borrow
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.players and snap.staff and snap.media == () and not snap.media_read
    assert not snap.outlets_read
    assert all(s.female is None for s in snap.staff)
    assert any(
        "journalists, club contacts and staff genders unavailable" in w for w in snap.meta.warnings
    )


def test_without_the_gender_table_the_people_stay_as_they_were(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save = FakeSave(people=True)
    real = save._context.name_pools

    def pools() -> NS:
        found = real()
        found.first_names = FakePool([*found.first_names.names, "Extra"])  # count no longer matches
        return found

    save._context.name_pools = pools  # type: ignore[method-assign]
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert not snap.media_read and not snap.support_contacts_read and snap.media == ()
    assert any("gender table was not found" in w for w in snap.meta.warnings)


@pytest.mark.parametrize(
    ("static_count", "human_count", "build", "news_schema", "expect_news", "pending"),
    [
        (1, 1, "27.1.0+2505117", 2964, True, False),
        (1, 1, "27.1.1+2511875", 2964, True, False),
        (0, 1, "27.1.1+2511875", 2964, False, False),
        (2, 1, "27.1.1+2511875", 2964, False, False),
        (1, 2, "27.1.1+2511875", 2964, False, False),
        (1, 1, "27.1.1+2511875", 2976, False, False),
        (1, 1, "27.2.0+2531741", 2976, True, True),
        (1, 1, "27.2.0+2531741", 2964, False, False),
        (1, 1, "27.2.0+2531742", 2976, False, False),
        (1, 1, "27.2.1+2536568", 2976, True, True),
        (1, 1, "27.2.1+2536568", 2964, False, False),
        (1, 1, "27.2.1+2536569", 2976, False, False),
    ],
)
def test_match_conference_snapshot_reads_news_only_for_a_vacancy_under_one_manager(
    monkeypatch: pytest.MonkeyPatch,
    static_count: int,
    human_count: int,
    build: str,
    news_schema: int,
    expect_news: bool,
    pending: bool,
) -> None:
    import struct

    from support.people import db, outlet

    from kitshot.core.records import MatchConference
    from kitshot.datasource import conference_recaps

    day = date(2026, 7, 13)
    save = FakeSave(people=True)
    save.info.build = build
    save.info.time_slot = 12
    save.info.section_schemas = {
        "humans": 24,
        "news": news_schema,
        "press_conference_manager": 10,
        "game_db": 4000,
    }
    club = fm_club(10, 1010)
    club.teams = (NS(team_id=21, slot=0, is_affiliate=False),)
    monkeypatch.setattr(save, "clubs", lambda: [club, fm_club(11, 1011)])
    monkeypatch.setattr(save, "managed_clubs", lambda: [NS(club_uid=10, manager_staff_uid=200)])
    monkeypatch.setattr(save, "competitions", lambda: [NS(id=7, database_id=11)])
    f = fixture(7, 2026, 10, 11, day=day)
    f.home_team_id, f.away_team_id, f.stage_id = 21, 33, 719
    monkeypatch.setattr(save, "fixtures", lambda: [f])
    manager = fm_staff(
        999,
        uid=200,
        team_id=21,
        team_slot=0,
        job=NS(raw=16, label=NS(name="MANAGER")),
        is_human_manager=True,
    )
    monkeypatch.setattr(save, "staff", lambda: [manager])
    raw = db()
    first = {"clubs": (1010, 10, 11), "competitions": (7, 8, 9)}
    if static_count == 0:
        raw = raw.replace(outlet(0, (280913,), **first), outlet(0, (280913,), mapc=0, **first))
    elif static_count == 2:
        raw = raw.replace(outlet(1, (280940,), mapc=0), outlet(1, (280940,), clubs=(1010,)))
    humans = b"\x03\x01tad.\x18\0" + struct.pack("<HI", human_count, 135)
    sections = {
        "game_db": raw,
        "manager_manager": b"",
        "humans": humans,
        "news": b"news",
        "press_conference_manager": b"pcm",
    }
    opened: list[str] = []
    active: list[str] = []

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        if name in ("news", "press_conference_manager"):
            assert "game_db" not in active
        active.append(name)
        opened.append(name)
        try:
            yield sections[name]
        finally:
            active.pop()

    def decode(news, links, human, team, pcm, *, allow_pending):
        assert allow_pending is pending
        assert (news, links, human, team, pcm) == (b"news", {280913: 1, 280940: 2}, 135, 21, b"pcm")
        record = conference_recaps.Recap(
            0,
            None if pending else 100,
            day,
            9,
            day,
            13 if pending else 11,
            human,
            team,
            2,
            1,
            8,
            day,
            719,
            1,
            33,
            (280940, 280940),
            (2,),
            b"fixture",
        )
        return [record], []

    monkeypatch.setattr(conference_recaps, "read_recaps", decode)
    monkeypatch.setattr(save._context, "section", section)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert snap.outlets_read and snap.media_read and len(snap.media) == 4
    assert ("news" in opened) == expect_news
    assert ("press_conference_manager" in opened) == expect_news
    assert snap.match_conferences == (
        (MatchConference(day, 9, frozenset({2002097940})),) if expect_news else ()
    )


@pytest.mark.parametrize("fail_media", [False, True])
def test_conversion_drops_owned_rows_after_name_and_appearance_consumers(monkeypatch, fail_media):
    import weakref

    import fmsave

    from kitshot.datasource import fmsave_source as adapter

    class Row(NS):
        pass

    class Rows(list):
        pass

    refs = {}
    events = []
    closes = []
    depth = 0

    @contextmanager
    def borrowed(save):
        nonlocal depth
        depth += 1
        try:
            yield
        finally:
            depth -= 1

    def players():
        rows = Rows(
            Row(**vars(fm_player(700, uid=i, nation_id=7, first_name=name, club_uid=None)))
            for i, name in enumerate(["Earliest", "Duplicate"])
        )
        refs["players"] = weakref.ref(rows)
        refs["last_player"] = weakref.ref(rows[-1])
        return rows

    def colours(save, rows):
        assert rows is refs["players"]() and depth == 1
        events.append("colours")
        return {0: (2, 5)}

    def staff():
        assert refs["players"]() is None and refs["last_player"]() is None
        events.append("staff")
        rows = Rows([Row(**vars(fm_staff(72, first_name="StaffName")))])
        refs["staff"] = weakref.ref(rows)
        refs["last_staff"] = weakref.ref(rows[-1])
        return rows

    convert = adapter.convert_staff

    def convert_staff(rows, *args, **kw):
        assert rows is refs["staff"]()
        return convert(rows, *args, **kw)

    def people(save, managed_uid, managed_id, staff_names, day, player_names, comp_keys, editors):
        assert refs["staff"]() is None and refs["last_staff"]() is None
        assert staff_names == {72: "StaffName"} and player_names == {700: "Earliest"} and depth == 1
        events.append("media")
        if fail_media:
            raise ValueError("fixture partial read")
        return (), {72: True}, {700: True}, None, None, None

    def fixtures():
        assert depth == 0
        events.append("fixtures")
        return []

    def opening(path):
        save = FakeSave()
        n = len(closes)
        closes.append(0)
        save.fixtures, save.players, save.staff = fixtures, players, staff

        def close():
            assert depth == 0
            closes[n] += 1

        save.close = close
        return save

    monkeypatch.setattr(fmsave, "open", opening)
    monkeypatch.setattr(adapter, "game_db_borrowed", borrowed)
    monkeypatch.setattr(adapter, "read_player_colours", colours)
    monkeypatch.setattr(adapter, "convert_staff", convert_staff)
    monkeypatch.setattr(adapter, "read_people", people)
    snap = FmsaveDataSource().load(Path("fixture.fm"))
    assert closes == [1, 1] and events == ["fixtures", "colours", "staff", "media"]
    assert snap.meta.skipped_players == 1 and [p.unique_id for p in snap.players] == [700]
    assert (snap.players[0].fm_hair_colour, snap.players[0].fm_skin_tone) == (2, 5)
    assert snap.players[0].female is (None if fail_media else True)
    assert snap.media_read is not fail_media and snap.staff_read and snap.competitions_read
    assert any("fixture partial read" in w for w in snap.meta.warnings) == fail_media


@pytest.mark.parametrize(
    "case", ["complete", "corrupt_manager", "absent_manager", "failed_media", "empty_client"]
)
def test_agents_read_independently_and_join_clients_by_pindex(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from support.people import agent_fixture, manager_contacts

    from kitshot.datasource import fmsave_source as adapter

    save = FakeSave(people=True)
    save.info.section_schemas = {} if case == "absent_manager" else {"agent_manager": 2}
    data, manager = agent_fixture()
    if case == "corrupt_manager":
        manager = manager[:-5]
    manager_contacts_data = manager_contacts(2002071000, 2002070998, 2002070999)

    @contextmanager
    def section(name: str) -> Iterator[bytes]:
        if name == "agent_manager" and case == "absent_manager":
            raise AssertionError("an absent optional section must not be opened")
        yield {
            "game_db": data,
            "agent_manager": manager,
            "manager_manager": manager_contacts_data,
        }[name]

    monkeypatch.setattr(save._context, "section", section)
    # Raw player's local UID, record position, pindex and game-facing ID are distinct.
    # An unreadable game-facing ID still has a current CA and club by its pindex.
    rows = [
        fm_player(2_100_000_005, uid=7005, club_uid=None, ability=NS(current=200, potential=200)),
        fm_player(
            2_100_000_002,
            uid=7002,
            club_uid=11,
            on_loan=True,
            loan_parent_club_uid=10,
            ability=NS(current=150, potential=150),
        ),
        fm_player(2_100_000_001, uid=7001, club_uid=10, ability=NS(current=149, potential=149)),
        fm_player(None, uid=7003, club_uid=12, ability=NS(current=190, potential=190)),
        fm_player(
            2_100_000_004,
            uid=7004,
            club_uid=13,
            on_loan=False,
            loan_parent_club_uid=10,
            ability=NS(current=151, potential=151),
        ),
    ]
    monkeypatch.setattr(save, "players", lambda: rows)
    monkeypatch.setattr(
        save._context,
        "player_records",
        lambda: NS(
            pindexes=(46, 20, 62 if case == "empty_client" else 60, 12, 90),
            position_by_uid={7003: 0, 7001: 1, 7005: 2, 7004: 3, 7002: 4},
        ),
        raising=False,
    )
    monkeypatch.setattr(
        save,
        "clubs",
        lambda: [
            fm_club(uid, uid + 1000, nation=139 if uid < 12 else 140 if uid < 14 else 99)
            for uid in range(10, 15)
        ],
    )
    monkeypatch.setattr(
        save, "competitions", lambda: [NS(id=7, database_id=11), NS(id=8, database_id=67)]
    )
    monkeypatch.setattr(
        save, "fixtures", lambda: [fixture(7, 2026, 10, 11), fixture(8, 2026, 12, 14)]
    )
    if case == "failed_media":

        def failed_media(*args: Any, **kwargs: Any) -> Any:
            raise ValueError("other media fixture failed")

        monkeypatch.setattr(adapter, "read_people", failed_media)
    _patch_open(monkeypatch, save)
    snap = FmsaveDataSource().load(Path("Career.fm"))
    assert len(snap.players) == 4 and snap.meta.skipped_players == 1
    assert snap.domestic.club_ids == {1010, 1011}
    agents = [m for m in snap.media if m.role in ("agent", "intermediary")]
    assert {uid: c.nation for uid, c in snap.clubs.items()} == {
        1010: 765,
        1011: 765,
        1012: 769,
        1013: 769,
        1014: None,
    }
    assert snap.clubs[1010].nation_id == 139
    if case in ("complete", "failed_media", "empty_client"):
        assert snap.agents_read
        assert [(m.unique_id, m.role, m.agent_status, m.name) for m in agents] == [
            (2002097910, "agent", 1, "Jake Diaz"),
            (2002097911, "agent", 2, "Emma Collinson"),
            (2002097912, "intermediary", 3, "Lauren Youngs"),
        ]
        assert all(m.club_id is None and m.nation == 765 and m.age == 55 for m in agents)
        assert [m.female for m in agents] == [False, True, True]
        assert [m.agent_clients for m in agents] == [
            ((1010, None, 149), (1011, 1010, 150), (1012, None, 190), (1013, None, 151)),
            () if case == "empty_client" else ((None, None, 200),),
            (),
        ]
        assert [
            (
                m.agent_client_count,
                m.agent_elite_client_count,
                m.agent_priority_client_count,
                m.agent_max_client_ca,
                m.agent_my_club_client_count,
                m.agent_my_league_client_count,
            )
            for m in agents
        ] == [
            (5, 3, 3, 190, 1, 2),
            (1, 0, 0, 0, 0, 0) if case == "empty_client" else (1, 1, 0, 200, 0, 0),
            (0, 0, 0, 0, 0, 0),
        ]
    else:
        assert not snap.agents_read and not agents
    assert snap.media_read is (case != "failed_media")
    assert any("agents unavailable" in note for note in snap.meta.warnings) is (
        case == "corrupt_manager"
    )
    if snap.media_read:
        assert [m.unique_id for m in snap.media if m.role == "journalist"] == [
            2002097913,
            2002097940,
        ]
        assert any(m.role == "press officer" for m in snap.media)
        assert snap.support_contacts_read and snap.outlets_read
