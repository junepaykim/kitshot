"""Select current-spell match recaps from a single snapshot's clock and schedule."""

from dataclasses import replace
from datetime import date
from types import SimpleNamespace as NS

import pytest

from kitshot.core.journalists import conference_regular
from kitshot.core.records import MatchConference
from kitshot.datasource.conference_recaps import Recap, UnreadableRecap
from kitshot.datasource.conference_source import (
    FixtureIndex,
    ScheduledMatch,
    Team,
    current_fixtures,
    managed_team,
    scheduled_matches,
    select_conferences,
)

DAY = date(2026, 8, 22)
KEY = DAY, 30, 1, 21
IDS = {101: 9001, 102: 9002, 103: 9003}
TEAM = Team(17, 100, 200)
FIXTURES = FixtureIndex({KEY: True}, {})


def recap(slot: int, kind: int = 1) -> Recap:
    return Recap(
        0,
        slot,
        DAY,
        slot,
        DAY,
        slot + 1,
        120,
        17,
        kind,
        71,
        slot,
        DAY,
        30,
        1,
        21,
        (101, 102, 101),
        (1, 2),
        b"fixture",
    )


def test_match_scope_includes_cups_and_ends_at_a_change_of_league() -> None:
    def fixture(stage: int, comp: int, year: int) -> ScheduledMatch:
        return ScheduledMatch((date(year, 11, 1), stage, 1, 21), comp, year, TEAM.team_id)

    matches = [
        fixture(i, c, y)
        for i, c, y in (
            (1, 10, 2023),
            (2, 30, 2024),
            (3, 20, 2024),
            (4, 10, 2025),
            (5, 10, 2026),
            (6, 20, 2025),
            (7, 20, 2026),
            (7, 20, 2026),
        )
    ]
    allowed = current_fixtures(matches, 10, 2026)
    assert [allowed.eligible[m.fixture] for m in matches] == [
        False,
        False,
        False,
        True,
        True,
        True,
        None,
        None,
    ]


def test_duplicate_feeds_rollback_and_pre_post_at_distinct_slots() -> None:
    first = recap(5)
    second = replace(recap(7, 2), serial=first.serial)
    truncated = replace(recap(10), article_slot=12)
    older_spell = replace(recap(1), date=date(2026, 1, 1))
    result = select_conferences(
        [first, first, replace(first, item_id=180), recap(6, 4), second, truncated, older_spell],
        [],
        FIXTURES,
        IDS,
        DAY,
        (DAY, 11),
    )
    assert result == (
        MatchConference(DAY, 5, frozenset({9001, 9002})),
        MatchConference(DAY, 7, frozenset({9001, 9002})),
    )


def test_latest_unreadable_or_disputed_match_breaks_the_window() -> None:
    rows = [recap(i) for i in range(1, 10)]
    faults = [
        UnreadableRecap(1, DAY, 3, "unknown question"),
        UnreadableRecap(4, None, None, "other type"),
    ]
    # Same item at two clocks invalidates both. An older window cannot skip those matches.
    rows.append(replace(recap(6), item_id=4))
    rows.append(replace(recap(7), serial=180))
    result = select_conferences(rows, faults, FIXTURES, IDS, DAY, (DAY, 11))
    assert [e.slot for e in result] == [8, 9]
    assert not select_conferences(
        rows, [UnreadableRecap(None, None, None, "layout")], FIXTURES, IDS, DAY, (DAY, 11)
    )


def test_unknown_fixture_breaks_the_window_and_known_previous_league_is_excluded() -> None:
    rows = [recap(1), replace(recap(2), stage_id=65), recap(3)]
    no_unknown = select_conferences(
        rows, [], FixtureIndex({KEY: True, (DAY, 65, 1, 21): False}, {}), IDS, DAY, (DAY, 5)
    )
    lost = select_conferences(rows, [], FIXTURES, IDS, DAY, (DAY, 5))
    assert [e.slot for e in no_unknown] == [1, 3]
    assert [e.slot for e in lost] == [3]


def calendar_match(**overrides: object) -> NS:
    return NS(
        **(
            {
                "date": DAY,
                "stage_id": 30,
                "competition_id": 20,
                "season_start_year": 2026,
                "home_team_id": 17,
                "home_club_uid": 100,
                "home_team_slot": 0,
                "away_team_id": 21,
                "away_club_uid": 101,
                "away_team_slot": 0,
                "is_neutral_venue": True,
            }
            | overrides
        )
    )


@pytest.mark.parametrize("nominal_side", [1, 2])
def test_neutral_cup_returns_unique_canonical_fixture(nominal_side: int) -> None:
    match = (
        calendar_match()
        if nominal_side == 1
        else calendar_match(home_team_id=21, home_club_uid=101, away_team_id=17, away_club_uid=100)
    )
    league = calendar_match(competition_id=10, stage_id=40, is_neutral_venue=False)
    matches = scheduled_matches([league, match], TEAM, {10: 10, 20: 20})
    index = current_fixtures(matches, 10, 2026)
    neutral = replace(recap(1), side=3)
    assert index.canonical(neutral) == (DAY, 30, nominal_side, 21)
    ordinary = replace(neutral, side=nominal_side)
    expected = (MatchConference(DAY, 1, frozenset({9001, 9002})),)
    assert select_conferences([neutral, neutral], [], index, IDS, DAY, (DAY, 2)) == expected
    assert select_conferences([ordinary], [], index, IDS, DAY, (DAY, 2)) == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"is_neutral_venue": False},
        {"is_neutral_venue": None},
        {"home_team_id": 19},
        {"home_club_uid": 104},
        {"home_team_slot": 1},
        {"away_team_slot": 1},
        {"away_team_slot": None},
        {"away_team_id": 22},
        {"away_team_id": None},
        {"stage_id": 31},
    ],
)
def test_unresolved_neutral_fixture_breaks_the_window(changes: dict[str, object]) -> None:
    league = calendar_match(competition_id=10, stage_id=40, is_neutral_venue=False)
    matches = scheduled_matches([league, calendar_match(**changes)], TEAM, {10: 10, 20: 20})
    index = current_fixtures(matches, 10, 2026)
    before = replace(recap(1), stage_id=40)
    unresolved = replace(recap(2), side=3)
    after = replace(recap(3), stage_id=40)
    events = select_conferences([before, unresolved, after], [], index, IDS, DAY, (DAY, 4))
    assert [event.slot for event in events] == [3]


def test_neutral_scope_and_duplicate_calendar_candidates() -> None:
    league = calendar_match(competition_id=10, stage_id=40, is_neutral_venue=False)
    home = calendar_match()
    away = calendar_match(home_team_id=21, home_club_uid=101, away_team_id=17, away_club_uid=100)
    cases = [
        ([calendar_match(season_start_year=2024)], [1, 3]),
        ([home, home], [3]),
        ([home, away], [3]),
        ([home, NS(**(vars(away) | {"is_neutral_venue": None}))], [3]),
        ([home, NS(**(vars(away) | {"is_neutral_venue": False}))], [3]),
        ([home, calendar_match(is_neutral_venue=False)], [3]),
    ]
    rows = [
        replace(recap(1), stage_id=40),
        replace(recap(2), side=3),
        replace(recap(3), stage_id=40),
    ]
    for candidates, expected in cases:
        matches = scheduled_matches([league, *candidates], TEAM, {10: 10, 20: 20})
        index = current_fixtures(matches, 10, 2026)
        assert [
            event.slot for event in select_conferences(rows, [], index, IDS, DAY, (DAY, 4))
        ] == expected
    index = current_fixtures(scheduled_matches([league, home], TEAM, {10: 10, 20: 20}), 10, 2026)
    assert index.canonical(replace(rows[1], team_id=18)) is None


def test_pending_completed_events_at_save_clock_and_delivered_copies() -> None:
    first = replace(recap(5), item_id=None, reporters=(101, 102, 103))
    second = replace(recap(7), item_id=None)
    delivered = replace(first, item_id=100, article_slot=8)
    rows = [first, second, delivered, replace(recap(6), article_slot=10), recap(10)]
    at_completion = select_conferences(rows, [], FIXTURES, IDS, DAY, (DAY, 5))
    assert at_completion == (MatchConference(DAY, 5, frozenset(IDS.values())),)
    assert conference_regular((9000,), (), 100, at_completion) is None
    for cutoff in (7, 8):
        assert [
            e.slot for e in select_conferences(rows, [], FIXTURES, IDS, DAY, (DAY, cutoff))
        ] == [
            5,
            7,
        ]
    assert select_conferences(rows, [], FIXTURES, IDS, DAY, (DAY, 4)) == ()


@pytest.mark.parametrize(
    "disagreement",
    [
        {"serial": 100},
        {"slot": 4},
        {"human_ref": 110},
        {"stage_id": 12},
        {"reporters": (101,)},
        {"outlets": (1,)},
        {"question_block": b"changed question"},
    ],
)
def test_disputed_pending_and_delivered_copies_break_the_window(
    disagreement: dict[str, object],
) -> None:
    pending = replace(recap(3), item_id=None, question_block=b"verified question")
    delivered = replace(pending, item_id=100, **disagreement)
    rows = [recap(1), pending, delivered, recap(6)]
    assert [e.slot for e in select_conferences(rows, [], FIXTURES, IDS, DAY, (DAY, 7))] == [6]


def test_unreadable_eligible_event_breaks_pending_window() -> None:
    rows = [replace(recap(i), item_id=None) for i in (2, 4, 6)]
    faults = [UnreadableRecap(1, DAY, 4, "unknown question")]
    assert [e.slot for e in select_conferences(rows, faults, FIXTURES, IDS, DAY, (DAY, 6))] == [6]


@pytest.mark.parametrize("build", ["27.2.0+2531741", "27.2.1+2536568"])
@pytest.mark.parametrize("section", ["game_db", "humans", "press_conference_manager"])
def test_managed_team_requires_verified_common_schemas(build: str, section: str) -> None:
    schemas = {"game_db": 4000, "humans": 24, "press_conference_manager": 10, "news": 2976}
    info = NS(game="FM27", build=build, section_schemas=schemas)
    managers = [NS(club_uid=TEAM.club_uid, manager_staff_uid=TEAM.manager_uid)]
    clubs = [NS(uid=TEAM.club_uid, teams=[NS(team_id=TEAM.team_id, slot=0, is_affiliate=False)])]
    assert managed_team(info, managers, clubs) == TEAM
    schemas[section] += 1
    assert managed_team(info, managers, clubs) is None
