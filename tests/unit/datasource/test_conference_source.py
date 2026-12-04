"""Select current-spell match recaps from a single snapshot's clock and schedule."""

from dataclasses import replace
from datetime import date

from kitshot.core.records import MatchConference
from kitshot.datasource.conference_recaps import Recap, UnreadableRecap
from kitshot.datasource.conference_source import (
    ScheduledMatch,
    current_fixtures,
    select_conferences,
)

DAY = date(2026, 8, 22)
KEY = DAY, 30, 1, 21
IDS = {101: 9001, 102: 9002}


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
        return ScheduledMatch((date(year, 11, 1), stage, 1, 21), comp, year)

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
    assert [allowed[m.fixture] for m in matches] == [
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
    second = recap(7, 2)
    truncated = replace(recap(10), article_slot=12)
    older_spell = replace(recap(1), date=date(2026, 1, 1))
    result = select_conferences(
        [first, first, replace(first, item_id=180), recap(6, 4), second, truncated, older_spell],
        [],
        {KEY: True},
        IDS,
        DAY,
        (DAY, 11),
    )
    assert result == (
        MatchConference(DAY, 5, frozenset(IDS.values())),
        MatchConference(DAY, 7, frozenset(IDS.values())),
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
    result = select_conferences(rows, faults, {KEY: True}, IDS, DAY, (DAY, 11))
    assert [e.slot for e in result] == [8, 9]
    assert not select_conferences(
        rows, [UnreadableRecap(None, None, None, "layout")], {KEY: True}, IDS, DAY, (DAY, 11)
    )


def test_unknown_fixture_breaks_the_window_and_known_previous_league_is_excluded() -> None:
    rows = [recap(1), replace(recap(2), stage_id=65), recap(3)]
    no_unknown = select_conferences(
        rows, [], {KEY: True, (DAY, 65, 1, 21): False}, IDS, DAY, (DAY, 5)
    )
    lost = select_conferences(rows, [], {KEY: True}, IDS, DAY, (DAY, 5))
    assert [e.slot for e in no_unknown] == [1, 3]
    assert [e.slot for e in lost] == [3]
