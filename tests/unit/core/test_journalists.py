from datetime import date

import pytest

from kitshot.core.journalists import conference_regular, regular_journalists
from kitshot.core.records import MatchConference, OutletRecord


def club(outlet_id: int, *reporters: int) -> OutletRecord:
    return OutletRecord(outlet_id, (20,), (10,), reporters, True)


def league(outlet_id: int, *reporters: int, attends: bool = True) -> OutletRecord:
    return OutletRecord(outlet_id, (20,), (), reporters, attends)


@pytest.mark.parametrize(
    ("count", "expected"),
    [(3, (6, 5, 4)), (4, (6, 5, 4, 3)), (5, (6, 5)), (6, (6, 5))],
)
def test_club_cap_uses_the_lowest_outlet_per_reporter(
    count: int, expected: tuple[int, ...]
) -> None:
    outlets = [club(i, 7 - i) for i in range(1, count + 1)]
    outlets.extend([club(99, 6), league(100, 8)])
    assert regular_journalists(outlets, 10, 20) == expected
    assert regular_journalists(reversed(outlets), 10, 20) == expected


@pytest.mark.parametrize(
    ("outlets", "expected"),
    [
        ([club(13, 3), club(14, 1), league(18, 2)], (3, 1)),
        ([club(13, 3), league(18, 1), league(19, 2)], (3,)),
        ([club(13, 3), league(18, 2), league(19, 1, attends=False)], (3, 2)),
        ([club(13, 3, 1), league(18, 4, 5)], ()),
        ([league(18, 3), league(19)], ()),
        ([club(13, 3), league(18, 3)], (3,)),
        ([club(13, 3), league(18, 3, 4)], (3,)),
        ([league(18, 4)], (4,)),
    ],
)
def test_regular_journalists(outlets: list[OutletRecord], expected: tuple[int, ...]) -> None:
    assert regular_journalists(outlets, 10, 20) == expected
    assert regular_journalists(reversed(outlets), 10, 20) == expected


def test_regular_journalists_with_unknown_league_or_club() -> None:
    outlets = [club(13, 2), league(18, 3)]
    assert regular_journalists(outlets, 10, None) == (2,)
    assert regular_journalists(outlets, None, 20) == ()


def matches(*appearances: tuple[int, ...]) -> tuple[MatchConference, ...]:
    return tuple(
        MatchConference(date(2026, 1, 1), slot, frozenset(reporters))
        for slot, reporters in enumerate(appearances)
    )


@pytest.mark.parametrize("size", [0, 2, 3, 4])
def test_conferences_only_fill_one_vacant_second_place(size: int) -> None:
    assert conference_regular(tuple(range(size)), (), 10, matches(*[(8,)] * 5)) is None


def test_five_distinct_conferences_three_appearances_and_consistent_copies() -> None:
    events = matches((1, 8, 8), (1, 8), (1, 8), (1,), (1,))
    assert conference_regular((1,), (), 10, events[:4] + events[:2]) is None
    assert conference_regular((1,), (), 10, reversed(events + events)) == 8
    assert conference_regular((1,), (), 10, matches((8,), (8,), (1,), (1,), (1,))) is None
    conflicting = MatchConference(events[-1].day, events[-1].slot, frozenset({9}))
    assert conference_regular((1,), (), 10, events + (conflicting,)) is None


def test_replay_current_snapshot_windows_to_resolve_an_incumbent_tie() -> None:
    events = matches((8,), (8, 9), (8, 9), (8, 9), (1,), (1,))
    # The first window names 8, then 8 and 9 both have three appearances.
    assert conference_regular((1,), (), 10, events) == 8
    # This branch has no earlier window proving an incumbent.
    assert conference_regular((1,), (), 10, events[1:]) is None
    direct = (club(77, 9, 77),)
    assert conference_regular((1,), direct, 10, events) == 9
    assert conference_regular((1,), direct, 10, events[:-1]) == 8
