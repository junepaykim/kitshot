import pytest

from kitshot.core.journalists import regular_journalists
from kitshot.core.records import OutletRecord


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
