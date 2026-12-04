import pytest

from kitshot.core.journalists import regular_journalists
from kitshot.core.records import OutletRecord


def club(*reporters: int) -> OutletRecord:
    return OutletRecord(13, (20,), (10,), reporters, True)


def league(*reporters: int, attends: bool = True) -> OutletRecord:
    return OutletRecord(18, (20,), (), reporters, attends)


@pytest.mark.parametrize(
    ("outlets", "expected"),
    [
        ([club(3), club(1), league(2)], (1, 3)),
        ([club(3), league(1), league(2), league(4), league(5)], (3,)),
        ([club(3), league(2), league(1, attends=False)], (3, 2)),
        ([club(3), club(1), club(2)], ()),
        ([club(3), club(1), club(2), league(4)], ()),
        ([club(3, 1), league(4, 5)], ()),
        ([league(3), league()], ()),
        ([club(3), league(3)], (3,)),
    ],
)
def test_regular_journalists(outlets: list[OutletRecord], expected: tuple[int, ...]) -> None:
    assert regular_journalists(outlets, 10, 20) == expected
    assert regular_journalists(reversed(outlets), 10, 20) == expected


def test_regular_journalists_with_unknown_league_or_fewer_places() -> None:
    outlets = [club(2), club(1), league(3)]
    assert regular_journalists(outlets, 10, None) == (1, 2)
    assert regular_journalists(outlets, 10, 20, places=1) == ()
    assert regular_journalists(outlets, 10, 20, places=0) == ()
    assert regular_journalists(outlets, None, None) == ()
