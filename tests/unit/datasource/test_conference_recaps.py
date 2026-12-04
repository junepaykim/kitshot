"""Synthetic FM27 recap sections. No save contents, names or storage are involved."""

import struct
from datetime import date

import pytest

from kitshot.datasource.conference_recaps import read_recaps

_HUMAN = 23175
_TEAM = 884
_OUTLETS = {6751: 22, 6895: 36}
_DAY = date(2028, 2, 15)


def _stamp(slot: int) -> bytes:
    return struct.pack("<HH", 46 | (slot << 9), 2028)


def _recap(
    *,
    reporters: tuple[tuple[int, int], ...] = ((22, 6751), (36, 6895), (22, 6751)),
    count: int | None = None,
    fixture_team: int = _TEAM,
    kind: int = 1,
) -> tuple[bytes, bytes]:
    outlets = tuple(dict.fromkeys(outlet for outlet, _ in reporters))
    header = bytearray(27)
    header[:2] = b"\xdc\x00"
    header[2:6] = _stamp(14)
    struct.pack_into("<I", header, 6, 973)
    context = bytearray(72)
    context[18:38] = struct.pack("<B4sIHIBI", 1, _stamp(22), 78, 2, fixture_team, 0, 391)
    media = (
        bytes([0, 0, 16])
        + struct.pack("<I", len(outlets))
        + struct.pack(f"<{len(outlets)}H", *outlets)
    )
    block = bytearray(46)
    block[:2] = b"\x08\x01"
    block[9:13] = bytes.fromhex("01 00 6c 07")
    block[38:42] = _stamp(13)
    struct.pack_into("<I", block, 42, len(reporters) if count is None else count)
    for outlet, reporter in reporters:
        # A nested property, date, subjects, reporter pair and a minimal answer.
        block += b"\x0a\x00" + struct.pack("<I", 1) + b"abcd\x01\x0a"
        block += struct.pack("<I", 1) + b"efgh\x01\x11\x03"
        block += _stamp(22) + bytes(9) + struct.pack("<HIB", outlet, reporter, 0) + bytes(60)
    tail = bytearray(34)
    struct.pack_into("<III", tail, 0, _HUMAN, _HUMAN, 3)
    struct.pack_into("<I", tail, 13, _TEAM)
    struct.pack_into("<I", tail, 23, 173)
    tail[31] = kind
    shared = bytes(block + tail)
    return bytes(header + context + media) + shared, shared


def test_preserves_counted_questions_and_feed_copies() -> None:
    news, history = _recap()
    rows, failures = read_recaps(news + news, _OUTLETS, _HUMAN, _TEAM, history)
    assert not failures
    assert [r.offset for r in rows] == [0, len(news)]
    for row in rows:
        assert (row.date, row.slot, row.article_date, row.article_slot) == (_DAY, 13, _DAY, 14)
        assert (row.item_id, row.kind, row.serial) == (973, 1, 173)
        assert (row.stage_id, row.side, row.opponent_id) == (78, 2, 391)
        assert row.reporters == (6751, 6895, 6751)
        assert row.outlets == (22, 36)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"count": 1}, "question boundaries or count"),
        ({"reporters": ((0, 6751),)}, "question has no outlet"),
        ({"reporters": ((36, 6751),)}, "question reporter or outlet unresolved"),
        ({"fixture_team": _TEAM + 1}, "unresolved fixture descriptor"),
    ],
)
def test_unreadable_confirmed_item_reports_its_clock_and_type(changes, reason) -> None:
    news, history = _recap(**changes)
    rows, failures = read_recaps(news, _OUTLETS, _HUMAN, _TEAM, history)
    assert not rows
    assert len(failures) == 1
    assert (failures[0].kind, failures[0].date, failures[0].slot) == (1, _DAY, 13)
    assert reason in failures[0].reason


def test_requires_owned_news_and_identical_conference_history() -> None:
    news, history = _recap()
    for human, team in ((_HUMAN + 1, _TEAM), (_HUMAN, _TEAM + 1)):
        assert read_recaps(news, _OUTLETS, human, team, history) == ([], [])
    for partial_news, partial_history in ((news, b""), (news, history[:-1]), (news[:-1], history)):
        rows, failures = read_recaps(partial_news, _OUTLETS, _HUMAN, _TEAM, partial_history)
        assert not rows
        assert len(failures) == 1
        assert (failures[0].kind, failures[0].date, failures[0].slot) == (None, None, None)
    assert read_recaps(b"", _OUTLETS, _HUMAN, _TEAM, history) == ([], [])


@pytest.mark.parametrize("field", [0, 4, 13, None])
def test_retained_body_with_damaged_ownership_interrupts_its_window(field) -> None:
    news, history = _recap()
    tail = len(news) - 34
    if field is None:
        damaged = news[:tail]
    else:
        changed = bytearray(news)
        changed[tail + field] ^= 1
        damaged = bytes(changed)
    rows, failures = read_recaps(damaged, _OUTLETS, _HUMAN, _TEAM, history)
    assert not rows
    assert [(f.date, f.slot, f.kind) for f in failures] == [(_DAY, 13, 1)]
    # A block found only in history, or a matching body without an article heading,
    # does not indicate a surviving news recap.
    assert read_recaps(history[:-34], _OUTLETS, _HUMAN, _TEAM, history) == ([], [])
