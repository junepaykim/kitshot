"""Research reader for FM27 invitation items in decompressed news. See FEAT-011.

The caller supplies a reciprocal reporter-ref -> outlet-ref lookup from the same
snapshot and verifies the returned human and first-team IDs. A roster records
invitees. The questions inside this item can predate the conference.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from struct import Struct

_U32 = Struct("<I")
_U16 = Struct("<H")
_MARKER = b"ricppser"
_TAG = b"tacn\x01\x12\x55\x04tcsn"
_BODY = b"\x01\x02" + bytes(12) + b"\x34"
_ROW = re.compile(rb"\x01\x01....\x00\xff{4}\x01.\x0c\x01[\x00\x01]\x00{4}\x1c", re.DOTALL)
# A conservative stop at another recognisable dated news envelope before the roster.
_ENVELOPE = re.compile(
    rb".[\x00-\x03]...[\x07-\x08]....[\x13\x33][\xc0-\xff][\x00-\x06]", re.DOTALL
)
# Sample maximum is below 32 KiB. Reject unfamiliar, larger items instead of
# continuing the search arbitrarily far into the next feed.
_MAX_SPAN = 128 * 1024
_ABSENT = 0xFFFFFFFF


@dataclass(frozen=True)
class Invitation:
    offset: int
    end: int
    item_id: int
    date: date
    posted_slot: int
    scheduled_date: date
    scheduled_slot: int
    manager_ref: int
    team_id: int
    kind: int
    subject: int
    fixture_date: date | None
    fixture_stage_id: int | None
    opponent_team_id: int | None
    fixture_descriptor: bytes
    reporters: tuple[int, ...]


def _word(data: bytes, at: int) -> int:
    return _U32.unpack_from(data, at)[0]


def _stamp(data: bytes, at: int) -> tuple[date, int]:
    packed, year = _U16.unpack_from(data, at)[0], _U16.unpack_from(data, at + 2)[0]
    day = packed & 511
    if not 1900 <= year <= 2399 or not 1 <= day <= 366:
        raise ValueError("date")
    result = date(year, 1, 1) + timedelta(days=day - 1)
    if result.year != year:
        raise ValueError("date")
    return result, packed >> 9


def _news_header(data: bytes, at: int) -> bool:
    if not _ENVELOPE.match(data, at):
        return False
    try:
        _stamp(data, at + 2)
    except ValueError:
        return False
    return bool(_word(data, at + 6))


def _invitation(data: bytes, j: int, limit: int, outlets: Mapping[int, int]) -> Invitation:
    if j < 14 or j + 155 > limit or data[j - 14 : j - 12] != b"\xdd\0":
        raise ValueError("item header")
    flags = data[j - 4 : j]
    if flags[:2] not in (b"\x33\xc0", b"\x33\xc2") or flags[2:] not in (b"\x01\x01", b"\x02\x01"):
        raise ValueError("response header")
    t = j + (57 if flags[2] == 1 else 101)
    if flags[2] == 2 and not data.startswith(b"cgrspser", j + 25):
        raise ValueError("second response tag")
    if not data.startswith(_TAG, t - 8):
        raise ValueError("news category")
    if not data.startswith(_BODY, t + 4):
        t += 29  # Two copies of this category precede some payloads.
        if not data.startswith(_TAG, t - 8) or not data.startswith(_BODY, t + 4):
            raise ValueError("news context")
    if t + 92 > limit:
        raise ValueError("truncated context")
    team, manager = _word(data, t + 22), _word(data, t + 28)
    if (
        not manager
        or team == _ABSENT
        or _word(data, t + 84) != manager
        or data[t + 26 : t + 28] != b"\0\0"
        or data[t + 32] != 1
    ):
        raise ValueError("context identifiers")
    item_id = _word(data, j - 8)
    if not item_id:
        raise ValueError("item ID")
    posted, posted_slot = _stamp(data, j - 12)
    scheduled, slot = _stamp(data, j + 8)
    if (posted, posted_slot) > (scheduled, slot):
        raise ValueError("scheduled time precedes invitation")
    if data[t + 47] != 0:
        raise ValueError("fixture separator")
    fixture_day, fixture_slot = _stamp(data, t + 33)
    stage, side = _word(data, t + 37), _U16.unpack_from(data, t + 41)[0]
    fixture_team, opponent = _word(data, t + 43), _word(data, t + 48)
    if side == 4 and (fixture_day, fixture_slot, stage, fixture_team, opponent) == (
        date(1900, 1, 1),
        0,
        _ABSENT,
        _ABSENT,
        _ABSENT,
    ):
        fixture_day = stage = opponent = None
    elif (
        side not in (1, 2)
        or fixture_day == date(1900, 1, 1)
        or fixture_team != team
        or opponent in (_ABSENT, team)
        or stage == _ABSENT
    ):
        raise ValueError("fixture context")

    row = _ROW.search(data, t + 92, limit)
    if row is None:
        raise ValueError("roster missing")
    a = row.start()
    if any(_news_header(data, m.start()) for m in _ENVELOPE.finditer(data, t + 92, a)):
        raise ValueError("crossed news boundary")
    count = _word(data, a - 4)
    gap = a + 21 * count
    second = gap + 36
    footer = second + 4 + 12 * count
    if not 1 <= count <= len(outlets) or footer + 6 > limit:
        raise ValueError("roster count or bounds")
    if (
        _word(data, a - 24) != manager
        or data[a - 5] != 1
        or data[gap : gap + 6] != b"\x01\x01\0\0\0\x01"
        or data[a - 32 : a - 28] != data[gap + 6 : gap + 10]
        or _word(data, gap + 11) != team
        or _word(data, gap + 26) != team
        or data[gap + 15 : gap + 19] != b"\x01\x05\x0d\x01"
        or _word(data, second) != count
    ):
        raise ValueError("roster context or second count")
    reporters = []
    for i in range(count):
        at = a + 21 * i
        copy = second + 4 + 12 * i
        ref = _word(data, at + 2)
        if (
            not _ROW.match(data, at)
            or not outlets.get(ref)
            or _word(data, copy + 4) != ref
            or _word(data, copy + 8) != 0
        ):
            raise ValueError("roster row or reciprocal reference")
        reporters.append(ref)
    if len(set(reporters)) != count:
        raise ValueError("duplicate invited reporter")
    flag_count = _word(data, footer + 2)
    end = footer + 15 + flag_count
    if (
        data[footer : footer + 2] != b"\xff\0"
        or end > limit
        or data[footer + 6 + flag_count : footer + 10 + flag_count] != bytes(4)
    ):
        raise ValueError("item footer")
    if end != len(data) and not (
        _news_header(data, end) or data.startswith(b"\xff\xff\0\0" * 3, end)
    ):
        raise ValueError("following item boundary")
    return Invitation(
        j,
        end,
        item_id,
        posted,
        posted_slot,
        scheduled,
        slot,
        manager,
        team,
        data[a - 6],
        _word(data, a - 10),
        fixture_day,
        stage,
        opponent,
        data[t + 32 : t + 52],
        tuple(reporters),
    )


def read_invitations(
    news: bytes, reporter_outlets: Mapping[int, int]
) -> tuple[list[Invitation], dict[str, int]]:
    """Return one observation per valid item and counts of rejected candidate layouts."""
    markers = [m.start() for m in re.finditer(_MARKER, news)]
    rows = []
    failures = Counter()
    for i, start in enumerate(markers):
        next_item = markers[i + 1] - 14 if i + 1 < len(markers) else len(news)
        try:
            rows.append(
                _invitation(news, start, min(next_item, start + _MAX_SPAN), reporter_outlets)
            )
        except ValueError as exc:
            failures[str(exc)] += 1
    return rows, dict(failures)
