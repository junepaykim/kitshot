"""Completed FM27 news recaps corroborated by press_conference_manager (FEAT-011).

Takes decompressed sections from the same supported snapshot and its reciprocal
journalist/outlet map. Returns each feed copy so callers can compare duplicates.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

_U32 = struct.Struct("<I")
_U16 = struct.Struct("<H")
_PROPERTY = re.compile(rb"[A-Za-z0-9_]{4}\x01")
_VALUE_BYTES = {1: 4, 2: 4, 3: 1, 0x11: 1, 0x12: 2, 0x18: 8, 0x20: 4}
_MAX_ITEM = 65536
_MAX_COUNT = 128
_NO_ID = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class Recap:
    offset: int
    item_id: int | None
    date: date
    slot: int
    article_date: date
    article_slot: int
    human_ref: int
    team_id: int
    kind: int
    subject_ref: int
    serial: int
    fixture_date: date | None
    stage_id: int | None
    side: int
    opponent_id: int | None
    reporters: tuple[int, ...]
    outlets: tuple[int, ...]
    fixture_descriptor: bytes
    question_block: bytes = b""

    @property
    def publication_pending(self) -> bool:
        return self.item_id is None


@dataclass(frozen=True, slots=True)
class UnreadableRecap:
    """A target-team trailer whose news copy could not be used.

    A corroborated clock/type lets selection exclude an old or out-of-scope failure.
    Missing values mean the failure might affect the current match window.
    """

    kind: int | None
    date: date | None
    slot: int | None
    reason: str


class _Unverified(ValueError):
    pass


def _u32(data: bytes, pos: int) -> int:
    return _U32.unpack_from(data, pos)[0]


def _u16(data: bytes, pos: int) -> int:
    return _U16.unpack_from(data, pos)[0]


def _stamp(data: bytes, pos: int) -> tuple[date, int]:
    packed, year = struct.unpack_from("<HH", data, pos)
    day = packed & 511
    if not 1900 <= year <= 2500 or not 1 <= day <= 366:
        raise _Unverified("invalid date")
    value = date(year, 1, 1) + timedelta(days=day - 1)
    if value.year != year:
        raise _Unverified("invalid day of year")
    return value, packed >> 9


def _properties(data: bytes, at: int, end: int, depth: int = 0, *, keyed: bool = True) -> int:
    """Walk a counted, typed four-character-key dictionary."""
    if at + 4 > end or depth > 6:
        raise _Unverified("property bounds")
    count = _u32(data, at)
    if count > _MAX_COUNT:
        raise _Unverified("property count")
    at += 4
    for _ in range(count):
        if keyed:
            if not _PROPERTY.match(data, at, end):
                raise _Unverified("property header")
            at += 4
        if at + 2 > end or data[at] != 1:
            raise _Unverified("property value header")
        kind = data[at + 1]
        at += 2
        if kind in (10, 11):
            at = _properties(data, at, end, depth + 1, keyed=kind == 10)
        elif kind in _VALUE_BYTES:
            at += _VALUE_BYTES[kind]
        else:
            raise _Unverified("property type")
    if at > end:
        raise _Unverified("property bounds")
    return at


def _news_prefix(data: bytes, head: int, end: int) -> tuple[int, tuple[int, ...], int]:
    """Return the question block, exact ordered outlet list and enclosing context offset."""
    at = head + 23
    if at + 15 > end:
        raise _Unverified("news header")
    count = _u32(data, at)
    at += 4
    if count > _MAX_COUNT:
        raise _Unverified("news header properties")
    for _ in range(count):
        if at + 7 > end or data[at] != 1 or data[at + 5 : at + 7] != b"\x01\x0a":
            raise _Unverified("news header property group")
        at = _properties(data, at + 7, end)
    context = at
    at += 72
    if at >= end:
        raise _Unverified("news metadata")
    groups = data[at]
    at += 1
    if groups > _MAX_COUNT:
        raise _Unverified("news metadata groups")
    for _ in range(groups):
        at = _properties(data, at, end)
    if at + 6 > end or data[at : at + 2] != b"\x00\x10":
        raise _Unverified("news outlet header")
    count = _u32(data, at + 2)
    block = at + 6 + 2 * count
    if not 1 <= count <= _MAX_COUNT or block + 52 > end:
        raise _Unverified("news outlet count")
    outlets = struct.unpack_from(f"<{count}H", data, at + 6)
    if data[block : block + 2] != b"\x08\x01" or len(set(outlets)) != count:
        raise _Unverified("news conference header")
    return block, outlets, context


def _questions(
    data: bytes, block: int, end: int, reporter_outlets: Mapping[int, int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    expected = _u32(data, block + 42)
    if not 1 <= expected <= _MAX_COUNT:
        raise _Unverified("question count")
    reporters = []
    outlets = []
    positions = []
    at = block + 46
    while (start := data.find(b"\x0a\x00", at, end)) != -1:
        at = start + 2
        try:
            stamp_at = _properties(data, at, end)
            if stamp_at + 13 + 67 > end:
                continue
            _stamp(data, stamp_at)
        except _Unverified:
            continue
        # Nine bytes after the four-byte question date encode other question subjects.
        pair = stamp_at + 13
        outlet, reporter, zero = struct.unpack_from("<HIB", data, pair)
        if zero:
            continue
        positions.append((start, pair))
        reporters.append(reporter)
        outlets.append(outlet)
    if (
        len(positions) != expected
        or positions[0][0] != block + 46
        or any(b[0] - a[1] < 67 for a, b in pairwise(positions))
    ):
        raise _Unverified("question boundaries or count")
    if any(o == 0 for o in outlets):
        raise _Unverified("question has no outlet")
    if any(reporter_outlets.get(r) != o for o, r in zip(outlets, reporters)):
        raise _Unverified("question reporter or outlet unresolved")
    return tuple(reporters), tuple(dict.fromkeys(outlets))


def _fixture(
    news: bytes, context: int, block: int, team_id: int, *, allow_neutral: bool
) -> tuple[date | None, int | None, int, int | None, bytes]:
    fixture_date, _ = _stamp(news, context + 19)
    # The item context carries a first-team fixture descriptor or its empty form.
    stage = _u32(news, context + 23)
    side = _u16(news, context + 27)
    fixture_team = _u32(news, context + 29)
    opponent = _u32(news, context + 34)
    descriptor = news[context + 18 : context + 38]
    if descriptor[0] != 1 or descriptor[10] or descriptor[15]:
        raise _Unverified("invalid fixture descriptor")
    if side == 4 and (descriptor[1:5], stage, fixture_team, opponent) == (
        b"\x01\x00\x6c\x07",
        _NO_ID,
        _NO_ID,
        _NO_ID,
    ):
        fixture_date = None
    elif (
        side not in ((1, 2, 3) if allow_neutral else (1, 2))
        or fixture_date == date(1900, 1, 1)
        or fixture_team != team_id
        or stage == _NO_ID
        or opponent in (_NO_ID, team_id)
    ):
        raise _Unverified("unresolved fixture descriptor")
    # Some completed blocks also carry the fixture inside the PCM copy.
    # Its absence is the four-byte empty FM date, including in pre-match recaps.
    inner_stamp = news[block + 9 : block + 13]
    if inner_stamp != b"\x01\x00\x6c\x07" and (
        inner_stamp != descriptor[1:5]
        or _u32(news, block + 14) != team_id
        or _u32(news, block + 19) != opponent
        or _u32(news, block + 29) != stage
    ):
        raise _Unverified("conference history fixture disagrees with news")
    return (
        fixture_date,
        None if stage == _NO_ID else stage,
        side,
        None if opponent == _NO_ID else opponent,
        descriptor,
    )


def _at_trailer(
    news: bytes,
    reporter_outlets: Mapping[int, int],
    human_ref: int,
    team_id: int,
    press_manager: bytes,
    tail: int,
    *,
    allow_pending: bool,
) -> Recap | UnreadableRecap:
    # The human/first-team trailer ends this candidate. The typed article prefix must
    # lead to the same complete question block in the conference history section.
    candidates = []
    head = tail
    lower = max(0, tail - _MAX_ITEM)
    while (head := news.rfind(b"\xdc\x00", lower, head)) >= 0:
        try:
            article_date, article_slot = _stamp(news, head + 2)
            block, outlet_list, context = _news_prefix(news, head, tail)
            day, slot = _stamp(news, block + 38)
        except _Unverified:
            continue
        item_id = _u32(news, head + 6) or None
        if (item_id is None and not allow_pending) or day != article_date or article_slot < slot:
            continue
        question_block = news[block : tail + 34]
        if press_manager.find(question_block) < 0:
            continue
        kind = news[tail + 31]
        serial = _u32(news, tail + 23)
        try:
            # Without an article ID, the history serial must identify the saved event.
            if item_id is None and serial in (0, _NO_ID):
                raise _Unverified("pending conference has no verified history serial")
            reporters, spoken_outlets = _questions(news, block, tail, reporter_outlets)
            if spoken_outlets != outlet_list:
                raise _Unverified("outlet list differs from speakers")
            fixture_date, stage, side, opponent, descriptor = _fixture(
                news, context, block, team_id, allow_neutral=allow_pending
            )
        except _Unverified as err:
            label = "pending article" if item_id is None else f"item {item_id}"
            candidates.append(UnreadableRecap(kind, day, slot, f"{label}: {err}"))
            continue
        candidates.append(
            Recap(
                head,
                item_id,
                day,
                slot,
                article_date,
                article_slot,
                human_ref,
                team_id,
                kind,
                _u32(news, tail + 8),
                serial,
                fixture_date,
                stage,
                side,
                opponent,
                reporters,
                outlet_list,
                descriptor,
                question_block,
            )
        )
    if len(candidates) == 1:
        return candidates[0]
    reason = "ambiguous recap" if candidates else "no supported recap header"
    return UnreadableRecap(None, None, None, reason)


def _damaged_ownership(
    news: bytes,
    press_manager: bytes,
    human: bytes,
    team_id: int,
    *,
    allow_pending: bool,
) -> list[UnreadableRecap]:
    """Check surviving article bodies when corruption hides the usual news trailer.

    Index plausible PCM block starts only for this manager/team. The news heading and
    exact body must both survive. An older event present only in PCM contributes nothing.
    """
    owned: dict[bytes, list[tuple[int, int]]] = {}
    previous = -1
    while (tail := press_manager.find(human, previous + 1)) >= 0:
        # No candidate can include a preceding conference's ownership trailer.
        lower = max(0, tail - _MAX_ITEM, previous + 1)
        previous = tail
        if tail + 34 > len(press_manager) or _u32(press_manager, tail + 13) != team_id:
            continue
        block = tail
        while (block := press_manager.rfind(b"\x08\x01", lower, block)) >= 0:
            if (
                block + 52 < tail
                and press_manager[block + 46 : block + 48] == b"\x0a\x00"
                and 1 <= _u32(press_manager, block + 42) <= _MAX_COUNT
            ):
                owned.setdefault(press_manager[block : block + 46], []).append((block, tail))
                break
    failures = []
    if not owned:
        return failures
    at = 0
    while (head := news.find(b"\xdc\x00", at)) >= 0:
        at = head + 2
        if head + 10 > len(news) or (not allow_pending and not _u32(news, head + 6)):
            continue
        try:
            article_date, article_slot = _stamp(news, head + 2)
            block, _, _ = _news_prefix(news, head, min(len(news), head + _MAX_ITEM))
        except _Unverified:
            continue
        for start, tail in owned.get(news[block : block + 46], ()):
            expected = block + tail - start
            if (
                expected + 17 <= len(news)
                and news[expected : expected + 8] == human
                and _u32(news, expected + 13) == team_id
            ):
                continue  # The normal trailer scan already handles this news copy.
            if news[block:expected] != press_manager[start:tail]:
                continue
            try:
                day, slot = _stamp(news, block + 38)
            except _Unverified:
                continue
            if day == article_date and slot <= article_slot:
                failures.append(
                    UnreadableRecap(
                        press_manager[tail + 31],
                        day,
                        slot,
                        "retained news has a damaged ownership trailer",
                    )
                )
                break
    return failures


def read_recaps(
    news: bytes,
    reporter_outlets: Mapping[int, int],
    human_ref: int,
    team_id: int,
    press_manager: bytes,
    *,
    allow_pending: bool = False,
) -> tuple[list[Recap], list[UnreadableRecap]]:
    """Read owned completed items and report uncertain evidence for the same team.

    Enable pending articles and neutral descriptors only for the verified 27.2 profile.
    When an attributed copy lacks a valid clock, header or matching history block,
    callers cannot determine whether it was among the latest eligible conferences.
    """
    rows = []
    failures = []
    if not 0 < human_ref < _NO_ID or not 0 <= team_id < _NO_ID:
        return [], [UnreadableRecap(None, None, None, "unresolved manager or team")]
    human = struct.pack("<II", human_ref, human_ref)
    at = 0
    while (tail := news.find(human, at)) >= 0:
        at = tail + 1
        if tail + 17 > len(news) or _u32(news, tail + 13) != team_id:
            continue
        if tail + 34 > len(news) or news[tail + 12]:
            failures.append(UnreadableRecap(None, None, None, "invalid recap trailer"))
            continue
        result = _at_trailer(
            news,
            reporter_outlets,
            human_ref,
            team_id,
            press_manager,
            tail,
            allow_pending=allow_pending,
        )
        if isinstance(result, UnreadableRecap):
            failures.append(result)
        else:
            rows.append(result)
    failures.extend(
        _damaged_ownership(news, press_manager, human, team_id, allow_pending=allow_pending)
    )
    return rows, failures
