"""Synthetic closing-header framing regressions for the temporary editor-player reader."""

from __future__ import annotations

import struct
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from fmsave._layouts import PlayerRecordLayout, find_layout

from kitshot.datasource.editor_players import closing_header

LAYOUT = find_layout(PlayerRecordLayout, "game_db", 4000, "27.2.1+2536568").layout
START = 256
NEXT = 3000
PINDEX = 1234
OPENING = 2_001_000_020
UID = 2_008_002_372
RANDOM = 715_508_591


def header(db: bytearray, at: int, ordinal: int, uid: int, random_id: int, kind: int) -> None:
    struct.pack_into("<IIIB", db, at, ordinal, uid, random_id, kind)


def fixture(*, kind: int = 7, length: int = 38, closing: int = 1150):
    db = bytearray(NEXT + 200)
    header(db, START - 19, PINDEX, OPENING, 199, 2)
    header(db, NEXT - 19, PINDEX + 90, UID + 300, UID + 300, 2)
    compact_chain(db, closing, UID, RANDOM, kind, length)
    # The record locator has already validated the opening player's body.
    records = NS(
        layout=LAYOUT,
        record_offsets=[START, NEXT],
        pindexes=[PINDEX, PINDEX + 90],
        uids=[OPENING, UID + 300],
        ambiguous_positions=frozenset(),
        position_by_pindex={PINDEX: 0, PINDEX + 90: 1},
        position_by_uid={OPENING: 0, UID + 300: 1},
    )
    return db, records


def compact_chain(db: bytearray, at: int, uid: int, random_id: int, kind: int, length: int):
    header(db, at, PINDEX + 1, uid, random_id, kind)
    header(db, at + length, PINDEX + 2, UID + 41, UID + 41, kind)
    header(db, at + 2 * length, PINDEX + 3, UID + 90, UID + 90, kind)


@pytest.mark.parametrize(("kind", "length", "at"), [(7, 38, 1150), (7, 34, 756), (8, 112, 696)])
def test_closing_header_requires_framing_and_uses_unique_id(
    kind: int, length: int, at: int
) -> None:
    db, records = fixture(kind=kind, length=length, closing=at)
    # The same ordinal occurs in unrelated contract fields and other payloads.
    header(db, START + 180, PINDEX + 1, 10, 0, 7)
    header(db, START + 240, PINDEX + 1, UID + 400, RANDOM, 7)
    assert closing_header(bytes(db), records, 0) == (at, UID)


def test_two_competing_framed_headers_fail_closed() -> None:
    db, records = fixture()
    compact_chain(db, 1500, UID + 400, RANDOM + 1, 8, 112)
    assert closing_header(bytes(db), records, 0) is None


@pytest.mark.parametrize(
    "damage", ["opening", "truncated", "next_boundary", "successor", "third", "kind"]
)
def test_reject_invalid_person_boundaries(damage: str) -> None:
    db, records = fixture()
    if damage == "opening":
        header(db, START - 19, PINDEX + 1, OPENING, RANDOM, 2)
    elif damage == "truncated":
        del db[1160:]
        records.record_offsets = [START]
    elif damage == "next_boundary":
        records.record_offsets[1] = 100
    elif damage == "successor":
        db[1150 + 38] ^= 1
    elif damage == "third":
        db[1150 + 76] ^= 1
    elif damage == "kind":
        db[1150 + 12] = 5
    assert closing_header(bytes(db), records, 0) is None


@pytest.mark.parametrize("random_id", [0, UID, 0xFFFFFFFF])
def test_reserved_or_equal_id_pairs_are_not_recovery_candidates(random_id: int) -> None:
    db, records = fixture()
    header(db, 1150, PINDEX + 1, UID, random_id, 7)
    assert closing_header(bytes(db), records, 0) is None


def test_layout_and_ambiguous_record_are_not_supported() -> None:
    db, records = fixture()
    records.layout = replace(LAYOUT, pindex_offset=-20)
    assert closing_header(bytes(db), records, 0) is None
    records.layout = LAYOUT
    records.ambiguous_positions = frozenset({0})
    assert closing_header(bytes(db), records, 0) is None


def test_immediately_following_player_supplies_boundary() -> None:
    db, records = fixture()
    db[1150 : 1150 + 13] = bytes(13)
    header(db, NEXT - 19, PINDEX + 1, UID, RANDOM, 3)
    records.pindexes[1] = PINDEX + 1
    records.position_by_pindex = {PINDEX: 0, PINDEX + 1: 1}
    records.uids[1] = UID
    records.position_by_uid = {OPENING: 0, UID: 1}
    assert closing_header(bytes(db), records, 0) == (NEXT - 19, UID)
    records.ambiguous_positions = frozenset({1})
    assert closing_header(bytes(db), records, 0) is None


@pytest.mark.parametrize("next_ordinal_delta", [1, 2, 3])
def test_compact_chain_must_not_contradict_next_indexed_player(next_ordinal_delta: int) -> None:
    db, records = fixture()
    # Low database Unique IDs cannot themselves be recovered by this helper,
    # but the indexed header still defines the physical ordinal boundary.
    low_uid = 85139014
    next_ordinal = PINDEX + next_ordinal_delta
    header(db, NEXT - 19, next_ordinal, low_uid, low_uid, 2)
    records.pindexes[1] = next_ordinal
    records.position_by_pindex = {PINDEX: 0, next_ordinal: 1}
    records.uids[1] = low_uid
    records.position_by_uid = {OPENING: 0, low_uid: 1}
    assert closing_header(bytes(db), records, 0) is None


@pytest.mark.parametrize("next_ordinal_delta", [2, 3])
def test_compact_chain_can_end_exactly_at_low_id_player(next_ordinal_delta: int) -> None:
    db, records = fixture()
    low_uid = 85139014
    next_ordinal = PINDEX + next_ordinal_delta
    next_header = 1150 + 38 * (next_ordinal_delta - 1)
    header(db, next_header, next_ordinal, low_uid, low_uid, 2)
    records.record_offsets[1] = next_header + 19
    records.pindexes[1] = next_ordinal
    records.position_by_pindex = {PINDEX: 0, next_ordinal: 1}
    records.uids[1] = low_uid
    records.position_by_uid = {OPENING: 0, low_uid: 1}
    assert closing_header(bytes(db), records, 0) == (1150, UID)
