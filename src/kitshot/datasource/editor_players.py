"""Temporary fmsave #212 fallback for Pre-Game Editor player identities.

The opening header is the preceding person's identity. Recover this person's
Unique ID and personal fields only when its closing header has independent
object framing and a single validated person block inside that boundary.
"""

from __future__ import annotations

import logging
import struct
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

_HEADER = struct.Struct("<IIIB")
_ALLOCATED_MINIMUM = 2_000_000_000
_MISSING = 0xFFFFFFFF
# Observed lengths of the compact kind-7 and kind-8 objects in the two probe saves.
_COMPACT_LENGTHS = {7: (34, 38), 8: (112,)}
# The surrounding player window can span megabytes of non-player objects.
# Limit recovery to short, verified local layouts.
_MAX_RECORD_BYTES = 64 * 1024
_PERSON_FIELDS = (
    "name",
    "first_name",
    "last_name",
    "common_name",
    "full_name",
    "legal_name",
    "birth_date",
    "age",
    "nation_id",
    "second_nation_ids",
    "home_grown_nation_ids",
    "home_grown_club_uids",
    "home_grown_club_names",
    "personality",
    "trait_bits",
    "traits",
)


def _header(db: bytes, at: int, limit: int) -> tuple[int, int, int, int] | None:
    if at < 0 or at + _HEADER.size > limit:
        return None
    return _HEADER.unpack_from(db, at)


def _valid_ids(uid: int, random_id: int) -> bool:
    return _ALLOCATED_MINIMUM <= uid < _MISSING and 0 < random_id < _MISSING


def _compact_successors(
    db: bytes,
    at: int,
    ordinal: int,
    candidate_uid: int,
    kind: int,
    limit: int,
    next_player_header: int | None,
    next_player_ordinal: int,
) -> bool:
    """Confirm a compact object's exact span with sequential, independently framed headers."""
    compact_limit = next_player_header if next_player_header is not None else limit
    for length in _COMPACT_LENGTHS.get(kind, ()):
        following_at = at + length
        following = _header(db, following_at, limit)
        if following is None:
            continue
        index, uid, random_id, following_kind = following
        if index != ordinal + 1 or uid == candidate_uid:
            continue
        if following_at == next_player_header and following_kind in (2, 3):
            return True
        if (
            index >= next_player_ordinal
            or not _valid_ids(uid, random_id)
            or uid != random_id
            or following_kind not in _COMPACT_LENGTHS
        ):
            continue
        # A second exact span rules out stray copies of the ordinal in payload fields.
        for following_length in _COMPACT_LENGTHS[following_kind]:
            third_at = following_at + following_length
            third = _header(db, third_at, limit)
            if third is None:
                continue
            third_index, third_uid, third_random, third_kind = third
            if third_index != ordinal + 2 or third_uid in (candidate_uid, uid):
                continue
            if third_at == next_player_header and third_kind in (2, 3):
                return True
            if (
                third_index < next_player_ordinal
                and _valid_ids(third_uid, third_random)
                and third_uid == third_random
                and third_kind in _COMPACT_LENGTHS
                and third_at + min(_COMPACT_LENGTHS[third_kind]) <= compact_limit
            ):
                return True
    return False


def closing_header(db: bytes, records: Any, position: int) -> tuple[int, int] | None:
    """Return (closing offset, Unique ID) only for an unambiguous framed unequal pair."""
    layout = records.layout
    # Guard every offset used here as well as the build/schema/version at the caller.
    if (
        layout.pindex_offset,
        layout.uid_offset,
        layout.uid_copy_offset,
        layout.object_kind_offset,
        layout.decode_extent,
        layout.player_kinds,
        layout.allocated_uid_minimum,
    ) != (-19, -15, -11, -7, 122, (2, 3), _ALLOCATED_MINIMUM):
        return None

    offsets = records.record_offsets
    if not 0 <= position < len(offsets) or position in records.ambiguous_positions:
        return None
    start = offsets[position]
    ordinal = records.pindexes[position]
    opening_uid = records.uids[position]
    if (
        records.position_by_pindex.get(ordinal) != position
        or records.position_by_uid.get(opening_uid) != position
        or not 0 <= ordinal < _MISSING - 2
        or (position > 0 and offsets[position - 1] >= start)
    ):
        return None
    opening = _header(db, start + layout.pindex_offset, len(db))
    if (
        opening is None
        or opening[:2] != (ordinal, opening_uid)
        or opening_uid in (0, _MISSING)
        or opening[3] not in layout.player_kinds
        or not 0 <= start < start + layout.decode_extent <= len(db)
    ):
        return None

    next_position = position + 1
    boundary = len(db)
    next_player_header = None
    next_player_ordinal = _MISSING
    if next_position < len(offsets):
        next_start = offsets[next_position]
        next_player_ordinal = records.pindexes[next_position]
        boundary = next_start + layout.pindex_offset
        next_opening = _header(db, boundary, len(db))
        if (
            boundary < start + layout.decode_extent
            or next_start + layout.decode_extent > len(db)
            or next_player_ordinal <= ordinal
            or next_opening is None
            or next_opening[:2] != (records.pindexes[next_position], records.uids[next_position])
            or next_opening[3] not in layout.player_kinds
        ):
            return None
        if next_position not in records.ambiguous_positions:
            next_player_header = boundary

    limit = min(boundary, start + _MAX_RECORD_BYTES)
    # The next player's opening header can also be this player's closing header.
    scan_end = min(len(db), limit + _HEADER.size)
    header_limit = min(len(db), boundary + (_HEADER.size if next_player_header is not None else 0))
    needle = struct.pack("<I", ordinal + 1)
    at = start + layout.decode_extent
    found = None
    while (at := db.find(needle, at, scan_end)) != -1 and at <= limit:
        candidate = _header(db, at, header_limit)
        if candidate is not None:
            _, uid, random_id, kind = candidate
            if _valid_ids(uid, random_id) and (
                (at == next_player_header and kind in layout.player_kinds)
                or (
                    ordinal + 1 < next_player_ordinal
                    and _compact_successors(
                        db,
                        at,
                        ordinal + 1,
                        uid,
                        kind,
                        header_limit,
                        next_player_header,
                        next_player_ordinal,
                    )
                )
            ):
                if found is not None:
                    return None
                found = (at, uid, random_id)
        at += 1
    if found is None or found[1] in (opening_uid, found[2]):
        return None
    # The recovered UID may occur in the next indexed opening header itself,
    # but an additional opening claim at any other offset is ambiguous.
    claimed_position = records.position_by_uid.get(found[1])
    if (
        claimed_position is not None
        and offsets[claimed_position] + layout.pindex_offset != found[0]
    ) or any(records.uids[i] == found[1] for i in records.ambiguous_positions):
        return None
    return found[:2]


def recover_players(
    save: Any,
    players: Sequence[Any],
    reader_version: str,
    decoder_factory: Callable[[Any], tuple[Any, Any, type[Exception]]],
) -> Sequence[Any]:
    """Return a save-local replacement sequence, leaving the native table and cache alone."""
    info = save.info
    if (
        reader_version != "0.25.0"
        or info.game != "FM27"
        or info.build != "27.2.1+2536568"
        or getattr(info, "section_schemas", {}).get("game_db") != 4000
        or info.game_date is None
    ):
        return players
    missing = [p for p in players if p.unique_id is None]
    if not missing:
        return players

    context = save._context
    records = context.player_records()
    person_layout, decoder, reader_error = decoder_factory(save)
    if not person_layout.require_unique_candidate:
        return players
    native_ids = {p.unique_id for p in players if p.unique_id is not None}
    missing_uids = {p.uid for p in missing}
    raw_uid_counts = Counter(p.uid for p in players if p.uid in missing_uids)
    replacements = {}
    with context.section("game_db") as db:
        candidates = []
        for player in missing:
            position = records.position_by_uid.get(player.uid)
            if position is None or raw_uid_counts[player.uid] != 1:
                continue
            identity = closing_header(db, records, position)
            if identity is None:
                continue
            end, unique_id = identity
            if unique_id in native_ids:
                continue
            candidates.append((player, position, end, unique_id))
        counts = Counter(item[3] for item in candidates)
        for player, position, end, unique_id in candidates:
            if counts[unique_id] != 1:
                continue
            start = records.record_offsets[position] + person_layout.window_start_offset
            try:
                person = decoder.decode(db, start, end)
            except (reader_error, ValueError, struct.error):
                continue
            if (
                person is None
                or decoder.last_block_start is None
                or decoder.last_block_start + person_layout.trait_bits_offset_from_block_start
                < start
                or not person[0]
                or person[6] is None
                or person[7] is None
                or not 0 <= person[7] <= 100
                or person[8] == 0xFFFF
            ):
                continue
            replacements[player.uid] = replace(
                player, unique_id=unique_id, **dict(zip(_PERSON_FIELDS, person, strict=True))
            )
    if not replacements:
        return players
    logging.getLogger("kitshot").info("Recovered %d editor player identities", len(replacements))
    return tuple(replacements.get(p.uid, p) if p.unique_id is None else p for p in players)
