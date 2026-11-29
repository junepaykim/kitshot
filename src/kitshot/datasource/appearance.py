"""Read two FM27 appearance bytes beside a player's validated birthday in game_db."""

from __future__ import annotations

import struct
from datetime import date

_DATE = struct.Struct("<HH")
_NATION = struct.Struct("<H")
_CLOSING_HEADER = struct.Struct("<III")
_NATION_OFFSET = 14
_PERSONALITY_OFFSET = 22
_PERSONALITY_SIZE = 8


def player_colours(
    db: bytes,
    start: int,
    end: int,
    pindex: int,
    unique_id: int,
    birthday: date,
    nation_id: int,
    personality: bytes,
) -> tuple[int | None, int | None]:
    """(Hair, skin) only for a unique matching birthday, nation and personality.

    fmsave's validated player owns the window and supplies its closing person ID.
    This header may straddle a window boundary. Stop at its start to exclude any
    other person's data. Never reuse either colour if the identity is ambiguous.
    """
    if len(personality) != _PERSONALITY_SIZE or not 0 <= start < end <= len(db):
        return None, None
    closing = _CLOSING_HEADER.pack(pindex + 1, unique_id, unique_id)
    limit = db.find(closing, start, end + _CLOSING_HEADER.size - 1)
    if limit < 0:
        return None, None
    day = birthday.toordinal() - date(birthday.year, 1, 1).toordinal() + 1
    birth_word = _DATE.pack(day, birthday.year)
    position = start
    matched = None
    while (position := db.find(birth_word, position, limit)) >= 0:
        if (
            position + _PERSONALITY_OFFSET + _PERSONALITY_SIZE <= limit
            and _NATION.unpack_from(db, position + _NATION_OFFSET)[0] == nation_id
            and db.startswith(personality, position + _PERSONALITY_OFFSET)
        ):
            if matched is not None:
                return None, None
            matched = position
        position += 1
    if matched is None:
        return None, None
    hair, skin = db[matched + 6], db[matched + 8]
    return hair if 1 <= hair <= 18 else None, skin if skin <= 19 else None
