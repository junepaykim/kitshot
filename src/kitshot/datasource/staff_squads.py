"""FM27 team category from a team object, joined to the club table and staff contract."""

from __future__ import annotations

import re
import struct
from collections.abc import Mapping
from typing import Any

_BUILDS = {
    "27.0.0+2486695",
    "27.0.1+2503222",
    "27.1.0+2505117",
    "27.1.1+2511875",
    "27.2.0+2531741",
    "27.2.1+2536568",
}
# Team types named in the installed Editor's db enums.xml (tmty).
_EDITOR_TYPES = frozenset({0, 1, 3, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 30, 33, 36, 37})
_FOOTER = struct.Struct("<III")
_U32 = struct.Struct("<I")


def _name_start(db: bytes, end: int) -> int | None:
    """Walk back over a byte-counted UTF-8 name including its trailing NUL."""
    if end < 5 or db[end - 1] != 0:
        return None
    content = db.rfind(b"\0", max(0, end - 4098), end - 1) + 1
    if content < 4 or _U32.unpack_from(db, content - 4)[0] != end - 1 - content:
        return None
    try:
        db[content : end - 1].decode("utf-8")
    except UnicodeDecodeError:
        return None
    return content - 4


def team_category(db: bytes, ordinal: int, owner: int) -> tuple[int, int] | None:
    """Return (Editor team type, separate age byte) for a validated team footer."""
    after = ordinal + _FOOTER.size
    if ordinal < 20 or after >= len(db) or db[after] not in (10, 11):
        return None
    # The next object's opening tag frames this footer. Leave the last team unresolved.
    _, object_id, secondary_id = _FOOTER.unpack_from(db, ordinal)
    if object_id in (0, 0xFFFFFFFF) or secondary_id in (0, 0xFFFFFFFF):
        return None
    short_name = _name_start(db, ordinal)
    full_name = None if short_name is None else _name_start(db, short_name)
    if full_name is None or full_name < 10 or _U32.unpack_from(db, full_name - 4)[0] != owner:
        return None
    if db[full_name - 9] != 0:
        return None
    return db[full_name - 10], db[full_name - 7]


def own_team_types(db: bytes, owner: int, team_ids: set[int]) -> dict[int, int]:
    """Resolve each requested ordinal only when exactly one owned team object matches."""
    resolved = {}
    for team_id in team_ids:
        # Search for this ordinal first, skipping the many unrelated object markers.
        tag = re.escape(_U32.pack(team_id))
        pattern = re.compile(tag + rb"(?=.{8}[\x0a\x0b])", re.DOTALL)
        category = None
        start = 0
        while (match := pattern.search(db, start)) is not None:
            start = match.start() + 1
            evidence = team_category(db, match.start(), owner)
            if evidence is not None:
                if category is not None:
                    category = None
                    break
                category = evidence[0]
        if category in _EDITOR_TYPES:
            resolved[team_id] = category
    return resolved


def read_team_types(save: Any, club_uid: int) -> Mapping[int, int]:
    """Own sides only. A separately indexed affiliate belongs to its own club."""
    info = save.info
    if (
        info.game != "FM27"
        or info.build not in _BUILDS
        or getattr(info, "section_schemas", {}).get("game_db") != 4000
    ):
        return {}
    index = save._context.club_index()
    club = index.club_by_uid.get(club_uid)
    if club is None:
        return {}
    owners = [i for i, uid in index.uid_by_club_index.items() if uid == club_uid]
    team_ids = {
        t.team_id
        for t in club.teams
        if not t.is_affiliate
        and t.club_uid == club_uid
        and index.team_to_club.get(t.team_id) == (club_uid, t.slot)
    }
    if len(owners) != 1 or not team_ids:
        return {}
    with save._context.section("game_db") as db:
        return own_team_types(db, owners[0], team_ids)
