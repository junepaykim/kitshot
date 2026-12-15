from contextlib import nullcontext
from datetime import date
from struct import pack
from types import SimpleNamespace as NS

import pytest

from kitshot.core.records import Personality
from kitshot.datasource.appearance import player_colours
from kitshot.datasource.fmsave_source import read_player_colours

BIRTHDAY = date(2004, 2, 29)
PERSONALITY = bytes(range(1, 9))
HEADER = pack("<III", 31, 5678, 5678)


def person(hair: int = 8, skin: int = 0) -> bytes:
    data = bytearray(30)
    data[:4] = pack("<HH", 60, 2004)
    data[6], data[8], data[14] = hair, skin, 7
    data[22:30] = PERSONALITY
    return bytes(data)


@pytest.mark.parametrize(
    ("db", "expected"),
    [
        (person() + HEADER, (8, 0)),
        (person(18, 19) + HEADER, (18, 19)),
        (person(0, 19) + HEADER, (None, 19)),
        (person(255, 12) + HEADER, (None, 12)),
        (person(7, 255) + HEADER, (7, None)),
        (person() + person() + HEADER, (None, None)),
        (person() + pack("<III", 31, 5679, 5679), (None, None)),
        (HEADER + person(), (None, None)),
        (person()[:-1] + HEADER, (None, None)),
    ],
)
def test_player_colours(db: bytes, expected: tuple[int | None, int | None]) -> None:
    assert player_colours(db, 0, len(db), 30, 5678, BIRTHDAY, 7, PERSONALITY) == expected


@pytest.mark.parametrize(
    "build",
    [
        "27.0.0+2486695",
        "27.0.1+2503222",
        "27.1.0+2505117",
        "27.1.1+2511875",
        "27.2.0+2531741",
        "27.2.1+2536568",
    ],
)
def test_read_selected_players_in_unrelated_order_with_partial_or_ambiguous_records(
    build: str,
) -> None:
    first = person(18, 19) + pack("<III", 21, 4567, 4567)
    second = person(15, 0) + HEADER
    db = first + second
    records = NS(
        position_by_uid={6001: 0, 7500: 1},
        pindexes=[20, 30],
        record_offsets=[0, len(first)],
    )
    source = NS(
        info=NS(game="FM27", build=build, section_schemas={"game_db": 4000}),
        _context=NS(section=lambda name: nullcontext(db), player_records=lambda: records),
    )
    fields = {"birth_date": BIRTHDAY, "nation_id": 7, "personality": Personality(*PERSONALITY)}
    a = NS(uid=6001, unique_id=4567, **fields)
    b = NS(uid=7500, unique_id=5678, **fields)
    assert read_player_colours(source, [b, a]) == {6001: (18, 19), 7500: (15, 0)}
    assert read_player_colours(source, [b]) == {7500: (15, 0)}
    # The reader omits ambiguous UIDs from its lookup, but retains their record offsets.
    del records.position_by_uid[7500]
    assert read_player_colours(source, [a, b]) == {6001: (18, 19)}
    a.unique_id = 4568
    assert read_player_colours(source, [a]) == {}
    a.unique_id = 4567
    a.birth_date = None
    assert read_player_colours(source, [a]) == {}
    a.birth_date = BIRTHDAY
    a.nation_id = 6
    assert read_player_colours(source, [a]) == {}
    a.nation_id = 7
    a.personality = Personality(*reversed(PERSONALITY))
    assert read_player_colours(source, [a]) == {}
    a.personality = Personality(*PERSONALITY)
    source.info.section_schemas["game_db"] = 4001
    assert read_player_colours(source, [a]) == {}
    source.info.section_schemas["game_db"] = 4000
    source.info.build = "27.2.1+2536569"
    assert read_player_colours(source, [a, b]) == {}
