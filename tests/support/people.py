"""Made-up game database bytes and name pools for the people reader and save adapter."""

from __future__ import annotations

import struct
from datetime import date

from kitshot.datasource.people import (
    AGENT_TYPE,
    CLUB_PERSON_TYPE,
    FEMALE_NAME_FLAG,
    JOURNALIST_TYPE,
    MISSING,
    PRESS_OFFICER_ROLE,
)

FIRST = ["Jake", "Emma", "Lauren", "Andrea", "Andrea", "Andrea", "Sam"]


FEMALE = {1, 2, 3, 4}  # one "Andrea" is a man's entry, two are women's


SURNAMES = ["Diaz", "Collinson", "Youngs", "Rouse"]


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def name_table() -> bytes:
    rows = b"".join(
        u32(i)
        + struct.pack("<HH", 7, 1)
        + bytes([FEMALE_NAME_FLAG if i in FEMALE else 0])
        + b"\xff" * 3
        for i in range(len(FIRST))
    )
    return u32(len(FIRST)) + b"\xff\xff" + rows


def person(
    uid: int,
    kind: int,
    header: bytes,
    first: int,
    surname: int,
    *,
    born: date = date(1970, 10, 24),
    nation: int = 139,
    personality: bytes = bytes([10, 12, 5, 15, 9, 11, 7, 3]),
    copy: int | None = None,
) -> bytes:
    day = born.timetuple().tm_yday
    birth = struct.pack("<HH", day, born.year)
    after_birth = b"\xff" + bytes(9) + struct.pack("<H", nation) + bytes(6) + personality
    name_block = u32(first) + b"\0" + u32(surname) + b"\0" + u32(MISSING) + b"\0" + u32(0)
    return (
        u32(280_000 + uid % 1000)
        + u32(uid)
        + u32(copy if copy is not None else uid)
        + bytes([kind])
        + header
        + name_block
        + birth
        + after_birth
        + bytes(24)
    )


def journalist(uid: int, first: int, surname: int, *, outlet_ref: int = 0, **kw: object) -> bytes:
    header = b"\x01\x10\x0b" + u32(outlet_ref) + b"\x03"
    return person(uid, JOURNALIST_TYPE, header, first, surname, **kw)


def outlet(
    index: int,
    reporters: tuple[int, ...] = (),
    *,
    clubs: tuple[int, ...] = (),
    competitions: tuple[int, ...] = (),
    mapc: int = 1,
    nations: tuple[int, ...] = (42, 45),
    scope: int = 0,
) -> bytes:
    uid = u32(7500 + index)
    name = f"Média {index}".encode()
    return b"".join(
        (
            u32(index),
            uid,
            uid,
            b"\0",
            u32(len(name)),
            name,
            b"\x01",
            u32(2),
            bytes(2),
            bytes([7, 9]),
            u32(len(competitions)),
            b"".join(map(u32, competitions)),
            u32(91),
            u32(1),
            u32(81),
            u32(len(nations)),
            b"".join(map(u32, nations)),
            u32(31),
            u32(len(clubs)),
            b"".join(u32(c) * 2 for c in clubs),
            bytes([0, scope, 0, 0, 0, 0]),
            bytes([len(reporters)]),
            b"".join(map(u32, reporters)),
            u32(1),
            u32(73),
            bytes([mapc]),
        )
    )


def club_person(uid: int, club_index: int, role: int, first: int, surname: int) -> bytes:
    header = u32(club_index) + struct.pack("<H", role)
    return person(uid, CLUB_PERSON_TYPE, header, first, surname)


def manager_contacts(liaison: int, spokesperson: int, officer: int, *, gap: int = 94) -> bytes:
    first, adjacent, last = (u32(280_001 + uid % 1000) for uid in (liaison, spokesperson, officer))
    return first + bytes(gap - len(first)) + adjacent + last


def db() -> bytes:
    return (
        b"\x00" * 64
        + name_table()
        + b"\x00" * 40
        + outlet(0, (280913,), clubs=(1010, 10, 11), competitions=(7, 8, 9))
        + outlet(1, (280940,), mapc=0)
        + u32(2)  # the table's row count ends it
        + journalist(2002097912, 0, 0, outlet_ref=1)
        + b"\x05" * 7
        + journalist(2002097939, 1, 1, nation=140, outlet_ref=2)
        + journalist(2002097949, 2, 2, copy=1)  # the ID's two copies differ: not a record
        + journalist(2002097950, 2, 2, born=date(2030, 1, 1))  # born after the game year
        + journalist(2002097951, 2, 2, personality=bytes([30] * 8))  # not a personality
        + journalist(2002097912, 0, 0)  # the same person again: kept once
        + club_person(2002070998, 12666, 56, 6, 3)
        + club_person(2002070999, 12666, PRESS_OFFICER_ROLE, 2, 3)
        + club_person(2002071000, 12666, 54, 0, 0)  # adjacent record has a different name
        + club_person(2002076999, 99, PRESS_OFFICER_ROLE, 1, 3)  # another club's
        + club_person(2002078000, MISSING, 82, 6, 2)
        + b"\x00" * 300
    )


SIZES = {"start": 0, "first_names": len(FIRST), "surnames": len(SURNAMES), "latest_year": 2026}


def first_at(i: int) -> str | None:
    return FIRST[i] if 0 <= i < len(FIRST) else None


def surname_at(i: int) -> str | None:
    return SURNAMES[i] if 0 <= i < len(SURNAMES) else None


def common_at(i: int) -> str | None:
    return None


def agent(
    uid: int,
    first: int,
    surname: int,
    *,
    status: int = 1,
    clients: tuple[int, ...] = (),
    history: tuple[tuple[int, int], ...] = (),
    **kw: object,
) -> bytes:
    header = (
        bytes([status])
        + bytes([7, 3, 15, 5, 10, 1])
        + u32(2026 << 16 | 200)
        + u32(139)
        + u32(len(clients))
        + b"".join(map(u32, clients))
        + u32(len(history))
        + b"".join(struct.pack("<II", *pair) for pair in history)
        + bytes([int(bool(clients))])
    )
    return person(uid, AGENT_TYPE, header, first, surname, **kw)


def agent_manager(*uids: int) -> bytes:
    refs = tuple(280_001 + uid % 1000 for uid in uids)
    return bytes(8) + u32(len(refs)) + b"".join(map(u32, refs)) + bytes(4)


def agent_fixture() -> tuple[bytes, bytes]:
    """A contiguous type-18 block just before the first existing type-6 journalist."""
    previous = person(2002097908, 4, bytes(8), 0, 0)
    agents = b"".join(
        (
            agent(2002097909, 0, 0, clients=(21, 91, 47, 13, 99)),
            agent(
                2002097910,
                1,
                1,
                status=2,
                clients=(61,),
                history=((2026 << 16 | 18, 2_000_300_100), (2025 << 16 | 300, 37)),
            ),
            agent(2002097911, 2, 2, status=3),
        )
    )
    data = db()
    at = data.index(journalist(2002097912, 0, 0, outlet_ref=1))
    return data[:at] + previous + agents + data[at:], agent_manager(2002097911)
