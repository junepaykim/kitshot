"""Save readers for gender, journalists, agents and club contacts.

Experimental readers over the decompressed game database (`game_db`) of an FM27 save, found by
reading copies of three careers' saves. See the journalist and press officer reader notes:
docs/research/fm-save-and-data.md#journalist--press-officer-reader-2026-11-13-updated-2026-11-29.
The readers take the documented bytes and name lookups and return plain values, so they are
tested on made-up bytes. The fmsave adapter hands them the real ones. Nothing here imports fmsave.

**Gender.** A person's record holds no gender. Their first name does: the game database keeps
one row per first-name entry, and a flag in it marks the women's names (the same text, say
"Andrea", has separate entries for men and women). The table is `count` rows of 12 bytes,
indexed by first-name ID, right after the count and two 0xFF bytes:

    [count u32][ff ff] then per entry: [ID u32][u16][u16][flags u8][3 bytes]

Bit 0x04 of `flags` is set on every first name of the women's players in a save with women's
football loaded and on none of the men's (28,660 names in the first-name pool check cited above).

**Journalists** are person records of type 6, **club people** are records of type 8:

    [local ID u32][unique ID u32][unique ID u32][type u8][header][name block]

The header is 8 bytes for a journalist; for a club person it is the club's index u32 (its
place in the game database's club table) and a role u16. Press officers have role 52. The
manager's personal assistant has role 82 and an unset club index (0xFFFFFFFF). The name block
is the players' (first, surname and common name IDs, each followed by a zero byte; the
legal name's length and text), then the birth date (day of year and year, as fmsave reads
them), the save-local nation ID as a u16 at 14 bytes past it, and eight personality bytes from
1 to 20 at 22. The repeated unique ID, a known name, a valid birth date and the personality
run together tell a record from chance bytes. FM27 shows journalists, press officers and
both support contacts under the next ID (`PersonRecord.game_unique_id`).

**Media outlets.** A journalist's local ID plus one is their reporter reference. At offset
3 of their header is the outlet index plus one (zero for no outlet). The outlet rows are
contiguous before the journalists and followed by a u32 equal to their count (all three
checked saves). Their reporter lists provide both the search anchor and a cross-check of the
table, without scanning the database for possible row headers.
"""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, timedelta

U32 = struct.Struct("<I")
U16 = struct.Struct("<H")
MISSING = 0xFFFFFFFF

NAME_ROW_BYTES = 12
FLAGS_OFFSET_IN_ROW = 8
FEMALE_NAME_FLAG = 0x04

AGENT_TYPE = 18
AGENT_UID_FLOOR = 2_000_000_000
# Both observed type-18 blocks follow type-4 records and precede type-6 journalists.
_BEFORE_AGENTS_TYPE = 4

JOURNALIST_TYPE = 6
JOURNALIST_HEADER_BYTES = 8
CLUB_PERSON_TYPE = 8
CLUB_PERSON_HEADER_BYTES = 6
PRESS_OFFICER_ROLE = 52
PLAYER_LIAISON_ROLE = 54
SUPPORTER_SPOKESPERSON_ROLE = 56
PERSONAL_ASSISTANT_ROLE = 82

_SUPPORT_TRIO_ROLES = frozenset(
    {PRESS_OFFICER_ROLE, PLAYER_LIAISON_ROLE, SUPPORTER_SPOKESPERSON_ROLE}
)
# From the liaison reference to the adjacent spokesperson and press officer references.
_LIAISON_REFERENCE_GAPS = (94, 122)

# From the birth date: the save-local nation ID, then the personality run.
NATION_OFFSET = 14
PERSONALITY_OFFSET = 22
PERSONALITY_BYTES = 8
LEGAL_NAME_MAX = 80
EARLIEST_YEAR = 1901

type NameAt = Callable[[int], str | None]
"""A name pool's lookup: the text at an ID, or None for a missing or blank entry."""


def first_name_flags(db: bytes, count: int, *, checks: int = 64) -> bytes | None:
    """The flags byte of every first-name entry, indexed by first-name ID; None if not found.

    `count` is how many first names the save's pool holds. Each match of the table's start is
    checked at `checks` rows spread over the table, which must hold their own IDs.
    """
    if count <= 0:
        return None
    needle = U32.pack(count) + b"\xff\xff" + U32.pack(0)
    sample = sorted({(count - 1) * k // checks for k in range(checks + 1)})
    at = -1
    while (at := db.find(needle, at + 1)) >= 0:
        start = at + 6
        end = start + NAME_ROW_BYTES * count
        if end > len(db):
            return None
        if all(U32.unpack_from(db, start + NAME_ROW_BYTES * i)[0] == i for i in sample):
            return bytes(db[start + FLAGS_OFFSET_IN_ROW : end : NAME_ROW_BYTES])
    return None


def name_is_female(flags: bytes, first_name_id: int) -> bool | None:
    """Whether a first-name entry is a woman's name; None for no name or one out of range."""
    if not 0 <= first_name_id < len(flags):
        return None
    return bool(flags[first_name_id] & FEMALE_NAME_FLAG)


def female_by_text(
    wanted: Iterable[str], first_name: NameAt, flags: bytes, *, unambiguous_only: bool = False
) -> dict[str, bool]:
    """For each wanted first name, as text, whether most of its entries are women's names.

    For people fmsave reads (staff) only the text of the first name is known, and a text can
    have entries of both kinds. The entries are counted, not the people using them: ties count
    as a man's name. With unambiguous_only, a text with conflicting flags is left out
    along with missing entries.
    """
    want = set(wanted)
    counts: dict[str, Counter[bool]] = {}
    if not want:
        return {}
    for i in range(len(flags)):
        text = first_name(i)
        if text in want:
            counts.setdefault(text, Counter())[bool(flags[i] & FEMALE_NAME_FLAG)] += 1
    return {
        text: c[True] > c[False]
        for text, c in counts.items()
        if not unambiguous_only or len(c) == 1
    }


@dataclass(frozen=True, slots=True)
class PersonRecord:
    """A journalist's, agent's or club person's record, as stored."""

    unique_id: int
    person_type: int
    first_name_id: int
    surname_id: int
    common_name_id: int
    birth_date: date
    nation_id: int
    club_index: int | None
    """Club people: the club's index in the game database's club table."""
    role: int | None
    """Club people: their role, PRESS_OFFICER_ROLE for the press officer."""
    local_id: int
    outlet_ref: int | None
    position: int
    """Byte offset of the local ID, the start of this record."""

    @property
    def game_unique_id(self) -> int:
        """FM27's identity and portrait ID for this person.

        FM27 confirms +1 for journalists and press officers. In Colchester on FM27 27.2.1,
        the in-game UID and portrait resource lookup also confirmed +1 for both support
        contacts. The offset is still inferred for the personal assistant.
        """
        # FEAT-032: agents use the next UID by analogy with the adjacent type-6 and
        # type-8 blocks. AC5 must verify +1 versus +0 and live numeric/r- portrait lookup.
        if self.person_type in (JOURNALIST_TYPE, AGENT_TYPE) or (
            self.person_type == CLUB_PERSON_TYPE
            and (self.role in _SUPPORT_TRIO_ROLES or self.role == PERSONAL_ASSISTANT_ROLE)
        ):
            return self.unique_id + 1
        return self.unique_id


@dataclass(frozen=True, slots=True)
class AgentRecord:
    person: PersonRecord
    status: int
    clients1: tuple[int, ...]
    """Current client refs, stored as player pindex plus one."""
    history: tuple[tuple[int, int], ...]
    """Past client records as (packed date, player UID) pairs."""
    intermediary: bool


def agent_manager_refs(manager: bytes) -> frozenset[int] | None:
    """The agent_manager section identifies intermediaries by local ID plus one."""
    if len(manager) < 12:
        return None
    count = U32.unpack_from(manager, 8)[0]
    end = 12 + count * 4
    # The checked schema has a final zero word; also accept the counted list on its own.
    if end > len(manager) or manager[end:] not in (b"", bytes(4)):
        return None
    refs = frozenset(r[0] for r in struct.iter_unpack("<I", manager[12:end]))
    if len(refs) != count or 0 in refs or MISSING in refs:
        return None
    return refs


def _agent_at(
    db: bytes,
    pos: int,
    end: int,
    intermediary_refs: frozenset[int],
    *,
    first_names: int,
    surnames: int,
    common_names: int,
    latest_year: int,
) -> AgentRecord | None:
    """Read one candidate, bounded by the next consecutive person header.

    After the common type-18 header, c1 client refs are u32 and c2 history rows
    are pairs of u32. The variable tail after the personality includes further data
    we need not interpret.
    """
    if end - pos < 37 + 19 + PERSONALITY_OFFSET + PERSONALITY_BYTES:
        return None
    local, uid, copy = struct.unpack_from("<III", db, pos)
    if db[pos + 12] != AGENT_TYPE or uid != copy or not AGENT_UID_FLOOR <= uid < 2**31:
        return None
    status = db[pos + 13]
    if status > 3:
        return None
    c1 = U32.unpack_from(db, pos + 28)[0]
    c2_at = pos + 32 + 4 * c1
    if c2_at + 4 > end:
        return None
    c2 = U32.unpack_from(db, c2_at)[0]
    flag_at = c2_at + 4 + 8 * c2
    q = flag_at + 1
    if q + 19 + PERSONALITY_OFFSET + PERSONALITY_BYTES > end or db[flag_at] > 2:
        return None
    if db[q + 4] or db[q + 9] or db[q + 14]:
        return None
    first, surname, common = (U32.unpack_from(db, q + k)[0] for k in (0, 5, 10))
    if not (
        (first < first_names or first == MISSING)
        and (surname < surnames or surname == MISSING)
        and (common < common_names or common == MISSING)
        and (first != MISSING or surname != MISSING)
    ):
        return None
    legal = U32.unpack_from(db, q + 15)[0]
    birth_at = q + 19 + legal
    if legal > LEGAL_NAME_MAX or birth_at + PERSONALITY_OFFSET + PERSONALITY_BYTES > end:
        return None
    birth = _birth(db, birth_at, latest_year)
    if birth is None or not all(
        1 <= b <= 20
        for b in db[
            birth_at + PERSONALITY_OFFSET : birth_at + PERSONALITY_OFFSET + PERSONALITY_BYTES
        ]
    ):
        return None
    clients = tuple(r[0] for r in struct.iter_unpack("<I", db[pos + 32 : c2_at]))
    history = tuple(struct.iter_unpack("<II", db[c2_at + 4 : flag_at]))
    intermediary = local + 1 in intermediary_refs
    if len(set(clients)) != c1 or 0 in clients or MISSING in clients or (intermediary and c1 != 0):
        return None
    person = PersonRecord(
        unique_id=uid,
        person_type=AGENT_TYPE,
        first_name_id=first,
        surname_id=surname,
        common_name_id=common,
        birth_date=birth,
        nation_id=U16.unpack_from(db, birth_at + NATION_OFFSET)[0],
        club_index=None,
        role=None,
        local_id=local,
        outlet_ref=None,
        position=pos,
    )
    return AgentRecord(person, status, clients, history, intermediary)


def _agent_neighbor(db: bytes, pos: int, step: int, start: int) -> int:
    """The nearest header with the consecutive local and stored UIDs, or -1."""
    local, uid = struct.unpack_from("<II", db, pos)
    local += step
    uid += step
    if not (0 <= local < MISSING and 0 <= uid < MISSING):
        return -1
    needle = struct.pack("<III", local, uid, uid)
    if step < 0:
        return db.rfind(needle, start, pos)
    return db.find(needle, pos + 13)


def _agent_chain(
    db: bytes,
    anchor: int,
    refs: frozenset[int],
    start: int,
    **sizes: int,
) -> list[AgentRecord] | None:
    # First find the start, then parse forward with the next header as the record's
    # bound. Both known adjacent person types must be present to establish completeness.
    pos = anchor
    while (previous := _agent_neighbor(db, pos, -1, start)) >= 0:
        kind = db[previous + 12]
        if kind == _BEFORE_AGENTS_TYPE:
            break
        if kind != AGENT_TYPE:
            return None
        pos = previous
    if previous < 0:
        return None
    rows = []
    while (following := _agent_neighbor(db, pos, 1, start)) >= 0 and following + 12 < len(db):
        if (row := _agent_at(db, pos, following, refs, **sizes)) is None:
            return None
        rows.append(row)
        kind = db[following + 12]
        if kind == JOURNALIST_TYPE:
            break
        if kind != AGENT_TYPE:
            return None
        pos = following
    else:
        return None
    if {r.person.local_id + 1 for r in rows if r.intermediary} != refs:
        return None
    return rows


def agents(
    db: bytes,
    manager: bytes,
    *,
    start: int,
    first_names: int,
    surnames: int,
    common_names: int,
    latest_year: int,
) -> list[AgentRecord] | None:
    """Read a complete type-18 block from a known intermediary reference.

    Both checked saves store the entire generated agent block with consecutive local
    and stored UIDs, adjacent to other person types. A missing boundary, malformed
    record or non-reciprocal manager link makes the read incomplete rather than
    silently dropping agents.
    """
    refs = agent_manager_refs(manager)
    if not refs:
        return None  # no manager anchor to establish complete membership
    needle = U32.pack(min(refs) - 1)
    pos = start - 1
    found = None
    while (pos := db.find(needle, pos + 1)) >= 0 and pos + 12 < len(db):
        if db[pos + 12] != AGENT_TYPE or db[pos + 4 : pos + 8] != db[pos + 8 : pos + 12]:
            continue
        uid = U32.unpack_from(db, pos + 4)[0]
        if not AGENT_UID_FLOOR <= uid < 2**31:
            continue
        rows = _agent_chain(
            db,
            pos,
            refs,
            start,
            first_names=first_names,
            surnames=surnames,
            common_names=common_names,
            latest_year=latest_year,
        )
        if rows is not None:
            if found is not None:
                return None  # ambiguous complete blocks
            found = rows
    return found


def _birth(db: bytes, at: int, latest_year: int) -> date | None:
    packed, year = struct.unpack_from("<HH", db, at)
    if packed >> 9:
        return None
    day = packed & 0x1FF
    if not (EARLIEST_YEAR <= year <= latest_year and 1 <= day <= 366):
        return None
    born = date(year, 1, 1) + timedelta(days=day - 1)
    return born if born.year == year else None


def scan_people(
    db: bytes,
    person_type: int,
    header_bytes: int,
    *,
    start: int,
    first_names: int,
    surnames: int,
    latest_year: int,
) -> Iterator[PersonRecord]:
    """Every record of one person type from `start` on, in stored order.

    `first_names` and `surnames` are the pools' sizes; `latest_year` the in-game year, the
    latest a birth date may fall in.
    """
    type_byte = bytes([person_type])
    tail = header_bytes + 1 + 19 + PERSONALITY_OFFSET + PERSONALITY_BYTES
    end = len(db) - tail - LEGAL_NAME_MAX
    pos = max(start, 12) - 1
    while (pos := db.find(type_byte, pos + 1)) >= 0 and pos < end:
        if db[pos - 8 : pos - 4] != db[pos - 4 : pos]:
            continue
        unique_id = U32.unpack_from(db, pos - 4)[0]
        if not 1 <= unique_id < 2**31:
            continue
        q = pos + 1 + header_bytes
        if db[q + 4] or db[q + 9] or db[q + 14]:
            continue
        first, surname, common = (U32.unpack_from(db, q + k)[0] for k in (0, 5, 10))
        if not (
            (first < first_names or first == MISSING)
            and (surname < surnames or surname == MISSING)
            and (first != MISSING or surname != MISSING)
        ):
            continue
        legal = U32.unpack_from(db, q + 15)[0]
        if legal > LEGAL_NAME_MAX:
            continue
        p = q + 19 + legal
        born = _birth(db, p, latest_year)
        if born is None:
            continue
        run = db[p + PERSONALITY_OFFSET : p + PERSONALITY_OFFSET + PERSONALITY_BYTES]
        if not all(1 <= b <= 20 for b in run):
            continue
        club_index = role = None
        if person_type == CLUB_PERSON_TYPE:
            club_index = U32.unpack_from(db, pos + 1)[0]
            role = U16.unpack_from(db, pos + 5)[0]
        yield PersonRecord(
            unique_id=unique_id,
            person_type=person_type,
            first_name_id=first,
            surname_id=surname,
            common_name_id=common,
            birth_date=born,
            nation_id=U16.unpack_from(db, p + NATION_OFFSET)[0],
            club_index=club_index,
            role=role,
            local_id=U32.unpack_from(db, pos - 12)[0],
            outlet_ref=U32.unpack_from(db, pos + 4)[0] if person_type == JOURNALIST_TYPE else None,
            position=pos - 12,
        )


def journalists(
    db: bytes, *, start: int, first_names: int, surnames: int, latest_year: int
) -> list[PersonRecord]:
    """Every journalist in the save, each unique ID once (the first record wins)."""
    seen: set[int] = set()
    out = []
    for r in scan_people(
        db,
        JOURNALIST_TYPE,
        JOURNALIST_HEADER_BYTES,
        start=start,
        first_names=first_names,
        surnames=surnames,
        latest_year=latest_year,
    ):
        if r.unique_id not in seen:
            seen.add(r.unique_id)
            out.append(r)
    return out


@dataclass(frozen=True, slots=True)
class Outlet:
    index: int
    unique_id: int
    competitions: tuple[int, ...]
    clubs: tuple[int, ...]
    reporter_refs: tuple[int, ...]
    attends_press_conferences: bool
    nations: tuple[int, ...] = ()
    scope: int = 0
    unresolved_coverage: bool = False


@dataclass(frozen=True, slots=True)
class _OutletRow:
    outlet: Outlet
    start: int
    reporters_at: int
    end: int


def _outlet_at(db: bytes, start: int, limit: int) -> _OutletRow | None:
    """Parse a candidate up to the first journalist, checking every variable-size field."""
    at = start

    def count(maximum: int) -> int:
        nonlocal at
        value = U32.unpack_from(db, at)[0]
        at += 4
        if value > maximum:
            raise ValueError
        return value

    def ids(n: int) -> tuple[int, ...]:
        nonlocal at
        values = struct.unpack_from(f"<{n}I", db, at)
        at += 4 * n
        return values

    try:
        index, uid, copy, marker = struct.unpack_from("<IIIB", db, at)
        if not uid or uid != copy or marker:
            return None
        at += 13
        length = count(250)
        db[at : at + length].decode("utf-8")
        at += length + 1
        types = count(16)
        at += 2 + types
        competitions = ids(count(200))
        at += 4
        n1 = count(500)
        at += 4 * n1
        nations = ids(count(500))
        at += 4
        pairs = ids(2 * count(2000))
        # Both fields must agree to establish coverage. The counted pair still
        # occupies the same space when its club association is unresolved.
        clubs = tuple(a for a, b in zip(pairs[::2], pairs[1::2]) if a == b)
        scope = db[at + 1]
        at += 6
        reporters = db[at]
        at += 1
        reporters_at = at
        refs = ids(reporters)
        linked = count(100)
        at += 4 * linked
        if at >= limit or db[at] > 1:
            return None
        outlet = Outlet(
            index,
            uid,
            competitions,
            clubs,
            refs,
            bool(db[at]),
            nations,
            scope,
            unresolved_coverage=len(clubs) != len(pairs) // 2,
        )
        return _OutletRow(outlet, start, reporters_at, at + 1)
    except (IndexError, ValueError, struct.error):
        return None


def _preceding_candidates(db: bytes, before: int, index: int, limit: int) -> Iterator[_OutletRow]:
    """Only try this row's index in the preceding 64 KiB, nearest first."""
    needle = U32.pack(index)
    lower = max(0, before - 65536)
    end = before
    while (pos := db.rfind(needle, lower, end)) >= 0:
        if row := _outlet_at(db, pos, limit):
            yield row
        end = pos + 3  # Include overlapping index bytes.


def _outlet_chain(db: bytes, anchor: _OutletRow, limit: int) -> list[Outlet] | None:
    rows = [anchor.outlet]
    start = anchor.start
    for index in range(anchor.outlet.index - 1, -1, -1):
        previous = next(
            (r for r in _preceding_candidates(db, start, index, start) if r.end == start), None
        )
        if previous is None:
            return None
        rows.append(previous.outlet)
        start = previous.start
    rows.reverse()
    at = anchor.end
    while (row := _outlet_at(db, at, limit)) is not None:
        if row.outlet.index != len(rows):
            return None
        rows.append(row.outlet)
        at = row.end
    # The rows end with their count. Rows past the anchor have no linked reporter, so this
    # end marker is their only check.
    if at + 4 > limit or U32.unpack_from(db, at)[0] != len(rows):
        return None
    return rows


def media_sources(
    db: bytes, journalists_with_positions: Iterable[PersonRecord]
) -> list[Outlet] | None:
    """Walk the media table from the highest linked outlet. None means unreadable."""
    journalists = list(journalists_with_positions)
    linked = [(j.outlet_ref - 1, j.local_id + 1) for j in journalists if j.outlet_ref]
    if not linked:
        return None
    index, ref = max(linked)
    if ref > MISSING:
        return None
    limit = min(j.position for j in journalists)
    needle = U32.pack(ref)
    pos = -1
    while (pos := db.find(needle, pos + 1, limit)) >= 0:
        for anchor in _preceding_candidates(db, pos, index, limit):
            offset = pos - anchor.reporters_at
            if offset < 0 or offset % 4 or offset // 4 >= len(anchor.outlet.reporter_refs):
                continue
            rows = _outlet_chain(db, anchor, limit)
            if rows is not None and all(ref in rows[i].reporter_refs for i, ref in linked):
                return rows
    return None


@dataclass(slots=True)
class ClubPeople:
    officers: list[PersonRecord]
    assistants: list[PersonRecord]
    support_candidates: list[PersonRecord]


def scan_club_contacts(
    db: bytes,
    club_indexes: Iterable[int],
    *,
    start: int,
    first_names: int,
    surnames: int,
    latest_year: int,
) -> ClubPeople:
    """Find local type-8 contacts and the sole unassigned personal assistant in one pass."""
    clubs = set(club_indexes)
    officers: dict[int, PersonRecord] = {}
    assistants: dict[int, PersonRecord] = {}
    support_candidates = []
    for r in scan_people(
        db,
        CLUB_PERSON_TYPE,
        CLUB_PERSON_HEADER_BYTES,
        start=start,
        first_names=first_names,
        surnames=surnames,
        latest_year=latest_year,
    ):
        if r.club_index in clubs and r.role in _SUPPORT_TRIO_ROLES:
            support_candidates.append(r)
            if r.role == PRESS_OFFICER_ROLE:
                officers.setdefault(r.unique_id, r)
        elif r.role == PERSONAL_ASSISTANT_ROLE and r.club_index == MISSING:
            assistants.setdefault(r.unique_id, r)
    # Multiple managers can have assistants. The record does not identify their manager.
    sole_assistant = list(assistants.values()) if len(assistants) == 1 else []
    return ClubPeople(list(officers.values()), sole_assistant, support_candidates)


def club_contacts(
    db: bytes,
    club_indexes: Iterable[int],
    *,
    start: int,
    first_names: int,
    surnames: int,
    latest_year: int,
) -> tuple[list[PersonRecord], list[PersonRecord]]:
    """Press officers of the given clubs and the sole unassigned personal assistant, if any."""
    found = scan_club_contacts(
        db,
        club_indexes,
        start=start,
        first_names=first_names,
        surnames=surnames,
        latest_year=latest_year,
    )
    return found.officers, found.assistants


def resolve_support_contacts(
    candidates: Iterable[PersonRecord], manager: bytes
) -> tuple[PersonRecord, PersonRecord] | None:
    """The liaison and spokesperson from the unique club-contact trio in manager_manager.

    The manager section refers to save-local IDs plus one. See the two observed layouts
    in docs/research/fm-save-and-data.md#type-8-club-contacts-2026-12-15.
    """
    by_ref: dict[int, PersonRecord] = {}
    for r in candidates:
        if not 0 <= r.local_id < MISSING - 1:
            continue
        previous = by_ref.setdefault(r.local_id + 1, r)
        if previous != r and replace(previous, position=r.position) != r:
            return None

    matches: set[tuple[PersonRecord, PersonRecord, PersonRecord]] = set()
    word = U32.size
    for ref, spokesperson in by_ref.items():
        if spokesperson.role != SUPPORTER_SPOKESPERSON_ROLE:
            continue
        needle = U32.pack(ref)
        at = -1
        while (at := manager.find(needle, at + 1)) >= 0 and at + 2 * word <= len(manager):
            officer = by_ref.get(U32.unpack_from(manager, at + word)[0])
            if (
                officer is None
                or officer.role != PRESS_OFFICER_ROLE
                or officer.club_index != spokesperson.club_index
            ):
                continue
            for gap in _LIAISON_REFERENCE_GAPS:
                if at < gap:
                    continue
                liaison = by_ref.get(U32.unpack_from(manager, at - gap)[0])
                if (
                    liaison is not None
                    and liaison.role == PLAYER_LIAISON_ROLE
                    and liaison.club_index == spokesperson.club_index
                    and len(
                        {
                            liaison.game_unique_id,
                            spokesperson.game_unique_id,
                            officer.game_unique_id,
                        }
                    )
                    == 3
                ):
                    matches.add((liaison, spokesperson, officer))
                    if len(matches) > 1:
                        return None
    if not matches:
        return None
    liaison, spokesperson, _ = matches.pop()
    return liaison, spokesperson


def press_officers(
    db: bytes,
    club_indexes: Iterable[int],
    *,
    start: int,
    first_names: int,
    surnames: int,
    latest_year: int,
) -> list[PersonRecord]:
    """The press officers attached to the clubs at these indexes, each unique ID once."""
    officers, _ = club_contacts(
        db,
        club_indexes,
        start=start,
        first_names=first_names,
        surnames=surnames,
        latest_year=latest_year,
    )
    return officers


def display_name(
    r: PersonRecord, first_name: NameAt, surname: NameAt, common_name: NameAt
) -> str | None:
    """The name the game shows: the common name, else first name and surname."""
    if r.common_name_id != MISSING and (common := common_name(r.common_name_id)):
        return common
    parts = [
        n
        for n in (
            first_name(r.first_name_id) if r.first_name_id != MISSING else None,
            surname(r.surname_id) if r.surname_id != MISSING else None,
        )
        if n
    ]
    return " ".join(parts) or None
