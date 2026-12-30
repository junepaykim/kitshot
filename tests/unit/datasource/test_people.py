"""The game database readers fmsave lacks: gender flags, journalists, press officers.

Made-up bytes following the layouts in the journalist and press officer reader notes:
docs/research/fm-save-and-data.md#journalist--press-officer-reader-2026-11-13-updated-2026-11-29.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest
from support.people import (
    FEMALE,
    FIRST,
    SIZES,
    agent,
    agent_fixture,
    agent_manager,
    club_person,
    common_at,
    db,
    first_at,
    journalist,
    manager_contacts,
    name_table,
    outlet,
    surname_at,
    u32,
)

from kitshot.datasource.conference_source import reporter_links
from kitshot.datasource.fmsave_source import convert_outlets
from kitshot.datasource.people import (
    AGENT_TYPE,
    MISSING,
    PERSONAL_ASSISTANT_ROLE,
    PRESS_OFFICER_ROLE,
    PersonRecord,
    agent_manager_refs,
    agents,
    club_contacts,
    display_name,
    female_by_text,
    first_name_flags,
    journalists,
    media_sources,
    name_is_female,
    press_officers,
    resolve_support_contacts,
    scan_club_contacts,
)


def test_the_first_name_flags_mark_womens_names() -> None:
    flags = first_name_flags(db(), len(FIRST))
    assert flags is not None and len(flags) == len(FIRST)
    assert [name_is_female(flags, i) for i in range(len(FIRST))] == [
        i in FEMALE for i in range(len(FIRST))
    ]
    assert name_is_female(flags, MISSING) is None


def test_no_table_without_the_count_or_rows() -> None:
    assert first_name_flags(db(), len(FIRST) + 1) is None
    assert first_name_flags(b"\x00" * 100, 7) is None
    broken = bytearray(db())
    start = bytes(broken).index(name_table()) + 6
    broken[start + 12 * 6 : start + 12 * 6 + 4] = u32(99)  # the last row's ID is wrong
    assert first_name_flags(bytes(broken), len(FIRST)) is None


def test_a_text_is_a_womans_name_by_most_of_its_entries() -> None:
    flags = first_name_flags(db(), len(FIRST))
    assert flags is not None
    found = female_by_text({"Jake", "Emma", "Andrea", "Sam", "Nobody"}, first_at, flags)
    assert found == {"Jake": False, "Emma": True, "Andrea": True, "Sam": False}


def test_journalists_are_found_and_chance_bytes_are_not() -> None:
    found = journalists(db(), **SIZES)
    assert [r.unique_id for r in found] == [2002097912, 2002097939]
    # FM27 shows a journalist under the next ID (checked in game, 2026-12-01).
    assert [r.game_unique_id for r in found] == [2002097913, 2002097940]
    jake, emma = found
    assert (jake.first_name_id, jake.surname_id, jake.nation_id) == (0, 0, 139)
    assert jake.birth_date == date(1970, 10, 24)
    assert emma.nation_id == 140 and jake.club_index is None and jake.role is None
    assert display_name(jake, first_at, surname_at, common_at) == "Jake Diaz"


def test_press_officers_of_my_club_only() -> None:
    found = press_officers(db(), [12666], **SIZES)
    assert [(r.unique_id, r.game_unique_id, r.club_index, r.role) for r in found] == [
        (2002070999, 2002071000, 12666, PRESS_OFFICER_ROLE)
    ]
    assert display_name(found[0], first_at, surname_at, common_at) == "Lauren Rouse"
    assert press_officers(db(), [], **SIZES) == []


@pytest.mark.parametrize("unequal_club_pair", [False, True])
def test_media_table_walks_both_ways_from_largest_linked_index(unequal_club_pair) -> None:
    first = outlet(
        0, (280102,), clubs=(9, 10, 11), competitions=(14,), mapc=0, nations=(139, 140), scope=3
    )
    if unequal_club_pair:
        first = first.replace(u32(11) * 2, u32(11) + u32(15))
    rows = (
        first
        + outlet(1, nations=())
        + outlet(2, (280105,), competitions=(12,), nations=(139,), scope=2)
        + outlet(3, nations=(), scope=6)
        + u32(4)
    )
    records = journalist(101, 0, 0, outlet_ref=1) + journalist(104, 1, 1, outlet_ref=3)
    # A copy of the anchor ref in the prefix is unrelated. The unlinked person is valid.
    db = u32(280105) + rows + records + journalist(105, 1, 0) + bytes(300)
    found = journalists(db, **SIZES)
    assert [(r.local_id, r.outlet_ref) for r in found] == [(280101, 1), (280104, 3), (280105, 0)]
    assert found[0].position == 4 + len(rows)

    class AnchorCheck(bytes):
        def find(self, sub: bytes, start: int, end: int) -> int:
            assert sub == u32(280105)
            assert end == found[0].position
            return super().find(sub, start, end)

    table = media_sources(AnchorCheck(db), found)
    assert table is not None and [r.index for r in table] == [0, 1, 2, 3]
    expected_clubs = (9, 10) if unequal_club_pair else (9, 10, 11)
    assert (table[0].clubs, table[0].attends_press_conferences) == (expected_clubs, False)
    assert [r.unresolved_coverage for r in table] == [unequal_club_pair, False, False, False]
    assert (table[0].competitions, table[0].reporter_refs) == ((14,), (280102,))
    assert [(r.nations, r.scope) for r in table] == [
        ((139, 140), 3),
        ((), 0),
        ((139,), 2),
        ((), 6),
    ]
    assert (table[2].competitions, table[2].reporter_refs, table[2].attends_press_conferences) == (
        (12,),
        (280105,),
        True,
    )

    links = reporter_links(found, table)
    assert links == (
        {280102: 1, 280105: 3},
        {j.local_id + 1: j.game_unique_id for j in found},
    )
    converted = convert_outlets(table, found, {12: 120, 14: 140}, frozenset({9, 10, 11, 15}))
    assert converted is not None
    assert converted[0].clubs == expected_clubs
    assert converted[0].competitions == (140,)
    assert converted[0].reporters == (found[0].game_unique_id,)
    assert not converted[0].attends_press_conferences
    assert reporter_links(found, [replace(table[0], reporter_refs=()), *table[1:]]) is None
    duplicate = replace(table[0], reporter_refs=(280102, 280102))
    assert reporter_links(found, [duplicate, *table[1:]]) is None
    assert reporter_links([*found, found[0]], table) is None


def test_worldwide_scope_with_discarded_sole_club_pair_has_unresolved_coverage() -> None:
    row = outlet(0, (280102,), clubs=(9,), nations=(), scope=6)
    row = row.replace(u32(9) * 2, u32(9) + u32(15))
    db = row + u32(1) + journalist(101, 0, 0, outlet_ref=1) + bytes(300)
    table = media_sources(db, journalists(db, **SIZES))
    assert table is not None
    (decoded,) = table
    assert decoded.nations == decoded.clubs == decoded.competitions == ()
    assert decoded.scope == 6
    assert decoded.attends_press_conferences
    assert decoded.unresolved_coverage


@pytest.mark.parametrize(
    "rows",
    [
        outlet(0, (280102,), clubs=(9,)).replace(u32(1) + u32(9) * 2, u32(2001) + u32(9) * 2)
        + outlet(1)
        + outlet(2, (280105,))
        + u32(3),  # malformed club-pair count
        outlet(0, (280102,), nations=(139,) * 501)
        + outlet(1)
        + outlet(2, (280105,))
        + u32(3),  # too many covered nations
        outlet(0, (280102,)) + outlet(2, (280105,)) + u32(3),  # missing predecessor
        outlet(0) + outlet(1) + outlet(2, (280105,)) + u32(3),  # non-reciprocal lower link
        outlet(0, (280102,)) + outlet(1, mapc=2) + outlet(2, (280105,)) + u32(3),
        outlet(0, (280102,)) + outlet(1) + outlet(2, (280105,)) + outlet(4) + u32(4),
        outlet(0, (280102,)) + outlet(1) + outlet(2, (280105,)),  # no row count after
        outlet(0, (280102,)) + outlet(1) + outlet(2, (280105,)) + u32(2),  # wrong count
    ],
)
def test_unreadable_media_table(rows: bytes) -> None:
    records = journalist(101, 0, 0, outlet_ref=1) + journalist(104, 1, 1, outlet_ref=3)
    db = rows + records + bytes(300)
    assert media_sources(db, journalists(db, **SIZES)) is None


def test_a_common_name_wins() -> None:
    (jake, _) = journalists(db(), **SIZES)

    def common(i: int) -> str | None:
        return "Jakey" if i == 7 else None

    assert display_name(jake, first_at, surname_at, common) == "Jake Diaz"  # no common name
    from dataclasses import replace

    assert display_name(replace(jake, common_name_id=7), first_at, surname_at, common) == "Jakey"


def test_personal_assistant_requires_an_unset_club_and_one_distinct_id() -> None:
    assistant = club_person(801, MISSING, 82, 1, 1)
    assigned = club_person(802, 12666, 82, 2, 1)
    other = club_person(803, MISSING, 82, 3, 1)

    def assistants(records: bytes) -> list[PersonRecord]:
        return club_contacts(records + bytes(300), [12666], **SIZES)[1]

    assert assistants(assigned) == []
    found = assistants(assigned + assistant + assistant)
    assert [(r.unique_id, r.game_unique_id, r.role) for r in found] == [
        (801, 802, PERSONAL_ASSISTANT_ROLE)
    ]
    assert assistants(assistant + other) == []


@pytest.mark.parametrize("gap", [94, 122])
@pytest.mark.parametrize("reverse", [False, True])
def test_active_support_contacts_use_the_local_reference_trio(gap: int, reverse: bool) -> None:
    club = 12666
    rows = [
        club_person(101, club, 54, 0, 0),
        club_person(102, club, 56, 1, 1),
        club_person(103, club, 52, 2, 2),
        club_person(201, club, 54, 3, 0),
        club_person(202, club, 56, 4, 1),
        club_person(203, club, 52, 5, 2),
        club_person(301, 99, 54, 3, 0),
        club_person(302, 99, 56, 4, 1),
        club_person(303, 99, 52, 5, 2),
    ]
    if reverse:
        rows.reverse()
    # A repeated record for the same person is still one possible identity.
    found = scan_club_contacts(b"".join([*rows, rows[0], bytes(300)]), [club], **SIZES)
    assert {r.unique_id for r in found.officers} == {103, 203}
    unrelated = manager_contacts(301, 302, 303, gap=gap) + manager_contacts(201, 202, 203, gap=50)
    manager = unrelated + u32(280_203) + u32(280_204) + manager_contacts(101, 102, 103, gap=gap)
    contacts = resolve_support_contacts(found.support_candidates, manager)
    assert contacts is not None
    assert [(r.unique_id, r.game_unique_id, r.role, r.club_index) for r in contacts] == [
        (101, 102, 54, club),
        (102, 103, 56, club),
    ]


@pytest.mark.parametrize(
    "manager",
    [
        b"",
        manager_contacts(101, 102, 103)[:-1],
        manager_contacts(101, 102, 303),  # a press officer from a different club
        manager_contacts(101, 103, 102),  # the adjacent roles are out of order
        manager_contacts(101, 102, 103) + manager_contacts(201, 202, 203, gap=122),
    ],
)
def test_missing_malformed_and_ambiguous_support_references(manager: bytes) -> None:
    club = 12666
    rows = (
        club_person(101, club, 54, 0, 0)
        + club_person(102, club, 56, 1, 1)
        + club_person(103, club, 52, 2, 2)
        + club_person(201, club, 54, 3, 0)
        + club_person(202, club, 56, 4, 1)
        + club_person(203, club, 52, 5, 2)
        + club_person(303, 99, 52, 5, 2)
    )
    found = scan_club_contacts(rows + bytes(300), [club, 99], **SIZES)
    assert resolve_support_contacts(found.support_candidates, manager) is None


def test_conflicting_records_with_the_same_local_reference_are_unreadable() -> None:
    clubs = [12666]
    rows = b"".join(
        club_person(uid, clubs[0], role, 0, 0)
        for uid, role in [(101, 54), (102, 56), (103, 52), (1101, 54)]
    )
    found = scan_club_contacts(rows + bytes(300), clubs, **SIZES)
    assert (
        resolve_support_contacts(found.support_candidates, manager_contacts(101, 102, 103)) is None
    )


def test_agent_records_variable_fields_and_adjacent_people() -> None:
    data, manager = agent_fixture()
    found = agents(data, manager, common_names=0, **SIZES)
    assert found is not None
    assert [(r.person.unique_id, r.person.game_unique_id) for r in found] == [
        (2002097909, 2002097910),
        (2002097910, 2002097911),
        (2002097911, 2002097912),
    ]
    assert [r.person.person_type for r in found] == [AGENT_TYPE] * 3
    assert [r.status for r in found] == [1, 2, 3]
    assert [r.intermediary for r in found] == [False, False, True]
    assert [r.clients1 for r in found] == [(21, 91, 47, 13, 99), (61,), ()]
    assert [r.history for r in found] == [
        (),
        ((2026 << 16 | 18, 2_000_300_100), (2025 << 16 | 300, 37)),
        (),
    ]
    assert [display_name(r.person, first_at, surname_at, common_at) for r in found] == [
        "Jake Diaz",
        "Emma Collinson",
        "Lauren Youngs",
    ]
    assert [r.unique_id for r in journalists(data, **SIZES)] == [
        r.unique_id for r in journalists(db(), **SIZES)
    ]
    assert press_officers(data, [12666], **SIZES)[0].unique_id == 2002070999
    assert media_sources(data, journalists(data, **SIZES)) is not None


@pytest.mark.parametrize("defect", ["status", "copy", "c1", "c2", "name", "personality", "last"])
def test_agent_unreadable_record_invalidates_complete_block(defect: str) -> None:
    data, manager = agent_fixture()
    # The middle record has unequal client and historical list lengths.
    needle = u32(2002097910) * 2 + bytes([AGENT_TYPE])
    pos = data.index(needle) - 4
    broken = bytearray(data)
    if defect == "status":
        broken[pos + 13] = 9
    elif defect == "copy":
        broken[pos + 8] ^= 1
    elif defect == "c1":
        broken[pos + 28 : pos + 32] = u32(0xFFFFFFFF)
    elif defect == "c2":
        broken[pos + 36 : pos + 40] = u32(0xFFFFFFFF)
    elif defect == "name":
        broken[pos + 62] = 255
    elif defect == "personality":
        q = pos + 32 + 4 + 4 + 16 + 1
        broken[q + 19 + 22] = 0
    else:
        next_person = u32(2002097912) * 2
        broken[data.index(next_person) + 8] = 16  # lost the closing boundary
    assert agents(bytes(broken), manager, common_names=0, **SIZES) is None


def test_agent_manager_links_are_reciprocal_and_unique() -> None:
    data, manager = agent_fixture()
    assert agent_manager_refs(manager) == {280912}
    for invalid in (
        manager[:-5],
        agent_manager(2002097911, 2002097911),
        agent_manager(2002097911, 2002097921),
        agent_manager(2002097910),  # a represented player agent, not a zero-client intermediary
        b"",
    ):
        assert agents(data, invalid, common_names=0, **SIZES) is None


def test_agent_valid_looking_bytes_outside_complete_block_do_not_override_anchor() -> None:
    data, manager = agent_fixture()
    chance = agent(2002097911, 0, 1)
    found = agents(chance + bytes(16) + data, manager, common_names=0, **SIZES)
    assert found is not None and len(found) == 3
    assert found[-1].person.first_name_id == 2
