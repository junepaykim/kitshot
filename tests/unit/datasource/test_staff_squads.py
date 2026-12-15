"""Guard FM27's team type against age/slot guessing and ambiguous footer matches."""

import struct
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
from support.fmsave import UID_MAP, coded, fm_staff

from kitshot.core.outfits import youth_coach_only
from kitshot.core.records import Appointment
from kitshot.datasource.fmsave_source import convert_staff
from kitshot.datasource.staff_squads import own_team_types, read_team_types


def team_object(team_id, kind, *, owner=25, age=255, names=(b"", b""), uid=33):
    header = bytes([kind, 0, 1, age, 255, 52]) + struct.pack("<I", owner)
    strings = b"".join(struct.pack("<I", len(name)) + name + b"\0" for name in names)
    return header + strings + struct.pack("<III", team_id, uid, 1234) + b"\x0a"


def test_own_types_use_separate_category_with_two_variable_names():
    db = (
        team_object(204, 9, age=255, names=("산호".encode(), b"U-23"))
        + team_object(205, 12, age=18)
        + team_object(206, 0, age=23)
        + team_object(207, 21, age=21)
        + team_object(208, 37, age=18)
    )
    assert own_team_types(db, 25, {204, 205, 206, 207, 208}) == {
        204: 9,
        205: 12,
        206: 0,
        207: 21,
        208: 37,
    }


def test_ambiguous_wrong_owner_unframed_and_malformed_teams_stay_unresolved():
    first = team_object(704, 9)
    broken_name = team_object(708, 12, names=(b"Kitshot", b"KS")).replace(
        b"\x07\0\0\0Kitshot", b"\x05\0\0\0Kitshot"
    )
    db = (
        first
        + first
        + team_object(705, 9, owner=26)
        + team_object(706, 12, uid=0xFFFFFFFF)
        + team_object(707, 10, names=(b"\xff", b"KS"))
        + broken_name
        + team_object(709, 255)
        + team_object(710, 12)[:-1]
    )
    assert own_team_types(db, 25, set(range(704, 711))) == {}


@pytest.mark.parametrize("build", ["27.1.1+2511875", "27.2.0+2531741", "27.2.1+2536568"])
def test_public_adapter_validates_game_schema_build_and_own_team_index(build):
    info = NS(game="FM27", build=build, section_schemas={"game_db": 4000})
    teams = [
        NS(team_id=100, club_uid=5, slot=0, is_affiliate=False),
        NS(team_id=101, club_uid=5, slot=1, is_affiliate=False),
        NS(team_id=102, club_uid=7, slot=2, is_affiliate=True),
        NS(team_id=103, club_uid=5, slot=3, is_affiliate=False),
    ]
    index = NS(
        uid_by_club_index={25: 5, 26: 7},
        club_by_uid={5: NS(teams=teams)},
        team_to_club={100: (5, 0), 101: (5, 1), 102: (7, 0), 103: (5, 4)},
    )
    db = b"".join(
        team_object(tid, kind) for tid, kind in [(100, 0), (101, 12), (102, 9), (103, 10)]
    )
    ctx = NS(club_index=lambda: index, section=lambda name: nullcontext(db))
    save = NS(info=info, _context=ctx)
    team_types = read_team_types(save, 5)
    assert team_types == {100: 0, 101: 12}
    first, junior = convert_staff(
        [
            fm_staff(123, job=coded("COACH"), team_id=100, team_slot=0),
            fm_staff(124, job=coded("COACH"), team_id=101, team_slot=1),
        ],
        UID_MAP,
        10,
        None,
        team_types=team_types,
    )
    assert first.appointments == (Appointment("coach", 0, 0),)
    assert junior.appointments == (Appointment("coach", 1, 12),)
    assert youth_coach_only(first, 1010) is False
    assert youth_coach_only(junior, 1010) is True
    index.uid_by_club_index[27] = 5
    assert read_team_types(save, 5) == {}
    del index.uid_by_club_index[27]
    assert read_team_types(save, 13) == {}
    info.section_schemas["game_db"] = 4001
    assert read_team_types(save, 5) == {}
    info.section_schemas["game_db"] = 4000
    info.build = "27.2.1+2536569"
    assert read_team_types(save, 5) == {}


@pytest.mark.parametrize("league_first", [True, False])
def test_first_own_contract_wins_and_secondary_job_uses_its_team(league_first):
    league_row = fm_staff(123, club_uid=11, name="League Row", job=coded("MANAGER"), team_slot=0)
    own = fm_staff(
        123,
        name="Own Row",
        job=coded("COACH"),
        secondary_job=coded("PHYSIO"),
        team_id=704,
        team_slot=1,
    )
    other = fm_staff(
        123, job=coded("MANAGER"), secondary_job=coded("UNKNOWN"), team_id=705, team_slot=2
    )
    duplicate = fm_staff(
        123, job=coded("COACH"), secondary_job=coded("COACH"), team_id=704, team_slot=1
    )
    rows = [own, duplicate, other]
    rows.insert(0 if league_first else len(rows), league_row)
    (staff,) = convert_staff(
        rows, UID_MAP, 10, None, team_types={704: 9, 705: 12}, manager_club_ids=frozenset({1011})
    )
    assert (staff.name, staff.club_id, staff.job) == ("Own Row", 1010, "coach")
    assert staff.appointments == (
        Appointment("coach", 1, 9),
        Appointment("physio", 1, 9),
        Appointment("manager", 2, 12),
        Appointment(None, 2, 12),
    )
