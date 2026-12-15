from dataclasses import replace
from datetime import date

import pytest
from factories import MY_CLUB, RIVAL, media_person, staff_member

from kitshot.core.outfits import (
    outfit_period,
    outfits_per_season,
    staff_outfit_cadence,
    youth_coach_only,
)
from kitshot.core.records import Appointment


@pytest.mark.parametrize(
    ("job", "slot", "expected"),
    [
        ("chairperson", None, 3),
        ("owner", 0, 0),
        ("director of football", 1, 3),
        ("head physio", None, 3),
        ("assistant manager", 0, 3),
        ("assistant manager", 1, 0),
        ("assistant manager", None, 0),
        ("head of sports science", 1, 2),
        ("chief scout", 0, 2),
        ("head of youth development", None, 2),
        ("head performance analyst", 0, 2),
        ("coach", 1, 0),
        ("manager", 0, 0),
        ("manager", 1, 0),
        ("head coach", None, 0),
        (None, None, 0),
    ],
)
def test_staff_cadence(job, slot, expected):
    person = replace(staff_member(1, job=job), team_slot=slot)
    assert outfits_per_season(person, MY_CLUB) == expected
    assert outfits_per_season(person, RIVAL) == 0


def test_highest_own_club_appointment_counts_once_unless_human():
    jobs = (
        Appointment("chief scout", 1),
        Appointment("assistant manager", 0),
        Appointment("coach", 0),
    )
    person = replace(staff_member(1, job="chief scout"), team_slot=1, appointments=jobs)
    assert outfits_per_season(person, MY_CLUB) == 3
    assert outfits_per_season(replace(person, is_human_manager=True), MY_CLUB) == 0


@pytest.mark.parametrize("team_type", [9, 10, 12])
@pytest.mark.parametrize("job", ["coach", "set piece coach", "fitness coach", "goalkeeping coach"])
def test_youth_appointments_separate_coach_quality_from_manager_outfits(team_type, job):
    coach = replace(staff_member(1), appointments=(Appointment(job, 1, team_type),))
    manager = replace(coach, appointments=(Appointment("manager", 1, team_type),))
    assert youth_coach_only(coach, MY_CLUB)
    assert not youth_coach_only(coach, RIVAL)
    assert outfits_per_season(coach, MY_CLUB) == 0
    assert not youth_coach_only(manager, MY_CLUB)
    assert outfits_per_season(manager, MY_CLUB) == 2


@pytest.mark.parametrize("team_type", [0, 1, 3, 11, 13, 18, 21, 37])
def test_only_selected_squad_types_change_coach_quality_or_manager_outfits(team_type):
    person = staff_member(1)
    coach = replace(person, appointments=(Appointment("coach", 1, team_type),))
    manager = replace(person, appointments=(Appointment("manager", 1, team_type),))
    assert youth_coach_only(coach, MY_CLUB) is False
    assert outfits_per_season(manager, MY_CLUB) == 0


def test_quality_uses_every_appointment_and_defaults_to_detailed():
    person = staff_member(1)
    assert youth_coach_only(person, MY_CLUB) is None
    assert youth_coach_only(replace(person, team_slot=0), MY_CLUB) is False
    appointments = (Appointment("fitness coach", 2, 12), Appointment("coach", 1, 10))
    coach = replace(person, appointments=appointments)
    assert youth_coach_only(coach, MY_CLUB)
    assert not youth_coach_only(replace(coach, is_human_manager=True), MY_CLUB)
    uncertain = (Appointment("coach", 1), *appointments)
    assert youth_coach_only(replace(coach, appointments=uncertain), MY_CLUB) is None
    for extra in (
        Appointment("coach", 0, 0),
        Appointment("coach", 0),
        Appointment(None, 1, 10),
        Appointment("physio", 1, 10),
        Appointment("assistant manager", 1, 10),
        Appointment("manager", 1, 10),
    ):
        assert youth_coach_only(replace(coach, appointments=(*uncertain, extra)), MY_CLUB) is False
        assert youth_coach_only(replace(coach, appointments=(extra, *uncertain)), MY_CLUB) is False


def test_confirmed_youth_team_is_never_the_first_team_assistant_appointment():
    person = replace(staff_member(1), appointments=(Appointment("assistant manager", 0, 12),))
    assert outfits_per_season(person, MY_CLUB) == 0


def test_only_youth_manager_duties_depend_on_squad_evidence():
    manager = Appointment("manager", 1, 9)
    coach = Appointment("coach", 2, 12)
    # Appointments list roles at the managed club, even when a person holds another title elsewhere.
    person = replace(staff_member(1, club_id=RIVAL), appointments=(manager, coach))
    assert staff_outfit_cadence(person, MY_CLUB) == (2, True)
    assert staff_outfit_cadence(person, None) == (0, False)
    for extra, expected in ((Appointment("chief scout", 0), 2), (Appointment("head physio", 0), 3)):
        mixed = replace(person, appointments=(manager, extra))
        assert staff_outfit_cadence(mixed, MY_CLUB) == (expected, False)
        assert staff_outfit_cadence(replace(mixed, is_human_manager=True), MY_CLUB) == (0, False)


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("press officer", 3),
        ("personal assistant", 2),
        ("player liaison officer", 2),
        ("supporter spokesperson", 0),
        ("journalist", 0),
    ],
)
def test_media_cadence(role, expected):
    person = media_person(1, role=role, club_id=MY_CLUB)
    assert outfits_per_season(person, MY_CLUB) == expected
    assert outfits_per_season(person, RIVAL) == 0
    assert outfits_per_season(replace(person, club_id=None), None) == 0


@pytest.mark.parametrize(
    ("start_month", "n", "indices"),
    [
        # Expected period indices from January through December.
        (8, 3, [1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1]),
        (8, 2, [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
        (3, 3, [2, 2, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]),
        (3, 2, [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]),
    ],
)
def test_period_boundaries(start_month, n, indices):
    for month, index in enumerate(indices, start=1):
        year = 2027 if month < start_month else 2026
        assert outfit_period(date(year, month, 1), start_month, n) == f"2026:{index}/{n}"
    assert outfit_period(date(2027, start_month, 1), start_month, n) == f"2027:0/{n}"


@pytest.mark.parametrize(
    ("today", "start_month", "n"),
    [
        (date(2026, 8, 1), 8, 0),
        (None, 8, 2),
        (date(2026, 8, 1), None, 3),
    ],
)
def test_period_requires_cadence_date_and_start_month(today, start_month, n):
    assert outfit_period(today, start_month, n) is None
