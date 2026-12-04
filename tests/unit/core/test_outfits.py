from dataclasses import replace
from datetime import date

import pytest
from factories import MY_CLUB, RIVAL, media_person, staff_member

from kitshot.core.outfits import outfit_period, outfits_per_season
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


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("press officer", 3),
        ("personal assistant", 2),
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
