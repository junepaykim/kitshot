from dataclasses import replace
from datetime import date, timedelta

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


FIRST = date(2026, 8, 1)
LAST = FIRST + timedelta(days=60)


@pytest.mark.parametrize(
    ("n", "offsets"),
    [
        (2, [(-1, 0), (0, 0), (29, 0), (30, 1), (59, 1), (60, 1), (61, 1)]),
        (3, [(-1, 0), (0, 0), (19, 0), (20, 1), (39, 1), (40, 2), (60, 2), (61, 2)]),
    ],
)
def test_period_boundaries(n, offsets):
    for offset, index in offsets:
        assert (
            outfit_period(FIRST + timedelta(days=offset), 2026, FIRST, LAST, n)
            == f"2026:{index}/{n}"
        )
    assert outfit_period(FIRST, 2026, FIRST, FIRST, n) == f"2026:{n - 1}/{n}"


@pytest.mark.parametrize(
    ("today", "year", "first", "last", "n"),
    [
        (FIRST, 2026, FIRST, LAST, 0),
        (None, 2026, FIRST, LAST, 2),
        (FIRST, None, FIRST, LAST, 2),
        (FIRST, 2026, None, LAST, 3),
        (FIRST, 2026, FIRST, None, 3),
    ],
)
def test_period_requires_cadence_date_and_season(today, year, first, last, n):
    assert outfit_period(today, year, first, last, n) is None
