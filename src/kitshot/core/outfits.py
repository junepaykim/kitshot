"""Seasonal outfit cadence and period keys for familiar people at the managed club."""

from datetime import date
from fractions import Fraction

from kitshot.core.records import Appointment, MediaRecord, StaffRecord

_STAFF_CADENCE = {
    "chairperson": 3,
    "director of football": 3,
    "head physio": 3,
    "head of sports science": 2,
    "chief scout": 2,
    "head of youth development": 2,
    "head performance analyst": 2,
}


def _staff_cadence(appointment: Appointment) -> int:
    if appointment.job == "assistant manager":
        return 3 if appointment.team_slot == 0 else 0
    return _STAFF_CADENCE.get(appointment.job, 0)


def outfits_per_season(
    person: StaffRecord | MediaRecord,
    managed_club_id: int | None,
    *,
    regular_journalist: bool = False,
) -> int:
    if isinstance(person, MediaRecord) and person.role == "journalist":
        return 3 if regular_journalist else 0
    if managed_club_id is None:
        return 0
    if isinstance(person, MediaRecord):
        if person.club_id != managed_club_id:
            return 0
        return {"press officer": 3, "personal assistant": 2}.get(person.role, 0)
    if person.is_human_manager:
        return 0
    if person.appointments:
        return max(map(_staff_cadence, person.appointments))
    if person.club_id == managed_club_id:
        return _staff_cadence(Appointment(person.job, person.team_slot))
    return 0


def outfit_period(
    game_date: date | None, season_year: int | None, first: date | None, last: date | None, n: int
) -> str | None:
    """Zero-based period within the league season, including dates outside its fixtures."""
    if n <= 0 or game_date is None or season_year is None or first is None or last is None:
        return None
    if game_date < first:
        index = 0
    elif game_date >= last:
        index = n - 1
    else:
        index = n * (game_date - first).days // (last - first).days
    return f"{season_year}:{index}/{n}"


def period_order(period: str) -> tuple[int, Fraction]:
    """Order period keys across seasons and changes of cadence."""
    year, fraction = period.split(":")
    return int(year), Fraction(fraction)


def period_label(period: str) -> str:
    """The one-based period number shown to the user."""
    index, count = period.split(":")[1].split("/")
    return f"{int(index) + 1}/{count}"
