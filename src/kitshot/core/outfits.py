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


def outfit_period(game_date: date | None, start_month: int | None, n: int) -> str | None:
    """Zero-based period in the twelve months starting with the league's first fixture month."""
    if n <= 0 or game_date is None or start_month is None:
        return None
    year = game_date.year if game_date.month >= start_month else game_date.year - 1
    index = ((game_date.month - start_month) % 12) * n // 12
    return f"{year}:{index}/{n}"


def period_order(period: str) -> tuple[int, Fraction]:
    """Order period keys across seasons and changes of cadence."""
    year, fraction = period.split(":")
    return int(year), Fraction(fraction)


def period_label(period: str) -> str:
    """The one-based period number shown to the user."""
    index, count = period.split(":")[1].split("/")
    return f"{int(index) + 1}/{count}"
