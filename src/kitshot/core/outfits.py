"""Portrait quality and seasonal outfits for familiar people at the managed club."""

from datetime import date
from fractions import Fraction

from kitshot.core.records import PLAYER_LIAISON_OFFICER, Appointment, MediaRecord, StaffRecord

# The editor's team-type enum: U23, U21, and U18 respectively.
_YOUTH_SQUAD_TYPES = {9, 10, 12}
_COACH_JOBS = {"coach", "set piece coach", "fitness coach", "goalkeeping coach"}

_STAFF_CADENCE = {
    "chairperson": 3,
    "director of football": 3,
    "head physio": 3,
    "head of sports science": 2,
    "chief scout": 2,
    "head of youth development": 2,
    "head performance analyst": 2,
}


_MEDIA_CADENCE = {"press officer": 3, "personal assistant": 2, PLAYER_LIAISON_OFFICER: 2}


def youth_coach_only(person: StaffRecord, managed_club_id: int | None) -> bool | None:
    """True for exclusively youth coaching jobs, None when a coach's squad is unreadable."""
    if person.club_id != managed_club_id or person.is_human_manager:
        return False
    appointments = person.appointments or (Appointment(person.job, person.team_slot),)
    result: bool | None = True
    for appointment in appointments:
        if appointment.job not in _COACH_JOBS:
            return False
        if appointment.team_type is None and appointment.team_slot != 0:
            result = None
        elif appointment.team_type not in _YOUTH_SQUAD_TYPES:
            return False
    return result


def _role_cadence(appointment: Appointment) -> int:
    if appointment.job == "assistant manager":
        return 3 if appointment.team_slot == 0 and appointment.team_type in (None, 0) else 0
    return _STAFF_CADENCE.get(appointment.job, 0)


def staff_outfit_cadence(person: StaffRecord, managed_club_id: int | None) -> tuple[int, bool]:
    """The outfit count and whether it depends entirely on managing a verified youth squad."""
    if managed_club_id is None or person.is_human_manager:
        return 0, False
    appointments = person.appointments
    if not appointments and person.club_id == managed_club_id:
        appointments = (Appointment(person.job, person.team_slot),)
    independent = max(map(_role_cadence, appointments), default=0)
    if independent:
        return independent, False
    if any(a.job == "manager" and a.team_type in _YOUTH_SQUAD_TYPES for a in appointments):
        return 2, True
    return 0, False


def outfits_per_season(
    person: StaffRecord | MediaRecord,
    managed_club_id: int | None,
    *,
    regular_journalist: bool = False,
) -> int:
    if isinstance(person, StaffRecord):
        return staff_outfit_cadence(person, managed_club_id)[0]
    if person.role == "journalist":
        return 3 if regular_journalist else 0
    if managed_club_id is None or person.club_id != managed_club_id:
        return 0
    return _MEDIA_CADENCE.get(person.role, 0)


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
