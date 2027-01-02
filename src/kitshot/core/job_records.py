"""Plain queue records and selection policy shared by runtime and persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from kitshot.core.domain import GroupName, JobKind, display_job_kind
from kitshot.core.records import Personality
from kitshot.core.settings_values import StyleSettings


@dataclass(frozen=True, slots=True)
class Career:
    id: int
    key: str
    display_name: str
    game_date: date | None = None
    """The in-game date of the last save synced; it sets the season of a player's clothes."""


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    unique_id: int
    kind: JobKind
    group: GroupName
    target_club_id: int | None
    target_band: str | None
    name: str
    at_my_club: bool
    goalkeeper: bool
    height_cm: int | None
    strength: int | None
    age: int | None
    manual: bool = False
    traits_version: int | None = None
    revision: int = 0
    personality: Personality | None = None
    staff: bool = False
    """On my club's staff: dressed by the wardrobe, aged by the staff table."""
    staff_job: str | None = None
    """The staff job in words, None for a player or where the save names none."""
    media_role: str | None = None
    """Journalist or club contact: work clothes and the media age table."""
    nation: int | None = None
    """The game's database ID of the person's nation (core/nations.py): a man's look."""
    female: bool | None = None
    club_gender: str | None = None
    fm_skin_tone: int | None = None
    fm_hair_colour: int | None = None
    target_outfit: str | None = None
    drafts: int | None = None
    gender_override: str | None = None
    reserved_portrait_version: int | None = None
    """Assigned on claim and reused when the same interrupted draw resumes."""
    admitted_model: str | None = None
    admitted_face_realism: str | None = None
    """The drawing policy captured by the claim, carried only in memory and on the wire."""

    reason: str | None = None

    @property
    def season_outfit(self) -> bool:
        return (
            self.target_outfit is not None
            and display_job_kind(
                self.kind, self.manual, reason=self.reason, target_outfit=self.target_outfit
            )
            == "season_outfit"
        )

    @property
    def display_kind(self) -> str:
        return "season_outfit" if self.season_outfit else self.kind

    def portrait_model(self, style: StyleSettings) -> str:
        return self.admitted_model or style.model_for(staff=self.staff, media_role=self.media_role)

    def portrait_face_realism(self, style: StyleSettings) -> str:
        return self.admitted_face_realism or style.face_realism

    def portrait_gender(self, style: StyleSettings) -> str:
        return style.portrait_gender(
            staff_or_media=self.staff or self.media_role is not None,
            female=self.female,
            club_gender=self.club_gender,
            override=self.gender_override,
        )


@dataclass(frozen=True, slots=True)
class JobFilter:
    groups: frozenset[str] | None = None
    """Only jobs in these groups; None for all."""
    my_club_only: bool = False
    manual_always: bool = False
    """Manual requests from the UI pass whatever the other conditions say."""

    def accepts(self, job: Job) -> bool:
        if self.manual_always and job.manual:
            return True
        return (self.groups is None or job.group in self.groups) and (
            job.at_my_club or not self.my_club_only
        )
