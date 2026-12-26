"""From classified players to queue actions. Pure.

The selection and UI specifications describe the rules the planner follows.

- docs/spec/selection.md#groups-and-cutoffs
- docs/spec/selection.md#queue-order
- docs/spec/selection.md#updates
- docs/spec/app-ui.md#user-interface for settings-driven changes

For each player the planner works out the one job they need now, if any, and reconciles it
with the job already queued for them. There is at most one queued or running job per
player, so planning twice from the same state changes nothing.

Rules:
- A portrait waits until the save supplies an age. An eligible player with no picture
  then gets an initial picture.
- A player in group A whose picture was drawn at B or C quality is re-drawn (upgrade).
  Agents and intermediaries are drawn once, without automatic redraws or upgrades.
- A tracked player is re-drawn on a club change (new kit) or a new age band, i.e. a new
  age wording (age.py). A free agent has no kit to draw, so their re-draw waits until
  they join a club. Media roles wear no kit: anyone in group A is tracked
  (classify.py), except agents and intermediaries, and re-drawn on a new age band alone.
- Queued automatic jobs for players who no longer need them are cancelled. Custom portraits
  and photo protection can stop an automatic draw in progress. An explicit portrait lock
  lets that draw finish in History. Manual requests retain their intent.
  Pictures are never deleted here.
- A job that failed its checks and went to review is not re-queued for the same target.
- A re-draw that keeps the character sheet may use the existing picture as a reference
  (`reference_scale`); by default only for players at my club.
- Pictures keep the gender and model they were drawn with until a re-draw for another
  reason: changing either setting re-draws nobody by itself (user, 2026-11-20).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from typing import Literal

from kitshot.core.classify import Classification, Group
from kitshot.core.domain import JobKind, JobStatus
from kitshot.core.outfits import period_label, period_order
from kitshot.core.records import AGENT, AGENT_ROLES
from kitshot.core.settings_values import ReferenceSettings

# Queue order (spec section 2): manual requests; group A at my club, newest arrivals first;
# the rest of group A; group B; agents of group B; group C. Non-agents in B, C and the
# rest of A go by PA, highest first.
TIER_MANUAL = 0
TIER_A_MY_CLUB = 1
TIER_A = 2
TIER_B = 3
TIER_B_AGENT = 4
TIER_C = 5
_GROUP_TIER = {Group.A: TIER_A, Group.B: TIER_B, Group.C: TIER_C}


@dataclass(frozen=True, slots=True)
class ImageState:
    """The player's current picture."""

    group: Group
    club_id: int | None
    age_band: str | None
    outfit_period: str | None = None


@dataclass(frozen=True, slots=True)
class JobState:
    job_id: int
    kind: JobKind
    group: Group
    status: JobStatus
    manual: bool
    tier: int
    rank: float
    target_club_id: int | None
    target_band: str | None
    reason: str = ""
    target_outfit: str | None = None


@dataclass(frozen=True, slots=True)
class PlayerPlanState:
    unique_id: int
    classification: Classification
    club_id: int | None
    age_band: str | None
    at_my_club: bool
    club_since: date | None
    pa: int | None
    image: ImageState | None = None
    active_job: JobState | None = None
    """The player's queued or running job."""
    last_failed_job: JobState | None = None
    manual_allowed: bool = True
    manual_band: str | None = None
    media: bool = False
    """A media role wears no kit, so no club is needed for a re-draw."""
    automatic_photo_protection: bool = False
    """Photo coverage prevents an automatic draw, including one already in progress."""
    custom_portrait: bool = False
    """The user's portrait takes precedence over every AI job, including manual requests."""
    outfit_period: str | None = None
    portrait_locked: bool = False
    media_role: str | None = None
    agent_elite_client_count: int = 0
    agent_priority_client_count: int = 0
    agent_max_client_ca: int = 0


@dataclass(frozen=True, slots=True)
class DesiredJob:
    kind: JobKind
    group: Group
    tier: int
    rank: float
    target_club_id: int | None
    target_band: str | None
    reason: str
    target_outfit: str | None = None

    def same_target(self, job: JobState) -> bool:
        return (
            self.kind,
            self.group,
            self.target_club_id,
            self.target_band,
            self.target_outfit,
        ) == (
            job.kind,
            job.group,
            job.target_club_id,
            job.target_band,
            job.target_outfit,
        )

    def same_as(self, job: JobState) -> bool:
        return self.same_target(job) and (self.tier, self.rank) == (job.tier, job.rank)


@dataclass(frozen=True, slots=True)
class Enqueue:
    unique_id: int
    job: DesiredJob


@dataclass(frozen=True, slots=True)
class Update:
    job_id: int
    unique_id: int
    job: DesiredJob


@dataclass(frozen=True, slots=True)
class Cancel:
    job_id: int
    unique_id: int
    reason: str
    status: Literal["queued", "running"] = "queued"


type Action = Enqueue | Update | Cancel


@dataclass(frozen=True, slots=True)
class Plan:
    enqueue: tuple[Enqueue, ...] = ()
    update: tuple[Update, ...] = ()
    cancel: tuple[Cancel, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.enqueue or self.update or self.cancel)


# Jobs that keep the character sheet and replace an existing picture. Only these can use
# that picture as a reference; "initial" has none and "reroll" ("new face") changes the
# sheet. "redraw" covers a requested new picture and an automatic season outfit.
REFERENCE_KINDS = frozenset({"kit", "age", "upgrade", "redraw"})


def reference_scale(kind: str, at_my_club: bool, s: ReferenceSettings) -> float | None:
    """The reference-picture strength for a job, or None to draw without one.

    `at_my_club` is where the player is when the new picture is drawn.
    """
    if not s.enabled or kind not in REFERENCE_KINDS:
        return None
    if not at_my_club and not s.other_clubs:
        return None
    return s.scale


def queue_position(
    group: Group,
    at_my_club: bool,
    club_since: date | None,
    pa: int | None,
    *,
    media_role: str | None = None,
    agent_elite_client_count: int = 0,
    agent_priority_client_count: int = 0,
    agent_max_client_ca: int = 0,
) -> tuple[int, float]:
    """(tier, rank) for an automatic job; the queue runs lowest first."""
    if media_role in AGENT_ROLES:
        if group is Group.A:
            # The save's client count is u32 and CA is at most 200. Pack the three
            # descending keys into the existing numeric rank, elite clients first.
            count = agent_elite_client_count * (1 << 32) + agent_priority_client_count
            return TIER_A, -float(count * 201 + agent_max_client_ca)
        if group is Group.B:
            # Every ordinary B job precedes the agent B tier. At equal exposure and CA,
            # player agents precede intermediaries (who typically have no clients).
            score = (agent_priority_client_count * 201 + agent_max_client_ca) * 2
            return TIER_B_AGENT, -float(score + (media_role == AGENT))
    if group is Group.A and at_my_club:
        return TIER_A_MY_CLUB, -float(club_since.toordinal() if club_since else 0)
    return _GROUP_TIER[group], -float(pa or 0)


def desired_job(s: PlayerPlanState) -> DesiredJob | None:
    """The one automatic job this player needs now, or None."""
    group = s.classification.group
    if (
        s.portrait_locked
        or s.custom_portrait
        or s.automatic_photo_protection
        or group is None
        or s.age_band is None
    ):
        return None
    agent = s.media_role in AGENT_ROLES
    if agent and s.image is not None:
        return None  # agents retain the current portrait until a manual request
    tier, rank = queue_position(
        group,
        s.at_my_club,
        s.club_since,
        s.pa,
        media_role=s.media_role,
        agent_elite_client_count=s.agent_elite_client_count,
        agent_priority_client_count=s.agent_priority_client_count,
        agent_max_client_ca=s.agent_max_client_ca,
    )

    def job(kind: JobKind, reason: str) -> DesiredJob:
        return DesiredJob(
            kind,
            group,
            tier,
            rank,
            s.club_id,
            s.age_band,
            reason,
            None if agent else s.outfit_period,
        )

    img = s.image
    if img is None:
        return job("initial", "first picture")
    if s.club_id is None and not s.media:
        return None  # a re-draw needs a kit; wait for the next club
    if group is Group.A and img.group is not Group.A:
        return job("upgrade", f"promoted to A from {img.group.label}")
    if s.classification.tracked:
        if s.club_id != img.club_id and not s.media:
            return job("kit", "changed club")
        if img.age_band is not None and s.age_band != img.age_band:
            return job("age", f"age band {img.age_band} to {s.age_band}")
    if (
        s.outfit_period
        and img.outfit_period
        and period_order(s.outfit_period) > period_order(img.outfit_period)
    ):
        return job("redraw", f"season outfit {period_label(s.outfit_period)}")
    return None


def plan_player(s: PlayerPlanState) -> Action | None:
    want = desired_job(s)
    active = s.active_job
    if active is not None:
        if s.custom_portrait and active.status in ("queued", "running"):
            return Cancel(active.job_id, s.unique_id, "custom portrait", active.status)
        if s.portrait_locked and not active.manual:
            if active.status == "queued":
                return Cancel(active.job_id, s.unique_id, "portrait locked")
            return None
        if active.status == "running" and not active.manual:
            if any(why.code == "my_club_manual" for why in s.classification.why):
                return Cancel(active.job_id, s.unique_id, "my club part is manual only", "running")
            if s.automatic_photo_protection:
                return Cancel(active.job_id, s.unique_id, "automatic portrait protected", "running")
            if (
                active.kind == "redraw"
                and active.target_outfit
                and (want is None or not want.same_target(active))
            ):
                return Cancel(
                    active.job_id, s.unique_id, "season outfit no longer needed", "running"
                )
        if active.status != "queued":
            return None
        if active.manual:
            if not s.manual_allowed:
                return Cancel(active.job_id, s.unique_id, "player no longer eligible")
            if s.manual_band is None:
                return Cancel(active.job_id, s.unique_id, "age unknown")
            # Keep the user's kind, group and priority; refresh only snapshot targets.
            refreshed = DesiredJob(
                active.kind,
                active.group,
                active.tier,
                active.rank,
                s.club_id,
                s.manual_band,
                active.reason,
                None if s.media_role in AGENT_ROLES else s.outfit_period,
            )
            return (
                Update(active.job_id, s.unique_id, refreshed)
                if not refreshed.same_as(active)
                else None
            )
        if want is None:
            if s.classification.group is None:
                why = "no longer qualifies"
            elif s.age_band is None:
                why = "age unknown"
            else:
                why = "no longer needed"
            return Cancel(active.job_id, s.unique_id, why)
        if not want.same_as(active):
            return Update(active.job_id, s.unique_id, want)
        return None
    if want is None:
        return None
    failed = s.last_failed_job
    if failed is not None and want.same_target(failed):
        return None
    return Enqueue(s.unique_id, want)


def plan(states: Iterable[PlayerPlanState]) -> Plan:
    """Every person's action."""
    enqueue: list[Enqueue] = []
    update: list[Update] = []
    cancel: list[Cancel] = []
    for s in states:
        match plan_player(s):
            case Enqueue() as a:
                enqueue.append(a)
            case Update() as a:
                update.append(a)
            case Cancel() as a:
                cancel.append(a)
                if a.status == "running":
                    # A sync may replace a running seasonal look with a later period or
                    # a higher priority redraw. Retire its claim and plan the free slot
                    # together; the old worker cannot commit or requeue it on interruption.
                    followup = plan_player(replace(s, active_job=None))
                    if isinstance(followup, Enqueue):
                        enqueue.append(followup)
            case None:
                pass
    return Plan(tuple(enqueue), tuple(update), tuple(cancel))
