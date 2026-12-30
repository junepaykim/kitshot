"""Pure group and tracking rules (spec section 2).

Every number means "at least" and CA/PA conditions use OR (Phase 16). Who each tier picks comes
from the effective cutoffs (core/cutoffs.py): my club's tiers, shares of my league, the league
above and below and the continental competitions my club plays in, and global numbers. The
share rules pick only candidates: newgens and, when enabled, known photo-less players (every
pre-existing player while photos are ignored at all clubs, BUG-020); academy rules stay newgens'
own. Own-club youth coaches are group B and other staff at my club are
group A. The player liaison officer and supporter spokesperson are tracked at my club in
groups A and B respectively. Regular journalists and the personal assistant are tracked in
group A; other journalists and press officers are group B and untracked unless pinned to A.
Eligible agents and intermediaries receive a one-time group A or B portrait. Everyone keeps existing
FM or external portraits unless a group pin, the club override or the all-club override applies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from kitshot.core.cutoffs import OFF, Cut, Cutoffs, Met
from kitshot.core.records import (
    AGENT_ROLES,
    CLUB_MEDIA_ROLES,
    CLUB_SUPPORT_ROLES,
    HUMAN_MANAGER_JOB,
    INTERMEDIARY,
    PLAYER_LIAISON_OFFICER,
    SUPPORTER_SPOKESPERSON,
    is_first_team_manager,
)

if TYPE_CHECKING:
    from kitshot.core.settings_values import Settings


class Group(StrEnum):
    A = "a"
    B = "b"
    C = "c"

    @property
    def label(self) -> str:
        return self.value.upper()


CLUB_SUPPORT_GROUPS = {PLAYER_LIAISON_OFFICER: Group.A, SUPPORTER_SPOKESPERSON: Group.B}
_STAFF_MEDIA_GROUPS = {"personal assistant": Group.A, **CLUB_SUPPORT_GROUPS}


# Lower is better.
GROUP_RANK = {Group.A: 0, Group.B: 1, Group.C: 2}

Pin = Literal["a", "b", "c", "never"]


@dataclass(frozen=True, slots=True)
class PlayerFacts:
    """What the rules need to know about one player, already resolved from the save."""

    unique_id: int
    is_newgen: bool
    ca: int
    pa: int | None
    in_scope: bool
    """In the chosen football (`eligibility.football`)."""
    at_my_club: bool
    in_my_league: bool
    in_continental: bool
    """At a club in a continental competition my club plays in."""
    academy: bool
    """A newgen who came through my academy (spec section 2)."""
    pin: Pin | None = None
    is_staff: bool = False
    """A staff member rather than a player, including other clubs' first-team managers."""
    photo: bool | None = None
    """FM27 shows its own or an external photo. None means its absence is unknown."""
    youth: bool = False
    """A player at my club in one of its teams other than the first team."""
    media: str | None = None
    """"journalist", a club contact, an agent or intermediary; None for players and staff."""
    local_media: bool = False
    """A journalist with relevant press-conference coverage, an intermediary from my club's country,
    or a contact at my club."""
    staff_job: str | None = None
    league_offset: int | None = None
    """How many levels their club's league is above mine (1: the league above, -1: below);
    None when it is not on my nation's ladder (core/leagues.py)."""
    loaned_out: bool = False
    """A player my club has loaned out to another club."""
    facepack: bool | None = False
    """An external pack maps a portrait. None means its scan was incomplete."""
    age: int | None = None
    """Age in years at the last save date."""
    regular_journalist: bool = False
    youth_coach_only: bool = False
    """All of this staff member's jobs at my club are coaching its U23, U21 or U18 squads."""
    agent_status: int | None = None
    agent_client_count: int = 0
    agent_elite_client_count: int = 0
    agent_priority_client_count: int = 0
    agent_max_client_ca: int = 0
    agent_my_club_client_count: int = 0
    agent_my_league_client_count: int = 0
    agent_adjacent_client_count: int = 0
    agent_continental_client_count: int = 0
    agent_in_my_continent: bool = False
    agent_pending_group: Group | None = None
    """The prior automatic tier while a migrated career awaits usable exposure facts."""


@dataclass(frozen=True, slots=True)
class Rules:
    """The switches the rules follow, from the settings."""

    staff: bool = True
    """Settings `staff.enabled`: my club's staff and eligible league managers get pictures."""
    no_photo: bool = True
    """Settings `no_photo.enabled`: pre-existing players without a photo are candidates."""
    journalists: bool = True
    """Settings `media.journalists`: press-conference journalists covering my club are in group B."""
    press_officers: bool = True
    """Settings `media.press_officers`: my club's press officers are in group B."""

    include_human_manager: bool = True
    ignore_facepacks: bool = False
    """At my club the normal selection rules may override FM and external photos."""
    ignore_photos_everywhere: bool = False
    """Settings `facepacks.ignore_everywhere` (BUG-020): FM and external photos protect no one
    at any club, and every pre-existing player is a candidate, photo or not. Serves FM27's
    fake-player saves, whose players keep real UIDs (and so real photo entries) in game."""

    agents: bool = True
    """Settings `media.agents`: eligible agents and intermediaries receive one portrait."""

    @classmethod
    def of(cls, settings: Settings) -> Rules:
        return cls(
            staff=settings.staff.enabled,
            include_human_manager=settings.staff.include_human_manager,
            ignore_facepacks=settings.facepacks.ignore_at_my_club,
            ignore_photos_everywhere=settings.facepacks.ignore_everywhere,
            no_photo=settings.no_photo.enabled,
            journalists=settings.media.journalists,
            press_officers=settings.media.press_officers,
            agents=settings.media.agents,
        )


ALL_RULES = Rules()
"""The default selection rules."""


WHO_TEXT = {"newgen": "newgen", "no_photo": "no photo", "existing": "pre-existing"}
WHERE_TEXT = {
    "league": "in my league",
    "above": "in the league above",
    "below": "in the league below",
    "continental": "in a continental competition",
}
_PART_REASON = {
    "first_team": "in my club's first team",
    "youth": "in my club's youth or reserve team",
    "loans": "loaned out by my club",
}
_PART_SHORT = {"first_team": "first team", "youth": "youth team", "loans": "on loan"}
MY_CLUB_PARTS = tuple(_PART_REASON)
MY_CLUB_MANUAL = OFF
"""A part of my club's tier (`cutoffs.my_club.*`) set to Manual only: nobody in it is drawn
unless hand-picked or pinned."""
_TEXT = {
    "staff": "on my club's staff",
    "youth_coach": "coaches my club's U23, U21 or U18 squad",
    "manager_no_photo": "manager in my league without a photo",
    "manager_league": "manager in my league",
    "journalist": "press-conference journalist covering my club's country",
    "regular_journalist": "a regular journalist at my club",
    "press_officer": "my club's press officer",
    "super_agent": "super-agent",
    "agent": "player agent",
    "top_intermediary": "top intermediary",
    "intermediary": "intermediary",
    "agents_off": "agent pictures are off (settings: agents)",
    "personal_assistant": "my manager's personal assistant",
    "player_liaison_officer": "my club's player liaison officer",
    "supporter_spokesperson": "my club's supporter spokesperson",
    "academy": "came through my academy",
    "not_mens": "not in the chosen football",
    "outside_scope": "outside the automatic portrait scope",
    "pin_never": "pinned to never",
    "human_manager_off": "automatic portraits for my manager are off",
    "facepack": "the external facepack's picture is kept",
    "game_photo": "FM27's photo is kept",
    "facepack_unknown": "waiting for a complete external facepack scan",
    "staff_off": "staff pictures are off (settings: staff)",
    "tracked_regular": "tracked: a regular at my club",
    "tracked_academy": "tracked: came through my academy",
    "tracked_loan": "tracked while I hold the contract",
    "tracked_at_club": "tracked while at my club",
    "left_staff": "no longer on my club's staff",
    "gone": "not in the latest save",
}
WHY_CODES = (*_TEXT, "part", "part_cut", "cut", "pin", "my_club_manual")
"""Every reason's code: the pages word each as `why.<code>` (Phase 17h)."""


@dataclass(frozen=True, slots=True)
class Why:
    """One reason as a code and the values it names (Phase 17h). The pages word it from the
    catalogs; `text` is the English sentence the command line and exports print."""

    code: str
    met: Met | None = None
    """The CA or PA condition that holds ("cut", "part_cut")."""
    who: str | None = None
    """Whom a cut picked ("cut"): "newgen", "no_photo", or "existing" (any pre-existing
    player while photos are ignored at every club, BUG-020)."""
    where: str | None = None
    """Where the cut applies ("cut"): a WHERE_TEXT key, None for everywhere."""
    part: str | None = None
    """The part of my club ("part", "part_cut", "my_club_manual"): "first_team", "youth" or
    "loans"."""
    group: str | None = None
    """The group a person is pinned to ("pin")."""

    @property
    def text(self) -> str:
        match self.code:
            case "part":
                return _PART_REASON[self.part or ""]
            case "part_cut":
                return f"{_PART_SHORT[self.part or '']}, {self.met.text if self.met else ''}"
            case "cut":
                who = WHO_TEXT[self.who or ""]
                met = self.met.text if self.met else ""
                if self.where is None:
                    return f"{who}, {met}"
                sep = " " if self.who == "newgen" else ", "
                return f"{who}{sep}{WHERE_TEXT[self.where]}, {met}"
            case "pin":
                return f"pinned to {(self.group or '').upper()}"
            case "my_club_manual":
                return f"{_PART_SHORT[self.part or '']}: manual portraits only"
        return _TEXT[self.code]

    @property
    def complete(self) -> bool:
        """Whether its code is known and has the values it names (a stored one may not)."""
        if self.code in _TEXT:
            return True
        part = self.part in _PART_REASON
        match self.code:
            case "part" | "my_club_manual":
                return part
            case "part_cut":
                return part and self.met is not None
            case "cut":
                where = self.where is None or self.where in WHERE_TEXT
                return self.who in WHO_TEXT and where and self.met is not None
            case "pin":
                return self.group in ("a", "b", "c")
        return False

    @property
    def tracking(self) -> bool:
        """Says why the person is tracked rather than why they are in their group."""
        return self.code.startswith("tracked_")

    def to_json(self) -> dict[str, Any]:
        """The code and the values it has, flat: what `players.why` stores."""
        out: dict[str, Any] = {"code": self.code}
        if self.met is not None:
            out.update(
                attr=self.met.attr, value=self.met.value, at=self.met.at, share=self.met.share
            )
        for name in ("who", "where", "part", "group"):
            if (value := getattr(self, name)) is not None:
                out[name] = value
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Why:
        met = None
        if "attr" in data:
            met = Met(data["attr"], data["value"], data["at"], data.get("share"))
        return cls(
            data["code"],
            met,
            data.get("who"),
            data.get("where"),
            data.get("part"),
            data.get("group"),
        )


def whys_from_json(text: str | None) -> tuple[Why, ...] | None:
    """The stored `players.why` list; None for a row not classified since it was added (its
    English `reasons` stand until then) or one this code cannot read."""
    if not text:
        return None
    try:
        whys = tuple(Why.from_json(item) for item in json.loads(text))
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    return whys if all(w.complete for w in whys) else None


def whys_to_json(whys: tuple[Why, ...]) -> str:
    return json.dumps([w.to_json() for w in whys])


@dataclass(frozen=True, slots=True)
class Classification:
    group: Group | None
    tracked: bool
    reasons: tuple[str, ...]
    """In English, for the command line and exports: each `why`'s text."""
    why: tuple[Why, ...] = ()


def classified(
    group: Group | None, tracked: bool, whys: list[Why] | tuple[Why, ...]
) -> Classification:
    """A classification with its reasons as records and as English text."""
    return Classification(group, tracked, tuple(w.text for w in whys), tuple(whys))


def _either(f: PlayerFacts, ca: Cut, pa: Cut) -> Met | None:
    """The first of the CA and PA conditions that holds, or None."""
    return ca.met("CA", f.ca) or pa.met("PA", f.pa)


def without_photo(f: PlayerFacts) -> bool:
    """A pre-existing player FM27 shows no photo for: neither its own nor a facepack's."""
    return not f.is_newgen and not f.is_staff and not f.media and f.photo is False


def is_candidate(f: PlayerFacts, rules: Rules = ALL_RULES) -> bool:
    """Someone the share and global rules can pick: a newgen, or (with `rules.no_photo`) a
    pre-existing player without a photo, or (with `rules.ignore_photos_everywhere`) any
    pre-existing player. Staff and media never are."""
    if f.is_staff or f.media or _automatic_photo_protection(f, rules):
        return False
    return f.is_newgen or rules.ignore_photos_everywhere or (rules.no_photo and without_photo(f))


def portrait_protection(
    *,
    pin: Pin | None,
    at_my_club: bool,
    ignore_at_my_club: bool,
    facepack: bool | None,
    photo: bool | None,
    ignore_everywhere: bool = False,
) -> str | None:
    """Why a Kitshot portrait is suppressed, or a draw must wait for a complete scan.

    Publication supplies only confirmed coverage. An incomplete scan defers automatic
    selection but leaves existing pictures alone until the scan confirms a replacement.
    `ignore_everywhere` (BUG-020) drops the photo and facepack checks at every club; a
    "never" pin still wins.
    """
    if pin == "never":
        return "pin_never"
    if pin is not None or ignore_everywhere or (at_my_club and ignore_at_my_club):
        return None
    if facepack:
        return "facepack"
    if photo:
        return "game_photo"
    if facepack is None:
        return "facepack_unknown"
    return None


def _automatic_photo_protection(f: PlayerFacts, rules: Rules) -> str | None:
    return portrait_protection(
        pin=None,
        at_my_club=f.at_my_club,
        ignore_at_my_club=rules.ignore_facepacks,
        facepack=f.facepack,
        photo=f.photo,
        ignore_everywhere=rules.ignore_photos_everywhere,
    )


def _automatic_exclusion(f: PlayerFacts, cuts: Cutoffs, rules: Rules) -> str | None:
    if cuts.scope != "all":
        if f.media in AGENT_ROLES:
            included = f.agent_my_club_client_count > 0 or (
                cuts.scope == "my_league" and f.agent_my_league_client_count > 0
            )
        elif f.media:
            included = f.regular_journalist or (f.media in CLUB_MEDIA_ROLES and f.local_media)
        else:
            included = f.at_my_club or (cuts.scope == "my_league" and f.in_my_league)
        if not included:
            return "outside_scope"
    return _automatic_photo_protection(f, rules)


def my_club_part(f: PlayerFacts) -> str | None:
    """Which part of my club a player is in: "loans", "youth" or "first_team"; None for
    someone not at my club, staff and media."""
    if not f.at_my_club or f.is_staff or f.media:
        return None
    if f.loaned_out:
        return "loans"
    return "youth" if f.youth else "first_team"


def my_club_manual_part(f: PlayerFacts, cuts: Cutoffs) -> str | None:
    """The player's part of my club when that part is set to Manual only, else None."""
    part = my_club_part(f)
    return part if part is not None and getattr(cuts, part) == MY_CLUB_MANUAL else None


def _within_max_age(age: int | None, maximum: int | None) -> bool:
    return maximum is None or (age is not None and 0 <= age <= maximum)


def agent_default_group(role: str, status: int | None, elite_client_count: int) -> Group:
    """One-time agent portrait quality, independent of automatic exposure filtering."""
    if role == INTERMEDIARY:
        return Group.A if status == 3 else Group.B
    return Group.A if status == 2 and elite_client_count >= 3 else Group.B


def _agent_has_exposure(f: PlayerFacts) -> bool:
    """Whether a non-top agent or intermediary is relevant to the managed club."""
    if f.media == INTERMEDIARY:
        return (f.agent_status == 2 and f.agent_in_my_continent) or (
            f.agent_status == 1 and f.local_media
        )
    return (
        f.agent_my_club_client_count > 0
        or f.agent_my_league_client_count > 0
        or f.agent_adjacent_client_count > 0
        or f.agent_continental_client_count > 0
    )


def rule_matches(
    f: PlayerFacts, cuts: Cutoffs, rules: Rules = ALL_RULES
) -> list[tuple[Group, Why]]:
    """Every group rule the person meets, with its reason, ignoring pins."""
    matches: list[tuple[Group, Why]] = []
    if _automatic_exclusion(f, cuts, rules):
        return matches
    if f.is_staff:
        if not rules.staff:
            return matches
        if f.at_my_club:
            if f.staff_job == HUMAN_MANAGER_JOB and not rules.include_human_manager:
                return matches
            if f.youth_coach_only:
                matches.append((Group.B, Why("youth_coach")))
            else:
                matches.append((Group.A, Why("staff")))
        elif f.in_my_league and is_first_team_manager(f.staff_job):
            if f.photo is False:
                matches.append((Group.C, Why("manager_no_photo")))
            elif rules.ignore_photos_everywhere:
                # BUG-020: with photos ignored everywhere, every rival manager in my league.
                matches.append((Group.C, Why("manager_league")))
        return matches
    if f.media in AGENT_ROLES:
        if rules.agents:
            group = f.agent_pending_group or agent_default_group(
                f.media, f.agent_status, f.agent_elite_client_count
            )
            reason = f.media
            if group is Group.A:
                reason = "top_intermediary" if f.media == INTERMEDIARY else "super_agent"
            if f.agent_pending_group is not None or group is Group.A or _agent_has_exposure(f):
                matches.append((group, Why(reason)))
        return matches
    if f.media == "journalist":
        if f.regular_journalist and rules.journalists:
            matches.append((Group.A, Why("regular_journalist")))
        elif f.local_media and rules.journalists:
            matches.append((Group.B, Why("journalist")))
        return matches
    if f.media is not None and (staff_group := _STAFF_MEDIA_GROUPS.get(f.media)) is not None:
        if f.local_media and rules.staff:
            matches.append((staff_group, Why(f.media.replace(" ", "_"))))
        return matches
    if f.media == "press officer":
        if f.local_media and rules.press_officers:
            matches.append((Group.B, Why("press_officer")))
        return matches

    league_age_ok = _within_max_age(f.age, cuts.league_max_age)
    global_age_ok = _within_max_age(f.age, cuts.everywhere_max_age)
    in_my_league = f.in_my_league and league_age_ok
    part = my_club_part(f)
    if part is not None:
        configured = getattr(cuts, part)
        if configured == MY_CLUB_MANUAL:
            # Manual only (spec section 2): no my-club tier and none of the league, adjacent,
            # continental or everywhere cuts either; only a pin draws them.
            return matches
        tier = Group(configured)
        matches.append((tier, Why("part", part=part)))
        if tier is not Group.A:
            # Youth, loanees (and a first team set lower) reach A by my league's or the global
            # A cut, whoever they are, subject to the age limit of that cut.
            met = (
                _either(f, cuts.league_cut("a_ca"), cuts.league_cut("a_pa"))
                if league_age_ok
                else None
            )
            if met is None and global_age_ok:
                met = _either(f, cuts.everywhere_cut("a_ca"), cuts.everywhere_cut("a_pa"))
            if met:
                matches.append((Group.A, Why("part_cut", met, part=part)))

    if f.is_newgen:
        who = "newgen"
    elif rules.no_photo and without_photo(f):
        who = "no_photo"
    elif rules.ignore_photos_everywhere:
        who = "existing"
    else:
        return matches

    def league(tier: Group, where: str, ca: Cut, pa: Cut) -> None:
        if met := _either(f, ca, pa):
            matches.append((tier, Why("cut", met, who=who, where=where)))

    def everywhere(tier: Group) -> None:
        if not global_age_ok:
            return
        g = tier.value
        if met := _either(f, cuts.everywhere_cut(f"{g}_ca"), cuts.everywhere_cut(f"{g}_pa")):
            matches.append((tier, Why("cut", met, who=who)))

    everywhere(Group.A)
    if in_my_league:
        league(Group.A, "league", cuts.league_cut("a_ca"), cuts.league_cut("a_pa"))
    if f.is_newgen and cuts.academy_alumni and f.academy and part is None:
        # Once they leave (spec section 2): while at my club, my club's tier is theirs.
        matches.append((Group.B, Why("academy")))
    if in_my_league:
        league(Group.B, "league", cuts.league_cut("b_ca"), cuts.league_cut("b_pa"))
    if f.league_offset == 1:
        league(Group.B, "above", cuts.other_cut("above_b_ca"), Cut(None))
    if f.in_continental:
        league(Group.B, "continental", cuts.other_cut("continental_b_ca"), Cut(None))
    everywhere(Group.B)
    if in_my_league:
        league(Group.C, "league", cuts.league_cut("c_ca"), cuts.league_cut("c_pa"))
    if f.league_offset == 1:
        league(Group.C, "above", cuts.other_cut("above_c_ca"), Cut(None))
    if f.league_offset == -1:
        league(Group.C, "below", cuts.other_cut("below_c_ca"), Cut(None))
    everywhere(Group.C)
    return matches


def classify(f: PlayerFacts, cuts: Cutoffs, rules: Rules = ALL_RULES) -> Classification:
    """The person's group, whether they are tracked, and why.

    - Players outside the eligible football (women's clubs) are ignored, pins included.
    - A pin overrides the rules: "never" excludes the person, a group sets it exactly.
    - A part of my club set to Manual only ("-") gets no automatic group, whatever the cuts
      say; its reasons say so ("my_club_manual"). A group pin still draws and tracks them.
    - Otherwise the person takes the highest group any rule gives.
    - Group A players are tracked; so is a player at my club while there (a loanee while I
      hold the contract), and an academy newgen, for good.
    - My club's staff are tracked. Youth-only coaches receive group B and other staff and my
      manager's personal assistant receive group A while `rules.staff` is on.
      My manager also needs `rules.include_human_manager`. The player liaison officer and
      supporter spokesperson use the same staff switch, with groups A and B respectively.
    - Players, staff and media keep FM photos and external facepack portraits. The club switch
      bypasses protection at my club, the all-club switch (BUG-020) at every club, and a
      positive pin bypasses it for that person.
    - Regular journalists are group A. Other local journalists and press officers get one
      group B portrait. Group A journalists and contacts are tracked for age changes.
    - Eligible agents and intermediaries receive one group A or B portrait and are never tracked.
    """
    if not f.in_scope:
        return classified(None, False, [Why("not_mens")])

    player = not f.is_staff and not f.media
    academy_tracked = cuts.academy_alumni and f.academy and f.is_newgen and player

    if f.pin == "never":
        return classified(None, False, [Why("pin_never")])

    if f.pin is not None:
        group = Group(f.pin)
        whys = [Why("pin", group=group.value)]
    elif matches := rule_matches(f, cuts, rules):
        group = min((m[0] for m in matches), key=GROUP_RANK.__getitem__)
        whys = [why for grp, why in matches if grp is group]
    elif (manual := my_club_manual_part(f, cuts)) is not None:
        manual_whys = [Why("my_club_manual", part=manual)]
        if reason := _automatic_exclusion(f, cuts, rules):
            manual_whys.append(Why(reason))
        return classified(None, False, manual_whys)
    elif reason := _automatic_exclusion(f, cuts, rules):
        return classified(None, False, [Why(reason)])
    elif f.is_staff and f.at_my_club:
        reason = "human_manager_off" if rules.staff else "staff_off"
        return classified(None, False, [Why(reason)])
    elif f.media in AGENT_ROLES and not rules.agents:
        return classified(None, False, [Why("agents_off")])
    elif f.media in CLUB_SUPPORT_ROLES and f.local_media and not rules.staff:
        return classified(None, False, [Why("staff_off")])
    else:
        return classified(None, False, [])

    if f.media:
        if f.media in AGENT_ROLES:
            return classified(group, False, whys)
        if f.media in CLUB_SUPPORT_ROLES and f.local_media:
            whys.append(Why("tracked_at_club"))
            return classified(group, True, whys)
        regular = group is Group.A
        if regular:
            whys.append(Why("tracked_regular"))
        return classified(group, regular, whys)
    part = my_club_part(f)
    tracked_at_club = part is not None or (
        f.is_staff and f.at_my_club and f.youth_coach_only and f.pin is None
    )
    tracked = group is Group.A or academy_tracked or tracked_at_club
    if group is not Group.A:
        if academy_tracked:
            whys.append(Why("tracked_academy"))
        elif part == "loans":
            whys.append(Why("tracked_loan"))
        elif tracked_at_club:
            whys.append(Why("tracked_at_club"))
    return classified(group, tracked, whys)
