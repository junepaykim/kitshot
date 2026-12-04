"""Match conferences in the current save, managed appointment and domestic league."""

from __future__ import annotations

import struct
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

from kitshot.core.records import MatchConference
from kitshot.datasource import conference_recaps

if TYPE_CHECKING:
    from kitshot.datasource.people import Outlet, PersonRecord

_BUILDS = {"27.1.0+2505117", "27.1.1+2511875"}
_SCHEMAS = {"game_db": 4000, "humans": 24, "news": 2964, "press_conference_manager": 10}
_MATCH_KINDS = (1, 2)
type Clock = tuple[date, int]
type FixtureKey = tuple[date, int, int, int]  # day, stage, home/away, opponent team
type ReporterLinks = tuple[dict[int, int], dict[int, int]]  # local ref -> outlet / game ID


@dataclass(frozen=True)
class Team:
    team_id: int
    club_uid: int
    manager_uid: int


@dataclass(frozen=True)
class ScheduledMatch:
    fixture: FixtureKey
    competition: int
    season: int


def managed_team(info: Any, managed: Sequence[Any], clubs: Iterable[Any]) -> Team | None:
    schemas = getattr(info, "section_schemas", {})
    if (
        info.game != "FM27"
        or info.build not in _BUILDS
        or len(managed) != 1
        or any(schemas.get(k) != v for k, v in _SCHEMAS.items())
    ):
        return None
    manager = managed[0]
    if not manager.manager_staff_uid:
        return None
    teams = [
        t.team_id
        for c in clubs
        if c.uid == manager.club_uid
        for t in c.teams
        if t.slot == 0 and not t.is_affiliate
    ]
    return Team(teams[0], manager.club_uid, manager.manager_staff_uid) if len(teams) == 1 else None


def scheduled_matches(
    fixtures: Iterable[Any], team: Team, comp_keys: Mapping[int, int]
) -> tuple[ScheduledMatch, ...]:
    matches = []
    for f in fixtures:
        if f.home_team_id == team.team_id:
            side, opponent, club, slot = 1, f.away_team_id, f.home_club_uid, f.home_team_slot
        elif f.away_team_id == team.team_id:
            side, opponent, club, slot = 2, f.home_team_id, f.away_club_uid, f.away_team_slot
        else:
            continue
        if (
            club == team.club_uid
            and slot == 0
            and opponent is not None
            and f.date is not None
            and f.competition_id in comp_keys
            and f.stage_id is not None
            and f.season_start_year is not None
        ):
            matches.append(
                ScheduledMatch(
                    (f.date, f.stage_id, side, opponent),
                    comp_keys[f.competition_id],
                    f.season_start_year,
                )
            )
    return tuple(matches)


def current_fixtures(
    matches: Sequence[ScheduledMatch], league: int, season: int
) -> dict[FixtureKey, bool | None]:
    """Keep cup and other fixtures in consecutive seasons with proven current-league membership."""
    seasons = {m.season for m in matches if m.competition == league}
    first = season + 1
    while first - 1 in seasons:
        first -= 1
    allowed = {}
    for match in matches:
        if match.fixture in allowed:
            allowed[match.fixture] = None  # The four fields do not identify a unique match.
        else:
            allowed[match.fixture] = first <= match.season <= season
    return allowed


def appointment_start(staff: Iterable[Any], team: Team) -> date | None:
    """The current contract start is a conservative lower bound after a renewal."""
    managers = [s for s in staff if s.is_human_manager]
    if len(managers) != 1:
        return None
    s = managers[0]
    if (s.uid, s.club_uid, s.team_id, s.team_slot, s.job.raw if s.job else None) != (
        team.manager_uid,
        team.club_uid,
        team.team_id,
        0,
        16,
    ):
        return None
    return s.contract_start


def reporter_links(
    journalists: Sequence[PersonRecord], outlets: Sequence[Outlet]
) -> ReporterLinks | None:
    employers = {
        j.local_id + 1: j.outlet_ref
        for j in journalists
        if j.outlet_ref is not None and j.outlet_ref > 0
    }
    refs = [(ref, o.index + 1) for o in outlets for ref in o.reporter_refs]
    ids = {j.local_id + 1: j.game_unique_id for j in journalists}
    if len(ids) != len(journalists) or len(refs) != len(employers) or dict(refs) != employers:
        return None
    return employers, ids


def select_conferences(
    recaps: Iterable[conference_recaps.Recap],
    unreadable: Iterable[conference_recaps.UnreadableRecap],
    fixtures: Mapping[FixtureKey, bool | None],
    ids: Mapping[int, int],
    since: date,
    cutoff: Clock,
) -> tuple[MatchConference, ...]:
    """An uncertain match interrupts the rolling window; newer confirmed clocks survive."""
    barrier: Clock | None = None
    for bad in unreadable:
        if bad.kind is not None and bad.kind not in _MATCH_KINDS:
            continue
        if bad.date is None:
            return ()
        if since <= bad.date <= cutoff[0]:
            # An unknown slot could have been as late as the snapshot on this day.
            clock = min(cutoff, (bad.date, bad.slot if bad.slot is not None else 127))
            if bad.slot is not None and (bad.date, bad.slot) > cutoff:
                continue
            barrier = max(barrier, clock) if barrier else clock

    slots = defaultdict(list)
    items: dict[int, set[Clock]] = defaultdict(set)
    for r in recaps:
        clock = (r.date, r.slot)
        if r.date < since or clock > cutoff or (r.article_date, r.article_slot) > cutoff:
            continue
        slots[clock].append(r)
        items[r.item_id].add(clock)
    conflicting = {clock for clocks in items.values() if len(clocks) > 1 for clock in clocks}
    events = []
    for clock, copies in sorted(slots.items()):
        if not any(r.kind in _MATCH_KINDS for r in copies):
            continue
        if barrier is not None and clock <= barrier:
            continue
        r = copies[0]
        # Same feed item can be copied. Different items can also report the exact same
        # completed PCM event. A disagreement in the conference or its questions breaks the window.
        descriptions = {
            (c.serial, c.kind, c.subject_ref, c.fixture_descriptor, c.reporters) for c in copies
        }
        if len(descriptions) != 1 or clock in conflicting:
            events.clear()
            continue
        key = (r.fixture_date, r.stage_id, r.side, r.opponent_id)
        eligible = fixtures.get(key)
        if eligible is None:
            events.clear()  # An unresolvable match could belong to the current league/spell.
        if not eligible:
            continue
        events.append(MatchConference(r.date, r.slot, frozenset(ids[ref] for ref in r.reporters)))
    return tuple(events)


def read_conferences(
    save: Any,
    team: Team,
    since: date,
    fixtures: Mapping[FixtureKey, bool | None],
    links: ReporterLinks,
) -> tuple[MatchConference, ...]:
    info = save.info
    if (
        not any(fixtures.values())
        or info.game_date is None
        or not isinstance(info.time_slot, int)
        or not 0 <= info.time_slot <= 127
    ):
        return ()
    ctx = save._context
    with ctx.section("humans") as data:
        # Both supported builds use humans schema 24, count and first person selector at 8/10.
        if len(data) < 14 or data[:8] != b"\x03\x01tad.\x18\0":
            return ()
        count, human_ref = struct.unpack_from("<HI", data, 8)
    if count != 1 or not human_ref:
        return ()
    employers, ids = links
    with ctx.section("news") as news, ctx.section("press_conference_manager") as pcm:
        recaps, unreadable = conference_recaps.read_recaps(
            news, employers, human_ref, team.team_id, pcm
        )
    return select_conferences(
        recaps, unreadable, fixtures, ids, since, (info.game_date, info.time_slot)
    )
