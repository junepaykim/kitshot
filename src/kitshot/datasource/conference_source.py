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

_NEWS_SCHEMAS = {
    "27.1.0+2505117": 2964,
    "27.1.1+2511875": 2964,
    "27.2.0+2531741": 2976,
    "27.2.1+2536568": 2976,
}
_COMMON_SCHEMAS = {"game_db": 4000, "humans": 24, "press_conference_manager": 10}
_PENDING_NEWS_SCHEMA = 2976
_MATCH_KINDS = (1, 2)
type Clock = tuple[date, int]
type FixtureKey = tuple[date, int, int, int]  # day, stage, home/away, opponent team
type NeutralKey = tuple[date, int, int, int]  # day, stage, managed team, opponent team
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
    managed_team_id: int
    is_neutral_venue: bool | None = None
    opponent_team_slot: int | None = None


@dataclass(frozen=True)
class FixtureIndex:
    eligible: Mapping[FixtureKey, bool | None]
    neutral: Mapping[NeutralKey, FixtureKey | None]

    def canonical(self, recap: conference_recaps.Recap) -> FixtureKey | None:
        if recap.fixture_date is None or recap.stage_id is None or recap.opponent_id is None:
            return None
        if recap.side == 3:
            return self.neutral.get(
                (recap.fixture_date, recap.stage_id, recap.team_id, recap.opponent_id)
            )
        return recap.fixture_date, recap.stage_id, recap.side, recap.opponent_id


def _news_schema(info: Any) -> int | None:
    schemas = getattr(info, "section_schemas", {})
    news = _NEWS_SCHEMAS.get(info.build)
    if (
        info.game == "FM27"
        and news is not None
        and schemas.get("news") == news
        and all(schemas.get(k) == v for k, v in _COMMON_SCHEMAS.items())
    ):
        return news
    return None


def managed_team(info: Any, managed: Sequence[Any], clubs: Iterable[Any]) -> Team | None:
    if len(managed) != 1 or _news_schema(info) is None:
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
            opponent_slot = f.away_team_slot
        elif f.away_team_id == team.team_id:
            side, opponent, club, slot = 2, f.home_team_id, f.away_club_uid, f.away_team_slot
            opponent_slot = f.home_team_slot
        else:
            continue
        if (
            club == team.club_uid
            and slot == 0
            and opponent is not None
            and opponent != team.team_id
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
                    team.team_id,
                    f.is_neutral_venue,
                    opponent_slot,
                )
            )
    return tuple(matches)


def current_fixtures(matches: Sequence[ScheduledMatch], league: int, season: int) -> FixtureIndex:
    """Keep cup and other fixtures in consecutive seasons with proven current-league membership."""
    seasons = {m.season for m in matches if m.competition == league}
    first = season + 1
    while first - 1 in seasons:
        first -= 1
    allowed: dict[FixtureKey, bool | None] = {}
    neutral: dict[NeutralKey, FixtureKey | None] = {}
    for match in matches:
        if match.fixture in allowed:
            allowed[match.fixture] = None  # The four fields do not identify a unique match.
        else:
            allowed[match.fixture] = first <= match.season <= season
        day, stage, _, opponent = match.fixture
        key = (day, stage, match.managed_team_id, opponent)
        if key in neutral or match.is_neutral_venue is not True or match.opponent_team_slot != 0:
            neutral[key] = None
        else:
            neutral[key] = match.fixture
    return FixtureIndex(allowed, neutral)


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
    fixtures: FixtureIndex,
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
    identities: dict[tuple[int, int, int], set[Clock]] = defaultdict(set)
    pending = set()
    for r in recaps:
        clock = (r.date, r.slot)
        if r.date < since or clock > cutoff:
            continue
        if not r.publication_pending and (r.article_date, r.article_slot) > cutoff:
            continue
        slots[clock].append(r)
        if r.item_id is not None:
            items[r.item_id].add(clock)
        identity = (r.human_ref, r.team_id, r.serial)
        identities[identity].add(clock)
        if r.publication_pending:
            pending.add(identity)
    conflicting = {clock for clocks in items.values() if len(clocks) > 1 for clock in clocks}
    for identity in pending:
        clocks = identities[identity]
        if len(clocks) > 1:
            conflicting.update(clocks)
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
            (
                c.human_ref,
                c.team_id,
                c.serial,
                c.kind,
                c.subject_ref,
                c.fixture_date,
                c.stage_id,
                c.side,
                c.opponent_id,
                c.fixture_descriptor,
                c.reporters,
                c.outlets,
                c.question_block,
            )
            for c in copies
        }
        if len(descriptions) != 1 or clock in conflicting:
            events.clear()
            continue
        key = fixtures.canonical(r)
        eligible = fixtures.eligible.get(key) if key is not None else None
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
    fixtures: FixtureIndex,
    links: ReporterLinks,
) -> tuple[MatchConference, ...]:
    info = save.info
    news_schema = _news_schema(info)
    if (
        news_schema is None
        or not any(fixtures.eligible.values())
        or info.game_date is None
        or not isinstance(info.time_slot, int)
        or not 0 <= info.time_slot <= 127
    ):
        return ()
    ctx = save._context
    with ctx.section("humans") as data:
        # Humans schema 24 stores count and first person selector at offsets 8 and 10.
        if len(data) < 14 or data[:8] != b"\x03\x01tad.\x18\0":
            return ()
        count, human_ref = struct.unpack_from("<HI", data, 8)
    if count != 1 or not human_ref:
        return ()
    employers, ids = links
    with ctx.section("news") as news, ctx.section("press_conference_manager") as pcm:
        recaps, unreadable = conference_recaps.read_recaps(
            news,
            employers,
            human_ref,
            team.team_id,
            pcm,
            allow_pending=news_schema == _PENDING_NEWS_SCHEMA,
        )
    return select_conferences(
        recaps, unreadable, fixtures, ids, since, (info.game_date, info.time_slot)
    )
