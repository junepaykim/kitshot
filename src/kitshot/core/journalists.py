"""Select journalists covering the managed club's press conferences."""

from collections import Counter
from collections.abc import Collection, Iterable
from datetime import date

from kitshot.core.records import MatchConference, OutletRecord

CLUB_ALL_UP_TO = 4
CLUB_CAP = 2
PLACES = 2
CONFERENCE_WINDOW = 5
MIN_SPEAKING_APPEARANCES = 3
OUTLET_SCOPE_WORLDWIDE = 6


def press_conference_journalists(
    outlets: Iterable[OutletRecord],
    my_nation_id: int | None,
    domestic_club_ids: Collection[int],
    relevant_competition_ids: Collection[int],
) -> set[int]:
    """Return game-facing journalist IDs from press outlets with relevant coverage.

    A matching nation, club or competition is independently sufficient, even when
    other links are foreign. Worldwide coverage requires genuinely unrestricted outlets.
    """
    reporters: set[int] = set()
    for outlet in outlets:
        if not outlet.attends_press_conferences:
            continue
        if (
            (my_nation_id is not None and my_nation_id in outlet.nations)
            or any(club_id in domestic_club_ids for club_id in outlet.clubs)
            or any(comp_id in relevant_competition_ids for comp_id in outlet.competitions)
            or (
                outlet.scope == OUTLET_SCOPE_WORLDWIDE
                and not outlet.nations
                and not outlet.clubs
                and not outlet.competitions
                and not outlet.unresolved_coverage
            )
        ):
            reporters.update(outlet.reporters)
    return reporters


def regular_journalists(
    outlets: Iterable[OutletRecord],
    my_club_id: int | None,
    my_league_key: int | None,
) -> tuple[int, ...]:
    if my_club_id is None:
        return ()
    first_outlet: dict[int, int] = {}
    league_outlets: list[OutletRecord] = []
    for outlet in outlets:
        if not outlet.attends_press_conferences:
            continue
        if my_club_id in outlet.clubs:
            if len(outlet.reporters) == 1:
                reporter = outlet.reporters[0]
                first_outlet[reporter] = min(
                    first_outlet.get(reporter, outlet.unique_id), outlet.unique_id
                )
        elif my_league_key is not None and my_league_key in outlet.competitions:
            league_outlets.append(outlet)
    chosen = sorted(first_outlet, key=lambda reporter: (first_outlet[reporter], reporter))
    if len(chosen) > CLUB_ALL_UP_TO:
        chosen = chosen[:CLUB_CAP]
    if len(chosen) < PLACES and len(league_outlets) == 1:
        reporters = league_outlets[0].reporters
        if len(reporters) == 1 and reporters[0] not in chosen:
            chosen.append(reporters[0])
    return tuple(chosen)


def conference_regular(
    static: tuple[int, ...],
    outlets: Iterable[OutletRecord],
    my_club_id: int | None,
    conferences: Iterable[MatchConference],
) -> int | None:
    """Fill one vacancy from five match conferences. Replay earlier windows to establish a tied incumbent."""
    if len(static) != 1 or my_club_id is None:
        return None

    by_clock: dict[tuple[date, int], frozenset[int]] = {}
    for conference in conferences:
        key = (conference.day, conference.slot)
        if key in by_clock and by_clock[key] != conference.speakers:
            return None
        by_clock[key] = conference.speakers
    events = [by_clock[key] for key in sorted(by_clock)]
    if len(events) < CONFERENCE_WINDOW:
        return None

    direct = {r for outlet in outlets if my_club_id in outlet.clubs for r in outlet.reporters}
    incumbent = None
    for end in range(CONFERENCE_WINDOW, len(events) + 1):
        window = events[end - CONFERENCE_WINDOW : end]
        counts = Counter(reporter for event in window for reporter in event)
        scores = {
            reporter: (hits, reporter in direct)
            for reporter, hits in counts.items()
            if reporter != static[0] and hits >= MIN_SPEAKING_APPEARANCES
        }
        best = max(scores.values(), default=None)
        leaders = [reporter for reporter, score in scores.items() if score == best]
        if incumbent not in leaders:
            incumbent = leaders[0] if len(leaders) == 1 else None
    return incumbent
