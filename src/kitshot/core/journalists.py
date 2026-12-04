"""Select the journalists regularly covering the managed club's press conferences."""

from collections.abc import Iterable

from kitshot.core.records import OutletRecord


def regular_journalists(
    outlets: Iterable[OutletRecord],
    my_club_id: int | None,
    my_league_key: int | None,
    places: int = 2,
) -> tuple[int, ...]:
    if my_club_id is None or places <= 0:
        return ()
    club_reporters: set[int] = set()
    league_outlets: list[OutletRecord] = []
    for outlet in outlets:
        if not outlet.attends_press_conferences:
            continue
        if my_club_id in outlet.clubs:
            if len(outlet.reporters) == 1:
                club_reporters.add(outlet.reporters[0])
        elif my_league_key is not None and my_league_key in outlet.competitions:
            league_outlets.append(outlet)
    if len(club_reporters) > places:
        # Equally supported candidates outnumber the places: leave them all open.
        return ()
    chosen = sorted(club_reporters)
    if len(chosen) < places and len(league_outlets) == 1:
        reporters = league_outlets[0].reporters
        if len(reporters) == 1 and reporters[0] not in chosen:
            chosen.append(reporters[0])
    return tuple(chosen)
