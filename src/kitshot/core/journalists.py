"""Select the journalists regularly covering the managed club's press conferences."""

from collections.abc import Iterable

from kitshot.core.records import OutletRecord

CLUB_ALL_UP_TO = 4
CLUB_CAP = 2
PLACES = 2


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
