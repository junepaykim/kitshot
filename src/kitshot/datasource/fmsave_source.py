"""DataSource backed by fmsave. This is the only module that imports fmsave.

fmsave joins records on save-local `uid`s. This adapter translates them into the game's
stable unique IDs, so nothing past this point depends on a save's internal numbering.
The conversion helpers take fmsave records by duck typing, which keeps them testable
without a save file.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, fields, replace
from datetime import date
from operator import attrgetter
from pathlib import Path
from typing import Any

from kitshot.core.journalists import regular_journalists
from kitshot.core.leagues import (
    UEFA_CLUB_COMPETITIONS,
    DomesticMembership,
    agent_priority_club_ids,
    domestic_membership,
    uefa_season,
)
from kitshot.core.records import (
    AGENT,
    INTERMEDIARY,
    PLAYER_LIAISON_OFFICER,
    SUPPORTER_SPOKESPERSON,
    Appointment,
    ClubRecord,
    CompetitionRules,
    Gender,
    LeagueTableRecord,
    MatchConference,
    MediaRecord,
    OutletRecord,
    Personality,
    PlayerRecord,
    SaveMeta,
    Snapshot,
    StaffRecord,
    is_first_team_manager,
)
from kitshot.datasource import (
    appearance,
    conference_source,
    editor_players,
    league_rules,
    people,
    staff_squads,
)
from kitshot.datasource.base import SaveReadError, UnsupportedSaveError

_GENDERS = {"MEN": Gender.MEN, "WOMEN": Gender.WOMEN}
_FIRST_TEAM_SLOTS = (0, None)
_FMSAVE_ALLOCATION_FLOOR = 2_000_000_000  # Player and staff layouts in 0.18.5 (#183).
_PERSONALITY_BYTES = attrgetter(*(f.name for f in fields(Personality)))
_APPEARANCE_BUILDS = {
    "27.0.0+2486695",
    "27.0.1+2503222",
    "27.1.0+2505117",
    "27.1.1+2511875",
    "27.2.0+2531741",
    "27.2.1+2536568",
}
type Colours = tuple[int | None, int | None]

logger = logging.getLogger("kitshot")
"""Unverified-build notices go here, not to the sync's warnings (BUG-018). The sync child has
no handler of its own, so they reach its stderr, which the parent writes to the log file."""


def competition_key(database_id: int | None, local_id: int) -> int:
    """The editor database ID when the save links one, else minus one minus the local ID."""
    return database_id if database_id is not None else -1 - local_id


def club_gender(coded: Any) -> Gender:
    if coded is None:
        return Gender.UNKNOWN
    return _GENDERS.get(coded.label.name, Gender.UNKNOWN)


def club_id_of(club: Any) -> int:
    """The club's stable ID: its unique ID, else (never seen so far) its save-local uid."""
    return club.unique_id if club.unique_id is not None else club.uid


def convert_clubs(clubs: Iterable[Any]) -> tuple[dict[int, ClubRecord], dict[int, int]]:
    """Club records by stable ID, and the save-local uid to stable ID map."""
    records: dict[int, ClubRecord] = {}
    uid_map: dict[int, int] = {}
    for c in clubs:
        club_id = club_id_of(c)
        uid_map[c.uid] = club_id
        records[club_id] = ClubRecord(
            club_id=club_id,
            name=c.name,
            gender=club_gender(c.gender),
            nation_id=c.nation_id,
            reputation=getattr(c, "reputation", None),
        )
    return records, uid_map


def _age_on(birth: date, today: date) -> int:
    return today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))


def convert_personality(personality: Any) -> Personality | None:
    if personality is None:
        return None
    return Personality(**{f.name: getattr(personality, f.name) for f in fields(Personality)})


def nation_of(local_id: int | None, nations: Mapping[int, int] | None) -> int | None:
    """A save-local nation ID as the game's database ID (core/nations.py); None if unknown."""
    if local_id is None or not nations:
        return None
    return nations.get(local_id)


def _recovered_database_id(person: Any) -> bool:
    """Recognize the closing-header fallback added in fmsave 0.18.5 (#183).

    The opening uid belongs to the preceding person. Only the new fallback can
    return a database ID below the layout's allocation floor after an allocated
    opening uid. This floor is independent of our career's newgen boundary.
    """
    return person.unique_id < _FMSAVE_ALLOCATION_FLOOR <= person.uid


def convert_player(
    p: Any,
    uid_map: Mapping[int, int],
    game_date: date | None,
    nations: Mapping[int, int] | None = None,
    colours: Colours = (None, None),
) -> PlayerRecord:
    """`nations` maps the save-local nation IDs to database IDs (`Save.nations()`)."""

    def club(uid: int | None) -> int | None:
        return None if uid is None else uid_map.get(uid)

    age = p.age
    if age is None and p.birth_date is not None and game_date is not None:
        age = _age_on(p.birth_date, game_date)
    attributes = getattr(p, "attributes", None)
    return PlayerRecord(
        unique_id=p.unique_id,
        name=p.name or p.full_name or p.legal_name or f"Player {p.unique_id}",
        birth_date=p.birth_date,
        age=age,
        height_cm=p.height_cm or None,
        ca=p.ability.current,
        pa=p.ability.potential,
        club_id=club(p.club_uid),
        loan_parent_club_id=club(p.loan_parent_club_uid) if p.on_loan else None,
        home_grown_club_ids=tuple(
            uid_map[u] for u in p.home_grown_club_uids if u is not None and u in uid_map
        ),
        # On loan, fmsave's join date is the parent club's; the loan start is the arrival.
        club_join_date=p.loan_start if p.on_loan and p.loan_start else p.club_join_date,
        is_goalkeeper=bool(p.natural_positions) and p.natural_positions[0] == "GK",
        strength=attributes.strength if attributes is not None else None,
        personality=convert_personality(getattr(p, "personality", None)),
        team_slot=getattr(p, "team_slot", None),
        nation=nation_of(getattr(p, "nation_id", None), nations),
        fm_hair_colour=colours[0],
        fm_skin_tone=colours[1],
        recovered_database_id=_recovered_database_id(p),
    )


def convert_players(
    players: Iterable[Any],
    uid_map: Mapping[int, int],
    game_date: date | None,
    nations: Mapping[int, int] | None = None,
    colours_by_uid: Mapping[int, Colours] | None = None,
) -> tuple[tuple[PlayerRecord, ...], int]:
    """Players with a unique ID, first record wins on a repeat; and how many were skipped."""
    seen: set[int] = set()
    out: list[PlayerRecord] = []
    skipped = 0
    for p in players:
        if p.unique_id is None or p.unique_id in seen:
            skipped += 1
            continue
        seen.add(p.unique_id)
        colours = colours_by_uid.get(p.uid, (None, None)) if colours_by_uid else (None, None)
        out.append(convert_player(p, uid_map, game_date, nations, colours))
    return tuple(out), skipped


def read_player_colours(save: Any, players: Iterable[Any]) -> dict[int, Colours]:
    """Join by fmsave's local UID, then verify each player's actual game Unique ID in its window.

    Call after players() so the validated record index is cached. A caller with selected
    players can pass only those rows. Reuse the outer game_db loan during normal sync.
    """
    info = save.info
    if (
        info.game != "FM27"
        or info.build not in _APPEARANCE_BUILDS
        or getattr(info, "section_schemas", {}).get("game_db") != 4000
    ):
        return {}
    records = save._context.player_records()
    # The pinned reader already excludes ambiguous local IDs from this index.
    index = records.position_by_uid
    offsets = records.record_offsets
    colours = {}
    with save._context.section("game_db") as db:
        for p in players:
            pos = index.get(p.uid)
            if (
                pos is None
                or p.unique_id is None
                or p.birth_date is None
                or p.nation_id is None
                or p.personality is None
            ):
                continue
            end = offsets[pos + 1] if pos + 1 < len(offsets) else len(db)
            pair = appearance.player_colours(
                db,
                offsets[pos],
                end,
                records.pindexes[pos],
                p.unique_id,
                p.birth_date,
                p.nation_id,
                bytes(_PERSONALITY_BYTES(p.personality)),
            )
            if pair != (None, None):
                colours[p.uid] = pair
    return colours


def staff_job(coded: Any) -> str | None:
    """A staff job in words ("director of football"), or None where the save does not name it."""
    label = getattr(coded, "label", None) if coded is not None else None
    if label is None or label.name == "UNKNOWN":
        return None
    return label.name.replace("_", " ").lower()


def convert_staff(
    staff: Iterable[Any],
    uid_map: Mapping[int, int],
    club_uid: int,
    game_date: date | None,
    *,
    team_types: Mapping[int, int] | None = None,
    manager_club_ids: frozenset[int] = frozenset(),
    nations: Mapping[int, int] | None = None,
) -> tuple[StaffRecord, ...]:
    """My club's staff and first-team managers of the supplied stable club IDs."""
    team_types = team_types or {}
    out: dict[int, StaffRecord] = {}
    appointments: dict[int, list[Appointment]] = defaultdict(list)
    for s in staff:
        mine = s.club_uid == club_uid
        slot = getattr(s, "team_slot", None)
        league_manager = (
            uid_map.get(s.club_uid) in manager_club_ids
            and slot == 0
            and is_first_team_manager(staff_job(s.job))
        )
        if not (mine or league_manager) or s.unique_id is None:
            continue
        job = staff_job(s.job)
        if mine:
            own = appointments[s.unique_id]
            first_own_row = not own
            roles = [job]
            # fmsave reads the optional secondary job from the same current contract.
            if (secondary := getattr(s, "secondary_job", None)) is not None:
                roles.append(staff_job(secondary))
            team_type = team_types.get(getattr(s, "team_id", None))
            for role in roles:
                appointment = Appointment(role, slot, team_type)
                if appointment not in own:
                    own.append(appointment)
            # Prefer the first own row even if another club's manager row came first.
            if not first_own_row:
                continue
        elif s.unique_id in out:
            continue
        age = s.age
        if age is None and s.birth_date is not None and game_date is not None:
            age = _age_on(s.birth_date, game_date)
        ability = s.ability
        out[s.unique_id] = StaffRecord(
            unique_id=s.unique_id,
            name=s.name or s.full_name or s.legal_name or f"Staff {s.unique_id}",
            birth_date=s.birth_date,
            age=age,
            club_id=uid_map.get(s.club_uid, s.club_uid),
            job=job,
            team_slot=slot,
            ca=ability.current if ability is not None else None,
            pa=ability.potential if ability is not None else None,
            club_join_date=s.contract_start,
            is_human_manager=bool(s.is_human_manager),
            recovered_database_id=_recovered_database_id(s),
            personality=convert_personality(s.personality),
            nation=nation_of(getattr(s, "nation_id", None), nations),
        )
    return tuple(
        replace(s, appointments=tuple(appointments.get(s.unique_id, ()))) for s in out.values()
    )


def convert_media(
    found: Iterable[people.PersonRecord],
    role: str,
    names: tuple[people.NameAt, people.NameAt, people.NameAt],
    flags: bytes,
    game_date: date | None,
    club_id: int | None = None,
    *,
    require_name: bool = False,
) -> list[MediaRecord]:
    """Convert journalists and club contacts into MediaRecords."""
    out = []
    for r in found:
        age = _age_on(r.birth_date, game_date) if game_date is not None else None
        unique_id = r.game_unique_id
        name = people.display_name(r, *names)
        if require_name and name is None:
            continue
        out.append(
            MediaRecord(
                unique_id=unique_id,
                name=name or f"{role.capitalize()} {unique_id}",
                birth_date=r.birth_date,
                age=age,
                role=role,
                nation_id=r.nation_id,
                club_id=club_id,
                female=people.name_is_female(flags, r.first_name_id),
            )
        )
    return out


def _agent_clients(
    save: Any,
    raw_players: Iterable[Any],
    refs: set[int],
    uid_map: Mapping[int, int],
) -> dict[int, tuple[int | None, int | None, int]]:
    """Current client ref to (game club ID, loan parent club ID, CA) by player pindex.

    An agent refers to the player's pindex plus one, which is neither their UID
    nor their position in the table. Raw players with no recoverable game-facing
    ID still supply usable club and ability facts for this join.
    """
    if not refs:
        return {}
    records = save._context.player_records()
    clients = {}
    for player in raw_players:
        position = records.position_by_uid.get(player.uid)
        if position is None:
            continue
        ref = records.pindexes[position] + 1
        if ref not in refs:
            continue
        ca = player.ability.current
        if 0 <= ca <= 200:
            parent = uid_map.get(player.loan_parent_club_uid) if player.on_loan else None
            clients.setdefault(ref, (uid_map.get(player.club_uid), parent, ca))
    return clients


def read_agents(
    save: Any,
    raw_players: Iterable[Any],
    leagues: Leagues,
    domestic: DomesticMembership,
    managed_id: int | None,
    nations: Mapping[int, int],
    game_date: date | None,
) -> tuple[MediaRecord, ...]:
    """Read agent identities and client metadata independently of other media."""
    context = save._context
    pools = context.name_pools()
    latest_year = game_date.year if game_date is not None else date.today().year
    with context.section("agent_manager") as manager, context.section("game_db") as db:
        agents = people.agents(
            db,
            manager,
            start=pools.end_offset,
            first_names=pools.first_names.entry_count,
            surnames=pools.surnames.entry_count,
            common_names=pools.common_names.entry_count,
            latest_year=latest_year,
        )
        if agents is None:
            raise ValueError("no complete type-18 block matching the intermediary references")

        def first(i: int) -> str | None:
            return pools.first_names.name_at(db, i)

        def surname(i: int) -> str | None:
            return pools.surnames.name_at(db, i)

        def common(i: int) -> str | None:
            return pools.common_names.name_at(db, i)

        names = (first, surname, common)
        flags = people.first_name_flags(db, pools.first_names.entry_count)
        if flags is None:
            raise ValueError("the first names' gender table was not found in the game database")
        refs = {ref for r in agents for ref in r.clients1}
        clients = _agent_clients(save, raw_players, refs, leagues.uid_map)
        if refs and not clients:
            raise ValueError("no agent client refs joined to the player index")
        # Career history can leave client references to people the player reader no
        # longer returns. Keep the raw count and compute CA and club facts for the
        # currently resolvable clients.
        priority_clubs = agent_priority_club_ids(domestic, leagues.tables, leagues.fixture_counts)
        out = []
        for agent in agents:
            record = agent.person
            role = INTERMEDIARY if agent.intermediary else AGENT
            converted = convert_media((record,), role, names, flags, game_date, require_name=True)
            if not converted:
                raise ValueError("an agent name is unreadable")
            current = tuple(clients[ref] for ref in agent.clients1 if ref in clients)
            out.append(
                replace(
                    converted[0],
                    nation=nation_of(record.nation_id, nations),
                    agent_status=agent.status,
                    agent_client_count=len(agent.clients1),
                    agent_clients=current,
                    agent_elite_client_count=sum(ca >= 150 for _, _, ca in current),
                    agent_priority_client_count=sum(
                        club in priority_clubs for club, _, _ in current
                    ),
                    agent_max_client_ca=max((ca for _, _, ca in current), default=0),
                    agent_my_club_client_count=sum(
                        managed_id is not None and club == managed_id for club, _, _ in current
                    ),
                    agent_my_league_client_count=sum(
                        club in domestic.club_ids for club, _, _ in current
                    ),
                )
            )
    return tuple(out)


def convert_outlets(
    outlets: list[people.Outlet] | None,
    journalists: list[people.PersonRecord],
    comp_keys: Mapping[int, int],
    editor_clubs: frozenset[int],
) -> tuple[OutletRecord, ...] | None:
    if outlets is None:
        return None
    reporters = {j.local_id + 1: j.game_unique_id for j in journalists}
    if len(reporters) != len(journalists):
        return None
    records = []
    for outlet in outlets:
        # Dropping an unknown reporter could turn an ambiguous outlet into a sole reporter.
        if any(ref not in reporters for ref in outlet.reporter_refs):
            return None
        records.append(
            OutletRecord(
                unique_id=outlet.unique_id,
                competitions=tuple(comp_keys[i] for i in outlet.competitions if i in comp_keys),
                clubs=tuple(i for i in outlet.clubs if i in editor_clubs),
                reporters=tuple(reporters[r] for r in outlet.reporter_refs),
                attends_press_conferences=outlet.attends_press_conferences,
                nations=outlet.nations,
                scope=outlet.scope,
                unresolved_coverage=(
                    outlet.unresolved_coverage
                    or any(i not in comp_keys for i in outlet.competitions)
                    or any(i not in editor_clubs for i in outlet.clubs)
                ),
            )
        )
    return tuple(records)


def _read_support_contacts(
    context: Any,
    candidates: list[people.PersonRecord],
    club_id: int | None,
    names: tuple[people.NameAt, people.NameAt, people.NameAt],
    flags: bytes,
    game_date: date | None,
) -> list[MediaRecord]:
    if club_id is None:
        raise ValueError("managed club ID unavailable")
    with context.section("manager_manager") as manager:
        contacts = people.resolve_support_contacts(candidates, manager)
    if contacts is None:
        raise ValueError("no unique liaison, spokesperson and press officer reference trio")
    out = [
        person
        for record, role in zip(
            contacts, (PLAYER_LIAISON_OFFICER, SUPPORTER_SPOKESPERSON), strict=True
        )
        for person in convert_media(
            (record,), role, names, flags, game_date, club_id, require_name=True
        )
    ]
    if len(out) != len(contacts):
        raise ValueError("a support contact's name is unreadable")
    return out


def read_people(
    save: Any,
    managed_uid: int | None,
    managed_id: int | None,
    staff_first_names: Mapping[int, str | None],
    game_date: date | None,
    player_first_names: Mapping[int, str],
    comp_keys: Mapping[int, int],
    editor_clubs: frozenset[int],
) -> tuple[
    tuple[MediaRecord, ...],
    dict[int, bool],
    dict[int, bool],
    tuple[OutletRecord, ...] | None,
    conference_source.ReporterLinks | None,
    str | None,
]:
    """Media records, genders, outlet and conference links, and any support-contact warning.

    fmsave exposes no media reader or staff gender field, so we read the game database's bytes
    through datasource/people.py. This borrows fmsave's decompressed section, its name pools and
    its club index: internals of the pinned version (AGENTS.md rule 5), so any failure here is
    reported and the sync goes on without them. `staff_first_names` maps a staff member's
    unique ID to their first name as fmsave reads it.
    """
    context = save._context
    pools = context.name_pools()
    latest_year = game_date.year if game_date is not None else date.today().year
    support_warning = None
    with context.section("game_db") as db:

        def first(i: int) -> str | None:
            return pools.first_names.name_at(db, i)

        def surname(i: int) -> str | None:
            return pools.surnames.name_at(db, i)

        def common(i: int) -> str | None:
            return pools.common_names.name_at(db, i)

        names = (first, surname, common)
        flags = people.first_name_flags(db, pools.first_names.entry_count)
        if flags is None:
            # Without it every gender would read as unknown: keep what earlier syncs read.
            raise ValueError("the first names' gender table was not found in the game database")
        sizes = {
            "start": pools.end_offset,
            "first_names": pools.first_names.entry_count,
            "surnames": pools.surnames.entry_count,
            "latest_year": latest_year,
        }
        journalists = people.journalists(db, **sizes)
        media = convert_media(journalists, "journalist", names, flags, game_date)
        raw_outlets = people.media_sources(db, journalists)
        outlets = convert_outlets(raw_outlets, journalists, comp_keys, editor_clubs)
        links = (
            conference_source.reporter_links(journalists, raw_outlets)
            if raw_outlets and outlets
            else None
        )
        if managed_uid is not None:
            by_index = context.club_index().uid_by_club_index
            mine = [index for index, uid in by_index.items() if uid == managed_uid]
            contacts = people.scan_club_contacts(db, mine, **sizes)
            media += convert_media(
                contacts.officers, "press officer", names, flags, game_date, managed_id
            )
            if managed_id is not None:
                media += convert_media(
                    contacts.assistants, "personal assistant", names, flags, game_date, managed_id
                )
            try:
                media += _read_support_contacts(
                    context, contacts.support_candidates, managed_id, names, flags, game_date
                )
            except Exception as exc:  # noqa: BLE001 - keep other media and previously stored contacts
                support_warning = f"club support contacts unavailable ({type(exc).__name__}: {exc})"
        by_text = people.female_by_text((n for n in staff_first_names.values() if n), first, flags)
        female = {uid: by_text[n] for uid, n in staff_first_names.items() if n and n in by_text}
        player_names = people.female_by_text(
            player_first_names.values(), first, flags, unambiguous_only=True
        )
        player_female = {
            uid: player_names[name]
            for uid, name in player_first_names.items()
            if name in player_names
        }
    return tuple(media), female, player_female, outlets, links, support_warning


def convert_league_tables(
    tables: Iterable[Any], uid_map: Mapping[int, int], comp_keys: Mapping[int, int]
) -> tuple[LeagueTableRecord, ...]:
    out = []
    for t in tables:
        cid = None if t.competition_id is None else comp_keys.get(t.competition_id)
        clubs = tuple(
            uid_map[r.club_uid]
            for r in t.rows
            if r.club_uid is not None and r.club_uid in uid_map and r.team_slot in _FIRST_TEAM_SLOTS
        )
        out.append(LeagueTableRecord(competition_id=cid, club_ids=clubs))
    return tuple(out)


def convert_fixtures(
    fixtures: Iterable[Any],
    uid_map: Mapping[int, int],
    comp_keys: Mapping[int, int],
    game_date: date | None = None,
    managed_uid: int | None = None,
) -> tuple[dict[int, dict[int, int]], dict[int, int], dict[int, tuple[date, date]]]:
    """First-team fixtures in the current UEFA edition or each other competition's latest
    season, its start year, and the managed first team's dates in that same season."""
    by_season: dict[int, dict[int, Counter[int]]] = defaultdict(lambda: defaultdict(Counter))
    dates: dict[tuple[int, int], tuple[date, date]] = {}
    edition = uefa_season(game_date)
    for f in fixtures:
        if f.competition_id is None or f.competition_id not in comp_keys:
            continue
        cid = comp_keys[f.competition_id]
        if cid in UEFA_CLUB_COMPETITIONS and (edition is None or f.season_start_year != edition):
            continue
        season = f.season_start_year if f.season_start_year is not None else -1
        counts = by_season[cid][season]
        for uid, slot in ((f.home_club_uid, f.home_team_slot), (f.away_club_uid, f.away_team_slot)):
            if uid is not None and uid in uid_map and slot in _FIRST_TEAM_SLOTS:
                counts[uid_map[uid]] += 1
                if uid == managed_uid and slot == 0 and f.date is not None:
                    first, last = dates.get((cid, season), (f.date, f.date))
                    dates[cid, season] = min(first, f.date), max(last, f.date)
    counts = {cid: dict(seasons[max(seasons)]) for cid, seasons in by_season.items()}
    latest = {cid: max(seasons) for cid, seasons in by_season.items() if max(seasons) >= 0}
    bounds = {cid: dates[cid, year] for cid, year in latest.items() if (cid, year) in dates}
    return counts, latest, bounds


def read_league_rules(save: Any) -> CompetitionRules:
    """The save's own division lists and competition levels (datasource/league_rules.py).

    Like `read_people`, this borrows fmsave's decompressed game database: an internal of the
    pinned version (AGENTS.md rule 5), so the caller reports a failure and goes on without."""
    with save._context.section("game_db") as db:
        return league_rules.competition_rules(db)


def unknown_build_note(build: str, reader: str) -> str:
    """The log line for a build the reader has no layouts of its own for. Logged only: a save
    that reads cleanly shows no warning on the Dashboard (BUG-018)."""
    return (
        f"FM27 build {build} is not one {reader} was made for: it was read with the layouts "
        "of a build it knows. Check that the players and clubs look right; a later Kitshot "
        "update may add support for this build."
    )


def is_unknown_build_warning(category: type[Warning], fmsave: Any) -> bool:
    """Whether a caught warning is the pinned reader's unverified-build notice."""
    return issubclass(category, fmsave.UnknownBuildWarning)


@dataclass(frozen=True)
class Leagues:
    """What the first pass over a save keeps: the clubs, and what its competitions, fixtures
    and league tables add up to. Nothing else of theirs outlives that pass."""

    clubs: dict[int, ClubRecord]
    uid_map: dict[int, int]
    """Save-local club uid to stable ID; the same for every opening of one file."""
    managed_uid: int | None
    comp_keys: dict[int, int]
    editor_clubs: frozenset[int]
    """Known club unique IDs, excluding save-local fallbacks for clubs missing an editor ID."""
    tables: tuple[LeagueTableRecord, ...] = ()
    fixture_counts: dict[int, dict[int, int]] = field(default_factory=dict)
    fixture_seasons: dict[int, int] = field(default_factory=dict)
    competitions_read: bool = False
    notes: tuple[str, ...] = ()
    fixture_bounds: dict[int, tuple[date, date]] = field(default_factory=dict)
    conference_team: conference_source.Team | None = None
    managed_matches: tuple[conference_source.ScheduledMatch, ...] = ()


def game_db_borrowed(save: Any) -> ExitStack:
    """The game database decompressed once for the readers run inside this block; each would
    otherwise decompress it on its own (456 MiB for a 378 MiB save). Readers inside borrow it
    anyway, so this costs no more memory while they run. A failure to borrow is left to the
    readers to report. Borrows fmsave's section loans: an internal of the pinned version."""
    stack = ExitStack()
    with suppress(Exception):
        stack.enter_context(save._context.section("game_db"))
    return stack


def read_leagues(save: Any, fmsave: Any) -> Leagues:
    """The first pass over a save: its clubs, and the competitions' clubs from the fixtures and
    league tables, added up.

    These only decide "my league", the leagues around it, continental membership and the
    managers read; a reader failure here should not stop a sync, so each reader is tried on
    its own. A competition's clubs come from its fixtures (a table counts only for a
    competition with none), so without the fixtures nothing is known: the sync then keeps the
    leagues and managers stored before. Only the clubs are required.
    """
    notes: list[str] = []
    kept = "so my league and its managers stay as the last sync read them"
    comp_keys: dict[int, int] | None = None
    with game_db_borrowed(save):
        raw_clubs = save.clubs()
        clubs, uid_map = convert_clubs(raw_clubs)
        editor_clubs = frozenset(c.unique_id for c in raw_clubs if c.unique_id is not None)
        managed = list(save.managed_clubs())
        managed_uid = managed[0].club_uid if managed else None
        if len(managed) > 1:
            notes.append(f"{len(managed)} managed clubs; using the first")
        try:
            comp_keys = {c.id: competition_key(c.database_id, c.id) for c in save.competitions()}
        except fmsave.FmsaveError as exc:
            notes.append(f"competition data unavailable, {kept}: {exc}")
    team = conference_source.managed_team(save.info, managed, raw_clubs)
    leagues = Leagues(clubs, uid_map, managed_uid, comp_keys or {}, editor_clubs)
    if comp_keys is None:
        return replace(leagues, notes=tuple(notes))
    # Outside the borrow: the fixtures stream the span once the game database is let go of,
    # so the two are never held at once.
    try:
        fixtures = save.fixtures()
        counts, seasons, bounds = convert_fixtures(
            fixtures, uid_map, comp_keys, save.info.game_date, managed_uid
        )
        matches = conference_source.scheduled_matches(fixtures, team, comp_keys) if team else ()
    except fmsave.FmsaveError as exc:
        notes.append(f"fixtures unavailable, {kept}: {exc}")
        return replace(leagues, notes=tuple(notes))
    tables: tuple[LeagueTableRecord, ...] = ()
    try:
        tables = convert_league_tables(save.league_tables(), uid_map, comp_keys)
    except fmsave.FmsaveError as exc:
        notes.append(f"league tables unavailable, so leagues come from fixtures: {exc}")
    return replace(
        leagues,
        tables=tables,
        fixture_counts=counts,
        fixture_seasons=seasons,
        competitions_read=True,
        notes=tuple(notes),
        fixture_bounds=bounds,
        conference_team=team,
        managed_matches=matches,
    )


def _player_first_names(
    raw_players: Iterable[Any], clubs: Mapping[int, ClubRecord], uid_map: Mapping[int, int]
) -> dict[int, str]:
    # fmsave exposes the first name as text. Only use its flag when all matching
    # entries agree and neither the current nor the loan-parent club gives a gender.
    gendered_clubs = {uid for uid, cid in uid_map.items() if clubs[cid].gender != Gender.UNKNOWN}
    player_first_names = {}
    for p in raw_players:
        if (
            p.unique_id is not None
            and p.club_uid not in gendered_clubs
            and not (p.on_loan and p.loan_parent_club_uid in gendered_clubs)
            and (name := getattr(p, "first_name", None))
        ):
            player_first_names.setdefault(p.unique_id, name)
    return player_first_names


def _read_staff(
    save: Any,
    fmsave: Any,
    leagues: Leagues,
    manager_clubs: frozenset[int],
    nations: Mapping[int, int],
    game_date: date | None,
    notes: list[str],
) -> tuple[tuple[StaffRecord, ...], bool, date | None, dict[int, str | None]]:
    """Keep reader rows and selection/slot indexes local to their final consumer."""
    uid_map, managed_uid = leagues.uid_map, leagues.managed_uid
    # Staff-reader failures must not prevent player syncs.
    staff: tuple[StaffRecord, ...] = ()
    staff_read = True
    appointment = None
    first_names: dict[int, str | None] = {}
    if managed_uid is not None:
        try:
            rows = save.staff()
            # fmsave.Table is a reiterable Sequence. Materialize only one-shot adapters.
            all_staff = rows if isinstance(rows, Sequence) else list(rows)
            try:
                team_types = staff_squads.read_team_types(save, managed_uid)
            except Exception as exc:  # noqa: BLE001 - optional team categories
                notes.append(f"staff squad types unavailable ({type(exc).__name__}: {exc})")
                team_types = {}
            staff = convert_staff(
                all_staff,
                uid_map,
                managed_uid,
                game_date,
                team_types=team_types,
                manager_club_ids=manager_clubs,
                nations=nations,
            )
            if leagues.conference_team is not None:
                appointment = conference_source.appointment_start(
                    all_staff, leagues.conference_team
                )
            selected = {(s.unique_id, s.club_id) for s in staff}
            for row in all_staff:
                if (row.unique_id, uid_map.get(row.club_uid, row.club_uid)) in selected:
                    first_names.setdefault(row.unique_id, getattr(row, "first_name", None))
        except fmsave.FmsaveError as exc:
            staff_read = False
            notes.append(f"staff data unavailable, staff pictures left as they were: {exc}")
    return staff, staff_read, appointment, first_names


def _editor_person_decoder(save: Any) -> tuple[Any, Any, type[Exception]]:
    """Construct the pinned fmsave person decoder only when #212 recovery needs it."""
    from fmsave import FmsaveError
    from fmsave._layouts import PersonBlockLayout, find_layout
    from fmsave.readers.persons import build_person_block_decoder

    info = save.info
    context = save._context
    layout = find_layout(PersonBlockLayout, "game_db", 4000, info.build).layout
    decoder = build_person_block_decoder(
        layout, context.name_pools(), context.club_index(), info.game_date, info.file_name
    )
    return layout, decoder, FmsaveError


class FmsaveDataSource:
    """Reads a save copy with fmsave. Never point it at the game's own saves folder.

    The save is read in two passes, each opening it anew (user, 2026-11-24: save reading used
    too much memory). fmsave keeps every table it reads until the save is closed, so in one
    pass the fixtures and the span they come from were still held while the players and staff
    were read. The first pass keeps only `Leagues`; the second reads the people.
    """

    def load(self, path: Path) -> Snapshot:
        import fmsave

        reader = f"fmsave {fmsave.__version__}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            leagues = self._pass(path, fmsave, reader, lambda save: read_leagues(save, fmsave))
            snapshot = self._pass(
                path, fmsave, reader, lambda save: self._read(save, fmsave, leagues)
            )
        # An unverified build is a notice for the log, not a reader warning: fmsave warns on
        # every such save, even one that reads cleanly (user, 2026-12-08). Every other warning
        # still reaches the report and the Dashboard.
        if not snapshot.meta.known_build:
            logger.warning("%s", unknown_build_note(snapshot.meta.build, reader))
        notices: dict[str, None] = {}
        messages: dict[str, None] = {}
        for w in caught:
            unverified = is_unknown_build_warning(w.category, fmsave)
            (notices if unverified else messages)[str(w.message)] = None
        for notice in notices:
            logger.warning("fmsave: %s", notice)
        meta = replace(snapshot.meta, warnings=snapshot.meta.warnings + tuple(messages))
        return replace(snapshot, meta=meta, read_domestic=snapshot.domestic)

    def _pass[T](
        self,
        path: Path,
        fmsave: Any,
        reader: str,
        read: Callable[[Any], T],
    ) -> T:
        """Open the save, read it with `read`, and close it, which drops all fmsave holds of it.
        fmsave's errors become the DataSource's."""
        try:
            save = fmsave.open(path)
        except fmsave.UnsupportedGameError as exc:
            raise UnsupportedSaveError(str(exc), reader=reader) from exc
        except fmsave.FmsaveError as exc:
            raise SaveReadError(str(exc)) from exc
        # fmsave reads an FM27 build it has no layouts for with a known build's layouts
        # where the sections match, and raises UnsupportedGameError from any reader whose
        # section does not. On such a build a reader's failed layout check means the same
        # (FM27 27.1.0 and fmsave 0.11.0: "the save layout differs from what fmsave
        # expects"). Either way the build is unsupported; say which one. On a build fmsave
        # knows, a failed check is a damaged save: a read error.
        try:
            info = save.info
            try:
                return read(save)
            except (fmsave.UnsupportedGameError, fmsave.ReaderCheckError) as exc:
                if isinstance(exc, fmsave.ReaderCheckError) and info.known_build:
                    raise SaveReadError(str(exc)) from exc
                raise UnsupportedSaveError(
                    f"{info.game} build {info.build} cannot be read by {reader}: {exc}",
                    build=info.build,
                    reader=reader,
                ) from exc
            except fmsave.FmsaveError as exc:
                raise SaveReadError(str(exc)) from exc
        finally:
            save.close()

    def _read(self, save: Any, fmsave: Any, leagues: Leagues) -> Snapshot:
        """The second pass: the people, and what the first pass's `leagues` decide about them."""
        info = save.info
        notes: list[str] = []
        clubs, uid_map = leagues.clubs, leagues.uid_map
        with game_db_borrowed(save):
            # Nations choose the men's look region and agent/intermediary exposure.
            nations: dict[int, int] = {}
            try:
                nations = {n.nation_id: n.database_id for n in save.nations()}
            except fmsave.FmsaveError as exc:
                notes.append(f"nations unavailable, so men's looks ignore nationality: {exc}")
            # Use the existing second-pass nation read to enrich the first-pass club records.
            # Their save-local nation IDs still determine domestic competition membership.
            clubs = {
                cid: replace(club, nation=nation_of(club.nation_id, nations))
                for cid, club in clubs.items()
            }
            raw_players = save.players()
            # Temporary compatibility for https://github.com/rhiever/fmsave/issues/212.
            try:
                raw_players = editor_players.recover_players(
                    save, raw_players, fmsave.__version__, _editor_person_decoder
                )
            except Exception as exc:  # noqa: BLE001 - optional recovery; keep native rows
                logger.warning("Editor player recovery unavailable (%s)", type(exc).__name__)
            try:
                colours = read_player_colours(save, raw_players)
            except Exception as exc:  # noqa: BLE001 - appearance is optional
                notes.append(f"player appearance unavailable ({type(exc).__name__}: {exc})")
                colours = {}
            players, skipped = convert_players(
                raw_players, uid_map, info.game_date, nations, colours
            )
            del colours
            player_first_names = _player_first_names(raw_players, clubs, uid_map)
            managed_uid = leagues.managed_uid
            managed_id = uid_map.get(managed_uid) if managed_uid is not None else None
            notes += leagues.notes
            rules: CompetitionRules | None = None
            try:
                rules = read_league_rules(save)
            except Exception as exc:  # noqa: BLE001 - experimental reader; the sync goes on
                notes.append(
                    "the save's league levels unavailable, so no league above or below "
                    f"({type(exc).__name__}: {exc})"
                )
            domestic = domestic_membership(
                managed_id,
                clubs,
                leagues.tables,
                leagues.fixture_counts,
                leagues.fixture_seasons,
                rules,
            )
            # agent_manager is optional; a missing or incomplete read must leave
            # already stored agents intact independently of journalists and contacts.
            agent_media: tuple[MediaRecord, ...] = ()
            agents_read = False
            if "agent_manager" in getattr(info, "section_schemas", {}):
                try:
                    agent_media = read_agents(
                        save, raw_players, leagues, domestic, managed_id, nations, info.game_date
                    )
                    agents_read = True
                except Exception as exc:  # noqa: BLE001 - optional agent reader
                    notes.append(
                        "agents unavailable "
                        f"({type(exc).__name__}: {exc}); their pictures are left as they were"
                    )
            del raw_players
            staff, staff_read, appointment, first_names = _read_staff(
                save, fmsave, leagues, domestic.club_ids, nations, info.game_date, notes
            )
            # The byte reader fills gaps in fmsave; its failure must not stop a sync.
            media: tuple[MediaRecord, ...] = ()
            media_read = True
            support_contacts_read = True
            outlets = None
            links = None
            try:
                media, female, player_female, outlets, links, support_warning = read_people(
                    save,
                    managed_uid,
                    managed_id,
                    first_names,
                    info.game_date,
                    player_first_names,
                    leagues.comp_keys,
                    leagues.editor_clubs,
                )
                del first_names, player_first_names
                if support_warning is not None:
                    support_contacts_read = False
                    notes.append(support_warning)
                if outlets is None:
                    notes.append(
                        "media outlets unreadable. Only previous outlet-based regulars are retained."
                    )
                if player_female:
                    players = tuple(
                        replace(p, female=player_female[p.unique_id])
                        if p.unique_id in player_female
                        else p
                        for p in players
                    )
                staff = tuple(replace(s, female=female.get(s.unique_id)) for s in staff)
                media = tuple(replace(m, nation=nation_of(m.nation_id, nations)) for m in media)
            except Exception as exc:  # noqa: BLE001 - experimental reader; the sync goes on
                media_read = False
                support_contacts_read = False
                notes.append(
                    "journalists, club contacts and staff genders unavailable "
                    f"({type(exc).__name__}: {exc}); their pictures are left as they were"
                )

        # Read news and the completed-conference section after releasing the large game_db.
        conferences: tuple[MatchConference, ...] = ()
        if (
            leagues.conference_team
            and appointment
            and links
            and len(domestic.competition_ids) == 1
            and media_read
            and outlets is not None
            and leagues.competitions_read
        ):
            league = next(iter(domestic.competition_ids))
            season = leagues.fixture_seasons.get(league)
            if season is not None and len(regular_journalists(outlets, managed_id, league)) == 1:
                fixtures = conference_source.current_fixtures(
                    leagues.managed_matches, league, season
                )
                try:
                    conferences = conference_source.read_conferences(
                        save, leagues.conference_team, appointment, fixtures, links
                    )
                except Exception as exc:  # noqa: BLE001 - optional evidence, static picks still work
                    notes.append(f"match conference history unavailable ({type(exc).__name__})")

        return Snapshot(
            meta=SaveMeta(
                game=info.game,
                build=info.build,
                known_build=info.known_build,
                game_date=info.game_date,
                save_name=info.save_name,
                file_name=info.file_name,
                warnings=tuple(notes),
                skipped_players=skipped,
            ),
            managed_club_id=managed_id,
            clubs=clubs,
            players=players,
            league_tables=leagues.tables,
            fixture_counts=leagues.fixture_counts,
            fixture_seasons=leagues.fixture_seasons,
            fixture_bounds=leagues.fixture_bounds,
            competition_rules=rules,
            read_domestic=domestic,
            staff=staff,
            staff_read=staff_read,
            media=media + agent_media,
            media_read=media_read,
            agents_read=agents_read,
            support_contacts_read=support_contacts_read,
            outlets=outlets or (),
            match_conferences=conferences,
            # Broad coverage can use the outlet fields even when competition reading failed.
            outlets_read=media_read and outlets is not None,
            competitions_read=leagues.competitions_read,
        )
