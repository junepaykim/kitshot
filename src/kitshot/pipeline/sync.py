"""Store a save snapshot, classify players and plan jobs in one transaction.

A dry run performs the same work and rolls it back.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, NamedTuple

from kitshot.core.identity import (
    Person,
    best_career,
    career_key,
    detect_newgen_boundary,
    fingerprint,
    is_newgen,
    person_hash,
)
from kitshot.core.leagues import (
    Ladder,
    clubs_in_competitions,
    continental_competitions,
)
from kitshot.core.records import (
    CLUB_CHANGE_NUMBERS,
    HUMAN_MANAGER_JOB,
    Gender,
    PlayerRecord,
    Snapshot,
)
from kitshot.core.settings_values import Eligibility, Settings
from kitshot.core.traits import personality_to_json
from kitshot.datasource.photos import PhotoScan
from kitshot.persistence import league_stats, photo_index
from kitshot.persistence.db import transaction
from kitshot.persistence.jobs import QUEUE_ORDER
from kitshot.pipeline import reclassification


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


@dataclass(frozen=True, slots=True)
class Career:
    id: int
    key: str
    display_name: str
    newgen_min_id: int | None
    newgen_id_source: str | None
    is_new: bool
    previous_managed_club_id: int | None = None
    previous_game_date: date | None = None


@dataclass(frozen=True, slots=True)
class QueueEntry:
    job_id: int
    unique_id: int
    name: str
    club: str | None
    ca: int
    pa: int | None
    kind: str
    group: str
    tier: int
    reason: str
    player_reasons: tuple[str, ...]


@dataclass
class SyncReport:
    dry_run: bool
    career: Career
    save_file: str
    build: str
    game_date: date | None
    managed_club: str | None
    managed_club_gender: str | None
    my_league_clubs: int
    continental_clubs: int
    counts: dict[str, int]
    enqueued: Counter[tuple[str, str]]
    updated: int
    cancelled: int
    queue: list[QueueEntry]
    warnings: list[str] = field(default_factory=list)
    table: list[dict[str, Any]] = field(default_factory=list)
    new_at_my_club: int = 0
    """Players at my club who were not there at the career's previous sync (youth intake,
    signings, loans in). Their jobs go to the front of the automatic queue. 0 on a first sync."""
    new_staff: int = 0
    """People on my club's staff who were not at the career's previous sync. 0 on a first sync."""
    leagues: list[league_stats.FoundLeague] = field(default_factory=list)
    """The leagues found for the cutoffs (my league, above, below, continental), each named by
    its best-known clubs."""
    club_changes: dict[str, int] = field(default_factory=dict)


def resolve_career(
    conn: sqlite3.Connection, snapshot: Snapshot, settings: Settings
) -> tuple[Career, list[str]]:
    """Find the career this save belongs to, or create it."""
    warnings: list[str] = []
    people = [Person(p.unique_id, p.name, p.birth_date) for p in snapshot.players]
    file_name = snapshot.meta.file_name
    current = {person_hash(p) for p in people} | set(fingerprint((), None, file_name))
    rows = conn.execute(
        "SELECT id, key, display_name, fingerprint, newgen_min_id, newgen_id_source,"
        " managed_club_id, last_game_date FROM careers"
    ).fetchall()
    match = best_career(((r["id"], json.loads(r["fingerprint"])) for r in rows), current)
    detected = detect_newgen_boundary(p.unique_id for p in snapshot.players)
    now = _now()
    display = snapshot.meta.save_name or file_name

    if match is None:
        if detected is not None:
            boundary, source = detected, "detected"
        else:
            boundary, source = settings.newgen.fallback_min_unique_id, "fallback"
            warnings.append(
                "no clear gap between database and created IDs; using the configured "
                f"newgen boundary {boundary:,}"
            )
        fp = fingerprint(people, boundary, file_name)
        key = career_key(fp)
        taken = {r["key"] for r in rows}
        suffix = 2
        while key in taken:
            key = f"{career_key(fp)}-{suffix}"
            suffix += 1
        cur = conn.execute(
            "INSERT INTO careers (key, display_name, fingerprint, newgen_min_id, newgen_id_source,"
            " managed_club_id, last_game_date, last_save_file, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                display,
                json.dumps(fp),
                boundary,
                source,
                snapshot.managed_club_id,
                _iso(snapshot.meta.game_date),
                file_name,
                now,
                now,
            ),
        )
        assert cur.lastrowid is not None
        return Career(cur.lastrowid, key, display, boundary, source, True), warnings

    row = next(r for r in rows if r["id"] == match)
    boundary = row["newgen_min_id"]
    if detected is not None and boundary is not None and detected < boundary:
        warnings.append(
            f"IDs from {detected:,} look game-created but the stored newgen boundary is "
            f"{boundary:,}; check docs/research.md"
        )
    # Refresh the fingerprint so it follows the career as created people retire.
    conn.execute(
        "UPDATE careers SET fingerprint = ?, display_name = ?, managed_club_id = ?,"
        " last_game_date = ?, last_save_file = ?, updated_at = ? WHERE id = ?",
        (
            json.dumps(fingerprint(people, boundary, file_name)),
            display,
            snapshot.managed_club_id,
            _iso(snapshot.meta.game_date),
            file_name,
            now,
            match,
        ),
    )
    previous_date = row["last_game_date"]
    career = Career(
        match,
        row["key"],
        display,
        boundary,
        row["newgen_id_source"],
        is_new=False,
        previous_managed_club_id=row["managed_club_id"],
        previous_game_date=date.fromisoformat(previous_date) if previous_date else None,
    )
    return career, warnings


class _PlayerRow(NamedTuple):
    """Named snapshot facts in the players table; booleans use SQLite integers."""

    career_id: int
    unique_id: int
    name: str
    birth_date: str | None
    age: int | None
    height_cm: int | None
    ca: int
    pa: int | None
    is_goalkeeper: int
    strength: int | None
    personality: str | None
    club_id: int | None
    loan_parent_club_id: int | None
    home_grown_club_ids: str
    club_since: str | None
    is_newgen: int
    in_scope: int
    at_my_club: int
    in_my_league: int
    in_continental: int
    first_club_id: int | None
    academy: int
    present: int
    first_seen_sync: int
    last_seen_sync: int
    is_staff: int
    staff_job: str | None
    youth_team: int
    media_role: str | None
    local_media: int
    female: int | None
    nation: int | None
    """The nation's database ID (core/nations.py); kept from an earlier sync when not read."""
    fm_skin_tone: int | None = None
    fm_hair_colour: int | None = None


_PLAYER_COLUMNS = _PlayerRow._fields
_KEEP_ON_UPDATE = {"career_id", "unique_id", "first_seen_sync"}
_UPSERT_PLAYER = (
    f"INSERT INTO players ({', '.join(_PLAYER_COLUMNS)})"
    f" VALUES ({', '.join('?' * len(_PLAYER_COLUMNS))})"
    " ON CONFLICT (career_id, unique_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in _PLAYER_COLUMNS if c not in _KEEP_ON_UPDATE)
)


def _nation(read: int | None, old: sqlite3.Row | None) -> int | None:
    """The nation read now, or the one an earlier sync read when this one could not."""
    if read is not None:
        return read
    return old["nation"] if old is not None else None


@dataclass(frozen=True, slots=True)
class IngestStats:
    first_sync: bool
    my_league_clubs: int
    continental_clubs: int
    arrivals_at_my_club: int = 0
    staff_arrivals: int = 0
    scopes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    """The cutoff scopes found ("league", "above", "below", "continental") and their
    competitions; a scope not found is left out."""
    club_changes: dict[str, int] = field(default_factory=dict)


def found_scopes(
    league_ids: frozenset[int], ladder: Ladder, continental_ids: frozenset[int]
) -> dict[str, tuple[int, ...]]:
    """The scopes the share rules can measure: my league, the levels above and below mine on
    the ladder, and the continental competitions my club plays in."""
    scopes: dict[str, tuple[int, ...]] = {}
    if league_ids:
        scopes["league"] = tuple(sorted(league_ids))
    for scope, offset in (("above", 1), ("below", -1)):
        found = ladder.at(offset)
        if found:
            scopes[scope] = tuple(sorted(lg.competition_id for lg in found))
    if continental_ids:
        scopes["continental"] = tuple(sorted(continental_ids))
    return scopes


@dataclass(frozen=True, slots=True)
class _Leagues:
    """Which clubs are in my league, in the leagues around it and in my continental
    competitions, and the scopes the share rules measure."""

    league_clubs: Collection[int]
    continental_clubs: Collection[int]
    ladder_clubs: Mapping[int, tuple[int, int | None]]
    """Club ID to (its league's competition ID, that league's offset from mine)."""
    scopes: dict[str, tuple[int, ...]]
    kept: bool = False
    """The last sync's, kept because the save's competitions could not be read."""


def _leagues_read(snapshot: Snapshot, elig: Eligibility) -> _Leagues:
    """The leagues as this save's competitions say."""
    ladder = snapshot.domestic.ladder
    continental_ids = continental_competitions(
        snapshot.managed_club_id,
        snapshot.clubs,
        snapshot.league_tables,
        snapshot.fixture_counts,
        elig.continental_competition_ids,
        seasons=snapshot.fixture_seasons,
        game_date=snapshot.meta.game_date,
    )
    return _Leagues(
        league_clubs=snapshot.domestic.club_ids,
        continental_clubs=clubs_in_competitions(
            continental_ids, snapshot.league_tables, snapshot.fixture_counts
        ),
        ladder_clubs=ladder.club_leagues(),
        scopes=found_scopes(snapshot.domestic.competition_ids, ladder, continental_ids),
    )


def _leagues_kept(conn: sqlite3.Connection, career_id: int, my_club: int | None) -> _Leagues | None:
    """The leagues the last sync stored, for a save whose competitions could not be read.

    None when there are none to keep: no league was found before, or my club is not in it
    (a new job elsewhere), so the stored leagues are not mine. Then nothing is in my league.
    """
    rows = conn.execute(
        "SELECT club_id, in_my_league, continental, league_id, league_offset FROM clubs"
        " WHERE career_id = ?",
        (career_id,),
    ).fetchall()
    league = {r["club_id"] for r in rows if r["in_my_league"]}
    if my_club is None or my_club not in league:
        return None
    return _Leagues(
        league_clubs=league,
        continental_clubs={r["club_id"] for r in rows if r["continental"]},
        ladder_clubs={
            r["club_id"]: (r["league_id"], r["league_offset"])
            for r in rows
            if r["league_id"] is not None
        },
        scopes={scope: s.competitions for scope, s in league_stats.load(conn, career_id).items()},
        kept=True,
    )


def _count_club_changes(
    counts: dict[str, int],
    my_club: int,
    player: PlayerRecord,
    old: sqlite3.Row | None,
) -> None:
    """Compare the contract club and the club the player represents, independently."""
    club, parent = player.club_id, player.loan_parent_club_id
    owned = (parent if parent is not None else club) == my_club
    on_loan_here = club == my_club and parent is not None and not owned
    if old is None:
        if on_loan_here:
            counts["loan_arrivals"] += 1
        elif owned and club == my_club:
            # A join date alone cannot distinguish a transfer from youth intake.
            counts["new_players"] += 1
        return

    old_club, old_parent = old["club_id"], old["loan_parent_club_id"]
    was_owned = (old_parent if old_parent is not None else old_club) == my_club
    was_on_loan_here = old_club == my_club and old_parent is not None and not was_owned
    if owned and not was_owned:
        counts["signings"] += 1
    elif was_owned and not owned:
        counts["departures"] += 1
    elif old_parent == my_club and old_club != my_club and club == my_club and parent is None:
        counts["loan_returns"] += 1
    # A sale with a loan back can change ownership and add an incoming loan in the same save.
    if on_loan_here and not was_on_loan_here:
        counts["loan_arrivals"] += 1


def ingest(
    conn: sqlite3.Connection,
    career: Career,
    snapshot: Snapshot,
    settings: Settings,
    sync_id: int,
) -> IngestStats:
    """Store the snapshot's clubs and people with the facts classification needs.

    Staff are stored as rows beside the players (`is_staff`), keyed on the same unique ID, and
    so are journalists and press officers (`media_role`). A person who is also a player (a
    player-coach) is stored once, as the player.

    When the save's competitions could not be read (`Snapshot.competitions_read`), my league,
    the leagues around it and the continental clubs stay as the last sync stored them, and so
    do the other clubs' managers it read, rather than counting as gone.
    """
    cid = career.id
    prev = {
        r["unique_id"]: r
        for r in conn.execute(
            "SELECT unique_id, is_newgen, in_scope, first_club_id, club_id, club_since,"
            " at_my_club, present, academy, is_staff, media_role, female, nation,"
            " name, birth_date, loan_parent_club_id, fm_skin_tone, fm_hair_colour FROM players"
            " WHERE career_id = ?",
            (cid,),
        )
    }
    first_sync = not prev
    my_club = snapshot.managed_club_id
    elig = settings.eligibility
    leagues = (
        None if snapshot.competitions_read else _leagues_kept(conn, cid, my_club)
    ) or _leagues_read(snapshot, elig)
    league_clubs, continental_clubs = leagues.league_clubs, leagues.continental_clubs
    game_date = snapshot.meta.game_date
    previous_date = career.previous_game_date
    # A new job or an older branch of the save starts a fresh comparison.
    compare_roster = (
        not first_sync
        and my_club == career.previous_managed_club_id
        and (game_date is None or previous_date is None or game_date >= previous_date)
    )
    club_changes = dict.fromkeys(CLUB_CHANGE_NUMBERS, 0)

    rows = []
    arrivals = 0
    for p in snapshot.players:
        old = prev.get(p.unique_id)
        club = snapshot.clubs.get(p.club_id) if p.club_id is not None else None
        if club is not None:
            in_scope = club.gender is Gender.MEN or not elig.mens_football_only
        else:
            in_scope = bool(old and old["in_scope"])  # free agent: as last seen
        at_my_club = my_club is not None and (
            p.club_id == my_club
            or (elig.loaned_out_at_my_club and p.loan_parent_club_id == my_club)
        )
        newgen = is_newgen(
            p.unique_id,
            career.newgen_min_id,
            previously_newgen=bool(old and old["is_newgen"]),
            first_seen_mid_career=old is None and not first_sync,
        )
        # "First seen at my club" only counts for players who appear after the first sync;
        # on the first sync, only home-grown data establishes academy membership.
        first_club = old["first_club_id"] if old else (None if first_sync else p.club_id)
        academy = bool(old and old["academy"]) or (
            newgen
            and my_club is not None
            and (first_club == my_club or my_club in p.home_grown_club_ids)
        )
        if (
            at_my_club
            and not first_sync
            and not (old and old["present"] and old["at_my_club"] and not old["is_staff"])
        ):
            arrivals += 1
        # When a read is incomplete, keep the last known colours only for the same person.
        # FM may reuse a retired player's ID after an intake.
        dob = _iso(p.birth_date)
        same_person = old is not None and (
            old["birth_date"] == dob if old["birth_date"] and dob else old["name"] == p.name
        )
        if my_club is not None and compare_roster:
            previous = (
                old
                if same_person
                and old is not None
                and old["present"]
                and not old["is_staff"]
                and old["media_role"] is None
                else None
            )
            _count_club_changes(club_changes, my_club, p, previous)
        last_skin = old["fm_skin_tone"] if same_person else None
        last_hair = old["fm_hair_colour"] if same_person else None
        club_since = _club_since(old, p.club_id, p.club_join_date, game_date)
        youth = p.club_id is not None and p.club_id == my_club and p.team_slot not in (None, 0)
        # Old player rows can lack a gender flag. Their previous club can still identify
        # a free agent on the first sync after upgrading.
        female = old["female"] if old is not None and old["female"] is not None else p.female
        gender_club = club
        if gender_club is None or gender_club.gender == Gender.UNKNOWN:
            parent = p.loan_parent_club_id
            gender_club = snapshot.clubs.get(parent) if parent is not None else None
        if gender_club is not None and gender_club.gender != Gender.UNKNOWN:
            female = gender_club.gender == Gender.WOMEN
        elif female is None and old is not None and old["club_id"] is not None:
            previous_club = snapshot.clubs.get(old["club_id"])
            if previous_club is not None and previous_club.gender != Gender.UNKNOWN:
                female = previous_club.gender == Gender.WOMEN
        rows.append(
            _PlayerRow(
                career_id=cid,
                unique_id=p.unique_id,
                name=p.name,
                birth_date=dob,
                age=p.age,
                height_cm=p.height_cm,
                ca=p.ca,
                pa=p.pa,
                is_goalkeeper=int(p.is_goalkeeper),
                strength=p.strength,
                personality=personality_to_json(p.personality),
                club_id=p.club_id,
                loan_parent_club_id=p.loan_parent_club_id,
                home_grown_club_ids=json.dumps(list(p.home_grown_club_ids)),
                club_since=club_since,
                is_newgen=int(newgen),
                in_scope=int(in_scope),
                at_my_club=int(at_my_club),
                in_my_league=int(p.club_id in league_clubs),
                in_continental=int(p.club_id in continental_clubs),
                first_club_id=first_club,
                academy=int(academy),
                present=1,
                first_seen_sync=sync_id,
                last_seen_sync=sync_id,
                is_staff=0,
                staff_job=None,
                youth_team=int(youth),
                media_role=None,
                local_media=0,
                female=None if female is None else int(female),
                nation=_nation(p.nation, old),
                fm_skin_tone=p.fm_skin_tone if p.fm_skin_tone is not None else last_skin,
                fm_hair_colour=p.fm_hair_colour if p.fm_hair_colour is not None else last_hair,
            )
        )
    staff_rows = _staff_rows(
        career, snapshot, settings, sync_id, prev, first_sync, league_clubs, continental_clubs
    )
    staff_arrivals = sum(
        1
        for r in staff_rows
        if not first_sync
        and r.at_my_club
        and not ((old := prev.get(r.unique_id)) and old["present"] and old["at_my_club"])
    )
    rows.extend(staff_rows)
    rows.extend(_media_rows(career, snapshot, sync_id, prev))
    conn.executemany(_UPSERT_PLAYER, rows)
    # People a reader could not read this time are left as they were, not counted as gone:
    # without the competitions, the other clubs' managers could not be picked out.
    conn.execute(
        "UPDATE players SET present = 0 WHERE career_id = ? AND last_seen_sync != ?"
        + ("" if snapshot.staff_read else " AND is_staff = 0")
        + ("" if snapshot.media_read else " AND media_role IS NULL")
        + (" AND NOT (is_staff = 1 AND at_my_club = 0)" if leagues.kept else ""),
        (cid, sync_id),
    )
    conn.executemany(
        "INSERT INTO clubs (career_id, club_id, name, gender, nation_id, in_my_league, continental,"
        " reputation, league_id, league_offset) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (career_id, club_id) DO UPDATE SET"
        " name = excluded.name, gender = excluded.gender, nation_id = excluded.nation_id,"
        " in_my_league = excluded.in_my_league, continental = excluded.continental,"
        " reputation = excluded.reputation, league_id = excluded.league_id,"
        " league_offset = excluded.league_offset",
        [
            (
                cid,
                c.club_id,
                c.name,
                c.gender.value,
                c.nation_id,
                int(c.club_id in league_clubs),
                int(c.club_id in continental_clubs),
                c.reputation,
                *leagues.ladder_clubs.get(c.club_id, (None, None)),
            )
            for c in snapshot.clubs.values()
        ],
    )
    return IngestStats(
        first_sync,
        len(league_clubs),
        len(continental_clubs),
        arrivals,
        staff_arrivals,
        leagues.scopes,
        club_changes,
    )


def _club_since(
    old: sqlite3.Row | None, club_id: int | None, joined: date | None, game_date: date | None
) -> str | None:
    """When the person arrived at their club: kept while they stay, else the join date, never
    after the in-game date (the save holds some join dates still to come)."""
    if old is not None and old["club_id"] == club_id and old["club_since"]:
        return old["club_since"]
    arrived = joined or game_date
    if arrived and game_date and arrived > game_date:
        arrived = game_date
    return _iso(arrived)


def _staff_rows(
    career: Career,
    snapshot: Snapshot,
    settings: Settings,
    sync_id: int,
    prev: dict[int, sqlite3.Row],
    first_sync: bool,
    league_clubs: Collection[int],
    continental_clubs: Collection[int],
) -> list[_PlayerRow]:
    """Snapshot facts for my staff and league managers."""
    my_club = snapshot.managed_club_id
    players = {p.unique_id for p in snapshot.players}
    rows = []
    for s in snapshot.staff:
        if s.unique_id in players:
            continue  # a player-coach is drawn as a player
        old = prev.get(s.unique_id)
        club = snapshot.clubs.get(s.club_id)
        if club is not None:
            in_scope = club.gender is Gender.MEN or not settings.eligibility.mens_football_only
        else:
            in_scope = bool(old and old["in_scope"])
        newgen = is_newgen(
            s.unique_id,
            career.newgen_min_id,
            previously_newgen=bool(old and old["is_newgen"]),
            first_seen_mid_career=old is None and not first_sync,
        )
        # Without the people reader this time, keep what an earlier sync read.
        female = s.female
        if female is None and not snapshot.media_read and old and old["female"] is not None:
            female = bool(old["female"])
        rows.append(
            _PlayerRow(
                career_id=career.id,
                unique_id=s.unique_id,
                name=s.name,
                birth_date=_iso(s.birth_date),
                age=s.age,
                height_cm=None,
                ca=s.ca or 0,
                pa=s.pa,
                is_goalkeeper=0,
                strength=None,
                personality=personality_to_json(s.personality),
                club_id=s.club_id,
                loan_parent_club_id=None,
                home_grown_club_ids="[]",
                club_since=_club_since(old, s.club_id, s.club_join_date, snapshot.meta.game_date),
                is_newgen=int(newgen),
                in_scope=int(in_scope),
                at_my_club=int(my_club is not None and s.club_id == my_club),
                in_my_league=int(s.club_id in league_clubs),
                in_continental=int(s.club_id in continental_clubs),
                first_club_id=old["first_club_id"] if old else (None if first_sync else s.club_id),
                academy=0,
                present=1,
                first_seen_sync=sync_id,
                last_seen_sync=sync_id,
                is_staff=1,
                staff_job=HUMAN_MANAGER_JOB if s.is_human_manager else s.job,
                youth_team=0,
                media_role=None,
                local_media=0,
                female=None if female is None else int(female),
                nation=_nation(s.nation, old),
            )
        )
    return rows


def _media_rows(
    career: Career, snapshot: Snapshot, sync_id: int, prev: dict[int, sqlite3.Row]
) -> list[_PlayerRow]:
    """Snapshot facts for journalists and my club's press officers.

    They are never newgens or players: CA 0, no club for a journalist. A journalist from my
    club's country, or a press officer of my club, is `local_media`. Someone who is also a
    player or on my club's staff is stored once, as that.
    """
    my_club = snapshot.managed_club_id
    club = snapshot.clubs.get(my_club) if my_club is not None else None
    my_nation = club.nation_id if club is not None else None
    taken = {p.unique_id for p in snapshot.players} | {s.unique_id for s in snapshot.staff}
    rows = []
    for m in snapshot.media:
        if m.unique_id in taken:
            continue
        # The reader lists journalists first. Keep their identity if an officer maps to it.
        taken.add(m.unique_id)
        old = prev.get(m.unique_id)
        at_my_club = my_club is not None and m.club_id == my_club
        local = at_my_club if m.role == "press officer" else m.nation_id == my_nation
        rows.append(
            _PlayerRow(
                career_id=career.id,
                unique_id=m.unique_id,
                name=m.name,
                birth_date=_iso(m.birth_date),
                age=m.age,
                height_cm=None,
                ca=0,
                pa=None,
                is_goalkeeper=0,
                strength=None,
                personality=None,
                club_id=m.club_id,
                loan_parent_club_id=None,
                home_grown_club_ids="[]",
                club_since=_club_since(old, m.club_id, None, snapshot.meta.game_date),
                is_newgen=0,
                in_scope=1,
                at_my_club=int(at_my_club),
                in_my_league=0,
                in_continental=0,
                first_club_id=old["first_club_id"] if old else None,
                academy=0,
                present=1,
                first_seen_sync=sync_id,
                last_seen_sync=sync_id,
                is_staff=0,
                staff_job=None,
                youth_team=0,
                media_role=m.role,
                local_media=int(local and my_nation is not None),
                female=None if m.female is None else int(m.female),
                nation=_nation(m.nation, old),
            )
        )
    return rows


def queue_preview(conn: sqlite3.Connection, career_id: int, limit: int) -> list[QueueEntry]:
    rows = conn.execute(
        "SELECT j.id, j.unique_id, j.kind, j.group_name, j.tier, j.reason, p.name, p.ca, p.pa,"
        " p.reasons, c.name AS club FROM jobs j"
        " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f" WHERE j.career_id = ? AND j.status = 'queued' ORDER BY {QUEUE_ORDER} LIMIT ?",
        (career_id, limit),
    )
    return [
        QueueEntry(
            job_id=r["id"],
            unique_id=r["unique_id"],
            name=r["name"],
            club=r["club"],
            ca=r["ca"],
            pa=r["pa"],
            kind=r["kind"],
            group=r["group_name"],
            tier=r["tier"],
            reason=r["reason"],
            player_reasons=tuple(json.loads(r["reasons"])),
        )
        for r in rows
    ]


def player_table(conn: sqlite3.Connection, career_id: int) -> list[dict[str, Any]]:
    """One row per present player with save facts, group and classification reasons."""
    rows = conn.execute(
        "SELECT p.unique_id, p.name, p.age, p.height_cm, p.ca, p.pa, c.name AS club,"
        " c.gender AS club_gender, p.in_my_league, p.in_continental, p.is_newgen,"
        " p.group_name, p.tracked, p.reasons FROM players p"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        " WHERE p.career_id = ? AND p.present = 1 ORDER BY p.unique_id",
        (career_id,),
    )
    table = []
    for r in rows:
        row = dict(r)
        for key in ("in_my_league", "in_continental", "is_newgen", "tracked"):
            row[key] = bool(row[key])
        row["group"] = (row.pop("group_name") or "").upper()
        row["reasons"] = "; ".join(json.loads(row["reasons"]))
        table.append(row)
    return table


def _counts(conn: sqlite3.Connection, career_id: int, snapshot: Snapshot) -> dict[str, int]:
    genders = Counter(
        (
            snapshot.clubs[p.club_id].gender.value
            if p.club_id is not None and p.club_id in snapshot.clubs
            else "no club"
        )
        for p in snapshot.players
    )
    row = conn.execute(
        "SELECT"
        " SUM(in_scope AND media_role IS NULL) AS in_scope,"
        " SUM(in_scope AND is_newgen) AS newgens,"
        " SUM(group_name = 'a') AS a,"
        " SUM(group_name = 'a' AND at_my_club) AS a_my_club,"
        " SUM(group_name = 'b') AS b,"
        " SUM(group_name = 'c') AS c,"
        " SUM(tracked) AS tracked,"
        " SUM(at_my_club AND media_role IS NULL) AS at_my_club,"
        " SUM(academy) AS academy,"
        " SUM(youth_team) AS youth_team,"
        " SUM(media_role = 'journalist') AS journalists,"
        " SUM(media_role = 'journalist' AND local_media) AS local_journalists,"
        " SUM(media_role = 'press officer') AS press_officers,"
        " SUM(media_role IS NOT NULL AND group_name IS NOT NULL) AS media_picked"
        " FROM players WHERE career_id = ? AND present = 1",
        (career_id,),
    ).fetchone()
    counts = {k: v or 0 for k, v in dict(row).items()}
    counts.update(photo_index.player_counts(conn, career_id))
    counts.update(
        players=len(snapshot.players),
        fm_appearance_players=sum(
            p.fm_skin_tone is not None or p.fm_hair_colour is not None for p in snapshot.players
        ),
        men=genders.get("men", 0),
        women=genders.get("women", 0),
        unknown_gender=genders.get("unknown", 0),
        no_club=genders.get("no club", 0),
        skipped=snapshot.meta.skipped_players,
    )
    return counts


def apply_photo_scan(
    conn: sqlite3.Connection,
    scan: PhotoScan,
    settings: Settings,
    *,
    syncing_career: int | None = None,
) -> bool:
    """Update shared coverage and all stored rosters inside the caller's transaction.

    A save sync reclassifies its own roster after ingestion. Other careers, including a
    newer active career, need their existing queues brought in line with the same index.
    """
    rewritten = photo_index.store(conn, scan)
    first_failure = scan.error is not None and not (scan.base_state or {}).get(
        "facepack_incomplete"
    )
    if not rewritten and not first_failure:
        return False
    for (career_id,) in conn.execute("SELECT id FROM careers WHERE id IS NOT ?", (syncing_career,)):
        league_stats.refresh_photo_candidates(
            conn, career_id, ignore_at_my_club=settings.facepacks.ignore_at_my_club
        )
        reclassification.classify_and_plan(conn, career_id, settings)
    return True


def run_sync(
    conn: sqlite3.Connection,
    snapshot: Snapshot,
    settings: Settings,
    *,
    save_file: str,
    save_mtime: float | None = None,
    dry_run: bool = False,
    preview: int = 20,
    with_table: bool = False,
    trigger: str | None = None,
    photos: PhotoScan | None = None,
    read_settings: Callable[[], Settings] | None = None,
    before_commit: Callable[[], None] | None = None,
) -> SyncReport:
    """Run one sync in a transaction; a dry run rolls everything back.

    `save_mtime` is the save's modification time as read. The career keeps the newest it has
    seen; the career with the newest save is the active one (spec section 8). `trigger` says
    who started the sync: 'poller', 'sync now' or 'command'. `photos` is a fresh look at who
    FM27 shows a photo for (photos.scan); without it the stored one stands. File-based sync
    supplies `read_settings` so changes saved while parsing are seen under the write lock.
    `before_commit` runs inside the transaction, once a non-dry run is ready to commit.
    """
    with transaction(conn, rollback=dry_run):
        scanned_paths = settings.paths
        if read_settings is not None:
            settings = read_settings()
        career, warnings = resolve_career(conn, snapshot, settings)
        if photos is not None and settings.paths == scanned_paths:
            apply_photo_scan(conn, photos, settings, syncing_career=career.id)
        cur = conn.execute(
            "INSERT INTO sync_runs (career_id, started_at, save_file, save_mtime, build,"
            " game_date, trigger) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                career.id,
                _now(),
                save_file,
                save_mtime,
                snapshot.meta.build,
                _iso(snapshot.meta.game_date),
                trigger,
            ),
        )
        sync_id = cur.lastrowid
        assert sync_id is not None
        if save_mtime is not None:
            conn.execute(
                "UPDATE careers SET last_save_mtime = MAX(COALESCE(last_save_mtime, ?), ?)"
                " WHERE id = ?",
                (save_mtime, save_mtime, career.id),
            )
        stats = ingest(conn, career, snapshot, settings, sync_id)
        league_stats.store(
            conn,
            career.id,
            league_stats.collect(
                conn,
                career.id,
                stats.scopes,
                ignore_at_my_club=settings.facepacks.ignore_at_my_club,
            ),
            snapshot.meta.game_date,
        )
        result = reclassification.classify_and_plan(conn, career.id, settings)
        counts = _counts(conn, career.id, snapshot)
        conn.execute(
            "UPDATE sync_runs SET finished_at = ?, counts = ? WHERE id = ?",
            (_now(), json.dumps({**counts, "club_changes": stats.club_changes}), sync_id),
        )

        managed_id = snapshot.managed_club_id
        managed = snapshot.clubs.get(managed_id) if managed_id is not None else None
        if managed is None:
            warnings.append("no managed club found: no one is 'at my club' or 'in my league'")
        elif managed.gender is not Gender.MEN and settings.eligibility.mens_football_only:
            warnings.append(
                f"the managed club ({managed.name}) is not a men's club, so with men's football "
                "only, 'my club' and 'my league' match nobody (decisions.md, open question 1)"
            )
        elif stats.my_league_clubs == 0:
            warnings.append("could not work out my club's league from the save")
        photo_status = photo_index.status(conn)
        if photo_status is not None:
            warnings.extend(photo_status.warnings)
        warnings.extend(snapshot.meta.warnings)

        report = SyncReport(
            dry_run=dry_run,
            career=career,
            save_file=save_file,
            build=snapshot.meta.build,
            game_date=snapshot.meta.game_date,
            managed_club=managed.name if managed else None,
            managed_club_gender=managed.gender.value if managed else None,
            my_league_clubs=stats.my_league_clubs,
            continental_clubs=stats.continental_clubs,
            counts=counts,
            enqueued=Counter((a.job.kind, a.job.group.value) for a in result.plan.enqueue),
            updated=len(result.plan.update),
            cancelled=len(result.plan.cancel),
            queue=queue_preview(conn, career.id, preview),
            warnings=warnings,
            table=player_table(conn, career.id) if with_table else [],
            new_at_my_club=stats.arrivals_at_my_club,
            new_staff=stats.staff_arrivals,
            leagues=league_stats.found_leagues(conn, career.id),
            club_changes=stats.club_changes,
        )
        if not dry_run and before_commit is not None:
            before_commit()
        return report


def record_failed_sync(
    conn: sqlite3.Connection,
    save_file: str,
    error: str,
    build: str | None = None,
    *,
    save_mtime: float | None = None,
    unsupported: bool = False,
    trigger: str | None = None,
) -> None:
    """Note a sync that could not read its save. Existing pictures and jobs are untouched.

    With `save_mtime`, the save watcher counts that version of the save as dealt with and
    does not try it again until it changes; leave it out for a failure worth retrying.
    """
    now = _now()
    with transaction(conn):
        conn.execute(
            "INSERT INTO sync_runs (started_at, finished_at, save_file, save_mtime, build, error,"
            " unsupported, trigger) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now, now, save_file, save_mtime, build, error, int(unsupported), trigger),
        )


def sync_of_save(conn: sqlite3.Connection, save_file: str, save_mtime: float) -> sqlite3.Row | None:
    """The latest sync, successful or not, that dealt with this version of a save, if any.

    An older successful sync without FM colour counts gets one new read after upgrading.
    A failure recorded without a save time (the save was still being written) does not count.
    """
    return conn.execute(
        "SELECT id, error, unsupported FROM ("
        " SELECT id, error, unsupported, counts FROM sync_runs"
        " WHERE save_file = ? AND save_mtime BETWEEN ? AND ? ORDER BY id DESC LIMIT 1"
        ") WHERE error IS NOT NULL OR json_type(counts, '$.fm_appearance_players') = 'integer'",
        (save_file, save_mtime - 0.001, save_mtime + 0.001),
    ).fetchone()
