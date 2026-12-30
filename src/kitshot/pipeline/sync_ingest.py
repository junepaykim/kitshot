"""Store player, staff, media and club facts from a save snapshot."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING, NamedTuple

from kitshot.core.identity import is_newgen
from kitshot.core.journalists import (
    conference_regular,
    press_conference_journalists,
    regular_journalists,
)
from kitshot.core.leagues import (
    Ladder,
    agent_priority_club_ids,
    clubs_in_competitions,
    continental_competitions,
)
from kitshot.core.nations import continent_of
from kitshot.core.outfits import outfits_per_season, staff_outfit_cadence, youth_coach_only
from kitshot.core.records import (
    AGENT,
    AGENT_ROLES,
    CLUB_CHANGE_NUMBERS,
    CLUB_SUPPORT_ROLES,
    HUMAN_MANAGER_JOB,
    INTERMEDIARY,
    ClubRecord,
    Gender,
    MediaRecord,
    PlayerRecord,
    Snapshot,
    StaffRecord,
    is_first_team_manager,
)
from kitshot.core.retention import archive_outfit, archive_player
from kitshot.core.settings_values import Eligibility, Settings
from kitshot.core.traits import personality_to_json
from kitshot.persistence import league_stats, photo_index, retention_backfill, retention_owners
from kitshot.persistence.retention import reconcile_review_changes

if TYPE_CHECKING:
    from kitshot.pipeline.sync import Career


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


class _PlayerRow(NamedTuple):
    """Named snapshot facts in the players table; booleans use SQLite integers."""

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
    staff_team_slot: int | None = None
    outfit_cadence: int = 0
    regular_journalist: int = 0
    conference_regular: int = 0
    youth_coach_only: int = 0
    outfit_requires_youth_squad: int = 0
    agent_status: int | None = None
    agent_client_count: int = 0
    agent_elite_client_count: int = 0
    agent_priority_client_count: int = 0
    agent_max_client_ca: int = 0
    agent_my_club_client_count: int = 0
    agent_my_league_client_count: int = 0
    agent_adjacent_client_count: int = 0
    agent_continental_client_count: int = 0
    agent_in_my_continent: int = 0

    def upsert_values(self, career_id: int, sync_id: int) -> tuple[int | str | None, ...]:
        return (career_id, *self[:_SYNC_STAMPS_AT], sync_id, sync_id, *self[_SYNC_STAMPS_AT:])


# The existing INSERT layout places the sync stamps immediately after present.
# Keep them out of the fact tuple so equality compares only the saved person.
_SYNC_STAMPS_AT = _PlayerRow._fields.index("present") + 1
_AGENT_FIELDS_AT = _PlayerRow._fields.index("agent_status")
_ROSTER_FIELDS = _PlayerRow._fields[:_AGENT_FIELDS_AT]
_AGENT_FIELDS = _PlayerRow._fields[_AGENT_FIELDS_AT:]
_PLAYER_COLUMNS = (
    "career_id",
    *_PlayerRow._fields[:_SYNC_STAMPS_AT],
    "first_seen_sync",
    "last_seen_sync",
    *_PlayerRow._fields[_SYNC_STAMPS_AT:],
)
_KEEP_ON_UPDATE = {"career_id", "unique_id", "first_seen_sync"}
_UPSERT_PLAYER = (
    f"INSERT INTO players ({', '.join(_PLAYER_COLUMNS)})"
    f" VALUES ({', '.join('?' * len(_PLAYER_COLUMNS))})"
    " ON CONFLICT (career_id, unique_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in _PLAYER_COLUMNS if c not in _KEEP_ON_UPDATE)
)


def _nation(read: int | None, old: _PlayerRow | None) -> int | None:
    """The nation read now, or the one an earlier sync read when this one could not."""
    if read is not None:
        return read
    return old.nation if old is not None else None


def _same_person(old: _PlayerRow, dob: str | None, name: str) -> bool:
    """FM can reuse a retired person's ID. Compare birth dates when both are available."""
    return old.birth_date == dob if old.birth_date and dob else old.name == name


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
    players_upserted: int = 0
    players_marked_absent: int = 0
    clubs_upserted: int = 0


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


class _ClubRow(NamedTuple):
    club_id: int
    name: str
    gender: str
    nation_id: int | None
    in_my_league: int
    continental: int
    reputation: int | None
    league_id: int | None
    league_offset: int | None


def _leagues_kept(
    conn: sqlite3.Connection, career_id: int, my_club: int | None, clubs: dict[int, _ClubRow]
) -> _Leagues | None:
    """The leagues the last sync stored, for a save whose competitions could not be read.

    None when there are none to keep: no league was found before, or my club is not in it
    (a new job elsewhere), so the stored leagues are not mine. Then nothing is in my league.
    """
    league = {r.club_id for r in clubs.values() if r.in_my_league}
    if my_club is None or my_club not in league:
        return None
    return _Leagues(
        league_clubs=league,
        continental_clubs={r.club_id for r in clubs.values() if r.continental},
        ladder_clubs={
            r.club_id: (r.league_id, r.league_offset)
            for r in clubs.values()
            if r.league_id is not None
        },
        scopes={scope: s.competitions for scope, s in league_stats.load(conn, career_id).items()},
        kept=True,
    )


def _count_club_changes(
    counts: dict[str, int],
    my_club: int,
    player: PlayerRecord,
    old: _PlayerRow | None,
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

    old_club, old_parent = old.club_id, old.loan_parent_club_id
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


def legacy_agent_exposure_sync(conn: sqlite3.Connection, career_id: int) -> int | None:
    """Last legacy sync whose agents still lack complete v42 exposure facts.

    Revision 0 records an attempted partial read without inviting repeated watcher
    retries. The boundary lets new rows use the modern rule even before the next
    complete read. A staged marker on the current sync is visible to its own planner.
    """
    row = conn.execute(
        "SELECT id, json_extract(counts, '$.agent_exposure_revision'),"
        " json_extract(counts, '$.agent_exposure_legacy_through')"
        " FROM sync_runs WHERE career_id = ? AND error IS NULL"
        " AND (finished_at IS NOT NULL OR json_type(counts, '$.agent_exposure_revision') = 'integer')"
        " ORDER BY id DESC LIMIT 1",
        (career_id,),
    ).fetchone()
    if row is None or row[1] == 1:
        return None
    return row[2] if row[1] == 0 and row[2] is not None else row[0]


def agent_exposure_complete(snapshot: Snapshot) -> bool:
    """Whether a legacy career has the facts needed to finish its exposure upgrade."""
    if not snapshot.agents_read or not snapshot.competitions_read:
        return False
    club = (
        snapshot.clubs.get(snapshot.managed_club_id)
        if snapshot.managed_club_id is not None
        else None
    )
    # An absent nations read must not discard a v41 intermediary while waiting
    # for the next usable read. Local save IDs suffice for domestic intermediaries.
    return (
        club is None
        or club.nation is not None
        or club.nation_id is None
        or not any(m.role == INTERMEDIARY and m.agent_status == 2 for m in snapshot.media)
    )


def _pending_id_recovery(conn: sqlite3.Connection, career_id: int) -> tuple[bool, bool]:
    """Which rosters still have a pre-0.18.5 baseline, players then staff.

    The first successful read records a count even when zero IDs were recovered.
    Look past optional staff failures for staff only. A new career has no legacy
    baseline, and a failed or rolled-back sync cannot consume the upgrade.
    """
    rows = conn.execute(
        "SELECT counts FROM sync_runs WHERE career_id = ? AND finished_at IS NOT NULL"
        " AND error IS NULL ORDER BY id DESC",
        (career_id,),
    )
    for index, (counts,) in enumerate(rows):
        facts = json.loads(counts or "{}")
        if "recovered_player_ids" not in facts:
            return index == 0, True
        if "recovered_staff_ids" in facts:
            break
    return False, False


def _identity(
    career: Career,
    unique_id: int,
    old: _PlayerRow | None,
    initial_record: bool,
    elig: Eligibility,
    club: ClubRecord | None,
) -> tuple[int, int]:
    newgen = is_newgen(
        unique_id,
        career.newgen_min_id,
        previously_newgen=bool(old and old.is_newgen),
        first_seen_mid_career=old is None and not initial_record,
    )
    # Without a known club (for example, a free agent), keep the last scope.
    in_scope = elig.counts(club.gender) if club is not None else bool(old and old.in_scope)
    return int(newgen), int(in_scope)


@dataclass(slots=True)
class IngestPlan:
    """Differences against one career's last sync. Apply only while that baseline is current."""

    career_id: int
    players: dict[int, _PlayerRow]
    vanished: list[tuple[int, int]]
    clubs: dict[int, _ClubRow]
    stats: IngestStats
    absent_regulars: list[int]
    deferred_manager_outfits: list[int]
    retention: dict[int, tuple[retention_owners.Observation, str | None]]
    review_changes: list[int]

    @property
    def changed_player_ids(self) -> set[int]:
        return set(self.players).union(
            (uid for _, uid in self.vanished), self.absent_regulars, self.deferred_manager_outfits
        )

    def apply(self, conn: sqlite3.Connection, sync_id: int) -> IngestStats:
        if not self.stats.first_sync and (changed := self.changed_player_ids):
            retention_backfill.remember_legacy_roster(conn, self.career_id, changed)
        for uid, (fact, prior_dob) in self.retention.items():
            retention_owners.observe_owner(conn, self.career_id, uid, fact, prior_dob=prior_dob)
        with photo_index.revision_batch(
            conn, self.career_id, bulk=len(self.players) + len(self.vanished) > 1
        ):
            if self.players:
                conn.executemany(
                    _UPSERT_PLAYER,
                    (row.upsert_values(self.career_id, sync_id) for row in self.players.values()),
                )
            if self.vanished:
                conn.executemany(
                    "UPDATE players SET present = 0 WHERE career_id = ? AND unique_id = ?",
                    self.vanished,
                )
        if self.deferred_manager_outfits:
            conn.executemany(
                "UPDATE players SET outfit_cadence = 0, outfit_requires_youth_squad = 0"
                " WHERE career_id = ? AND unique_id = ?",
                ((self.career_id, uid) for uid in self.deferred_manager_outfits),
            )
        if self.absent_regulars:
            conn.executemany(
                "UPDATE players SET regular_journalist = 0, conference_regular = 0,"
                " outfit_cadence = 0, at_my_club = 0"
                " WHERE career_id = ? AND unique_id = ?",
                ((self.career_id, uid) for uid in self.absent_regulars),
            )
        if self.clubs:
            conn.executemany(
                "INSERT INTO clubs (career_id, club_id, name, gender, nation_id, in_my_league,"
                " continental, reputation, league_id, league_offset)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (career_id, club_id) DO UPDATE SET"
                " name = excluded.name, gender = excluded.gender, nation_id = excluded.nation_id,"
                " in_my_league = excluded.in_my_league, continental = excluded.continental,"
                " reputation = excluded.reputation, league_id = excluded.league_id,"
                " league_offset = excluded.league_offset",
                ((self.career_id, *row) for row in self.clubs.values()),
            )
        if self.review_changes:
            reconcile_review_changes(conn, self.career_id, self.review_changes)
        return self.stats


def ingest(
    conn: sqlite3.Connection,
    career: Career,
    snapshot: Snapshot,
    settings: Settings,
    sync_id: int,
) -> IngestStats:
    return prepare_ingest(conn, career, snapshot, settings).apply(conn, sync_id)


_PREVIOUS_BATCH_SIZE = 512


def _previous_batch(
    cursor: sqlite3.Cursor, cid: int, uids: Collection[int]
) -> dict[int, _PlayerRow]:
    if not uids:
        return {}
    previous = {
        r[0]: _PlayerRow(*r)
        for r in cursor.execute(
            f"SELECT {', '.join(_ROSTER_FIELDS)} FROM players WHERE career_id = ?"
            " AND unique_id IN (SELECT value FROM json_each(?))",
            (cid, json.dumps(list(uids))),
        )
    }
    # Only agents have client facts. Keep the common roster projection narrow, then
    # fetch the agent-specific columns by primary key for the known agent rows.
    agent_ids = [uid for uid, row in previous.items() if row.media_role in AGENT_ROLES]
    if agent_ids:
        for uid, *values in cursor.execute(
            f"SELECT unique_id, {', '.join(_AGENT_FIELDS)} FROM players WHERE career_id = ?"
            " AND unique_id IN (SELECT value FROM json_each(?))",
            (cid, json.dumps(agent_ids)),
        ):
            previous[uid] = previous[uid]._replace(**dict(zip(_AGENT_FIELDS, values, strict=True)))
    return previous


def _with_previous[Person: (PlayerRecord, StaffRecord, MediaRecord)](
    cursor: sqlite3.Cursor,
    cid: int,
    people: tuple[Person, ...],
    *,
    first_batch: dict[int, _PlayerRow] | None = None,
) -> Iterator[tuple[Person, _PlayerRow | None]]:
    """Compare in feed order, including duplicate UIDs, against original stored facts.

    Hold at most one batch of full prior rows, plus the few loop-local references
    across a batch boundary (and one replacement when loading agent fields).
    """
    for start in range(0, len(people), _PREVIOUS_BATCH_SIZE):
        batch = people[start : start + _PREVIOUS_BATCH_SIZE]
        previous = (
            first_batch
            if start == 0 and first_batch is not None
            else _previous_batch(cursor, cid, {p.unique_id for p in batch})
        )
        for person in batch:
            yield person, previous.get(person.unique_id)
        previous.clear()


def prepare_ingest(
    conn: sqlite3.Connection,
    career: Career,
    snapshot: Snapshot,
    settings: Settings,
    *,
    restore_league_managers: bool = False,
) -> IngestPlan:
    """Find changes to the club and person facts classification needs.

    Staff are stored as rows beside the players (`is_staff`), keyed on the same unique ID, and
    so are people with a `media_role`. A person who is also a player (a player-coach) is stored
    once, as the player.

    When the save's competitions could not be read (`Snapshot.competitions_read`), my league,
    the leagues around it and the continental clubs stay as the last sync stored them, and so
    do the other clubs' managers it read, rather than counting as gone.
    """
    if conn.in_transaction:
        return _prepare_ingest(conn, career, snapshot, settings, restore_league_managers)
    conn.execute("BEGIN")
    try:
        return _prepare_ingest(conn, career, snapshot, settings, restore_league_managers)
    finally:
        conn.execute("ROLLBACK")


def _prepare_ingest(
    conn: sqlite3.Connection,
    career: Career,
    snapshot: Snapshot,
    settings: Settings,
    restore_league_managers: bool,
) -> IngestPlan:
    cid = career.id
    cursor = conn.cursor()
    cursor.row_factory = None
    first_batch = _previous_batch(
        cursor, cid, {p.unique_id for p in snapshot.players[:_PREVIOUS_BATCH_SIZE]}
    )
    # A career can have historical rows even when the incoming roster is entirely new.
    first_sync = (
        not first_batch
        and cursor.execute("SELECT 1 FROM players WHERE career_id = ? LIMIT 1", (cid,)).fetchone()
        is None
    )
    legacy_through = legacy_agent_exposure_sync(conn, cid)
    legacy_agents = (
        {
            r[0]
            for r in cursor.execute(
                "SELECT unique_id FROM players WHERE career_id = ?"
                " AND media_role IN ('agent','intermediary') AND (first_seen_sync IS NULL OR first_seen_sync <= ?)",
                (cid, legacy_through),
            )
        }
        if legacy_through is not None
        else set()
    )
    prev_clubs = {
        r[0]: _ClubRow(*r)
        for r in cursor.execute(
            f"SELECT {', '.join(_ClubRow._fields)} FROM clubs WHERE career_id = ?", (cid,)
        )
    }
    recover_players, recover_staff = _pending_id_recovery(conn, cid)
    my_club = snapshot.managed_club_id
    elig = settings.eligibility
    leagues = (
        None if snapshot.competitions_read else _leagues_kept(conn, cid, my_club, prev_clubs)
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

    changed_rows: dict[int, _PlayerRow] = {}
    seen_uids: set[int] = set()

    # Compare against owners as well: a raw slot can change while the saved youth flag stays zero.
    owners = {
        r["unique_id"]: r
        for r in conn.execute(
            "SELECT unique_id,is_archive_tier,was_human_manager,"
            " json_extract(identity_evidence,'$.dob') AS dob,"
            " json_extract(identity_evidence,'$.name') AS name"
            " FROM portrait_retention_owners WHERE career_id=? AND current_identity=1",
            (cid,),
        )
    }
    # A media correction can leave a previously used UID vacant. Establish the new
    # occupant before planning their first job, even for a Standard person without art.
    vacated = {
        uid
        for (uid,) in conn.execute(
            "SELECT DISTINCT unique_id FROM portrait_retention_owners WHERE career_id=?"
            " AND current_identity=0",
            (cid,),
        )
        if uid not in owners
    }
    retention = {}
    review_changes: set[int] = set()

    def compare(row: _PlayerRow, old: _PlayerRow | None, archive: bool) -> None:
        uid = row.unique_id
        dob = row.birth_date
        # A Standard person may first get a portrait while this feed is incomplete.
        # Preserve the last known DOB for the owner that draw will create.
        if old and old.birth_date and dob is None:
            row = row._replace(birth_date=old.birth_date)
        if row != old:
            changed_rows[uid] = row
            if (old is not None and (row.age is None) != (old.age is None)) or (
                old is None and uid in owners
            ):
                review_changes.add(uid)
            else:
                review_changes.discard(uid)
        else:
            # A later copy of a duplicate UID can even restore the original facts.
            changed_rows.pop(uid, None)
            review_changes.discard(uid)
        seen_uids.add(uid)
        known = owners.get(uid)
        manager = row.is_staff and row.staff_job == HUMAN_MANAGER_JOB
        if (
            uid in vacated
            or (archive and not (known and known["is_archive_tier"]))
            or (manager and not (known and known["was_human_manager"]))
            or (known and (known["name"] != row.name or (dob and known["dob"] != dob)))
            or (old and old.birth_date and dob and not _same_person(old, dob, row.name))
        ):
            retention[uid] = (
                retention_owners.Observation(row.name, dob, archive, bool(manager)),
                old.birth_date if old else None,
            )
        else:
            retention.pop(uid, None)

    arrivals = 0
    for p, old in _with_previous(cursor, cid, snapshot.players, first_batch=first_batch):
        club = snapshot.clubs.get(p.club_id) if p.club_id is not None else None
        # An ID missed by an earlier reader is not evidence of a mid-career debut.
        initial_record = first_sync or (recover_players and old is None and p.recovered_database_id)
        newgen, in_scope = _identity(career, p.unique_id, old, initial_record, elig, club)
        at_my_club = my_club is not None and (
            p.club_id == my_club
            or (elig.loaned_out_at_my_club and p.loan_parent_club_id == my_club)
        )
        # A newly readable player may have joined long ago. Only home-grown
        # evidence can establish their academy membership on this read.
        first_club = old.first_club_id if old else (None if initial_record else p.club_id)
        academy = bool(old and old.academy) or (
            newgen
            and my_club is not None
            and (first_club == my_club or my_club in p.home_grown_club_ids)
        )
        if (
            at_my_club
            and not initial_record
            and not (old and old.present and old.at_my_club and not old.is_staff)
        ):
            arrivals += 1
        # When a read is incomplete, keep the last known colours only for the same person.
        # FM may reuse a retired player's ID after an intake.
        dob = _iso(p.birth_date)
        same_person = old is not None and _same_person(old, dob, p.name)
        if my_club is not None and compare_roster and not initial_record:
            previous = (
                old
                if same_person
                and old is not None
                and old.present
                and not old.is_staff
                and old.media_role is None
                else None
            )
            _count_club_changes(club_changes, my_club, p, previous)
            del previous
        last_skin = old.fm_skin_tone if same_person else None
        last_hair = old.fm_hair_colour if same_person else None
        club_since = _club_since(old, p.club_id, p.club_join_date, game_date)
        youth = p.club_id is not None and p.club_id == my_club and p.team_slot not in (None, 0)
        # Old player rows can lack a gender flag. Their previous club can still identify
        # a free agent on the first sync after upgrading.
        female = old.female if old is not None and old.female is not None else p.female
        gender_club = club
        if gender_club is None or gender_club.gender == Gender.UNKNOWN:
            parent = p.loan_parent_club_id
            gender_club = snapshot.clubs.get(parent) if parent is not None else None
        if gender_club is not None and gender_club.gender != Gender.UNKNOWN:
            female = gender_club.gender == Gender.WOMEN
        elif female is None and old is not None and old.club_id is not None:
            previous_club = snapshot.clubs.get(old.club_id)
            if previous_club is not None and previous_club.gender != Gender.UNKNOWN:
                female = previous_club.gender == Gender.WOMEN
        compare(
            _PlayerRow(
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
                home_grown_club_ids=json.dumps(p.home_grown_club_ids)
                if p.home_grown_club_ids
                else "[]",
                club_since=club_since,
                is_newgen=newgen,
                in_scope=in_scope,
                at_my_club=int(at_my_club),
                in_my_league=int(p.club_id in league_clubs),
                in_continental=int(p.club_id in continental_clubs),
                first_club_id=first_club,
                academy=int(academy),
                present=1,
                is_staff=0,
                staff_job=None,
                youth_team=int(youth),
                media_role=None,
                local_media=0,
                female=None if female is None else int(female),
                nation=_nation(p.nation, old),
                fm_skin_tone=p.fm_skin_tone if p.fm_skin_tone is not None else last_skin,
                fm_hair_colour=p.fm_hair_colour if p.fm_hair_colour is not None else last_hair,
            ),
            old,
            archive_player(p, my_club),
        )
    old = None
    staff_arrivals = 0
    recovery_candidates = {
        s.unique_id
        for s in snapshot.staff
        if (recover_staff and s.recovered_database_id)
        or (
            restore_league_managers
            and s.club_id != my_club
            and s.club_id in league_clubs
            and s.team_slot == 0
            and is_first_team_manager(s.job)
        )
    }
    for row, old, restored in _staff_rows(
        career,
        snapshot,
        elig,
        _with_previous(cursor, cid, snapshot.staff),
        first_sync,
        league_clubs,
        continental_clubs,
        seen_uids,
        recovery_candidates,
    ):
        if (
            not first_sync
            and not restored
            and row.at_my_club
            and not (old and old.present and old.at_my_club)
        ):
            staff_arrivals += 1
        compare(row, old, archive_outfit(row.outfit_cadence))
    old = None
    league_ids = leagues.scopes.get("league", ())
    for row, old in _media_rows(
        snapshot,
        _with_previous(cursor, cid, snapshot.media),
        seen_uids,
        league_ids[0] if len(league_ids) == 1 else None,
        owners,
        leagues=leagues,
        elig=elig,
        same_club=my_club == career.previous_managed_club_id,
        legacy_agents=legacy_agents,
    ):
        compare(row, old, archive_outfit(row.outfit_cadence))
    old = None
    clear_absent_statics = (
        snapshot.outlets_read and snapshot.media_read and snapshot.competitions_read
    )
    absent_regulars = []
    deferred_manager_outfits = []
    vanished = []
    # Stream only compact departure evidence for unseen historical rows.
    for (
        uid,
        regular_journalist,
        was_conference_regular,
        present,
        outfit_requires_youth_squad,
        media_role,
        club_id,
        is_staff,
        at_my_club,
    ) in cursor.execute(
        "SELECT unique_id, regular_journalist, conference_regular, present,"
        " outfit_requires_youth_squad, media_role, club_id, is_staff, at_my_club"
        " FROM players WHERE career_id = ?"
        " AND unique_id NOT IN (SELECT value FROM json_each(?)) ORDER BY unique_id",
        (cid, json.dumps(list(seen_uids))),
    ):
        if regular_journalist and (was_conference_regular or clear_absent_statics):
            absent_regulars.append(uid)
        if not present:
            continue
        if not snapshot.staff_read and outfit_requires_youth_squad:
            deferred_manager_outfits.append(uid)
        # Confirmed club changes retire old local staff and support contacts even if the
        # corresponding feed was incomplete.
        if media_role in AGENT_ROLES:
            if snapshot.agents_read:
                vanished.append((cid, uid))
            continue
        if media_role in CLUB_SUPPORT_ROLES:
            if club_id != my_club or (snapshot.media_read and snapshot.support_contacts_read):
                vanished.append((cid, uid))
            continue
        if (
            (snapshot.staff_read or not is_staff or (at_my_club and club_id != my_club))
            and (snapshot.media_read or media_role is None)
            and not (leagues.kept and is_staff and not at_my_club)
        ):
            vanished.append((cid, uid))
    changed_clubs = {}
    for club in snapshot.clubs.values():
        club_row = _ClubRow(
            club.club_id,
            club.name,
            club.gender.value,
            club.nation_id,
            int(club.club_id in league_clubs),
            int(club.club_id in continental_clubs),
            club.reputation,
            *leagues.ladder_clubs.get(club.club_id, (None, None)),
        )
        if club_row != prev_clubs.get(club.club_id):
            changed_clubs[club.club_id] = club_row
        else:
            changed_clubs.pop(club.club_id, None)
    stats = IngestStats(
        first_sync,
        len(league_clubs),
        len(continental_clubs),
        arrivals,
        staff_arrivals,
        leagues.scopes,
        club_changes,
        players_upserted=len(changed_rows),
        players_marked_absent=len(vanished),
        clubs_upserted=len(changed_clubs),
    )
    return IngestPlan(
        cid,
        changed_rows,
        vanished,
        changed_clubs,
        stats,
        absent_regulars,
        deferred_manager_outfits,
        retention,
        [uid for uid in changed_rows if uid in review_changes],
    )


def _club_since(
    old: _PlayerRow | None, club_id: int | None, joined: date | None, game_date: date | None
) -> str | None:
    """When the person arrived at their club: kept while they stay, else the join date, never
    after the in-game date (the save holds some join dates still to come)."""
    if old is not None and old.club_id == club_id and old.club_since:
        return old.club_since
    arrived = joined or game_date
    if arrived and game_date and arrived > game_date:
        arrived = game_date
    return _iso(arrived)


def _staff_rows(
    career: Career,
    snapshot: Snapshot,
    elig: Eligibility,
    previous: Iterator[tuple[StaffRecord, _PlayerRow | None]],
    first_sync: bool,
    league_clubs: Collection[int],
    continental_clubs: Collection[int],
    players: set[int],
    recovery_candidates: set[int],
) -> Iterator[tuple[_PlayerRow, _PlayerRow | None, bool]]:
    """Snapshot facts for my staff and league managers."""
    my_club = snapshot.managed_club_id
    # The caller adds staff to the shared membership set as they are yielded.
    # A duplicate staff UID still compares against the original stored row.
    staff_seen: set[int] = set()
    for s, old in previous:
        if s.unique_id in players and s.unique_id not in staff_seen:
            continue  # a player-coach is drawn as a player
        staff_seen.add(s.unique_id)
        club = snapshot.clubs.get(s.club_id)
        restored = old is None and s.unique_id in recovery_candidates
        initial_record = first_sync or restored
        newgen, in_scope = _identity(career, s.unique_id, old, initial_record, elig, club)
        # Without the people reader this time, keep what an earlier sync read.
        female = s.female
        if female is None and not snapshot.media_read and old and old.female is not None:
            female = bool(old.female)
        dob = _iso(s.birth_date)
        cadence, requires_youth_squad = staff_outfit_cadence(s, my_club)
        youth_coach = youth_coach_only(s, my_club)
        if youth_coach is None:
            # An unresolved coaching squad cannot establish a promotion for a returning coach.
            youth_coach = bool(
                old
                and old.present
                and old.youth_coach_only
                and old.at_my_club
                and old.club_id == my_club
                and _same_person(old, dob, s.name)
            )
        yield (
            _PlayerRow(
                unique_id=s.unique_id,
                name=s.name,
                birth_date=dob,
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
                is_newgen=newgen,
                in_scope=in_scope,
                at_my_club=int(my_club is not None and s.club_id == my_club),
                in_my_league=int(s.club_id in league_clubs),
                in_continental=int(s.club_id in continental_clubs),
                first_club_id=old.first_club_id if old else (None if initial_record else s.club_id),
                academy=0,
                present=1,
                is_staff=1,
                staff_job=HUMAN_MANAGER_JOB if s.is_human_manager else s.job,
                staff_team_slot=s.team_slot,
                outfit_cadence=cadence,
                outfit_requires_youth_squad=int(requires_youth_squad),
                youth_coach_only=int(youth_coach),
                youth_team=0,
                media_role=None,
                local_media=0,
                female=None if female is None else int(female),
                nation=_nation(s.nation, old),
            ),
            old,
            restored,
        )


def _scoped_agent(
    person: MediaRecord,
    snapshot: Snapshot,
    elig: Eligibility,
    leagues: _Leagues,
    priority_clubs: Collection[int],
    adjacent_clubs: Collection[int],
) -> tuple[MediaRecord, bool, int]:
    """Aggregate resolved client facts within the chosen football.

    Old snapshot producers may supply only scalar counts. Their gender is unknown,
    so keep their existing counts and eligibility until client facts are available.
    """
    if person.role != AGENT or person.agent_clients is None:
        return person, True, person.agent_client_count

    clients = []
    for club_id, parent_id, ca in person.agent_clients:
        club = snapshot.clubs.get(club_id) if club_id is not None else None
        if club is None or club.gender == Gender.UNKNOWN:
            club = snapshot.clubs.get(parent_id) if parent_id is not None else None
        if elig.football == "all" or (club is not None and elig.counts(club.gender)):
            clients.append((club_id, parent_id, ca))

    my_club = snapshot.managed_club_id
    scoped = replace(
        person,
        agent_elite_client_count=sum(ca >= 150 for _, _, ca in clients),
        agent_priority_client_count=sum(cid in priority_clubs for cid, _, _ in clients),
        agent_max_client_ca=max((ca for _, _, ca in clients), default=0),
        agent_my_club_client_count=sum(
            my_club is not None
            and (cid == my_club or (elig.loaned_out_at_my_club and parent == my_club))
            for cid, parent, _ in clients
        ),
        agent_my_league_client_count=sum(cid in leagues.league_clubs for cid, _, _ in clients),
        agent_adjacent_client_count=sum(cid in adjacent_clubs for cid, _, _ in clients),
        agent_continental_client_count=sum(
            cid in leagues.continental_clubs for cid, _, _ in clients
        ),
    )
    return scoped, elig.football == "all" or bool(clients), len(clients)


def _media_rows(
    snapshot: Snapshot,
    previous: Iterator[tuple[MediaRecord, _PlayerRow | None]],
    players_and_staff: set[int],
    league_key: int | None,
    owners: Mapping[int, sqlite3.Row],
    *,
    leagues: _Leagues,
    elig: Eligibility,
    same_club: bool,
    legacy_agents: Collection[int],
) -> Iterator[tuple[_PlayerRow, _PlayerRow | None]]:
    """Snapshot facts for journalists, club contacts, agents and intermediaries.

    They are never newgens or players: CA 0, no club for a journalist. Journalists covering
    relevant press conferences and contacts attached to my club are local.
    Someone who is also a player or on my club's staff is stored once, as that.
    """
    my_club = snapshot.managed_club_id
    club = snapshot.clubs.get(my_club) if my_club is not None else None
    my_nation = club.nation_id if club is not None else None
    my_db_nation = club.nation if club is not None else None
    my_continent = continent_of(my_db_nation)
    priority_clubs = agent_priority_club_ids(
        snapshot.domestic, snapshot.league_tables, snapshot.fixture_counts
    ) | set(leagues.league_clubs)
    adjacent_clubs = set(leagues.league_clubs) | {
        cid for cid, (_, offset) in leagues.ladder_clubs.items() if offset in (-1, 0, 1)
    }
    covered = None
    if snapshot.media_read and snapshot.outlets_read:
        domestic_clubs = set(leagues.league_clubs) | {
            c.club_id
            for c in snapshot.clubs.values()
            if my_nation is not None and c.nation_id == my_nation
        }
        relevant_competitions = (
            {comp for comps in leagues.scopes.values() for comp in comps}
            | {comp for comp, _ in leagues.ladder_clubs.values()}
            | {
                comp
                for comp, counts in snapshot.fixture_counts.items()
                if counts.get(my_club, 0) > 0
            }
        )
        covered = press_conference_journalists(
            snapshot.outlets, my_nation, domestic_clubs, relevant_competitions
        )
    regulars = (
        regular_journalists(snapshot.outlets, my_club, league_key)
        if snapshot.media_read and snapshot.outlets_read and snapshot.competitions_read
        else None
    )
    observed = (
        conference_regular(regulars, snapshot.outlets, my_club, snapshot.match_conferences)
        if regulars and league_key is not None and snapshot.competitions_read
        else None
    )
    media_seen: set[int] = set()
    for m, old in previous:
        agent = m.role in AGENT_ROLES
        if agent and not snapshot.agents_read:
            continue
        if m.role in CLUB_SUPPORT_ROLES and (my_club is None or m.club_id != my_club):
            continue
        if (
            m.unique_id in players_and_staff
            or m.unique_id in media_seen
            or (not snapshot.staff_read and old is not None and old.is_staff)
        ):
            continue
        # The reader lists journalists first. Keep their identity if a club contact maps to it.
        media_seen.add(m.unique_id)
        dob = _iso(m.birth_date)
        known = owners.get(m.unique_id)
        old_dob = (known and known["dob"]) or (old and old.birth_date)
        reused = bool(dob and old_dob and dob != old_dob)
        regular = m.role == "journalist" and (
            (m.unique_id in regulars or m.unique_id == observed)
            if regulars is not None
            else bool(old and not reused and old.regular_journalist and not old.conference_regular)
        )
        # Client exposure is independent of the person's club membership.
        club_id = None if agent else m.club_id
        at_my_club = regular or (my_club is not None and club_id == my_club)
        prior_agent = old if agent and old and old.media_role == m.role and not reused else None
        m, in_scope, scoped_count = _scoped_agent(
            m, snapshot, elig, leagues, priority_clubs, adjacent_clubs
        )
        local = at_my_club
        if m.role == "journalist":
            if covered is not None:
                local = m.unique_id in covered
            elif same_club and old and old.media_role == m.role and not reused:
                local = bool(old.local_media)
            else:
                local = my_nation is not None and m.nation_id == my_nation
        in_continent = False
        if m.role == INTERMEDIARY:
            nation = _nation(m.nation, prior_agent)
            if my_db_nation is not None and nation is not None:
                local = my_db_nation == nation
            elif my_nation is not None and m.nation_id is not None:
                local = my_nation == m.nation_id
            elif same_club and prior_agent is not None:
                local = bool(prior_agent.local_media)
            in_continent = my_continent is not None and my_continent == continent_of(nation)
            if (
                prior_agent is not None
                and same_club
                and (my_continent is None or continent_of(nation) is None)
            ):
                in_continent = bool(prior_agent.agent_in_my_continent)
        if leagues.kept and prior_agent is not None:
            # The saved competition exposure is the last complete read. Keep it,
            # bounded by the number of clients in the chosen football.
            m = replace(
                m,
                agent_priority_client_count=min(
                    prior_agent.agent_priority_client_count, scoped_count
                ),
                agent_my_league_client_count=min(
                    prior_agent.agent_my_league_client_count, scoped_count
                ),
                # New v42 columns on legacy rows start at zero, which is
                # unknown until their clients have been measured. Use the saved
                # club ladder and continental membership instead of those zeros.
                agent_adjacent_client_count=(
                    m.agent_adjacent_client_count
                    if m.unique_id in legacy_agents
                    else min(prior_agent.agent_adjacent_client_count, scoped_count)
                ),
                agent_continental_client_count=(
                    m.agent_continental_client_count
                    if m.unique_id in legacy_agents
                    else min(prior_agent.agent_continental_client_count, scoped_count)
                ),
            )
        yield (
            _PlayerRow(
                unique_id=m.unique_id,
                name=m.name,
                birth_date=dob,
                age=m.age,
                height_cm=None,
                ca=0,
                pa=None,
                is_goalkeeper=0,
                strength=None,
                personality=None,
                club_id=club_id,
                loan_parent_club_id=None,
                home_grown_club_ids="[]",
                club_since=None
                if agent
                else _club_since(old, club_id, None, snapshot.meta.game_date),
                is_newgen=0,
                in_scope=int(in_scope),
                at_my_club=int(at_my_club),
                in_my_league=0,
                in_continental=0,
                first_club_id=old.first_club_id if old else None,
                academy=0,
                present=1,
                is_staff=0,
                staff_job=None,
                youth_team=0,
                media_role=m.role,
                regular_journalist=int(regular),
                conference_regular=int(regular and m.unique_id == observed),
                outfit_cadence=0
                if agent
                else outfits_per_season(m, my_club, regular_journalist=regular),
                local_media=int(local),
                female=None if m.female is None else int(m.female),
                nation=_nation(m.nation, old),
                agent_status=m.agent_status,
                agent_client_count=m.agent_client_count,
                agent_elite_client_count=m.agent_elite_client_count,
                agent_priority_client_count=m.agent_priority_client_count,
                agent_max_client_ca=m.agent_max_client_ca,
                agent_my_club_client_count=m.agent_my_club_client_count,
                agent_my_league_client_count=m.agent_my_league_client_count,
                agent_adjacent_client_count=m.agent_adjacent_client_count,
                agent_continental_client_count=m.agent_continental_client_count,
                agent_in_my_continent=int(in_continent),
            ),
            old,
        )
