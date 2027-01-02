"""SQLite reads for the player roster.

The page query selects the matching IDs using only the joins needed for filtering and
ordering. It fetches full rows for those IDs. The Review and club-name filters each use
a single lookup across the roster. The index measurements are in
docs/research/windows-and-runtime.md#sqlite-queries-after-phase-12-2026-11-17.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from kitshot.core.classify import whys_from_json
from kitshot.core.domain import display_job_kind
from kitshot.persistence import photo_index
from kitshot.persistence.retention import current_job_sql
from kitshot.persistence.role_filters import (
    AGENT_ROLE_FILTER,
    CLUB_MEDIA_ROLES_SQL,
    MEDIA_ROLE_FILTER,
    NON_AGENT_ROLE_FILTER,
    STAFF_ROLE_FILTER,
)

PER_PAGE = 100

# A legacy age failure stays in the job history. Until the save supplies the player's age,
# omit that failure from the current status and Review.
_LATEST_JOB = (
    "(SELECT CASE WHEN jj.status = 'failed' AND jj.error = 'age unknown' AND p.age IS NULL"
    " THEN NULL ELSE jj.status END FROM jobs jj WHERE jj.career_id = p.career_id"
    f" AND jj.unique_id=p.unique_id AND {current_job_sql('jj')} AND jj.status != 'cancelled' ORDER BY jj.id DESC LIMIT 1)"
)
_REVIEWABLE_FAILED_JOB = (
    f"rj.status = 'failed' AND {current_job_sql('rj')} AND rj.id = (SELECT MAX(rjj.id) FROM jobs rjj"
    " WHERE rjj.career_id = rj.career_id AND rjj.unique_id = rj.unique_id"
    " AND rjj.status != 'cancelled')"
    " AND NOT (rj.error IS 'age unknown' AND EXISTS (SELECT 1 FROM players rp"
    " WHERE rp.career_id = rj.career_id AND rp.unique_id = rj.unique_id AND rp.age IS NULL))"
)
# The same test for the Review filter, as a list of players found once in the jobs table (not
# correlated with the player row, which asked the jobs for every player) and not pinned to never;
# and the players whose current picture was sent to Review (Phase 17m) while no replacement is
# queued or drawn.
_IN_REVIEW = (
    "((p.pin IS NOT 'never' AND (p.career_id, p.unique_id) IN (SELECT rj.career_id, rj.unique_id"
    f" FROM jobs rj WHERE {_REVIEWABLE_FAILED_JOB}))"
    " OR (p.career_id, p.unique_id) IN (SELECT fi.career_id, fi.unique_id FROM images fi"
    " WHERE fi.flagged_at IS NOT NULL AND fi.is_current = 1 AND fi.storage_state!='purged' AND NOT EXISTS (SELECT 1 FROM jobs fj"
    " WHERE fj.career_id = fi.career_id AND fj.unique_id = fi.unique_id"
    " AND fj.status IN ('queued', 'running'))))"
)
"""Its aliases are not the page's own (`j`), so `_count_from` joins nothing for it."""
# Picture targets (Phase 17h, spec section 7): in a group, pinned (to "never" too), with a
# current picture, a queued or running job, or in review. One list of the career's few targets,
# looked up by the players' key, instead of testing every player; `+career_id` keeps the jobs'
# status index in use, and `players_pinned` finds the pins (research.md section 15b).
_TARGET = (
    "p.unique_id IN ("
    "SELECT unique_id FROM players WHERE career_id = ? AND group_name IS NOT NULL"
    " UNION ALL SELECT unique_id FROM players WHERE career_id = ? AND pin IS NOT NULL"
    " UNION ALL SELECT unique_id FROM images WHERE career_id = ? AND is_current = 1 AND storage_state!='purged'"
    " UNION ALL SELECT unique_id FROM custom_portraits WHERE career_id = ?"
    " UNION ALL SELECT unique_id FROM jobs WHERE +career_id = ? AND status IN ('queued', 'running')"
    " UNION ALL SELECT rj.unique_id FROM jobs rj WHERE +rj.career_id = ?"
    f" AND {_REVIEWABLE_FAILED_JOB})"
)
"""Its parameters are the career, six times. No alias of the page's own, so `_count_from`
joins nothing for it."""

SORTS = {
    "ca": "p.ca DESC, p.pa DESC",
    "pa": "p.pa DESC, p.ca DESC",
    "name": "p.name COLLATE NOCASE",
    "age": "p.age, p.name COLLATE NOCASE",
    "club": "c.name COLLATE NOCASE, p.ca DESC",
}
PLAIN_SORTS = {
    "name": SORTS["name"],
    "age": SORTS["age"],
    "club": "c.name COLLATE NOCASE, p.name COLLATE NOCASE",
}
"""The sorts while CA and PA are hidden (display.hide_abilities): none orders by them, not even
to break a tie, as the order would give them away."""


@dataclass(frozen=True, slots=True)
class PlayerFilter:
    q: str = ""
    club: str = ""
    club_id: int | None = None
    league: str = "any"
    ca_min: int | None = None
    ca_max: int | None = None
    pa_min: int | None = None
    pa_max: int | None = None
    origin: str = "any"
    role: str = "any"
    group: str = "any"
    picture: str = "any"
    photo: str = "any"
    scope: str = "mens"
    shown: str = "everyone"
    """"targets": only the picture targets (`_TARGET`); the Players page's default."""
    sort: str = "ca"
    page: int = 1


# Keep this predicate aligned with the players_my_club partial index (migration 40).
MY_CLUB_ROSTER = (
    "p.career_id = ? AND p.present = 1 AND p.in_scope = 1"
    f" AND (p.at_my_club = 1 OR p.academy = 1 OR p.media_role IN ({CLUB_MEDIA_ROLES_SQL}))"
    f" AND {NON_AGENT_ROLE_FILTER}"
)

_KIT_SOURCE = "json_extract(i.render, '$.kit_source')"
_KIT_SIGNATURE = "json_extract(i.render, '$.kit_signature')"
_STORED_KIT_RANK = (
    f"CASE WHEN {_KIT_SOURCE} IN ('catalog', 'bundled') THEN 1"
    f" WHEN {_KIT_SOURCE} = 'fallback' OR"
    f" ({_KIT_SOURCE} IS NULL AND json_extract(i.render, '$.kit_known') = 0) THEN 0 END"
)
# A current AI picture with no custom portrait qualifies when its stored kit ranks below
# what the person's current club offers now (fallback 0, catalog/bundled 1, table/game/custom 2),
# or when it shows another design than the club's current kit, for a club with a My Club kit
# or an installed pack, and for a picture drawn in either source (changed or reset since).
# The four ? placeholders take _kit_args(kit_ranks).
_OLD_KIT = (
    f"({NON_AGENT_ROLE_FILTER} AND i.id IS NOT NULL AND cp.unique_id IS NULL AND (CASE {_STORED_KIT_RANK}"
    " WHEN 0 THEN p.club_id IN (SELECT value FROM json_each(?))"
    " WHEN 1 THEN p.club_id IN (SELECT value FROM json_each(?)) ELSE 0 END"
    f" OR ((p.club_id || CASE WHEN p.is_goalkeeper=1 AND p.is_staff=0 AND p.media_role IS NULL"
    " THEN ':gk' ELSE ':home' END IN (SELECT value FROM json_each(?))"
    f" OR {_KIT_SOURCE} IN ('custom', 'pack'))"
    f" AND p.club_id || ':' || COALESCE({_KIT_SIGNATURE}, '')"
    " NOT IN (SELECT value FROM json_each(?)))))"
)


@dataclass(frozen=True, slots=True)
class KitCheck:
    """What the current kits say about the kits stored with pictures (the Old kit filter)."""

    ranks: Mapping[int, int] = field(default_factory=dict)
    """Club to its best non-fallback kit now: estimates 1; table, FM27 or My Club 2."""
    custom: frozenset[int] = frozenset()
    """Clubs with a My Club kit now: their pictures in any other design are old."""
    signatures: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    """Club to the current kit signatures for watched custom and pack designs."""
    packs: frozenset[int] = frozenset()
    """Clubs with pack home kits; only outfield/staff portraits compare signatures."""


type KitRanks = KitCheck | Mapping[int, int] | None
"""A KitCheck, or just the ranks (no My Club kits)."""


def kit_check_clubs(
    conn: sqlite3.Connection,
    career_id: int,
    *,
    my_club: bool = False,
    home_clubs: set[int] | None = None,
) -> tuple[set[int], set[int], set[int]]:
    """Current portrait clubs, rank candidates, and clubs drawn in custom kits.

    Optionally collect clubs with a portrait that uses the home kit in the same query.
    """
    if my_club:
        # Start with the small My Club index, including loans and alumni. Look up
        # each member's current image without walking unrelated careers or portraits.
        source = (
            " FROM players p INDEXED BY players_my_club CROSS JOIN images i"
            " ON i.career_id=p.career_id AND i.unique_id=p.unique_id"
        )
        where = MY_CLUB_ROSTER
    else:
        source = (
            " FROM images i JOIN players p ON p.career_id=i.career_id AND p.unique_id=i.unique_id"
        )
        where = f"i.career_id = ? AND {NON_AGENT_ROLE_FILTER}"
    rows = conn.execute(
        f"SELECT DISTINCT p.club_id, ({_STORED_KIT_RANK}) IS NOT NULL, {_KIT_SOURCE} = 'custom',"
        " (p.is_goalkeeper=0 OR p.is_staff=1 OR p.media_role IS NOT NULL)"
        f"{source} WHERE {where} AND i.is_current = 1 AND i.storage_state!='purged'"
        " AND p.club_id IS NOT NULL",
        (career_id,),
    ).fetchall()
    if home_clubs is not None:
        home_clubs.update(club for club, _, _, home in rows if home)
    return (
        {club for club, _, _, _ in rows},
        {club for club, rank, _, _ in rows if rank},
        {club for club, _, custom, _ in rows if custom},
    )


def _kit_args(kit_ranks: KitRanks) -> tuple[str, str, str, str]:
    """Rank improvements, watched club/role pairs and current club/signature pairs."""
    check = kit_ranks if isinstance(kit_ranks, KitCheck) else KitCheck(kit_ranks or {})
    ranks = check.ranks
    return (
        json.dumps([club for club, rank in ranks.items() if rank >= 1]),
        json.dumps([club for club, rank in ranks.items() if rank == 2]),
        json.dumps(
            [f"{club}:{role}" for club in sorted(check.custom) for role in ("home", "gk")]
            + [f"{club}:home" for club in sorted(check.packs - check.custom)]
        ),
        json.dumps(
            [f"{club}:{sig}" for club, sigs in sorted(check.signatures.items()) for sig in sigs]
        ),
    )


def _substring_pattern(term: str) -> str:
    escaped = term.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return f"%{escaped}%"


def name_or_id_match(
    q: str, *, person: str = "p", uid_source: str | None = None
) -> tuple[str, list[Any]]:
    """The search box's condition on the `person` table alias, and its arguments: the name
    holds `q` as typed (`_` and `%` are plain characters), or, when `q` is decimal digits (in
    any script), the unique ID is that number. The players page and the gallery share it."""
    name_match = f"{person}.name LIKE ? ESCAPE '!'"
    args: list[Any] = []
    if q.isdecimal():  # not isdigit(): "²" is a digit but no number
        name_match = f"({uid_source or person}.unique_id = ? OR {name_match})"
        # Bind decimal text so an ID outside SQLite's integer range can still match a name.
        args.append("".join(str(int(digit)) for digit in q))
    args.append(_substring_pattern(q))
    return name_match, args


def _where(f: PlayerFilter, career_id: int, kit_ranks: KitRanks = None) -> tuple[str, list[Any]]:
    """The filter's condition and its arguments, the career's first."""
    clauses = ["p.career_id = ?", "p.present = 1"]
    args: list[Any] = [career_id]
    if f.q:
        name_match, name_args = name_or_id_match(f.q)
        clauses.append(name_match)
        args += name_args
    if f.club_id is not None:
        clauses.append("p.club_id = ?")
        args.append(f.club_id)
    elif f.club:
        # The matching clubs found once, as with the Review filter; a player without a club
        # (or whose club is not stored) matches neither way.
        clauses.append(
            "(p.career_id, p.club_id) IN"
            " (SELECT career_id, club_id FROM clubs WHERE name LIKE ? ESCAPE '!')"
        )
        args.append(_substring_pattern(f.club))
    match f.league:
        case "mine":
            clauses.append("p.in_my_league = 1")
        case "continental":
            clauses.append("p.in_continental = 1")
        case "other":
            clauses.append("p.in_my_league = 0 AND p.in_continental = 0")
    for col, low, high in (("p.ca", f.ca_min, f.ca_max), ("p.pa", f.pa_min, f.pa_max)):
        if low is not None:
            clauses.append(f"{col} >= ?")
            args.append(low)
        if high is not None:
            clauses.append(f"{col} <= ?")
            args.append(high)
    if f.origin == "newgen":
        clauses.append("p.is_newgen = 1")
    elif f.origin == "existing":
        clauses.append("p.is_newgen = 0")
    match f.role:
        case "players":
            clauses.append("p.is_staff = 0 AND p.media_role IS NULL")
        case "youth":
            clauses.append(f"p.youth_team = 1 AND {NON_AGENT_ROLE_FILTER}")
        case "staff":
            clauses.append(STAFF_ROLE_FILTER)
        case "media":
            clauses.append(MEDIA_ROLE_FILTER)
        case "agents":
            clauses.append(AGENT_ROLE_FILTER)
        case "agent" | "intermediary":
            clauses.append("p.media_role = ?")
            args.append(f.role)
    match f.group:
        case "grouped":
            clauses.append("p.group_name IS NOT NULL")
        case "a" | "b" | "c":
            clauses.append("p.group_name = ?")
            args.append(f.group)
        case "none":
            clauses.append("p.group_name IS NULL")
        case "pinned":
            clauses.append("p.pin IS NOT NULL")
        case "tracked":  # auto-update: kept up to date when they move or age (Phase 17e)
            clauses.append("p.tracked = 1 AND cp.unique_id IS NULL")
    match f.picture:
        case "yes":
            clauses.append("(i.id IS NOT NULL OR cp.unique_id IS NOT NULL)")
        case "no":
            clauses.append("i.id IS NULL AND cp.unique_id IS NULL")
        case "queued":
            clauses.append("j.id IS NOT NULL")
        case "review":
            clauses.append(_IN_REVIEW)
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM custom_portraits cr"
                " WHERE cr.career_id = p.career_id AND cr.unique_id = p.unique_id)"
            )
        case "old_kit":
            clauses.append(_OLD_KIT)
            args.extend(_kit_args(kit_ranks))
    match f.photo:
        case "game":
            clauses.append("ph.game = 1")
        case "facepack":
            clauses.append("ph.facepack = 1")
        case "none":
            clauses.append("ph.unique_id IS NULL")
    if f.scope == "mens":
        clauses.append("p.in_scope = 1")
    if f.shown == "targets":
        clauses.append(_TARGET)
        args += [career_id] * 6
    return " AND ".join(clauses), args


_JOINS = {
    "c": " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id",
    "i": " LEFT JOIN images i ON i.career_id = p.career_id AND i.unique_id = p.unique_id"
    "   AND i.is_current = 1 AND i.storage_state!='purged'",
    "j": " LEFT JOIN jobs j ON j.career_id = p.career_id AND j.unique_id = p.unique_id"
    "   AND j.status IN ('queued', 'running')",
    "ph": " LEFT JOIN photos ph ON ph.unique_id = p.unique_id",
    "cp": " LEFT JOIN custom_portraits cp ON cp.career_id = p.career_id"
    " AND cp.unique_id = p.unique_id",
}
_FROM = " FROM players p" + "".join(_JOINS.values())
_COLUMNS = (
    "SELECT p.unique_id, p.name, p.age, p.ca, p.pa, p.is_newgen, p.academy, p.at_my_club,"
    " p.in_my_league, p.in_continental, p.in_scope, p.group_name, p.tracked, p.reasons, p.why,"
    " p.pin, p.club_id, p.is_goalkeeper, p.is_staff, p.staff_job, p.media_role,"
    " p.youth_team, p.local_media, p.agent_status, p.agent_client_count,"
    " p.agent_elite_client_count, p.agent_priority_client_count, p.agent_max_client_ca,"
    " p.agent_my_club_client_count, p.agent_my_league_client_count, c.name AS club,"
    " i.id AS image_id, cp.unique_id IS NOT NULL AS custom_override,"
    " ph.game AS photo_game, ph.facepack AS photo_facepack,"
    " i.published_path, i.group_name AS image_group, i.flagged_at AS flagged,"
    " j.status AS job_status,"
    f" j.kind AS job_kind, j.manual AS job_manual, j.reason AS job_reason, j.target_outfit AS job_outfit, {_LATEST_JOB} AS latest_job"
)


def _count_from(where: str) -> str:
    """`_FROM` with only the joins the filter uses. Each joins at most one row per player (a
    unique key: one club, one current image, one active job, one photo row), so the others
    cannot change the count; leaving them out makes counting 160,000 players several times
    faster."""
    used = (j for alias, j in _JOINS.items() if re.search(rf"\b{alias}\.", where))
    return " FROM players p" + "".join(used)


def _decode_player(r: sqlite3.Row) -> dict[str, Any]:
    """The row with its reasons read: `reasons` in English, `why` as records (None for a row
    not classified since `why` was added: the pages show `reasons` then)."""
    row = dict(r)
    row["job_display_kind"] = display_job_kind(
        row["job_kind"],
        row["job_manual"],
        reason=row["job_reason"],
        target_outfit=row["job_outfit"],
    )
    row["reasons"] = json.loads(row["reasons"] or "[]")
    row["why"] = whys_from_json(row.get("why"))
    return row


def player_count(
    conn: sqlite3.Connection,
    career_id: int,
    f: PlayerFilter,
    kit_ranks: KitRanks = None,
) -> int:
    """How many players match the filter."""
    if f.photo == "none":
        photos = photo_index.status(conn)
        if photos is None or not photos.coverage_known:
            return 0
    where, args = _where(f, career_id, kit_ranks)
    return conn.execute(f"SELECT COUNT(*){_count_from(where)} WHERE {where}", args).fetchone()[0]


def players_page(
    conn: sqlite3.Connection,
    career_id: int,
    f: PlayerFilter,
    per_page: int = PER_PAGE,
    *,
    hide_abilities: bool = False,
    kit_ranks: KitRanks = None,
) -> tuple[list[dict[str, Any]], int]:
    """One page and the total number of matches. The unique ID breaks sort ties in both
    the page of IDs and the final result. `hide_abilities` sorts by PLAIN_SORTS."""
    where, args = _where(f, career_id, kit_ranks)
    total = player_count(conn, career_id, f, kit_ranks)
    if f.photo == "none" and not total:
        # An incomplete photo scan cannot supply any confirmed blanks.
        return [], 0
    order = f"{(PLAIN_SORTS if hide_abilities else SORTS)[f.sort]}, p.unique_id"
    window = (
        f"SELECT p.unique_id{_count_from(f'{where} {order}')} WHERE {where}"
        f" ORDER BY {order} LIMIT ? OFFSET ?"
    )
    rows = conn.execute(
        f"{_COLUMNS}{_FROM} WHERE p.career_id = ? AND p.unique_id IN ({window}) ORDER BY {order}",
        (career_id, *args, per_page, (f.page - 1) * per_page),
    ).fetchall()
    return [_decode_player(r) for r in rows], total


def player_row(conn: sqlite3.Connection, career_id: int, uid: int) -> dict[str, Any] | None:
    """The stored player and current club, image, photo and job for the detail page."""
    r = conn.execute(
        "SELECT p.*, c.name AS club, c.gender AS club_gender, lp.name AS loan_parent_club, ms.gender AS gender_override,"
        " i.id AS image_id, cp.unique_id IS NOT NULL AS custom_override,"
        " ph.game AS photo_game, ph.facepack AS photo_facepack,"
        f" j.status AS job_status, j.kind AS job_kind, j.manual AS job_manual, j.reason AS job_reason, j.target_outfit AS job_outfit,"
        f" {_LATEST_JOB} AS latest_job{_FROM}"
        " LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id"
        " LEFT JOIN clubs lp ON lp.career_id = p.career_id AND lp.club_id = p.loan_parent_club_id"
        " WHERE p.career_id = ? AND p.unique_id = ?",
        (career_id, uid),
    ).fetchone()
    return _decode_player(r) if r is not None else None


def club_name(conn: sqlite3.Connection, career_id: int, club_id: int) -> str | None:
    row = conn.execute(
        "SELECT name FROM clubs WHERE career_id = ? AND club_id = ?", (career_id, club_id)
    ).fetchone()
    return row[0] if row else None


def portrait_search(conn: sqlite3.Connection, career_id: int, query: str) -> list[dict[str, Any]]:
    """Find people throughout the career, including an explicit UID absent from the roster."""
    query = query.strip()
    if not query:
        return []
    number = query.lower().removeprefix("r-")
    by_id = number.isascii() and number.isdecimal()
    if by_id:
        uid = int(number)
        if not 1 <= uid <= 0xFFFFFFFF:
            return []
        where, arg = "p.unique_id = ?", uid
    else:
        where, arg = "p.name LIKE ? ESCAPE '!'", _substring_pattern(query)
    rows = conn.execute(
        "SELECT p.unique_id AS uid, p.name, c.name AS club, cp.unique_id IS NOT NULL"
        " AS custom_override FROM players p"
        + _JOINS["c"]
        + _JOINS["cp"]
        + f" WHERE p.career_id = ? AND {where} ORDER BY p.name COLLATE NOCASE, p.unique_id LIMIT 25",
        (career_id, arg),
    ).fetchall()
    if by_id and not rows:
        locked = conn.execute(
            "SELECT 1 FROM custom_portraits WHERE career_id = ? AND unique_id = ?", (career_id, uid)
        ).fetchone()
        return [{"uid": uid, "name": None, "club": None, "custom_override": locked is not None}]
    return [dict(row) for row in rows]
