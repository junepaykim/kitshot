"""SQLite reads for the My Club workspace (`/club`, spec section 7).

Each roster member belongs to one section: the first team, youth teams, players loaned
out, staff (including local club contacts) or academy alumni (newgens from my academy now
elsewhere). The All tab combines the four active sections.
Every query covers the present, in-scope members of the career and
never narrows to picture targets, so photo-protected and unapplied (`pin = 'never'`)
members stay visible. The players_my_club partial index limits roster reads to candidates
for these sections.

There is no stored "loaned out" column: a loanee's parent club is the managed club while
they play elsewhere, as reclassification derives it.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kitshot.core.card import GUNZO
from kitshot.core.domain import display_job_kind
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import CUTOUT_MODEL, MASKED_BACKGROUNDS
from kitshot.persistence import image_checks
from kitshot.persistence.player_queries import (
    _IN_REVIEW,
    _JOINS,
    _LATEST_JOB,
    _OLD_KIT,
    KitRanks,
    _count_from,
    _decode_player,
    _kit_args,
    name_or_id_match,
)
from kitshot.persistence.player_queries import (
    MY_CLUB_ROSTER as _BASE,
)
from kitshot.persistence.retention import current_job_sql, prior_manager_uploads
from kitshot.persistence.role_filters import CLUB_MEDIA_ROLES_SQL

MANAGED_TABS = ("first_team", "youth", "loans", "staff")
"""The sections included in the All tab and summary chips."""
ENTITY_TABS = (*MANAGED_TABS, "alumni")
TABS = ("all", *ENTITY_TABS)
STATUS_FILTERS = (
    "all",
    "applied",
    "unapplied",
    "queued",
    "review",
    "no_picture",
    "old_kit",
    "photo_protected",
)
ORIGIN_FILTERS = ("all", "newgen", "existing", "has_photo")
SORTS = {
    "ca": "p.ca DESC, p.pa DESC",
    "pa": "p.pa DESC, p.ca DESC",
    "name": "p.name COLLATE NOCASE",
    "age": "p.age, p.name COLLATE NOCASE",
}
DEFAULT_SORT = "ca"
PLAIN_SORTS = {k: v for k, v in SORTS.items() if k not in ("ca", "pa")}
"""The sorts while CA and PA are hidden (display.hide_abilities)."""
PLAIN_DEFAULT_SORT = "name"

_PLAYER = "p.is_staff = 0 AND p.media_role IS NULL"

_APPLIED = (
    "(p.pin IS NOT 'never' AND (p.group_name IS NOT NULL OR i.published_path IS NOT NULL"
    " OR j.id IS NOT NULL OR cp.published IS 1))"
)
_UNAPPLIED = f"(NOT {_APPLIED})"
_QUEUED = "(j.id IS NOT NULL)"
_REVIEW = (
    f"({_IN_REVIEW} AND NOT EXISTS (SELECT 1 FROM custom_portraits cr"
    " WHERE cr.career_id = p.career_id AND cr.unique_id = p.unique_id))"
)
_NO_PICTURE = "(i.id IS NULL AND cp.unique_id IS NULL)"
_CLUB_OLD_KIT = f"(j.id IS NULL AND {_APPLIED} AND {_OLD_KIT})"
"""Club-wide kit redraws cover active AI portraits and exclude people with a queued or running job.
When this predicate is in the SELECT list, pass `_kit_args(kit_ranks)` before the other parameters.
"""
_HAS_PHOTO = "(COALESCE(ph.game, 0) = 1 OR COALESCE(ph.facepack, 0) = 1)"
_PROTECTION_CODES = ("game_photo", "facepack", "facepack_unknown")
# The unary + keeps the status filter from searching every ungrouped player in the
# career through players_by_group. Test NULL only after finding the club candidates.
_PHOTO_PROTECTED = (
    "(+p.group_name IS NULL AND EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(p.why)"
    " THEN p.why END) w WHERE json_extract(w.value, '$.code') IN ("
    + ", ".join(f"'{code}'" for code in _PROTECTION_CODES)
    + ")))"
)
"""Kept from automatic portraits by FM27's own or an external facepack's photo."""
_MANUAL_ONLY = (
    "EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(p.why) THEN p.why END) mw"
    " WHERE json_extract(mw.value, '$.code') = 'my_club_manual')"
)

_STATUS = {
    "applied": _APPLIED,
    "unapplied": _UNAPPLIED,
    "queued": _QUEUED,
    "review": _REVIEW,
    "no_picture": _NO_PICTURE,
    "old_kit": _CLUB_OLD_KIT,
    "photo_protected": _PHOTO_PROTECTED,
}
_ORIGIN = {
    "newgen": "p.is_newgen = 1",
    "existing": "p.is_newgen = 0",
    "has_photo": _HAS_PHOTO,
}


def _loaned(managed: int | None) -> str:
    """Loaned out by the managed club. The club's ID comes from the database as a number."""
    if managed is None:
        return "0"
    club = int(managed)
    return f"(p.loan_parent_club_id IS {club} AND p.club_id IS NOT {club})"


def _entity_conditions(managed: int | None) -> dict[str, str]:
    loaned = _loaned(managed)
    mine = f"p.at_my_club = 1 AND {_PLAYER}"
    return {
        "first_team": f"({mine} AND p.youth_team = 0 AND NOT {loaned})",
        "youth": f"({mine} AND p.youth_team = 1 AND NOT {loaned})",
        "loans": f"({mine} AND {loaned})",
        "staff": "((p.at_my_club = 1 AND p.is_staff = 1)"
        f" OR (p.media_role IN ({CLUB_MEDIA_ROLES_SQL}) AND p.local_media = 1))",
        "alumni": f"(p.academy = 1 AND p.is_newgen = 1 AND p.at_my_club = 0 AND {_PLAYER})",
    }


def _tab_case(managed: int | None) -> str:
    """The member's tab as an SQL expression; NULL for someone in none."""
    conditions = _entity_conditions(managed)
    whens = " ".join(f"WHEN {conditions[tab]} THEN '{tab}'" for tab in ENTITY_TABS)
    return f"CASE {whens} END"


def _any_tab(managed: int | None, tabs: tuple[str, ...] = ENTITY_TABS) -> str:
    conditions = _entity_conditions(managed)
    return "(" + " OR ".join(conditions[tab] for tab in tabs) + ")"


def _tab_conditions(managed: int | None) -> dict[str, str]:
    return {"all": _any_tab(managed, MANAGED_TABS), **_entity_conditions(managed)}


_FROM = " FROM players p" + _JOINS["c"] + _JOINS["i"] + _JOINS["j"] + _JOINS["ph"] + _JOINS["cp"]


def _columns(managed: int | None) -> str:
    return (
        "SELECT p.unique_id, p.name, p.age, p.ca, p.pa, p.is_newgen, p.academy, p.at_my_club,"
        " p.in_my_league, p.in_continental, p.in_scope, p.present, p.group_name, p.tracked,"
        " p.reasons, p.why, p.pin, p.club_id, p.loan_parent_club_id, p.is_goalkeeper,"
        " p.is_staff, p.staff_job, p.media_role, p.youth_team, p.local_media, c.name AS club,"
        " i.id AS image_id, i.published_path, i.group_name AS image_group,"
        " i.master_path AS image_master_path, cp.digest AS custom_digest,"
        " i.flagged_at AS flagged, ph.game AS photo_game, ph.facepack AS photo_facepack,"
        " j.status AS job_status, j.kind AS job_kind, j.manual AS job_manual, j.reason AS job_reason, j.target_outfit AS job_outfit,"
        f" {_LATEST_JOB} AS latest_job,"
        " cp.unique_id IS NOT NULL AS custom_portrait,"
        f" {_loaned(managed)} AS loaned_out,"
        f" {_APPLIED} AS applied, {_UNAPPLIED} AS unapplied, {_QUEUED} AS queued,"
        f" {_REVIEW} AS in_review, {_CLUB_OLD_KIT} AS old_kit, {_NO_PICTURE} AS no_picture,"
        f" {_HAS_PHOTO} AS has_photo, {_PHOTO_PROTECTED} AS photo_protected,"
        f" {_MANUAL_ONLY} AS manual_only,"
        f" CASE WHEN p.present = 1 AND p.in_scope = 1 THEN {_tab_case(managed)} END AS tab"
    )


_FLAGS = (
    "custom_portrait",
    "loaned_out",
    "applied",
    "unapplied",
    "queued",
    "in_review",
    "old_kit",
    "no_picture",
    "has_photo",
    "photo_protected",
    "manual_only",
)


def _decode(r: sqlite3.Row) -> dict[str, Any]:
    row = _decode_player(r)
    for name in _FLAGS:
        row[name] = bool(row[name])
    return row


@dataclass(frozen=True, slots=True)
class ClubFilter:
    """One tab's filters (spec section 7): status and origin chips, search and sort."""

    tab: str = "first_team"
    status: str = "all"
    origin: str = "all"
    q: str = ""
    sort: str = DEFAULT_SORT

    def __post_init__(self) -> None:
        for name, value, choices in (
            ("tab", self.tab, TABS),
            ("status", self.status, STATUS_FILTERS),
            ("origin", self.origin, ORIGIN_FILTERS),
            ("sort", self.sort, tuple(SORTS)),
        ):
            if value not in choices:
                raise ValueError(f"unknown {name} {value!r}; choose from {', '.join(choices)}")


@dataclass(frozen=True, slots=True)
class TabCount:
    applied: int
    total: int


@dataclass(frozen=True, slots=True)
class ClubSummary:
    """The summary chips, over the managed club's members (MANAGED_TABS)."""

    applied: int
    queued: int
    unapplied: int
    review: int
    old_kit: int
    total: int


def managed_club_id(conn: sqlite3.Connection, career_id: int) -> int | None:
    row = conn.execute("SELECT managed_club_id FROM careers WHERE id = ?", (career_id,)).fetchone()
    return row[0] if row is not None else None


def managed_club(conn: sqlite3.Connection, career_id: int) -> tuple[int, str | None] | None:
    """The managed club's ID and stored name (None when not stored); None without one."""
    club = managed_club_id(conn, career_id)
    if club is None:
        return None
    row = conn.execute(
        "SELECT name FROM clubs WHERE career_id = ? AND club_id = ?", (career_id, club)
    ).fetchone()
    return club, (row[0] if row is not None else None)


def revision_rows(
    conn: sqlite3.Connection, career_id: int, *, hide_abilities: bool, background: str = "studio"
) -> list[tuple]:
    """A narrow, indexed projection of all club tabs and their count dependencies.

    No rendering, kit lookup, decoding, or career-wide Review subquery runs on a tick.
    Membership and order inputs are included even for members outside the selected filter.
    Hidden abilities must never affect the revision, including through stored reason values.
    """
    managed = managed_club_id(conn, career_id)
    abilities = "NULL, NULL" if hide_abilities else "p.ca, p.pa"
    # A completed matte changes the selected rendition without replacing the master.
    # Join by its exact key so completions outside the club cannot invalidate this view.
    masked = background in MASKED_BACKGROUNDS
    mask_fields = (
        ", m.revision, m.mask_path, m.source_sha256, m.source_size, m.source_mtime_ns"
        if masked
        else ""
    )
    card_fields = (
        ", i.published_background, i.aspect, i.seed, i.apply_seq, i.version,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.card_style') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.prompt_mode') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.crop_box') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.picked_master') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.selected_appearance') END,"
        " CASE WHEN i.master_path LIKE '%-pick-%' THEN i.check_result END"
        if background == GUNZO
        else ""
    )
    mask_join = (
        " LEFT JOIN image_masks m ON m.image_id=i.id AND m.master_path=i.master_path"
        " AND m.model=? AND m.status='done'"
        if masked
        else ""
    )
    rows = conn.execute(
        f"SELECT p.unique_id, p.name, p.age, {abilities}, p.is_newgen, p.academy,"
        f" p.at_my_club, p.group_name, {_PHOTO_PROTECTED}, {_MANUAL_ONLY},"
        " p.pin, p.club_id, p.loan_parent_club_id,"
        " p.is_goalkeeper, p.is_staff, p.staff_job, p.media_role, p.youth_team, p.local_media,"
        " c.name, i.id, i.published_path, i.flagged_at IS NOT NULL, i.master_path,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.kit_source') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.kit_known') END,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render, '$.kit_signature') END,"
        " ph.game, ph.facepack, j.status, j.kind, j.manual, cp.digest, cp.published,"
        f" {_LATEST_JOB}{mask_fields}{card_fields} FROM players p INDEXED BY players_my_club"
        + _JOINS["c"]
        + _JOINS["i"]
        + _JOINS["j"]
        + _JOINS["ph"]
        + _JOINS["cp"]
        + mask_join
        + f" WHERE {_BASE} AND {_any_tab(managed)} ORDER BY p.unique_id",
        (CUTOUT_MODEL, career_id) if masked else (career_id,),
    )
    return list(map(tuple, rows))


def tab_counts(conn: sqlite3.Connection, career_id: int) -> dict[str, TabCount]:
    """Each tab's `(applied, total)`, every tab present (zeros included)."""
    managed = managed_club_id(conn, career_id)
    counts = {tab: TabCount(0, 0) for tab in TABS}
    select = f"SELECT {_tab_case(managed)} AS tab, SUM({_APPLIED}), COUNT(*)"
    where = f"{_BASE} AND {_any_tab(managed)}"
    rows = conn.execute(
        f"{select}{_count_from(f'{select} {where}')} WHERE {where} GROUP BY tab",
        (career_id,),
    ).fetchall()
    for tab, applied, total in rows:
        if tab in counts:
            counts[tab] = TabCount(int(applied or 0), int(total))
    counts["all"] = TabCount(
        sum(counts[tab].applied for tab in MANAGED_TABS),
        sum(counts[tab].total for tab in MANAGED_TABS),
    )
    return counts


def club_summary(
    conn: sqlite3.Connection, career_id: int, kit_ranks: KitRanks = None
) -> ClubSummary:
    """Applied, queued (or running), unapplied, in Review and old-kit members of my club."""
    managed = managed_club_id(conn, career_id)
    totals = (
        f"SELECT COALESCE(SUM({_APPLIED}), 0), COALESCE(SUM({_QUEUED}), 0),"
        f" COALESCE(SUM({_UNAPPLIED}), 0), COALESCE(SUM({_REVIEW}), 0),"
        f" COALESCE(SUM({_CLUB_OLD_KIT}), 0), COUNT(*)"
    )
    where = f"{_BASE} AND {_any_tab(managed, MANAGED_TABS)}"
    source = _count_from(f"{totals} {where}")
    row = conn.execute(
        f"{totals}{source} WHERE {where}", (*_kit_args(kit_ranks), career_id)
    ).fetchone()
    return ClubSummary(*(int(v) for v in row))


def _roster_where(f: ClubFilter, managed: int | None, kit_ranks: KitRanks) -> tuple[str, list[Any]]:
    clauses = [_BASE, _tab_conditions(managed)[f.tab]]
    args: list[Any] = []
    if f.q:
        match, match_args = name_or_id_match(f.q)
        clauses.append(match)
        args += match_args
    if f.status != "all":
        clauses.append(_STATUS[f.status])
        if f.status == "old_kit":
            args.extend(_kit_args(kit_ranks))
    if f.origin != "all":
        clauses.append(_ORIGIN[f.origin])
    return " AND ".join(clauses), args


def club_roster(
    conn: sqlite3.Connection, career_id: int, f: ClubFilter, kit_ranks: KitRanks = None
) -> list[dict[str, Any]]:
    """The tab's members matching the filter, sorted (the unique ID breaks ties)."""
    managed = managed_club_id(conn, career_id)
    where, args = _roster_where(f, managed, kit_ranks)
    rows = conn.execute(
        f"{_columns(managed)}{_FROM} WHERE {where} ORDER BY {SORTS[f.sort]}, p.unique_id",
        (*_kit_args(kit_ranks), career_id, *args),
    ).fetchall()
    return [_decode(r) for r in rows]


def roster_membership(
    conn: sqlite3.Connection,
    career_id: int,
    f: ClubFilter,
    uid: int,
    kit_ranks: KitRanks = None,
) -> tuple[int, bool]:
    """Return the filtered roster size and whether a changed row still belongs in it."""
    where, args = _roster_where(f, managed_club_id(conn, career_id), kit_ranks)
    row = conn.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE p.unique_id = ?){_count_from(where)} WHERE {where}",
        (uid, career_id, *args),
    ).fetchone()
    return row[0], bool(row[1])


def club_member(
    conn: sqlite3.Connection, career_id: int, uid: int, kit_ranks: KitRanks = None
) -> dict[str, Any] | None:
    """One person's row as the roster shows it (after a toggle); `tab` is None for someone
    who is not a present, in-scope member of any tab. None for an unknown person."""
    managed = managed_club_id(conn, career_id)
    r = conn.execute(
        f"{_columns(managed)}{_FROM} WHERE p.career_id = ? AND p.unique_id = ?",
        (*_kit_args(kit_ranks), career_id, uid),
    ).fetchone()
    return _decode(r) if r is not None else None


def tab_uids(conn: sqlite3.Connection, career_id: int, tab: str) -> list[int]:
    """Every member of a tab, best first (CA)."""
    if tab not in TABS:
        raise ValueError(f"unknown tab {tab!r}")
    managed = managed_club_id(conn, career_id)
    rows = conn.execute(
        f"SELECT p.unique_id FROM players p WHERE {_BASE} AND {_tab_conditions(managed)[tab]}"
        f" ORDER BY {SORTS[DEFAULT_SORT]}, p.unique_id",
        (career_id,),
    ).fetchall()
    return [r[0] for r in rows]


def old_kit_uids(conn: sqlite3.Connection, career_id: int, kit_ranks: KitRanks = None) -> list[int]:
    """My club's members whose current picture has older kit info and can be redrawn: the
    Old kit callout's Redraw (`redraw-old-kit`)."""
    managed = managed_club_id(conn, career_id)
    rows = conn.execute(
        f"SELECT p.unique_id FROM players p{_JOINS['i']}{_JOINS['cp']}{_JOINS['j']}"
        f" WHERE {_BASE} AND {_any_tab(managed, MANAGED_TABS)} AND {_CLUB_OLD_KIT}"
        f" ORDER BY {SORTS[DEFAULT_SORT]}, p.unique_id",
        (career_id, *_kit_args(kit_ranks)),
    ).fetchall()
    return [r[0] for r in rows]


def studio_settings(conn: sqlite3.Connection, career_id: int, uid: int) -> StudioSettings:
    row = conn.execute(
        "SELECT gender, outfit_prompt, appearance_prompt FROM manager_studio"
        " WHERE career_id=? AND unique_id=?",
        (career_id, uid),
    ).fetchone()
    return StudioSettings(**dict(row)) if row else StudioSettings()


def store_studio(
    conn: sqlite3.Connection, career_id: int, uid: int, studio: StudioSettings
) -> None:
    conn.execute(
        "INSERT INTO manager_studio (career_id,unique_id,gender,outfit_prompt,appearance_prompt,updated_at)"
        " VALUES (?,?,?,?,?,?)"
        " ON CONFLICT(career_id,unique_id) DO UPDATE SET gender=excluded.gender,"
        " outfit_prompt=excluded.outfit_prompt, appearance_prompt=excluded.appearance_prompt,"
        " updated_at=excluded.updated_at",
        (
            career_id,
            uid,
            studio.gender,
            studio.outfit_prompt,
            studio.appearance_prompt,
            datetime.now(UTC).isoformat(),
        ),
    )


def fetch_manager_import(
    conn: sqlite3.Connection, career_id: int, uid: int, digest: str
) -> bytes | None:
    """Read a prior upload belonging to the present manager's lifetime."""
    row = conn.execute(
        "SELECT h.png FROM manager_import_history h JOIN players p USING(career_id,unique_id)"
        " LEFT JOIN portrait_retention_owners o ON o.career_id=h.career_id"
        " AND o.unique_id=h.unique_id AND o.current_identity=1"
        " WHERE h.career_id=? AND h.unique_id=? AND h.digest=?"
        " AND p.present=1 AND p.is_staff=1 AND p.staff_job=?"
        " AND (json_extract(o.identity_evidence,'$.import_after_seq') IS NULL OR"
        " h.apply_seq > json_extract(o.identity_evidence,'$.import_after_seq'))"
        " AND NOT EXISTS (SELECT 1 FROM custom_portraits cp WHERE cp.career_id=h.career_id"
        " AND cp.unique_id=h.unique_id AND cp.digest=h.digest)",
        (career_id, uid, digest, HUMAN_MANAGER_JOB),
    ).fetchone()
    return row[0] if row else None


def applied_history(
    conn: sqlite3.Connection, career_id: int, uid: int, data_dir: Path, *, limit: int = 10
) -> list[dict]:
    rows = conn.execute(
        "SELECT i.* FROM images i WHERE i.career_id=? AND i.unique_id=?"
        " AND i.storage_state='full' AND (i.retention_owner IS NULL OR i.retention_owner IN"
        " (SELECT id FROM portrait_retention_owners WHERE career_id=i.career_id"
        " AND unique_id=i.unique_id AND current_identity=1))"
        " AND (i.is_current=0 OR EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id))"
        f" AND i.applied_at IS NOT NULL AND {image_checks.PASSED_SQL}"
        " ORDER BY i.apply_seq DESC, i.applied_at DESC, i.id DESC",
        (career_id, uid),
    )
    history = []
    for row in rows:
        check = image_checks.json_record(row["check_result"])
        render = image_checks.json_record(row["render"])
        passed = image_checks.selected_master_passed(row, check, render, data_dir, restoring=True)
        if image_checks.history_restorable(
            data_dir, current=False, qc_passed=passed, master_path=row["master_path"]
        ):
            history.append(
                {key: row[key] for key in ("id", "version", "seed", "applied_at", "apply_seq")}
            )
            if len(history) == limit:
                break
    uploads = prior_manager_uploads(conn, career_id, uid, limit)
    history.extend(dict(upload) for upload in uploads)
    # Live positive sequences precede legacy selections even if the wall clock regresses.
    # A legacy/null sequence remains displayable while migration is still in progress.
    history.sort(
        key=lambda item: (
            item["apply_seq"] is not None,
            item["apply_seq"] or 0,
            item["applied_at"],
        ),
        reverse=True,
    )
    return history[:limit]


def human_managers(
    conn: sqlite3.Connection,
    career_id: int,
    data_dir: Path,
    *,
    uid: int | None = None,
) -> list[dict]:
    """All present human managers, with the current selection and checked alternatives."""
    rows = conn.execute(
        "SELECT p.career_id, p.unique_id, p.name, p.club_id, c.name AS club, p.age,"
        " ms.gender AS gender_override, COALESCE(ms.outfit_prompt, '') AS outfit_prompt,"
        " ms.appearance_prompt, p.fm_skin_tone, p.fm_hair_colour, p.nation, p.female,"
        " p.is_staff, p.media_role, c.gender AS club_gender, j.drafts,"
        " p.in_scope, p.pin, p.group_name, pl.image_id AS locked_image_id,"
        " cp.unique_id IS NOT NULL AS custom_portrait, cp.published IS 1 AS custom_published,"
        " cp.digest AS custom_digest, j.status AS job_status, j.kind AS job_kind,"
        " j.manual AS job_manual, j.reason AS job_reason, j.target_outfit AS job_outfit, (SELECT last.status FROM jobs last"
        " WHERE last.career_id=p.career_id AND last.unique_id=p.unique_id"
        f" AND {current_job_sql('last')} ORDER BY last.id DESC LIMIT 1) IS 'failed' AS latest_failed"
        " FROM players p INDEXED BY players_present_staff"
        + _JOINS["c"]
        + _JOINS["cp"]
        + _JOINS["j"]
        + " LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id"
        " LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id"
        " WHERE p.career_id=? AND p.present=1 AND p.is_staff=1 AND p.staff_job=?"
        + (" AND p.unique_id=?" if uid is not None else "")
        + " ORDER BY p.name COLLATE NOCASE, p.unique_id",
        (career_id, HUMAN_MANAGER_JOB, uid) if uid is not None else (career_id, HUMAN_MANAGER_JOB),
    )
    managers = {
        r["unique_id"]: dict(
            r,
            job_display_kind=display_job_kind(
                r["job_kind"],
                r["job_manual"],
                reason=r["job_reason"],
                target_outfit=r["job_outfit"],
            ),
            current=None,
            drafts_tab=[],
        )
        for r in rows
    }
    if managers:
        images = conn.execute(
            "SELECT * FROM images WHERE career_id=? AND unique_id IN (SELECT value FROM json_each(?))"
            " AND storage_state='full' AND (retention_owner IS NULL OR retention_owner IN"
            " (SELECT id FROM portrait_retention_owners WHERE career_id=images.career_id"
            " AND unique_id=images.unique_id AND current_identity=1))"
            " AND (is_current=1 OR held IN ('locked', 'studio')) ORDER BY unique_id, version DESC",
            (career_id, json.dumps(list(managers))),
        )
        for row in images:
            render = image_checks.json_record(row["render"])
            check = image_checks.json_record(row["check_result"])
            passed = image_checks.selected_master_passed(
                row, check, render, data_dir, restoring=True
            )
            manager = managers[row["unique_id"]]
            if row["held"] == "studio" and passed and check:
                candidates = [
                    c
                    for c in check.get("candidates", [])
                    if image_checks.passed(c)
                    and image_checks.source_path(row["master_path"], row["version"], c)
                ]
                if candidates:
                    manager["drafts_tab"].append(
                        {
                            "id": row["id"],
                            "version": row["version"],
                            "held": "studio",
                            "candidates": candidates,
                            "chosen": check.get("chosen"),
                            "current": bool(row["is_current"]),
                        }
                    )
            if row["is_current"]:
                manager["current"] = {
                    key: row[key]
                    for key in (
                        "id",
                        "version",
                        "seed",
                        "gender",
                        "published_path",
                        "master_path",
                        "created_at",
                        "restored_at",
                    )
                } | {
                    "qc_passed": passed,
                    "appearance_prompt": (render or {}).get("appearance_prompt"),
                }
            elif (
                row["held"] == "locked"
                and row["applied_at"] is None
                and image_checks.history_restorable(
                    data_dir, current=False, qc_passed=passed, master_path=row["master_path"]
                )
            ):
                manager["drafts_tab"].append(
                    {key: row[key] for key in ("id", "version", "seed", "held")}
                )
        for manager in managers.values():
            applied = applied_history(conn, career_id, manager["unique_id"], data_dir)
            manager["applied"] = applied
            manager["revert_target"] = applied[0] if applied else None
    return list(managers.values())
