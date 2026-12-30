"""Read models and filter presentation for the web pages."""

from __future__ import annotations

import json
import sqlite3
import threading
import tomllib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kitshot.core import man_traits
from kitshot.core.domain import display_job_kind
from kitshot.core.estimate import Drawn
from kitshot.core.job_records import Career
from kitshot.core.kit_values import COLOURS, PATTERNS, ClubKits, Kit, KitError, KitSource
from kitshot.core.man_traits import ManSheet
from kitshot.core.prompt import (
    effective_eye_shape,
    eye_feature_words,
    hair_colour_words,
    hair_structure_words,
)
from kitshot.core.records import CLUB_CHANGE_NUMBERS
from kitshot.core.settings_values import MyClubSettings, Settings
from kitshot.core.swatch import skin_presentation, skin_shade, swatch_by_id
from kitshot.core.traits import (
    EXPRESSION_V2,
    TRAIT_TABLES,
    CharacterSheet,
    effective_palette_mode,
    lean_matches_expression,
    personality_from_json,
    personality_leans,
)
from kitshot.datasource import custom_kits, kits
from kitshot.persistence import club_queries, image_checks, photo_index, player_queries, review_seen
from kitshot.persistence.jobs import QUEUE_ORDER
from kitshot.persistence.retention import REVIEWABLE_FAILURE_SQL, current_job_sql
from kitshot.persistence.role_filters import (
    AGENT_ROLE_FILTER,
    MEDIA_ROLE_FILTER,
    NON_AGENT_ROLE_FILTER,
    STAFF_ROLE_FILTER,
)
from kitshot.pipeline import manager_portrait
from kitshot.web.filters import GALLERY_SORTS, GalleryFilter


def manager_cards(
    conn: sqlite3.Connection,
    career: Career,
    settings: Settings,
    *,
    uid: int | None = None,
) -> list[dict[str, Any]]:
    cards = []
    for person in club_queries.human_managers(conn, career.id, settings.paths.data_dir, uid=uid):
        publication = manager_portrait.publication_state(
            conn, settings, career, person["unique_id"]
        )
        if person["job_status"]:
            state = person["job_status"]
        elif person["pin"] == "never":
            state = "never"
        elif publication.selection is None:
            state = "history" if person["applied"] or person["drafts_tab"] else "empty"
        elif publication.state in {"stale", "file_missing", "mapping_missing"}:
            state = "repair"
        else:
            state = publication.state
        cards.append(
            dict(
                person,
                draft_count=sum(
                    len(im["candidates"]) if im["held"] == "studio" else 1
                    for im in person["drafts_tab"]
                ),
                publication=publication,
                state=state,
                custom_override=person["custom_portrait"],
            )
        )
    return cards


def portrait_gender(person: Mapping[str, Any], settings: Settings) -> str:
    return settings.style.portrait_gender(
        staff_or_media=bool(person["is_staff"] or person["media_role"]),
        female=person["female"],
        club_gender=person["club_gender"],
        override=person.get("gender_override"),
    )


_HAIR_AXES = ("base_cut", "texture", "fringe", "hair_detail")
_EYE_AXES = (
    "eye_primary",
    "eye_secondary",
    "eye_shape",
    "sanpaku",
    "iris_effect",
    "pupil_shape",
    "eye_intensity",
)
_MAN_TAG_TABLES = {
    "hair_colour": man_traits.HAIR_COLOUR,
    "hair_style": man_traits.HAIR_STYLE,
    "skin": man_traits.SKIN,
    "eye_colour": man_traits.EYE_COLOUR,
    "expression": man_traits.EXPRESSION,
    "facial_hair": man_traits.FACIAL_HAIR,
}


def _sheet_fields(subject: CharacterSheet | ManSheet) -> dict[str, Any]:
    """Visible identity only. V2's legacy projections and allocation inputs are private."""
    appearance = subject.appearance
    if appearance:
        fields = {k: getattr(appearance, k) for k in (*_HAIR_AXES, *_EYE_AXES, "expression")}
        if appearance.hair_family:
            swatch = swatch_by_id(appearance.swatch_id, revision=appearance.palette_revision)
            fields.update(hair_colour=swatch.shade, hair_family=appearance.hair_family)
    else:
        fields = {k: getattr(subject, k) for k in ("hair_style", "eye_colour", "expression")}
        fields["hair_colour"] = subject.hair_shade or subject.hair_colour

    if isinstance(subject, ManSheet):
        fields.update(
            look=subject.look,
            facial_hair=subject.facial_hair,
            greying_from=subject.greying_from,
            glasses=subject.glasses,
        )
    else:
        fields.update(height=subject.height, build=subject.build, mark=subject.mark)
        if appearance:
            fields["glasses"] = subject.accessory == "glasses"
        else:
            fields.update(
                accessory=subject.accessory, fringe=subject.fringe, eye_shape=subject.eye_shape
            )
    tone = subject.skin_step
    fields["skin"] = (
        skin_shade(tone, mode=effective_palette_mode(subject)) if tone is not None else subject.skin
    )
    return fields


def _sheet_tags(subject: CharacterSheet | ManSheet, fields: dict[str, Any]) -> dict[str, str]:
    """Illustration vocabulary for this sheet. The image records its exact model input."""
    if isinstance(subject, ManSheet):
        tags = {
            k: option.anime
            for k, table in _MAN_TAG_TABLES.items()
            if (option := table.get(fields.get(k)))
        }
    else:
        tags = {
            k: option.words
            for k, table in TRAIT_TABLES.items()
            if (option := table.get(fields.get(k)))
        }
    if appearance := subject.appearance:
        tags["hair_colour"] = hair_colour_words(appearance, tags=True, photo=False)
        tags.update(
            zip(_HAIR_AXES, hair_structure_words(appearance, tags=True, photo=False), strict=True)
        )
        tags.update(
            eye_feature_words(appearance, shape=fields["eye_shape"], tags=True, photo=False)
        )
        tags["expression"] = EXPRESSION_V2[appearance.expression].tag
    if subject.skin_step is not None:
        tags["skin"] = ", ".join(
            skin_presentation(subject.skin_step, mode=effective_palette_mode(subject)).tags
        )
    return tags


def _sheet_detail(row: sqlite3.Row, gender: str, my_club: MyClubSettings | None) -> dict[str, Any]:
    man = gender == "man"
    subject = (
        ManSheet.from_json(row["man_sheet"], row["base_seed"])
        if man
        else CharacterSheet.from_json(row["sheet"], row["base_seed"])
    )
    fields = _sheet_fields(subject)
    rounded = False
    if "eye_shape" in fields:
        stored = fields["eye_shape"]
        fields["eye_shape"] = effective_eye_shape(stored, subject.base_seed, my_club)
        rounded = fields["eye_shape"] != stored
        if rounded:
            fields["sanpaku"] = False
    return {
        "version": row["version"],
        "created_at": row["created_at"],
        "base_seed": subject.base_seed,
        "appearance_schema": subject.appearance_schema,
        "man": man,
        "eyes_round": rounded,
        "fields": fields,
        "tags": _sheet_tags(subject, fields),
    }


def player_detail(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    data_dir: Path | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Everything the player page shows. With `data_dir`, each earlier picture says whether
    it can be restored (it passed its check and its file is still there)."""
    player = player_queries.player_row(conn, career_id, uid)
    if player is None:
        return None
    player["home_grown_club_ids"] = json.loads(player["home_grown_club_ids"] or "[]")
    personality = personality_from_json(player.pop("personality", None))
    player["personality"] = None if personality is None else asdict(personality)
    images = [
        _image(row, data_dir)
        for row in conn.execute(
            "SELECT i.*, c.name AS club, date(q.scheduled_at,'unixepoch','localtime') AS cleanup_date,"
            " q.last_error AS cleanup_error,q.action AS cleanup_action FROM images i"
            " LEFT JOIN clubs c ON c.career_id = i.career_id AND c.club_id = i.club_id"
            " LEFT JOIN portrait_cleanup q ON q.image_id=i.id AND q.phase IN ('waiting','preparing')"
            " AND CASE WHEN json_valid(q.manifest) THEN json_type(q.manifest,'$.replacement') END IS NULL"
            " WHERE i.career_id = ? AND i.unique_id = ? AND i.storage_state IN ('full','archived')"
            " AND NOT EXISTS (SELECT 1 FROM portrait_retention_owners o"
            " WHERE o.id=i.retention_owner AND o.current_identity=0) ORDER BY i.version DESC",
            (career_id, uid),
        )
    ]
    # The sheet the current picture was drawn from (its version, and the men's sheet for a man);
    # without a picture, the one the next picture uses.
    current = next((i for i in images if i["is_current"]), None)
    shown = current["traits_version"] if current is not None else None
    sheet_row = conn.execute(
        "SELECT version, base_seed, sheet, man_sheet, created_at FROM traits"
        " WHERE career_id = ? AND unique_id = ? AND version = COALESCE(?,"
        " (SELECT active_traits_version FROM players WHERE career_id = ? AND unique_id = ?),"
        " (SELECT MAX(version) FROM traits WHERE career_id = ? AND unique_id = ?))"
        " AND version > COALESCE((SELECT json_extract(o.identity_evidence,'$.traits_after_version')"
        " FROM portrait_retention_owners o WHERE o.career_id=traits.career_id"
        " AND o.unique_id=traits.unique_id AND o.current_identity=1),-1)",
        (career_id, uid, shown, career_id, uid, career_id, uid),
    ).fetchone()
    gender = portrait_gender(player, settings) if settings else "woman"
    if current:
        gender = current["gender"]
    my_club = settings.my_club if settings and player["at_my_club"] else None
    sheet = None
    schema = 2  # A first allocation uses v2.
    if sheet_row is not None:
        if gender == "man" and sheet_row["man_sheet"] is None:
            # The parent pins the version's rules even before its male companion exists.
            schema = json.loads(sheet_row["sheet"]).get("appearance_schema", 1)
        else:
            sheet = _sheet_detail(sheet_row, gender, my_club)
            schema = sheet["appearance_schema"]
    jobs = [
        dict(j, display_kind=display_job_kind(j["kind"], j["manual"]))
        for j in conn.execute(
            "SELECT id, kind, group_name, manual, status, reason, attempts, error, created_at,"
            " drafts, updated_at FROM jobs j WHERE career_id = ? AND unique_id = ?"
            f" AND {current_job_sql('j')} ORDER BY id DESC LIMIT 20",
            (career_id, uid),
        )
    ]
    player["drafts"] = next(
        (j["drafts"] for j in jobs if j["status"] in ("queued", "running")), None
    )
    # Each expression the personality favours, with the attribute ends that favour it, in
    # LEANS order: [{"expression": "confident", "reasons": [{"attribute", "high"}, ...]}].
    rules = personality_leans(personality, appearance_schema=schema)
    leans = {}
    matched = []
    for rule in rules:
        leans.setdefault(rule.expression, []).append(rule)
        if sheet and lean_matches_expression(rule, sheet["fields"]["expression"]):
            matched.append(rule)
    return {
        "player": player,
        "images": images,
        "current": current,
        "sheet": sheet,
        "sheet_unavailable": sheet_row is not None and sheet is None,
        "leans": [{"expression": e, "reasons": reasons} for e, reasons in leans.items()],
        "expression_reasons": matched,
        "portrait_gender": gender,
        "jobs": jobs,
    }


SHOT_FIELDS = {
    "crop": ("face", "bust", "upper", "waist"),
    "gaze": ("viewer", "side", "away"),
    "orientation": ("front", "three_quarter", "slight_left", "slight_right", "look_back"),
    "elevation": ("eye", "above", "below"),
}


def _image(row: sqlite3.Row, data_dir: Path | None = None) -> dict[str, Any]:
    image = dict(row)
    check = image_checks.json_record(image.pop("check_result"))
    render = image_checks.json_record(image["render"])
    image["qc_passed"] = image["storage_state"] == "full" and image_checks.selected_master_passed(
        row, check, render, data_dir, restoring=not row["is_current"]
    )
    image["restorable"] = image_checks.history_restorable(
        data_dir,
        current=image["is_current"],
        qc_passed=image["qc_passed"],
        master_path=image["master_path"],
    )
    image["check"] = check or {}
    image["render"] = render or {}
    shot = image["render"].get("shot")
    # Resolved shots record the gesture and orientation as keys, e.g. "raised_fist, front".
    if isinstance(shot, dict) and isinstance(pose := image["render"].get("pose"), str):
        image["render"]["pose"] = pose.replace("_", " ")
    image["shot_details"] = {
        axis: f"shot.{axis}.{shot[axis]}" if shot[axis] in choices else "common.unknown"
        for axis, choices in SHOT_FIELDS.items()
        if isinstance(shot, dict) and shot.get(axis) is not None
    }
    image["display_kind"] = (
        "season_outfit" if image["render"].get("season_outfit") else image["reason"]
    )
    image["rejected"] = bool(
        image["master_path"] and image["master_path"].endswith("-rejected.png")
    )
    return image


@dataclass
class _RosterCounts:
    revision: tuple[int, int]
    values: dict[str, int] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class DashboardRosterCache:
    """One app's recent career aggregates. Call only in the dashboard read transaction."""

    def __init__(self, limit: int = 4) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._entries: OrderedDict[int, _RosterCounts] = OrderedDict()

    def counts(self, conn: sqlite3.Connection, career_id: int) -> dict[str, int]:
        revision = photo_index.dashboard_revision(conn, career_id)
        with self._lock:
            entry = self._entries.get(career_id)
            if entry is None or entry.revision < revision:
                entry = self._entries[career_id] = _RosterCounts(revision)
            if entry.revision > revision:
                # This request's read transaction predates an already cached
                # generation. Its older result is private to this request.
                entry = _RosterCounts(revision)
            else:
                self._entries.move_to_end(career_id)
                if len(self._entries) > self._limit:
                    self._entries.popitem(last=False)
        # Coordinate fills only for this career and generation. Replaced or
        # evicted entries are detached, so a delayed fill cannot reinstall one.
        with entry.lock:
            if entry.values is None:
                entry.values = photo_index.player_counts(conn, career_id, include_groups=True)
            return entry.values.copy()


def counts(
    conn: sqlite3.Connection, career_id: int, *, roster_cache: DashboardRosterCache | None = None
) -> dict[str, int]:
    out = (
        photo_index.player_counts(conn, career_id, include_groups=True)
        if roster_cache is None
        else roster_cache.counts(conn, career_id)
    )
    pics = conn.execute(
        "SELECT COUNT(*) AS current, COALESCE(SUM(published), 0) AS published FROM ("
        " SELECT published_path IS NOT NULL AS published FROM images i"
        " WHERE i.career_id = ? AND i.is_current = 1 AND i.storage_state!='purged' AND NOT EXISTS ("
        " SELECT 1 FROM custom_portraits cp WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
        " UNION ALL SELECT published FROM custom_portraits WHERE career_id = ?)",
        (career_id, career_id),
    ).fetchone()
    out.update(pictures=pics["current"], published=pics["published"])
    out["review"] = review_count(conn, career_id)
    return out


def queue(conn: sqlite3.Connection, career_id: int, limit: int = 15) -> list[dict[str, Any]]:
    return [
        dict(r, display_kind=display_job_kind(r["kind"], r["manual"]))
        for r in conn.execute(
            "SELECT j.id, j.unique_id, j.kind, j.group_name, j.manual, j.tier, j.status, j.reason,"
            " j.skipped,"
            " p.name, p.at_my_club, p.is_staff, p.media_role, p.female, c.gender AS club_gender,"
            " ms.gender AS gender_override, c.name AS club, i.master_path, i.model, i.gender, j.drafts FROM jobs j"
            " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
            " LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id"
            " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
            " LEFT JOIN images i ON i.career_id = j.career_id AND i.unique_id = j.unique_id"
            "  AND i.is_current = 1 AND i.storage_state!='purged'"
            " WHERE j.career_id = ? AND j.status IN ('queued', 'running')"
            f" ORDER BY j.status = 'queued', {QUEUE_ORDER} LIMIT ?",
            (career_id, limit),
        )
    ]


TIMING_PICTURES = 400
"""The latest pictures the estimate reads (core.estimate keeps 30 per group and model)."""


def drawn_times(conn: sqlite3.Connection, limit: int = TIMING_PICTURES) -> list[Drawn]:
    """The latest pictures of every career with their drawing times and models: how fast this
    PC draws does not depend on the career."""
    out = []
    for group, at, render, model in conn.execute(
        "SELECT group_name, created_at, render, model FROM images WHERE storage_state!='purged' ORDER BY id DESC LIMIT ?",
        (limit,),
    ):
        try:
            seconds = json.loads(render).get("seconds") if render else None
        except (ValueError, AttributeError):
            seconds = None
        out.append(Drawn(group, at, float(seconds) if seconds is not None else None, model or ""))
    return out


def queued_count(conn: sqlite3.Connection, career_id: int) -> int:
    """Pictures waiting in the career's queue (the one being drawn is not counted)."""
    return conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE career_id = ? AND status = 'queued'", (career_id,)
    ).fetchone()[0]


def queued_by_group(conn: sqlite3.Connection, career_id: int) -> dict[str, tuple[int, int]]:
    """Group -> (queued jobs, of them requested by hand)."""
    return {
        group: (n, manual or 0)
        for group, n, manual in conn.execute(
            "SELECT group_name, COUNT(*), SUM(manual) FROM jobs"
            " WHERE career_id = ? AND status = 'queued' GROUP BY group_name",
            (career_id,),
        )
    }


def recent_pictures(
    conn: sqlite3.Connection, career_id: int, limit: int = 8
) -> list[dict[str, Any]]:
    """The latest pictures that passed their checks, newest first."""
    return [
        dict(r)
        for r in conn.execute(
            "SELECT i.id, i.unique_id, i.version, i.group_name, i.reason, i.created_at,"
            " i.is_current, i.master_path, p.name"
            " FROM images i JOIN players p"
            " ON p.career_id = i.career_id AND p.unique_id = i.unique_id"
            " WHERE i.career_id = ? AND i.master_path IS NOT NULL AND i.storage_state!='purged'"
            " AND NOT EXISTS (SELECT 1 FROM portrait_retention_owners o"
            " WHERE o.id=i.retention_owner AND o.current_identity=0)"
            " AND i.master_path NOT LIKE '%-rejected.png'"
            " AND NOT EXISTS (SELECT 1 FROM custom_portraits cp"
            " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
            " ORDER BY i.id DESC LIMIT ?",
            (career_id, limit),
        )
    ]


GALLERY_PER_PAGE = 60


def gallery_page(
    conn: sqlite3.Connection, career_id: int, f: GalleryFilter, per_page: int | None = None
) -> tuple[list[dict[str, Any]], int]:
    """One page of current pictures matching the filter, and how many match in all. A
    current picture is the one FM27 shows, so it passed its checks."""
    per_page = per_page or GALLERY_PER_PAGE
    # A locked player's retained AI version belongs in their history. Only the effective
    # portrait appears on the wall. Project metadata here, never the PNG blobs.
    portraits = (
        "WITH portraits AS (SELECT i.id, i.unique_id, i.version, i.group_name, i.created_at,"
        " i.master_path, NULL AS digest FROM images i WHERE i.career_id = ? AND i.is_current = 1 AND i.storage_state!='purged'"
        " AND i.master_path IS NOT NULL AND NOT EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
        " UNION ALL SELECT NULL, unique_id, NULL, NULL, updated_at, NULL, digest"
        " FROM custom_portraits WHERE career_id = ?)"
    )
    clauses = []
    args: list[Any] = [career_id, career_id, career_id]
    if f.q:
        name_match, name_args = player_queries.name_or_id_match(f.q, uid_source="i")
        clauses.append(name_match)
        args += name_args
    match f.where:
        case "mine":
            clauses.append("p.at_my_club = 1")
        case "league":
            clauses.append("p.in_my_league = 1")
        case "other":
            clauses.append("p.at_my_club = 0 AND p.in_my_league = 0")
    if f.group != "any":
        clauses.append("COALESCE(i.group_name, p.group_name) = ?")
        args.append(f.group)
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
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    joins = " FROM portraits i LEFT JOIN players p ON p.career_id = ? AND p.unique_id = i.unique_id"
    total = conn.execute(f"{portraits} SELECT COUNT(*){joins}{where}", args).fetchone()[0]
    rows = conn.execute(
        f"{portraits} SELECT i.id, i.unique_id, i.version, COALESCE(i.group_name,p.group_name)"
        " AS group_name, i.created_at, i.master_path, i.digest, p.name,"
        " p.at_my_club, p.is_staff, p.staff_job, p.media_role, p.local_media,"
        " p.agent_status, p.agent_elite_client_count, c.name AS club"
        f"{joins} LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f"{where} ORDER BY {GALLERY_SORTS[f.sort]} LIMIT ? OFFSET ?",
        (*args, per_page, (f.page - 1) * per_page),
    ).fetchall()
    return [dict(r) for r in rows], total


def first_picture_at(conn: sqlite3.Connection, career_id: int) -> str | None:
    """When the career's first picture was made (the guide's finish, Phase 12f)."""
    row = conn.execute(
        "SELECT MIN(created_at) FROM images WHERE career_id = ? AND master_path IS NOT NULL AND storage_state!='purged'"
        " AND master_path NOT LIKE '%-rejected.png'",
        (career_id,),
    ).fetchone()
    return row[0] if row else None


def current_picture_id(conn: sqlite3.Connection, career_id: int, unique_id: int) -> int | None:
    row = conn.execute(
        "SELECT id FROM images WHERE career_id = ? AND unique_id = ? AND is_current = 1 AND storage_state!='purged'"
        " AND master_path IS NOT NULL",
        (career_id, unique_id),
    ).fetchone()
    return row[0] if row else None


def careers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every career, the active one (newest save) first."""
    from kitshot.persistence.db import ACTIVE_CAREER_ORDER

    return [
        dict(r)
        for r in conn.execute(
            "SELECT id, key, display_name, last_save_file, last_game_date FROM careers"
            f" ORDER BY {ACTIVE_CAREER_ORDER}"
        )
    ]


def last_sync(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    out = dict(row)
    out["counts"] = json.loads(out["counts"] or "{}")
    return out


def club_change_counts(numbers: Mapping[str, int]) -> list[tuple[str, int]]:
    """The positive club changes from a live status or a stored sync."""
    return [(key, numbers[key]) for key in CLUB_CHANGE_NUMBERS if numbers.get(key)]


def _review_where() -> str:
    """Latest non-cancelled failures for Review, excluding Never draw pins, custom portraits
    and legacy age failures while the player's age is still missing."""
    return "j.career_id = ? AND " + REVIEWABLE_FAILURE_SQL


def _flagged_where() -> str:
    """Current pictures sent to Review (Phase 17m, `images` as `i`) whose player has no queued
    or running job: a replacement under way takes them off the list until it is done."""
    return (
        "i.career_id = ? AND i.flagged_at IS NOT NULL AND i.is_current = 1 AND i.storage_state!='purged' AND NOT EXISTS"
        " (SELECT 1 FROM jobs a WHERE a.career_id = i.career_id AND a.unique_id = i.unique_id"
        " AND a.status IN ('queued', 'running'))"
        " AND NOT EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=i.career_id AND cp.unique_id=i.unique_id)"
    )


def review_count(conn: sqlite3.Connection, career_id: int) -> int:
    """Players in Review: their latest job failed its checks (unless they are pinned to never),
    or they were sent there."""
    return conn.execute(
        f"SELECT COUNT(*) FROM (SELECT j.unique_id FROM jobs j WHERE {_review_where()}"
        f" UNION SELECT i.unique_id FROM images i WHERE {_flagged_where()})",
        (career_id, career_id),
    ).fetchone()[0]


def review_entries(conn: sqlite3.Connection, career_id: int) -> list[tuple[int, str]]:
    """Each reason a person is in Review, as (unique ID, key): the keys
    `persistence.review_seen` stores when Review is opened."""
    return [
        (row[0], row[1])
        for row in conn.execute(
            f"SELECT j.unique_id, 'job:' || j.id FROM jobs j WHERE {_review_where()}"
            " UNION ALL SELECT i.unique_id, 'flag:' || i.id || ':' || i.flagged_at"
            f" FROM images i WHERE {_flagged_where()}",
            (career_id, career_id),
        )
    ]


def review_unseen_count(conn: sqlite3.Connection, career_id: int) -> int:
    """People in Review for a reason that came after Review was last opened: the sidebar's
    count, so it clears once the user has looked (user, 2026-12-01)."""
    seen = review_seen.seen_keys(conn, career_id)
    return len({uid for uid, key in review_entries(conn, career_id) if key not in seen})


def review_items(
    conn: sqlite3.Connection, career_id: int, *, keys: set[str] | None = None
) -> list[dict[str, Any]]:
    """Players whose latest job failed its checks and who are not pinned to never, with the best
    rejected try if kept, and players whose current picture was sent to Review (`flagged`,
    when; Phase 17m). Newest first: by the job's last change or the time it was sent.
    If supplied, fill keys with every listed reason, including both reasons on one card."""
    # A flag survives a missing master path; the comparison needs a viewable picture.
    rows = conn.execute(
        "SELECT j.id AS job_id, j.unique_id, j.kind, j.manual, j.group_name, j.error, j.updated_at,"
        " p.name, p.age, p.in_scope, p.present, p.pin, c.name AS club, cur.flagged_at AS flagged,"
        " CASE WHEN cur.master_path IS NOT NULL THEN cur.id END AS current_id,"
        " rejected.id AS rejected_id, rejected.check_result AS rejected_check FROM jobs j"
        " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        " LEFT JOIN images cur ON cur.career_id = j.career_id AND cur.unique_id = j.unique_id"
        " AND cur.is_current = 1 AND cur.storage_state!='purged'"
        " LEFT JOIN images rejected ON rejected.id = ("
        " SELECT i.id FROM images i WHERE i.career_id = j.career_id AND i.unique_id = j.unique_id"
        " AND i.is_current = 0 AND i.storage_state='full' AND i.master_path GLOB '*-rejected.png'"
        " AND NOT EXISTS (SELECT 1 FROM portrait_retention_owners o"
        " WHERE o.id=i.retention_owner AND o.current_identity=0) ORDER BY i.version DESC LIMIT 1)"
        f" WHERE {_review_where()}",
        (career_id,),
    ).fetchall()
    sent = conn.execute(
        "SELECT i.id AS flag_id, NULL AS job_id, i.unique_id, NULL AS kind, NULL AS manual, i.group_name, NULL AS error,"
        " i.flagged_at AS updated_at, p.name, p.age, p.in_scope, p.present, p.pin, c.name AS club,"
        " i.flagged_at AS flagged, CASE WHEN i.master_path IS NOT NULL THEN i.id END AS current_id,"
        " NULL AS rejected_id, NULL AS rejected_check FROM images i"
        " JOIN players p ON p.career_id = i.career_id AND p.unique_id = i.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f" WHERE {_flagged_where()}",
        (career_id,),
    ).fetchall()
    if keys is not None:
        keys.update(f"job:{row['job_id']}" for row in rows)
        keys.update(f"flag:{row['flag_id']}:{row['flagged']}" for row in sent)
    failed = {r["unique_id"] for r in rows}
    items = []
    for r in [*rows, *(r for r in sent if r["unique_id"] not in failed)]:
        item = dict(r)
        item.pop("flag_id", None)
        item["display_kind"] = display_job_kind(r["kind"], r["manual"])
        rejected_id = item.pop("rejected_id")
        rejected_check = item.pop("rejected_check")
        item["image"] = (
            {"id": rejected_id, "check": image_checks.json_record(rejected_check) or {}}
            if rejected_id is not None
            else None
        )
        items.append(item)
    items.sort(key=lambda it: (it["updated_at"] or "", it["job_id"] or 0), reverse=True)
    return items


_KIT_SOURCE_MAP: dict[str, str] = {
    "custom": "custom",
    "pack": "pack",
    "table": "table",
    "game": "game_db",
    "catalog": "probe",
    "bundled": "bundled",
    "fallback": "fallback",
}
KIT_SOURCES = tuple(dict.fromkeys(_KIT_SOURCE_MAP.values()))
"""Kit provenance labels for the My Club kit strip."""


def old_kit_ranks(
    conn: sqlite3.Connection, career_id: int, settings: Settings, *, my_club: bool = False
) -> player_queries.KitCheck:
    """What the Old kit filter compares stored pictures with: the clubs' kit ranks, and the
    current custom and pack signatures for the affected portrait clubs."""
    data_dir, install_dir = settings.paths.data_dir, settings.paths.fm_install_dir
    home_clubs: set[int] = set()
    clubs, candidates, drawn_custom = player_queries.kit_check_clubs(
        conn, career_id, my_club=my_club, home_clubs=home_clubs
    )
    custom_kits_now = custom_kits.load_custom_kits(data_dir)
    custom = frozenset(clubs.intersection(custom_kits_now))
    packs = kits.selected_pack_kits(
        home_clubs - custom,
        graphics_dir=settings.paths.graphics_dir,
        data_dir=data_dir,
        install_dir=install_dir,
    )
    signatures = {}
    for club in sorted(custom | drawn_custom | packs.keys()):
        if club in custom:
            signatures[club] = custom_kits_now[club].signatures()
        elif club in packs and club not in drawn_custom:
            signatures[club] = (packs[club].signature(),)
        else:
            try:
                base, _ = kits.load_club_kit(
                    club,
                    data_dir=data_dir,
                    install_dir=install_dir,
                    prepare_worker_cache=False,
                )
            except (KitError, tomllib.TOMLDecodeError, OSError):
                base = ClubKits(Kit(("white",)), Kit(("green",), goalkeeper=True))
            signatures[club] = (
                (packs[club].signature(), base.goalkeeper.signature())
                if club in packs
                else base.signatures()
            )
    return player_queries.KitCheck(
        kits.club_kit_ranks(candidates, data_dir=data_dir, install_dir=install_dir),
        custom,
        signatures,
        frozenset(packs),
    )


def club_kits_with_source(club_id: int | None, settings: Settings) -> tuple[ClubKits, KitSource]:
    """Resolve the club colours and their provenance even when a kit catalog is unavailable."""
    try:
        return kits.load_club_kit(
            club_id,
            data_dir=settings.paths.data_dir,
            install_dir=settings.paths.fm_install_dir,
            prepare_worker_cache=False,
            graphics_dir=settings.paths.graphics_dir,
        )
    except (KitError, tomllib.TOMLDecodeError, OSError):
        return ClubKits(Kit(("white",)), Kit(("green",))), "fallback"


def managed_club_kit(club_id: int | None, settings: Settings) -> dict[str, Any]:
    """Summarize the managed club's home and goalkeeper kits for display and the editor."""
    shirts, source = club_kits_with_source(club_id, settings)
    home, gk = shirts.home, shirts.goalkeeper
    return {
        "club_id": club_id,
        "home_colours": list(home.shirt),
        "home_pattern": home.pattern,
        "home_trim": home.trim,
        "home_shorts": home.shorts,
        "gk_colours": list(gk.shirt),
        "gk_pattern": gk.pattern,
        "gk_trim": gk.trim,
        "gk_gloves": gk.gloves,
        "source": _KIT_SOURCE_MAP.get(source, "fallback"),
        "custom": source == "custom",
    }


KIT_EDITOR_PATTERNS = tuple(p for p in PATTERNS if p != "mixed")
"""Patterns the My Club kit editor offers: "mixed" only says an estimate's layout is unknown,
so a stored one is still shown and kept, but not offered for a new kit."""


def kit_editor() -> dict[str, Any]:
    """The vocabulary the My Club kit editor offers, with each pattern's colour counts."""
    return {
        "colours": list(COLOURS),
        "patterns": list(KIT_EDITOR_PATTERNS),
        "counts": {pattern: list(PATTERNS[pattern]) for pattern in PATTERNS},
    }
