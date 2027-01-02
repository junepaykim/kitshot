"""Web read models for players."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kitshot.core import man_traits
from kitshot.core.domain import display_job_kind
from kitshot.core.man_traits import ManSheet
from kitshot.core.prompt import (
    effective_eye_shape,
    eye_feature_words,
    hair_colour_words,
    hair_structure_words,
)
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
from kitshot.persistence import image_checks, player_queries
from kitshot.persistence.retention import current_job_sql
from kitshot.web.queries.portraits import portrait_gender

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
        dict(
            j,
            display_kind=display_job_kind(
                j["kind"], j["manual"], reason=j["reason"], target_outfit=j["target_outfit"]
            ),
        )
        for j in conn.execute(
            "SELECT id, kind, group_name, manual, status, reason, target_outfit, attempts, error, created_at,"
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
