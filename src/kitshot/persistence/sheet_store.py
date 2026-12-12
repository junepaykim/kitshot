"""Character-sheet selection and storage; callers own the transaction."""

from __future__ import annotations

import sqlite3
from collections.abc import Collection
from datetime import UTC, datetime

from kitshot.core.body import DEFAULT_BODY, BodyThresholds
from kitshot.core.job_records import Career
from kitshot.core.man_traits import ManSheet, sample_man_sheet
from kitshot.core.manager_prompt import default_appearance
from kitshot.core.manager_studio import GENDERS
from kitshot.core.records import Personality
from kitshot.core.traits import DEFAULT_PERSONALITY_WEIGHT, CharacterSheet, sample_sheet
from kitshot.persistence.settings import load_settings


def next_sheet_version(conn: sqlite3.Connection, career_id: int, unique_id: int) -> int:
    return conn.execute(
        "SELECT COALESCE(MAX(version), 0) + 1 FROM traits WHERE career_id = ? AND unique_id = ?",
        (career_id, unique_id),
    ).fetchone()[0]


def select_sheet(conn: sqlite3.Connection, career_id: int, unique_id: int, version: int) -> None:
    conn.execute(
        "UPDATE players SET active_traits_version = ? WHERE career_id = ? AND unique_id = ?",
        (version, career_id, unique_id),
    )


def load_sheet(
    conn: sqlite3.Connection, career_id: int, unique_id: int, version: int | None = None
) -> tuple[int, CharacterSheet] | None:
    """Load an explicit version, or the selected sheet (latest for legacy/unselected rows)."""
    if version is None:
        # Only a positively linked first/same-face v2 sheet can be the default
        # before selection. A reroll can be rejected or its queued job replaced.
        # Legacy rows and standalone sheets retain the latest-version fallback.
        row = conn.execute(
            """SELECT t.version, t.base_seed, t.sheet FROM traits t
               LEFT JOIN players p ON p.career_id=t.career_id AND p.unique_id=t.unique_id
               LEFT JOIN portrait_retention_owners o ON o.career_id=t.career_id
                     AND o.unique_id=t.unique_id AND o.current_identity=1
               WHERE t.career_id=? AND t.unique_id=? AND
                   t.version>COALESCE(json_extract(o.identity_evidence,'$.traits_after_version'),-1) AND (
                   t.version=p.active_traits_version OR (p.active_traits_version IS NULL AND (
                       p.unique_id IS NULL OR json_extract(t.sheet, '$.appearance_schema') IS NULL
                       OR EXISTS (SELECT 1 FROM jobs j WHERE j.career_id=t.career_id
                                  AND j.unique_id=t.unique_id AND j.traits_version=t.version
                                  AND j.kind!='reroll')
                   ))
               ) ORDER BY t.version DESC LIMIT 1""",
            (career_id, unique_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT version, base_seed, sheet FROM traits"
            " WHERE career_id=? AND unique_id=? AND version=?",
            (career_id, unique_id, version),
        ).fetchone()
    if row is None:
        return None
    return row["version"], CharacterSheet.from_json(row["sheet"], row["base_seed"])


def manager_appearance_defaults(
    conn: sqlite3.Connection,
    career: Career,
    uid: int,
    *,
    age: int | None,
    nation: int | None,
    fm_skin_tone: int | None,
    fm_hair_colour: int | None,
    palette_mode: str | None = None,
    photo: bool = True,
    banned_traits: Collection[str] = (),
    round_eyes: float = 0.0,
    sheet: CharacterSheet | None = None,
    man: ManSheet | None = None,
    version: int = 1,
) -> dict[str, str]:
    """Describe a job's sheets, or the selected face when opening the Studio.

    Pass the traits version with a job sheet so an absent male companion can be
    previewed from the same allocation inputs. Suggestions never allocate a sheet.
    """
    if sheet is None:
        row = conn.execute(
            "SELECT t.version, t.base_seed, t.sheet, t.man_sheet FROM players p"
            " LEFT JOIN images i ON i.career_id=p.career_id AND i.unique_id=p.unique_id AND i.is_current=1"
            " JOIN traits t ON t.career_id=p.career_id AND t.unique_id=p.unique_id"
            " AND t.version=COALESCE(i.traits_version, p.active_traits_version)"
            " WHERE p.career_id=? AND p.unique_id=?",
            (career.id, uid),
        ).fetchone()
        if row is not None:
            version = row["version"]
            sheet = CharacterSheet.from_json(row["sheet"], row["base_seed"])
            if row["man_sheet"]:
                man = ManSheet.from_json(row["man_sheet"], row["base_seed"])
    if sheet is not None and sheet.appearance_schema == 2 and man is None:
        man = sample_companion(
            career.key, uid, version, sheet, nation=nation, banned_traits=banned_traits
        )
    return {
        gender: default_appearance(
            gender,
            career.key,
            uid,
            age=age,
            nation=nation,
            fm_skin_tone=fm_skin_tone,
            fm_hair_colour=fm_hair_colour,
            version=version,
            sheet=sheet,
            man=man,
            palette_mode=palette_mode,
            photo=photo,
            banned_traits=banned_traits,
            round_eyes=round_eyes,
        )
        for gender in GENDERS
    }


def store_sheet(
    conn: sqlite3.Connection, career_id: int, unique_id: int, version: int, sheet: CharacterSheet
) -> None:
    conn.execute(
        "INSERT INTO traits (career_id, unique_id, version, base_seed, sheet, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            career_id,
            unique_id,
            version,
            sheet.base_seed,
            sheet.to_json(),
            datetime.now(UTC).isoformat(timespec="seconds"),
        ),
    )


def sheet_for(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    unique_id: int,
    *,
    height_cm: int | None,
    strength: int | None,
    body: BodyThresholds = DEFAULT_BODY,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    fm_skin_tone: int | None = None,
    fm_hair_colour: int | None = None,
    new_face: bool = False,
    activate: bool = True,
    manager: bool = False,
    nation: int | None = None,
    palette_mode: str | None = None,
    round_eyes: float = 0.0,
    banned_traits: frozenset[str] = frozenset(),
) -> tuple[int, CharacterSheet]:
    """Load the player's sheet, sampling and storing it on first use.

    `new_face` samples the next version instead (the UI's "new face", spec section 4).
    The worker uses `activate=False`: a pending or rejected reroll must not change the
    selected appearance before a picture passes its checks.
    """
    found = load_sheet(conn, career_id, unique_id)
    if found is not None and not new_face:
        return found
    version = next_sheet_version(conn, career_id, unique_id)
    sheet = sample_sheet(
        career_key,
        unique_id,
        version,
        height_cm=height_cm,
        strength=strength,
        body=body,
        personality=personality,
        personality_weight=personality_weight,
        fm_skin_tone=fm_skin_tone,
        fm_hair_colour=fm_hair_colour,
        manager=manager,
        nation=nation,
        palette_mode=palette_mode
        if palette_mode is not None
        else load_settings(conn).style.palette_mode,
        round_eyes=round_eyes,
        banned_traits=banned_traits,
    )
    store_sheet(conn, career_id, unique_id, version, sheet)
    if activate:
        select_sheet(conn, career_id, unique_id, version)
    return version, sheet


def load_man_sheet(
    conn: sqlite3.Connection, career_id: int, unique_id: int, version: int
) -> ManSheet | None:
    """The men's sheet stored with a sheet version, or None if that version was never drawn as
    a man (or does not exist)."""
    row = conn.execute(
        "SELECT base_seed, man_sheet FROM traits"
        " WHERE career_id = ? AND unique_id = ? AND version = ?",
        (career_id, unique_id, version),
    ).fetchone()
    if row is None or row["man_sheet"] is None:
        return None
    return ManSheet.from_json(row["man_sheet"], row["base_seed"])


def man_sheet_for(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    unique_id: int,
    version: int,
    *,
    nation: int | None,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    fm_skin_tone: int | None = None,
    fm_hair_colour: int | None = None,
) -> ManSheet:
    """The men's sheet of an existing sheet version, sampled and stored with it on first use,
    so a later change of nation or personality leaves his look as it is."""
    found = load_man_sheet(conn, career_id, unique_id, version)
    if found is not None:
        return found
    parent = load_sheet(conn, career_id, unique_id, version)
    if parent is None:
        raise RuntimeError(f"no character sheet version {version} for {unique_id}")
    sheet = sample_companion(
        career_key,
        unique_id,
        version,
        parent[1],
        nation=nation,
        personality=personality,
        personality_weight=personality_weight,
        fm_skin_tone=fm_skin_tone,
        fm_hair_colour=fm_hair_colour,
    )
    cur = conn.execute(
        "UPDATE traits SET man_sheet = ? WHERE career_id = ? AND unique_id = ? AND version = ?"
        " AND man_sheet IS NULL",
        (sheet.to_json(), career_id, unique_id, version),
    )
    if cur.rowcount == 1:
        return sheet
    # A direct caller outside a write transaction may race another first male draw.
    winner = load_man_sheet(conn, career_id, unique_id, version)
    if winner is None:
        raise RuntimeError(f"no character sheet version {version} for {unique_id}")
    return winner


def sample_companion(
    career_key: str,
    unique_id: int,
    version: int,
    parent: CharacterSheet,
    *,
    nation: int | None = None,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    fm_skin_tone: int | None = None,
    fm_hair_colour: int | None = None,
    banned_traits: Collection[str] = (),
) -> ManSheet:
    """Replay the parent version's allocation inputs. Only v1 uses current player facts."""
    if parent.appearance_schema == 2:
        inputs = parent.companion_inputs
        if inputs is not None:
            nation = inputs.nation
            personality = inputs.personality
            personality_weight = inputs.personality_weight
        return sample_man_sheet(
            career_key,
            unique_id,
            version,
            palette_mode=parent.palette_mode,
            palette_revision=parent.palette_revision,
            fm_hair_colour=parent.source_hair_code,
            fm_skin_tone=parent.source_skin_code,
            nation=nation,
            personality=personality,
            personality_weight=personality_weight,
            round_eyes=inputs.round_eyes if inputs is not None else 0.0,
            banned_traits=inputs.banned_traits if inputs is not None else banned_traits,
        )
    return sample_man_sheet(
        career_key,
        unique_id,
        version,
        palette_mode=None,
        nation=nation,
        personality=personality,
        personality_weight=personality_weight,
        fm_skin_tone=fm_skin_tone,
        fm_hair_colour=fm_hair_colour,
        banned_traits=banned_traits,
    )
