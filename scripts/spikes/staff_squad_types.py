"""Read FEAT-010 team categories and staff appointments from local FM27 snapshot copies.

Example from the repository root:
    .venv/bin/python scripts/spikes/staff_squad_types.py data/snapshots/feat011/mubase.fm

Add --club-id with an editor database club ID to inspect another club in that save.
Add --names to show the names on coaching appointments.
"""

import argparse
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import fmsave

from kitshot.datasource.staff_squads import team_category

# Subset of the installed FM27 Editor's db enums.xml, record tmty.
TEAM_TYPES = {
    0: "First Team",
    1: "Reserve Team",
    3: "B Team",
    9: "U23 Team",
    10: "U21 Team",
    11: "U19 Team",
    12: "U18 Team",
    13: "C Team",
    15: "II Team",
    18: "U20 Team",
    21: "Youth U21 Team",
    37: "U18 B Team",
}
COACHING = {
    "MANAGER",
    "ASSISTANT_MANAGER",
    "COACH",
    "SET_PIECE_COACH",
    "FITNESS_COACH",
    "GOALKEEPING_COACH",
}


def team_evidence(db, teams, owner_indexes):
    """Match team footers to team ordinals and owners independently read in the club table."""
    found = defaultdict(list)
    for match in re.finditer(rb"[\x0a\x0b]", db):
        # These bytes open the next object. An unframed last row is left unresolved.
        ordinal = match.start() - 12
        if ordinal < 20 or db[ordinal - 1] != 0:
            continue
        (team_id,) = struct.unpack_from("<I", db, ordinal)
        if team_id in teams:
            evidence = team_category(db, ordinal, owner_indexes[teams[team_id][0]])
            if evidence is not None:
                found[team_id].append(evidence)
    return found


def inspect_copy(path, editor_club_id, show_names, audit):
    if "games" in {p.casefold() for p in path.resolve().parts}:
        raise ValueError("Supply a snapshot copy outside the FM games folder.")
    with fmsave.open(path) as save:
        if (
            not save.info.build.startswith("27.")
            or save.info.section_schemas.get("game_db") != 4000
        ):
            raise ValueError("This probe was checked on FM27 game_db schema 4000.")
        index = save._context.club_index()
        if editor_club_id is None:
            (managed,) = save.managed_clubs()
            club = index.club_by_uid[managed.club_uid]
        else:
            (club,) = (c for c in index.clubs if c.unique_id == editor_club_id)
        owners = {uid: i for i, uid in index.uid_by_club_index.items()}
        own_teams = {
            t.team_id: t for t in club.teams if not t.is_affiliate and t.club_uid == club.uid
        }
        with save._context.section("game_db") as db:
            teams = index.team_to_club if audit else {t: index.team_to_club[t] for t in own_teams}
            found = team_evidence(db, teams, owners)

        jobs = defaultdict(list)
        coaching_rows = 0
        linked_rows = 0
        for staff in save.staff():
            if not staff.job or staff.job.label.name not in COACHING:
                continue
            coaching_rows += 1
            if len(found.get(staff.team_id, ())) == 1:
                linked_rows += 1
            if staff.club_uid == club.uid:
                jobs[staff.team_id].append((staff.job.label.name, staff.name))
        rows = []
        for team_id, team in own_teams.items():
            matches = found[team_id]
            code, age = matches[0] if len(matches) == 1 else (None, None)
            row = {
                "slot": team.slot,
                "team_id": team_id,
                "matches": len(matches),
                "team_type": code,
                "editor_label": TEAM_TYPES.get(code),
                "age_byte": age,
                "appointments": dict(Counter(job for job, _ in jobs[team_id])),
            }
            if show_names:
                row["staff"] = jobs[team_id]
            rows.append(row)
        result = {
            "build": save.info.build,
            "date": str(save.info.game_date),
            "club_id": club.unique_id,
            "club": club.short_name,
            "teams": rows,
            "coaching_rows_outside_own_teams": sum(
                len(people) for t, people in jobs.items() if t not in own_teams
            ),
        }
        if audit:
            result["save_wide"] = {
                "own_teams_in_club_index": len(teams),
                "uniquely_resolved": sum(len(v) == 1 for v in found.values()),
                "ambiguous": sum(len(v) > 1 for v in found.values()),
                "coaching_appointments": coaching_rows,
                "linked_appointments": linked_rows,
            }
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copies", nargs="+", type=Path)
    parser.add_argument("--club-id", type=int)
    parser.add_argument("--names", action="store_true")
    parser.add_argument(
        "--audit", action="store_true", help="Also count team and coaching joins across the save."
    )
    args = parser.parse_args()
    for path in args.copies:
        print(
            json.dumps(inspect_copy(path, args.club_id, args.names, args.audit), ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
