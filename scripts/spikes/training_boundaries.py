"""Compare two FM27 27.2 training block boundaries against a local snapshot.

The populated save verified the extra byte before the group count. The adjacent
fmsave patch registers only that layout for use in a disposable QA environment.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import fmsave
from fmsave._layouts import TrainingLayout, fm27_27_0_0
from fmsave.readers.training import (
    RawTrainingBlock,
    build_training_tables,
    find_training_layout,
    walk_training_blocks,
)

_BUILD = "27.2.0+2531741"
_SECTION = "training_man"
_SCHEMA = 32


def candidate_layouts(build: str, schema: int | None) -> dict[str, TrainingLayout]:
    if fmsave.__version__ != "0.17.1" or schema != _SCHEMA:
        raise ValueError("This probe requires fmsave 0.17.1 and training_man schema 32.")
    if build == "27.1.1+2511875":
        return {"stock 27.1.1": find_training_layout(schema, build)}
    if build != _BUILD:
        raise ValueError(f"No boundary candidates for {build}.")
    weekly = replace(fm27_27_0_0.TRAINING, week_lead_byte=0x0C, week_record_fixed_bytes=81)
    return {
        "extra byte before group count": replace(weekly, block_tail_bytes=33),
        "extra byte after groups": replace(weekly, block_trailer_bytes=5),
    }


def block_summary(block: RawTrainingBlock, details: bool) -> dict[str, object]:
    coaches = block.coach_entries
    result: dict[str, object] = {
        "team_id": block.team_id,
        "weeks": len(block.weeks),
        "groups": len(block.groups),
        "coach_entries": None if coaches is None else len(coaches),
    }
    if details:
        result["coach_selectors_and_categories"] = coaches
    return result


def compare(path: Path, *, details: bool = False) -> dict[str, object]:
    if "games" in {part.casefold() for part in path.resolve().parts}:
        raise ValueError("Supply a snapshot copy outside the FM games folder.")
    with fmsave.open(path) as save:
        info = save.info
        if info.game != "FM27":
            raise ValueError("This probe expects an FM27 snapshot.")
        layouts = candidate_layouts(info.build, info.section_schemas.get(_SECTION))
        context = save._context
        with context.section("game_db"):
            managed = save.managed_clubs()
            if len(managed) != 1:
                raise ValueError("This probe expects one managed club.")
            club_uid = managed[0].club_uid
            club = save.clubs().get_by_uid(club_uid)
            if club is None:
                raise ValueError("The managed club is missing from the club table.")
            team_ids = frozenset(team.team_id for team in club.teams)
            players = save.players() if details else None

        results = {}
        with context.section(_SECTION) as section:
            for label, layout in layouts.items():
                try:
                    blocks, counts = walk_training_blocks(section, team_ids, layout, info.file_name)
                except fmsave.FmsaveError as exc:
                    results[label] = {"error": str(exc)}
                    continue
                result = {
                    "blocks": [block_summary(block, details) for block in blocks],
                    "missing_team_ids": sorted(team_ids - {block.team_id for block in blocks}),
                    "counts": asdict(counts),
                    "bytes_after_training_blocks": len(section) - counts.blocks_end,
                }
                if players is not None:
                    _, groups, _ = build_training_tables(
                        blocks,
                        None,
                        context.club_index(),
                        context.player_records(),
                        players,
                        club_uid,
                        counts,
                    )
                    result["mentoring_groups"] = [asdict(group) for group in groups]
                results[label] = result
        return {"build": info.build, "team_ids": sorted(team_ids), "candidates": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--details", action="store_true", help="Show member names and coach selectors"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(compare(args.snapshot, details=args.details), indent=2, ensure_ascii=False)
        )
    except (ValueError, fmsave.FmsaveError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
