"""Synthetic training block tests for the diagnostic hypotheses, outside Kitshot sync."""

import json
from dataclasses import asdict
from runpy import run_path
from struct import pack, pack_into
from types import SimpleNamespace as NS

import fmsave
import pytest
from fmsave._layouts import TrainingLayout
from fmsave.readers.training import (
    RawTrainingBlock,
    TrainingWalkCounts,
    build_training_tables,
    walk_training_blocks,
)
from support.paths import ROOT

candidate_layouts = run_path(str(ROOT / "scripts/spikes/training_boundaries.py"))[
    "candidate_layouts"
]

_BUILD = "27.2.0+2531741"
_OLDER = "27.1.1+2511875"
_TEAMS = frozenset({532, 23724})


def _week(lead: int, fixed: int, name: bytes, day: int) -> bytes:
    record = bytearray(fixed + len(name))
    record[0] = lead
    pack_into("<HH", record, 1, day, 2026)
    record[5] = 1
    for index in range(7):
        record[6 + index * 8] = 4
    pack_into("<I", record, 62, len(name))
    record[66 : 66 + len(name)] = name
    return bytes(record)


def _training(lead: int, fixed: int, tail: int, trailer: int, first_group: bytes = b"") -> bytes:
    result = bytearray(33)
    for team_id in sorted(_TEAMS):
        result += pack("<IBI", team_id, 2, 1)
        result += pack("<BI9B", 5, team_id + 1, 1, 0, 0, 0, 0, 0, 0, 0, 1)
        result += pack("<I", 2)
        result += _week(lead, fixed, b"Recovery", 197)
        result += _week(lead, fixed, b"Match Preparation", 204)
        group = first_group if team_id == min(_TEAMS) else b""
        result += bytes(tail) + pack("<I", bool(group)) + group + bytes(trailer)
        if team_id != max(_TEAMS):
            result += b"\x00"
    return bytes(result)


def _walk(
    section: bytes, layout: TrainingLayout
) -> tuple[tuple[RawTrainingBlock, ...], TrainingWalkCounts]:
    return walk_training_blocks(section, _TEAMS, layout, "synthetic.fm")


@pytest.mark.filterwarnings("ignore::fmsave.UnknownBuildWarning")
def test_272_empty_groups_cannot_resolve_the_extra_byte() -> None:
    section = _training(0x0C, 81, 33, 4)
    candidates = candidate_layouts(_BUILD, 32)
    before, after = [_walk(section + b"following tables", layout) for layout in candidates.values()]
    assert before == after
    blocks, counts = before
    assert tuple(block.team_id for block in blocks) == (532, 23724)
    assert counts.blocks_end == len(section)
    assert (counts.weeks, counts.week_steps, counts.seven_day_steps) == (4, 2, 2)
    for block in blocks:
        assert not block.groups
        assert tuple(week.schedule_name for week in block.weeks) == (
            "Recovery",
            "Match Preparation",
        )
        assert block.coach_entries == ((block.team_id + 1, (0, 8)),)
    for layout in candidates.values():
        with pytest.raises(fmsave.ReaderCheckError, match="block.s trailer"):
            _walk(section[:-1], layout)


def test_2711_uses_its_previous_record_width() -> None:
    (layout,) = candidate_layouts(_OLDER, 32).values()
    section = _training(0x0B, 80, 32, 4)
    blocks, counts = _walk(section, layout)
    assert tuple(block.team_id for block in blocks) == (532, 23724)
    assert counts.blocks_end == len(section)
    with pytest.raises(fmsave.ReaderCheckError, match="0x0c rather than 0x0b"):
        _walk(_training(0x0C, 81, 33, 4), layout)


@pytest.mark.filterwarnings("ignore::fmsave.UnknownBuildWarning")
@pytest.mark.parametrize(
    ("label", "tail", "trailer"),
    [("extra byte before group count", 33, 4), ("extra byte after groups", 32, 5)],
)
def test_nonempty_group_distinguishes_the_boundaries(label: str, tail: int, trailer: int) -> None:
    group_name = b"First Team Pair"
    group = pack("<BII", 2, 7, len(group_name)) + group_name + pack("<III", 2, 101, 202)
    section = _training(0x0C, 81, tail, trailer, group)
    candidates = candidate_layouts(_BUILD, 32)
    for other, layout in candidates.items():
        if other != label:
            with pytest.raises(fmsave.ReaderCheckError, match="mentoring group"):
                _walk(section, layout)

    blocks, counts = _walk(section + b"following tables", candidates[label])
    assert tuple(block.team_id for block in blocks) == (532, 23724)
    assert counts.blocks_end == len(section)
    assert blocks[0].groups == ((7, "First Team Pair", (101, 202)),)
    assert not blocks[1].groups

    club = NS(name="Test Club", teams=tuple(_TEAMS))
    club_index = NS(
        team_to_club={532: (99, 0), 23724: (99, 1)},
        affiliate_team_to_club={},
        club_by_uid={99: club},
    )
    players = {
        8001: NS(name="Alex North", club_uid=99),
        8002: NS(name="Jamie West", club_uid=99),
    }
    teams, groups, stats = build_training_tables(
        blocks,
        None,
        club_index,
        NS(position_by_pindex={100: 0, 201: 1}, uids=(8001, 8002)),
        NS(get_by_uid=players.get),
        99,
        counts,
        coach_uids={533: 9001, 23725: 9002},
    )
    assert (stats.members_resolved, stats.members_at_club) == (2, 2)
    (mentoring,) = groups
    encoded = json.loads(json.dumps(asdict(mentoring)))
    assert encoded["member_uids"] == [8001, 8002]
    assert encoded["member_names"] == ["Alex North", "Jamie West"]
    assert [team.coach_assignments[0].staff_uid for team in teams] == [9001, 9002]
    assert [category.raw for category in teams[0].coach_assignments[0].categories] == [0, 8]
