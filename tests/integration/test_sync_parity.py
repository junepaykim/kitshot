"""All public record fields enter the digest, including derived domestic membership."""

import json
import os
import sys
from copy import deepcopy
from dataclasses import replace

import pytest
from factories import player, snapshot
from support.paths import ROOT

from kitshot.platform.procs import run_quiet


@pytest.fixture
def parity(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_parity

    return sync_parity


def sections():
    return {
        "snapshot": snapshot(players=[player(7, name="Private Name")]),
        "database": {"secret row": [7]},
        "queue": [("add", 7), ("cancel", 9)],
        "sync_counts": {"updated": 1},
        "warnings": ["Private diagnostic"],
        "pack": {"confidential target": 7},
    }


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("player", "snapshot.players.ca"),
        ("domestic", "snapshot.domestic.club_ids"),
        ("warning", "snapshot.meta.warnings"),
        ("skipped", "snapshot.meta.skipped_players"),
        ("flag", "snapshot.staff_read"),
        ("queue", "queue"),
        ("pack", "pack"),
        ("database", "database"),
        ("sync_counts", "sync_counts"),
        ("warnings", "warnings"),
    ],
)
def test_digest_detects_one_field_without_values(parity, change, expected):
    data = sections()
    baseline = parity.result_digests(**data)
    snap = data["snapshot"]
    match change:
        case "player":
            data["snapshot"] = replace(
                snap, players=(*snap.players[:-1], replace(snap.players[-1], ca=29))
            )
        case "domestic":
            data["snapshot"] = replace(
                snap, read_domestic=replace(snap.domestic, club_ids=frozenset({79}))
            )
            assert data["snapshot"] == snap  # ignored by the dataclass's ordinary equality
        case "warning":
            data["snapshot"] = replace(snap, meta=replace(snap.meta, warnings=("private warning",)))
        case "skipped":
            data["snapshot"] = replace(snap, meta=replace(snap.meta, skipped_players=1))
        case "flag":
            data["snapshot"] = replace(snap, staff_read=False)
        case "queue":
            data["queue"].reverse()
        case "pack":
            data["pack"]["confidential target"] = 8
        case "database":
            data["database"]["secret row"].append(8)
        case "sync_counts":
            data["sync_counts"]["updated"] += 1
        case "warnings":
            data["warnings"].clear()
    result = parity.result_digests(**data)
    assert parity.differences(baseline, result) == [expected]
    output = json.dumps([baseline, result]).lower()
    for word in (
        "private name",
        "secret row",
        "private diagnostic",
        "private warning",
        "confidential target",
    ):
        assert word not in output


def test_rejects_missing_or_invalid_digest(parity):
    r = parity.result_digests(**sections())
    for path in ("snapshot", "queue"):
        partial = deepcopy(r)
        partial["fields"][path].pop("$")
        with pytest.raises(ValueError):
            parity.differences(partial, partial)
    with pytest.raises(ValueError):
        parity.result_digests(queue=[])


def test_order_and_key_types_are_unambiguous(parity):
    f = parity.fingerprint
    assert f({1: {2, 3}, "5": 3}) == f({"5": 3, 1: {3, 2}})
    assert f({1: [2]}) != f({"1": [2]})
    assert f([1, 2]) != f([2, 1])
    assert f([[1], [2]]) != f([[], [1, 2]])
    assert f([None, ""]) != f(["", None])


def test_digest_stable_across_hash_seeds():
    program = """import json
from sync_parity import fingerprint
keys = {"anonymized a", "anonymized b", "anonymized c"}
print(json.dumps(fingerprint({k: (keys, [1, 2]) for k in keys}), sort_keys=True))
"""
    outputs = [
        run_quiet(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            cwd=ROOT / "scripts/spikes",
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            check=True,
            timeout=15,
        ).stdout
        for seed in (2, 41)
    ]
    assert outputs[0] == outputs[1]


def test_only_matched_complete_runs_can_compare(parity):
    import sync_metrics as m

    ticks = iter((3, 5))
    c = m.Collector(clock=lambda: next(ticks), memory=lambda: dict.fromkeys(m.MEMORY))
    with c.phase("sync"):
        pass
    report = {
        "version": m.VERSION,
        "sample_count": 1,
        "cases": ["repeat"],
        "platform": "linux",
        "interpreter": "3.12",
        "reader": "0.17",
        "revision": "test",
        "extension": None,
        "variant": "control",
        "failures": [],
        "samples": [
            {
                "case": "repeat",
                "input": "a" * 64,
                "baseline": "b" * 64,
                "counts": {"players": 1},
                "status": "ok",
                "exit_code": 0,
                "result": parity.result_digests(**sections()),
                "lifetime": m.lifetime(0, 1, 3, 5, 9, 10),
                "metrics": c.metrics(),
            }
        ],
    }
    assert parity.compare_reports(report, deepcopy(report)) == []
    for key, value in [
        ("version", 9),
        ("sample_count", 2),
        ("failures", ["timeout"]),
        ("samples", []),
    ]:
        with pytest.raises(ValueError):
            parity.compare_reports(report, {**report, key: value})
    for key, value in [
        ("input", "f" * 64),
        ("baseline", "c" * 64),
        ("status", "timeout"),
        ("exit_code", 1),
    ]:
        other = deepcopy(report)
        other["samples"][0][key] = value
        with pytest.raises(ValueError):
            parity.compare_reports(report, other)
