"""Exercise the portable status probe. Times are observations, never pass/fail thresholds."""

from __future__ import annotations

import json
import sys

from support.paths import ROOT

from kitshot.platform.procs import run_quiet


def test_disposable_probe_reports_real_route_work_and_control_conditions() -> None:
    run = run_quiet(
        [
            sys.executable,
            ROOT / "scripts/spikes/cutout_status_cost.py",
            "--size",
            "small",
            "--repeats",
            "2",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(run.stdout)
    assert data["image_rows"] == 15 and data["portrait_files"] == 19
    assert data["warm_repeats"] == 2
    rows = data["measurements"]
    for state, eligible, pending in (("idle", 7, 0), ("progress", 5, 1)):
        cases = [r for r in rows if r["state"] == state]
        assert {(r["background"], r["route"]) for r in cases} == {
            (bg, route) for bg in ("cutout", "gunzo") for route in ("basic", "quality", "status")
        }
        for row in cases:
            assert row["status"] == {
                "eligible": eligible,
                "done": 2,
                "queued": pending,
                "running": pending,
                "failed": 1,
            }
            ops = row["operations"]
            assert ops["sql_reads"] >= ops["source_queries"] == 1
            assert ops["data_file"] == (13 if pending else 15)
            assert ops["data_root_resolves"] == 2  # connection setup and one batch scan
            assert ops["stat"] > 0
            assert (
                ops["digest"] == 2 and ops["digest_bytes"] == 2 * data["source_payload_bytes"] + 17
            )
            assert ops["candidate_lists"] == ops["candidate_tuples"] == 0
            assert row["first_ms"] >= 0 and row["warm_median_ms"] >= 0
        for route in ("status", "quality", "basic"):
            same = [r for r in cases if r["route"] == route]
            assert same[0]["operations"] == same[1]["operations"]
        assert {r["poll_interval_s"] for r in cases if r["route"] == "status"} == {
            3 if pending else 30
        }

    controls = [
        r for r in rows if r["state"] in ("ordinary_background", "no_career", "missing_model")
    ]
    assert len(controls) == 4
    for row in controls:
        assert row["status"] is None
        assert row["operations"]["data_root_resolves"] == 1
        assert all(
            n == 0
            for key, n in row["operations"].items()
            if key not in ("sql_reads", "data_root_resolves")
        )
    changed = {r["state"]: r["status"] for r in rows}
    assert (changed["removed_file"]["done"], changed["removed_file"]["eligible"]) == (1, 5)
    assert (changed["replaced_file"]["done"], changed["replaced_file"]["eligible"]) == (1, 6)
    assert not any(changed["new_career"].values())
    empty = next(r for r in rows if r["state"] == "new_career")
    assert empty["operations"]["data_root_resolves"] == 1
