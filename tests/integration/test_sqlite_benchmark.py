"""Smoke-check the README's SQLite benchmark on a synthetic career."""

from __future__ import annotations

import json
import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from factories import filler, player
from support.paths import ROOT
from support.web import synced

from kitshot.persistence import db
from kitshot.platform.procs import run_quiet


def run_benchmark(source_db: Path, work_dir: Path, *options: str) -> tuple[str, dict[str, Any]]:
    source_bytes = source_db.read_bytes()
    report_path = work_dir / "result.json"

    result = run_quiet(
        [
            sys.executable,
            "scripts/spikes/sqlite_indexes.py",
            "--db",
            str(source_db),
            "--work",
            str(work_dir),
            *options,
            "--out",
            str(report_path),
        ],
        cwd=ROOT,
        timeout=30,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert source_db.read_bytes() == source_bytes
    return result.stdout, json.loads(report_path.read_text(encoding="utf-8"))


def test_sqlite_benchmark_reports_baseline_without_changing_source(
    config_file: Path, tmp_path: Path
) -> None:
    source_db = synced(config_file, [player(1001, name="Sample Player", ca=150)])
    source_db = source_db.replace(tmp_path / "synthetic source #1.db")
    stdout, report = run_benchmark(source_db, tmp_path / "benchmark", "--only", "baseline")
    assert [line for line in stdout.splitlines() if line.startswith("-- ")] == ["-- baseline"]
    present_people = len(filler()) + 1
    assert report["present_people"] == present_people
    assert set(report["variants"]) == {"baseline"}
    baseline = report["variants"]["baseline"]
    assert baseline["players"]["default (CA)"]["total"] == 1
    for query in baseline["players"].values():
        assert query["count_plan"]
        assert query["page_plan"]
        assert len(query["hash"]) == 16

    assert set(baseline["other"]) == {"dashboard counts", "review count", "review items", "gallery"}
    assert all(
        len(query["hash"]) == 16 and query["ms"] >= 0 for query in baseline["other"].values()
    )

    writes = baseline["writes_ms"]
    assert set(writes) == {
        "sync upsert",
        "classify update",
        f"upsert {present_people} with CA changed",
    }
    assert all(elapsed >= 0 for elapsed in writes.values())


def test_sqlite_benchmark_variants_keep_results_and_defer_the_page(
    config_file: Path, tmp_path: Path
) -> None:
    source_db = synced(
        config_file,
        [
            player(1001, name="Sample Player", ca=150),
            player(1002, name="Another Player", ca=150),
        ],
    )
    with closing(db.connect(source_db)) as conn:
        conn.execute("UPDATE jobs SET status = 'failed' WHERE unique_id IN (1001, 1002)")

    stdout, report = run_benchmark(source_db, tmp_path / "benchmark")
    variants = report["variants"]
    assert [line.removeprefix("-- ") for line in stdout.splitlines() if line.startswith("-- ")] == (
        list(variants)
    )
    assert list(variants) == [
        "baseline",
        "earlier proposal",
        "rank index",
        "rank index without scope",
        "club index",
        "jobs partial index",
        "rank + club indexes",
        "deferred page",
    ]
    assert "DIFFERS" not in stdout

    baseline = variants["baseline"]
    baseline_players = {
        label: (query["total"], query["hash"]) for label, query in baseline["players"].items()
    }
    baseline_other = {label: query["hash"] for label, query in baseline["other"].items()}
    for name, variant in variants.items():
        assert {
            label: (query["total"], query["hash"]) for label, query in variant["players"].items()
        } == baseline_players, name
        assert {label: query["hash"] for label, query in variant["other"].items()} == (
            baseline_other
        ), name

    baseline_review = baseline["players"]["review"]
    deferred_review = variants["deferred page"]["players"]["review"]
    assert baseline_review["total"] == 2
    assert deferred_review["count_plan"] == baseline_review["count_plan"]
    assert deferred_review["page_plan"] != baseline_review["page_plan"]
    combined = variants["rank + club indexes"]
    assert {sql.split()[2] for sql in combined["indexes"]} == {"players_rank", "players_by_club"}
    assert set(combined["create_ms"]) == {"players_rank", "players_by_club"}
    if combined["index_bytes"] is not None:
        assert set(combined["index_bytes"]) == {"players_rank", "players_by_club"}


def test_sqlite_benchmark_index_sizes_require_optional_dbstat() -> None:
    index_sizes = runpy.run_path(str(ROOT / "scripts/spikes/sqlite_indexes.py"))["index_sizes"]
    conn = Mock(spec=sqlite3.Connection)
    conn.execute.side_effect = sqlite3.OperationalError("no such table: dbstat")
    assert index_sizes(conn, ["players_rank"]) is None

    conn.execute.side_effect = sqlite3.OperationalError("database is locked")
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        index_sizes(conn, ["players_rank"])
