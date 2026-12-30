"""Measure production SQLite opens using disposable, empty databases."""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path

from kitshot.persistence import db


def timed_open(path: Path | str) -> float:
    start = time.perf_counter_ns()
    conn = db.connect(path)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    with closing(conn):
        # Verify the same fresh state on each revision outside the timed interval.
        assert db.schema_version(conn) == 43
        assert list(map(tuple, conn.execute("SELECT * FROM model_onboarding"))) == [
            (1, "new", "pending")
        ]
        assert conn.execute("SELECT pass FROM portrait_retention_backfill").fetchone()[0] == "done"
        assert conn.execute("SELECT COUNT(*) FROM careers").fetchone()[0] == 0
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    return elapsed_ms


def benchmark(samples: int) -> dict[str, list[float]]:
    results: dict[str, list[float]] = {"fresh_file": [], "fresh_memory": [], "reopen_file": []}
    with tempfile.TemporaryDirectory(prefix="kitshot-db-benchmark-") as folder:
        root = Path(folder)
        # Warm imports and both SQLite connection paths before measuring.
        timed_open(":memory:")
        timed_open(root / "warmup.db")
        for index in range(samples):
            path = root / f"sample-{index}.db"
            # Alternate the order to reduce systematic warm-cache and timing bias.
            if index % 2:
                results["fresh_memory"].append(timed_open(":memory:"))
                results["fresh_file"].append(timed_open(path))
            else:
                results["fresh_file"].append(timed_open(path))
                results["fresh_memory"].append(timed_open(":memory:"))
            results["reopen_file"].append(timed_open(path))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    result = benchmark(args.samples)
    print(
        json.dumps(
            {
                "sqlite_version": sqlite3.sqlite_version,
                "schema_version": db.LATEST_VERSION,
                "modes": {
                    mode: {
                        "samples": len(values),
                        "median_ms": statistics.median(values),
                        "times_ms": values,
                    }
                    for mode, values in result.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
