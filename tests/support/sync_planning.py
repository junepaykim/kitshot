"""Synthetic post-parse sync workloads and a full-roster reference for parity and cost tests."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from unittest.mock import patch

from factories import ABROAD, MANUAL, MY_CLUB, NEWGEN, RIVAL, player, snapshot, staff_member

from kitshot.core.planner import Plan
from kitshot.core.records import Snapshot
from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import db, jobs, league_stats, publication
from kitshot.persistence.settings import set_overrides
from kitshot.pipeline import reclassification, sync


def workload(case: str, size: int = 96) -> Snapshot:
    """One existing person, league youth, own-club staff, and a larger unrelated population."""
    roster = [
        player(1001, ca=135),
        player(1002, ca=133),
        player(NEWGEN + 1, club_id=RIVAL, ca=90, pa=152),
        player(NEWGEN + 2, club_id=ABROAD, ca=165, pa=185),
        *(player(10000 + i, club_id=ABROAD, ca=63 + i % 7) for i in range(size)),
    ]
    staff = [staff_member(8001, human=True), staff_member(8002, job="coach")]
    if case in {"first", "unchanged"}:
        return snapshot(roster, staff=staff)
    if case == "sparse":
        roster[0] = replace(roster[0], club_id=RIVAL, loan_parent_club_id=MY_CLUB)
        del roster[1]
        roster.append(player(NEWGEN + 3, age=16, join=date(2026, 4, 1)))
        return snapshot(
            roster,
            staff_read=False,
            media_read=False,
            competitions_read=False,
            game_date=date(2026, 4, 1),
        )
    if case == "full":
        return snapshot(
            [replace(p, ca=p.ca + 1) for p in roster],
            managed=RIVAL,
            staff=staff,
            game_date=date(2025, 8, 1),
        )
    raise ValueError(case)


@contextmanager
def paired_databases(directory, config, *, populated, decorate=None):
    with (
        closing(db.connect(directory / "actual.db")) as actual,
        closing(db.connect(directory / "reference.db")) as expected,
    ):
        settings = set_overrides(actual, MANUAL, config)
        if populated:
            sync.run_sync(
                actual,
                workload("first"),
                settings,
                save_file="career.fm",
                photos=PhotoScan(
                    {"configs": []}, PhotoIndex(frozenset({10003}), frozenset({10004}))
                ),
            )
            publication.mark_pending(actual)
        if decorate:
            decorate(actual)
        actual.backup(expected)
        yield actual, expected, settings


@dataclass
class Work:
    roster_queries: Counter[str] = field(default_factory=Counter)
    roster_rows: Counter[str] = field(default_factory=Counter)
    roster_cells: Counter[str] = field(default_factory=Counter)
    classified: Counter[str] = field(default_factory=Counter)
    write_statements: Counter[str] = field(default_factory=Counter)


@dataclass
class Result:
    report: sync.SyncReport
    actions: Plan
    tables: dict[str, list[tuple]]
    work: Work


def database_state(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    """All application tables, every column. Integer IDs keep physical job insertion order."""
    result = {}
    for (table,) in conn.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ):
        width = len(conn.execute(f'SELECT * FROM "{table}" LIMIT 0').description)
        order = ", ".join(str(i) for i in range(1, width + 1))
        result[table] = list(map(tuple, conn.execute(f'SELECT * FROM "{table}" ORDER BY {order}')))
    return result


def assert_equivalent(expected: Result, actual: Result) -> None:
    assert actual.actions == expected.actions, "ordered job actions"
    assert actual.report == expected.report, "sync report and queue preview"
    assert actual.tables.keys() == expected.tables.keys()
    for table in expected.tables:
        assert actual.tables[table] == expected.tables[table], table


_SYNC_WRITE = re.compile(
    r"\s*(?:(?:insert(?:\s+or\s+\w+)?|replace)\s+into|update(?:\s+or\s+\w+)?|delete\s+from)"
    r"\s+(?P<table>\w+)\b",
    re.IGNORECASE,
)


class _WriteCountingCursor(sqlite3.Cursor):
    writes: Counter[str]

    def execute(self, sql, parameters=(), /):
        result = super().execute(sql, parameters)
        if match := _SYNC_WRITE.match(sql):
            self.writes[match["table"].lower()] += 1
        return result

    def executemany(self, sql, parameters, /):
        match = _SYNC_WRITE.match(sql)
        if not match:
            return super().executemany(sql, parameters)
        table = match["table"].lower()

        def count_completed():
            for values in parameters:
                yield values
                # SQLite requests the next set only after the previous execution succeeds.
                self.writes[table] += 1

        return super().executemany(sql, count_completed())


class WriteCountingConnection:
    """Use real SQLite cursors, counting each completed sync DML execution at the caller boundary.

    SQLite trace callbacks repeat the outer SQL for each trigger program. The cursor instead
    sees one execute call, or one parameter set per execution of an executemany batch.
    """

    def __init__(self, connection, writes):
        self.connection = connection

        self.writes = writes

    def cursor(self):
        cursor = self.connection.cursor(factory=_WriteCountingCursor)
        cursor.writes = self.writes
        return cursor

    def execute(self, sql, parameters=(), /):
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql, parameters, /):
        return self.cursor().executemany(sql, parameters)

    def __getattr__(self, name):
        return getattr(self.connection, name)


def compare_run(conn, snap, settings, *, reference=False, **kwargs) -> Result:
    """The reference always calls the production full-plan fallback on all post-ingest rows.

    Count the result rows and projected columns of roster SELECTs inside their original
    transaction. The read-only probes use the same connection and snapshot, including
    changes already written during this sync. Counts are deterministic, independent of time.
    """
    work = Work()
    phase = "other"
    actions = Plan()
    probe_error = []
    probing = False

    def trace(sql):
        nonlocal probing
        if probing:
            return
        normal = " ".join(sql.lower().split())
        if not normal.startswith(("select ", "with ")) or not re.search(
            r"\b(?:from|join) players\b", normal
        ):
            return
        probing = True
        try:
            wrapped = "SELECT * FROM (" + sql + ") LIMIT 0"
            width = len(conn.execute(wrapped).description)
            count = conn.execute("SELECT COUNT(*) FROM (" + sql + ")").fetchone()[0]
            work.roster_queries[phase] += 1
            work.roster_rows[phase] += count
            work.roster_cells[phase] += width * count
        except sqlite3.Error as exc:
            # Exceptions raised inside sqlite's trace callback do not propagate.
            probe_error.append(exc)
        finally:
            probing = False

    def in_phase(name, function):
        def measured(*args, **kw):
            nonlocal phase
            prior, phase = phase, name
            try:
                return function(*args, **kw)
            finally:
                phase = prior

        return measured

    classify = reclassification.classify

    def count_classifications(*args, **kw):
        work.classified[phase] += 1
        return classify(*args, **kw)

    full_plan = lambda con, current, prepared, *_: reclassification.classify_and_plan(
        con, prepared.career_id, current
    )
    plan_ingested = full_plan if reference else sync._plan_ingested

    def plan(*args):
        nonlocal actions
        result = plan_ingested(*args)
        actions = result.plan
        return result

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(jobs, "now", return_value="2026-06-01T12:00:00+00:00"))
        hooks.enter_context(patch.object(reclassification, "classify", count_classifications))
        for owner, attr, stage, function in (
            (sync, "prepare_ingest", "prepare", sync.prepare_ingest),
            (
                reclassification,
                "sync_candidates",
                "candidates",
                (lambda *_: None) if reference else reclassification.sync_candidates,
            ),
            (sync, "_plan_ingested", "plan", plan),
            (sync, "_counts", "counts", sync._counts),
            (league_stats, "collect", "league", league_stats.collect),
        ):
            hooks.enter_context(patch.object(owner, attr, in_phase(stage, function)))
        conn.set_trace_callback(trace)
        try:
            report = sync.run_sync(
                WriteCountingConnection(conn, work.write_statements),
                snap,
                settings,
                save_file="career.fm",
                **kwargs,
            )
        finally:
            conn.set_trace_callback(None)
    if probe_error:
        raise probe_error[0]
    return Result(report, actions, database_state(conn), work)
