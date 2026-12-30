"""Synthetic measurements of previous-person ownership during sync preparation."""

from __future__ import annotations

import math
import tracemalloc
import weakref
from contextlib import closing
from dataclasses import replace

import pytest
from factories import ABROAD, player, snapshot
from support.sync_planning import workload

from kitshot.persistence import db
from kitshot.pipeline import reclassification, sync, sync_ingest


def _seed(conn, snap, settings):
    with db.transaction(conn):
        career, _ = sync.resolve_career(conn, snap, settings)
        run = conn.execute(
            "INSERT INTO sync_runs(career_id,started_at,save_file) VALUES (?, 'seed', 'career.fm')",
            (career.id,),
        ).lastrowid
        sync_ingest.prepare_ingest(conn, career, snap, settings).apply(conn, run)
    return replace(
        career,
        is_new=False,
        previous_managed_club_id=snap.managed_club_id,
        previous_game_date=snap.meta.game_date,
    )


def _peak(conn, career, snap, settings):
    conn.execute("BEGIN")
    tracemalloc.start()
    try:
        plan = sync_ingest.prepare_ingest(conn, career, snap, settings)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        conn.execute("ROLLBACK")
    return plan, current, peak


@pytest.mark.parametrize("size", [4096, 100_000])
def test_prepared_roster_previous_object_and_query_bound(conn, settings, monkeypatch, size):
    # Exclude snapshot construction, identity matching, classification and DB seeding.
    template = snapshot()
    snap = replace(
        template,
        players=tuple(player(10_000 + i, club_id=ABROAD) for i in range(size)),
    )
    career = _seed(conn, snap, settings)
    row_type = sync_ingest._PlayerRow
    live = peak_live = batches = roster_queries = 0

    class TrackedPrevious(row_type):
        def __new__(cls, *args):
            nonlocal live, peak_live
            obj = super().__new__(cls, *args)
            live += 1
            peak_live = max(peak_live, live)
            return obj

        def __del__(self):
            nonlocal live
            live -= 1

    def tracked_row(*args, **kwargs):
        # Stored facts are constructed positionally, incoming facts by keyword.
        return TrackedPrevious(*args) if args else row_type(**kwargs)

    def trace(sql):
        nonlocal batches, roster_queries
        if sql.startswith("SELECT ") and "FROM players" in sql:
            roster_queries += 1
        if sql.startswith("SELECT unique_id, name, birth_date, age,"):
            batches += 1

    conn.set_trace_callback(trace)
    with monkeypatch.context() as patch:
        patch.setattr(sync_ingest, "_PlayerRow", tracked_row)
        plan, _, _ = _peak(conn, career, snap, settings)
    conn.set_trace_callback(None)
    assert not plan.players and not plan.vanished
    assert live == 0
    batch_size = sync_ingest._PREVIOUS_BATCH_SIZE
    # One prior row may still be referenced by the caller's loop and club comparison.
    assert 0 < peak_live <= batch_size + 2
    assert batches == math.ceil(size / batch_size)
    assert roster_queries == batches + 1  # one narrow departure query
    actual, current, peak = _peak(conn, career, snap, settings)
    print(
        f"prepared {size}: live previous={peak_live}, batches={batches}, "
        f"roster queries={roster_queries}, traced peak={peak / 2**20:.2f} MiB, "
        f"at return={current / 2**20:.2f} MiB"
    )

    if size == 100_000:
        # Independently load the old full-roster projection, as before batching.
        # Run the same comparison on the full dictionary to measure the complete
        # preparation peak on identical data, without the ownership instrumentation.
        def full_previous(cursor, cid, uids):
            assert len(uids) == size
            return {
                r[0]: row_type(*r)
                for r in cursor.execute(
                    f"SELECT {', '.join(sync_ingest._ROSTER_FIELDS)} FROM players WHERE career_id=?",
                    (cid,),
                )
            }

        def full_comparison(cursor, cid, people, *, first_batch=None):
            if people:
                assert first_batch is not None
            for person in people:
                yield person, first_batch.get(person.unique_id)

        with monkeypatch.context() as patch:
            patch.setattr(sync_ingest, "_previous_batch", full_previous)
            patch.setattr(sync_ingest, "_PREVIOUS_BATCH_SIZE", size)
            patch.setattr(sync_ingest, "_with_previous", full_comparison)
            reference, _, reference_peak = _peak(conn, career, snap, settings)
        assert actual == reference
        assert peak < reference_peak
        print(f"full-row reference peak={reference_peak / 2**20:.2f} MiB")


def test_historical_rows_use_narrow_departure_evidence(conn, settings, monkeypatch):
    snap = replace(snapshot(), players=tuple(player(i, club_id=ABROAD) for i in range(1, 2049)))
    career = _seed(conn, snap, settings)
    conn.execute("UPDATE players SET present=0 WHERE unique_id > 1024")
    incoming = replace(snap, players=snap.players[:1])
    batch = sync_ingest._previous_batch
    row_type = sync_ingest._PlayerRow
    sizes = []
    previous_constructed = 0

    def count_rows(*args, **kwargs):
        nonlocal previous_constructed
        if args:
            previous_constructed += 1
        return row_type(*args, **kwargs)

    def measure(cursor, cid, uids):
        result = batch(cursor, cid, uids)
        sizes.append(len(result))
        return result

    monkeypatch.setattr(sync_ingest, "_previous_batch", measure)
    monkeypatch.setattr(sync_ingest, "_PlayerRow", count_rows)
    with db.transaction(conn):
        plan = sync_ingest.prepare_ingest(conn, career, incoming, settings)
    assert sizes == [1]
    assert previous_constructed == 1
    assert plan.vanished == [(career.id, uid) for uid in range(2, 1025)]
    assert not plan.stats.first_sync
    sizes.clear()
    entirely_new = replace(snap, players=(player(9999, club_id=ABROAD),))
    plan = sync_ingest.prepare_ingest(conn, career, entirely_new, settings)
    assert sizes == [0]
    assert previous_constructed == 1
    assert not plan.stats.first_sync
    assert plan.players[9999].is_newgen
    assert len(plan.vanished) == 1024


@pytest.mark.parametrize("conflicts", [1, 2])
def test_obsolete_preparation_released_before_retry_or_fallback(
    tmp_path, settings, monkeypatch, conflicts
):
    path = tmp_path / "roster.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        sync.run_sync(conn, workload("first"), settings, save_file="career.fm")
        prepare = sync.prepare_ingest
        candidates = reclassification.sync_candidates
        references = []
        edits = 0

        class TrackedPlan:
            def __init__(self, plan):
                self.plan = plan

            def __getattr__(self, name):
                return getattr(self.plan, name)

        def measure(*args, **kwargs):
            assert all(ref() is None for ref in references)
            plan = TrackedPlan(prepare(*args, **kwargs))
            references.append(weakref.ref(plan))
            return plan

        def interleave(*args, **kwargs):
            nonlocal edits
            result = candidates(*args, **kwargs)
            if edits < conflicts:
                edits += 1
                with db.transaction(other):
                    other.execute(
                        "UPDATE players SET pin='never' WHERE unique_id=?", (1000 + edits,)
                    )
            return result

        monkeypatch.setattr(sync, "prepare_ingest", measure)
        monkeypatch.setattr(reclassification, "sync_candidates", interleave)
        sync.run_sync(conn, workload("sparse"), settings, save_file="career.fm")
        assert len(references) == conflicts + 1
        assert all(ref() is None for ref in references)
        assert (
            conn.execute("SELECT COUNT(*) FROM players WHERE pin='never'").fetchone()[0]
            == conflicts
        )


def test_standalone_preparation_reads_one_snapshot(tmp_path, settings, monkeypatch):
    path = tmp_path / "coherent.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        size = sync_ingest._PREVIOUS_BATCH_SIZE + 1
        snap = replace(
            snapshot(), players=tuple(player(i, club_id=ABROAD) for i in range(1, size + 1))
        )
        career = _seed(conn, snap, settings)
        batch = sync_ingest._previous_batch
        reads = 0

        def interleave(cursor, cid, uids):
            nonlocal reads
            previous = batch(cursor, cid, uids)
            reads += 1
            if reads == 1:
                other.execute(
                    "UPDATE players SET ca=ca+1 WHERE career_id=? AND unique_id=?", (cid, size)
                )
            return previous

        monkeypatch.setattr(sync_ingest, "_previous_batch", interleave)
        plan = sync_ingest.prepare_ingest(conn, career, snap, settings)
        assert not plan.players
        assert not conn.in_transaction
        subsequent = sync_ingest.prepare_ingest(conn, career, snap, settings)
        assert set(subsequent.players) == {size}
        assert not conn.in_transaction
