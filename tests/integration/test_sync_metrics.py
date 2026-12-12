"""Contracts for the benchmark clock, OS counters and parent-observed process status."""

import gc
from copy import deepcopy

import pytest
from support.paths import ROOT


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_metrics

    return sync_metrics


def sample_with_phases(m):
    ticks = iter([10, 11, 14, 15, 17, 18, 19, 25])
    rss = iter(range(8))
    collect = m.Collector(
        lambda: next(ticks),
        lambda: {
            "rss_bytes": next(rss),
            "peak_working_set_bytes": None,
            "private_commit_bytes": None,
        },
    )
    with collect.phase("sync"):
        with collect.phase("lock_wait"):
            pass
        with collect.phase("writer_hold"), collect.phase("commit"):
            pass
    return {
        "status": "ok",
        "exit_code": 0,
        "metrics": collect.metrics(),
        "lifetime": m.lifetime(1, 4, 10, 25, 90, 101),
    }


def test_nested_timing_and_boundaries(metrics):
    sample = sample_with_phases(metrics)
    assert sample["lifetime"] == {
        "launch_ns": 3,
        "setup_ns": 6,
        "sync_ns": 15,
        "hash_ns": 65,
        "exit_ns": 11,
        "child_ns": 100,
    }
    phases = sample["metrics"]["phases"]
    assert phases["lock_wait"]["exclusive_ns"] == 3
    assert phases["writer_hold"] == {"calls": 1, "inclusive_ns": 4, "exclusive_ns": 3}
    assert phases["commit"]["exclusive_ns"] == 1
    assert phases["sync"]["exclusive_ns"] == 8
    assert sum(row["exclusive_ns"] for row in phases.values() if row) == 15
    assert phases["league_pass"] is None
    event = sample["metrics"]["events"][-1]
    assert [event[k]["rss_bytes"] for k in ("before", "after")] == [0, 7]
    assert event["after"]["private_commit_bytes"] is None
    metrics.validate_sample(sample)


@pytest.mark.parametrize(
    "damage", ["timeout", "crash", "no_gc", "unfinished", "inflated", "clock", "rss"]
)
def test_unusable_samples_fail_closed(metrics, damage):
    s = deepcopy(sample_with_phases(metrics))
    match damage:
        case "timeout":
            s["status"] = "timeout"
        case "crash":
            s["exit_code"] = -9
        case "no_gc":
            s["metrics"]["gc"].pop()
        case "unfinished":
            s["metrics"]["events"].pop()
        case "inflated":
            s["metrics"]["events"][-1]["exclusive_ns"] += 1
        case "clock":
            s["lifetime"]["child_ns"] -= 1
        case "rss":
            del s["metrics"]["events"][0]["after"]["rss_bytes"]
    with pytest.raises(ValueError):
        metrics.validate_sample(s)


def test_gc_removes_callback_on_exception_and_times_each_generation(metrics):
    before = list(gc.callbacks)
    ticks = iter((1, 3, 4, 10, 12, 25))
    c = metrics.Collector(clock=lambda: next(ticks))
    # Invoke deterministic callbacks with automatic collection suspended for this test.
    enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(RuntimeError), c.observe_gc():
            for gen in range(3):
                gc.callbacks[-1]("start", {"generation": gen})
                gc.callbacks[-1]("stop", {"generation": gen})
            raise RuntimeError
    finally:
        if enabled:
            gc.enable()
    assert gc.callbacks == before
    assert c.gc_stats == [{"count": 1, "elapsed_ns": n} for n in (2, 6, 13)]


def test_invalid_lifetime(metrics):
    with pytest.raises(ValueError):
        metrics.lifetime(2, 1, 3, 4, 5, 6)


def test_memory_has_only_process_scoped_byte_counters(metrics):
    snapshot = metrics.process_memory()
    assert set(snapshot) == set(metrics.MEMORY)
    assert all(v is None or isinstance(v, int) and v > 0 for v in snapshot.values())


def test_peak_private_is_opt_in_and_platform_scoped(metrics):
    ordinary = metrics.process_memory()
    expanded = metrics.process_memory(peak_private=True)
    assert set(ordinary) == set(metrics.MEMORY)
    assert set(expanded) == set(ordinary) | {"peak_private_commit_bytes"}
    if metrics.os.name == "nt":
        assert expanded["peak_private_commit_bytes"] >= expanded["private_commit_bytes"] > 0
    else:
        assert expanded["peak_private_commit_bytes"] is None
