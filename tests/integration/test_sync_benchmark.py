"""Real CLI + execute_sync children with only invented saves and disposable storage."""

import json
import os
import shutil
import sys

import pytest
from support.paths import ROOT

from kitshot.persistence.settings import DEFAULTS_PATH
from kitshot.platform.procs import run_quiet


def cli(*args, seed=1):
    return run_quiet(
        [sys.executable, str(ROOT / "scripts/spikes/sync_benchmark.py"), *map(str, args)],
        cwd=ROOT,
        timeout=60,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": str(seed)},
    )


def report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_serial_children_restore_baseline_and_replay_without_save(tmp_path):
    original, changed = tmp_path / "private first.fm", tmp_path / "private later.fm"
    original.write_bytes(b"3")
    changed.write_bytes(b"4")
    # The supplied changed copy has exactly the original size and timestamp.
    stamp = original.stat().st_mtime_ns
    os.utime(changed, ns=(stamp, stamp))
    assert (changed.stat().st_size, changed.stat().st_mtime_ns) == (original.stat().st_size, stamp)
    control, second = tmp_path / "a.json", tmp_path / "b.json"
    local = DEFAULTS_PATH.with_name("local.toml")
    tracked_inputs = [original, changed, DEFAULTS_PATH, *([local] if local.exists() else [])]
    before = {p: p.read_bytes() for p in tracked_inputs}
    for path, seed in ((control, 2), (second, 33)):
        proc = cli(
            "run",
            "--synthetic",
            "--snapshot",
            original,
            "--changed-snapshot",
            changed,
            "--out",
            path,
            seed=seed,
        )
        assert proc.returncode == 0, proc.stderr
    assert before == {p: p.read_bytes() for p in tracked_inputs}
    assert not list(tmp_path.glob("kitshot-sync-*"))
    data = report(control)
    rows = data["samples"]
    assert [s["case"] for s in rows] == ["first", "repeat", "changed", "replay"]
    assert [s["counts"]["queued"] for s in rows] == [3, 0, 1, 0]
    assert [s["counts"]["players"] for s in rows] == [3, 3, 4, 3]
    assert rows[2]["counts"]["new_players"] == 1
    assert len({s["pid"] for s in rows}) == 4
    assert all(s["baseline"] == rows[0]["state"] for s in rows[1:])
    assert rows[0]["input"] == rows[1]["input"] == rows[3]["input"] != rows[2]["input"]
    assert rows[1]["result"]["fields"]["snapshot"] == rows[3]["result"]["fields"]["snapshot"]
    for s in rows:
        phases = s["metrics"]["phases"]
        assert all(
            phases[k] for k in ("ingest_preparation", "writer_hold", "planning", "commit", "sync")
        )
        assert all(
            phases[k] is None
            for k in ("league_pass", "fixture_read", "people_pass", "player_read", "staff_read")
        )
        if s["case"] == "replay":
            assert phases["copy"] is phases["photo_scan"] is phases["publication"] is None
        else:
            assert all(phases[k] for k in ("copy", "photo_scan", "publication", "lock_wait"))
    text = control.read_text()
    for private in (str(tmp_path), original.name, changed.name, "Fixture Club", "Fixture 1"):
        assert private not in text
    matched = cli("compare", control, second)
    assert matched.returncode == 0, matched.stderr
    assert "Result parity passed." in matched.stdout and "median=" in matched.stdout


def test_pair_measures_explicit_candidate_and_reports_actual_changed_field(tmp_path):
    # Keep the parent checkout on PYTHONPATH as happens in an isolated gate. The
    # candidate must import this deliberately changed checkout in its own processes.
    candidate = tmp_path / "variant"
    shutil.copytree(
        ROOT / "src" / "kitshot",
        candidate / "src" / "kitshot",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    record = candidate / "src" / "kitshot" / "core" / "records.py"
    source = record.read_text()
    hook = 'object.__setattr__(self, "domestic", read_domestic)'
    assert source.count(hook) == 1
    record.write_text(
        source.replace(
            hook,
            hook + "\n        from dataclasses import replace\n"
            '        object.__setattr__(self, "players", tuple(replace(p, ca=p.ca+1) for p in self.players))',
        )
    )
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    proc = cli(
        "run",
        "--out",
        a,
        "--paired-out",
        b,
        "--paired-python",
        sys.executable,
        "--paired-root",
        candidate,
        "--candidate-first",
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    left, right = report(a), report(b)
    assert left["source_sha256"] != right["source_sha256"]
    assert [left["order"], right["order"]] == [1, 0]
    assert [s["baseline"] for s in left["samples"]] == [s["baseline"] for s in right["samples"]]
    compared = cli("compare", a, b)
    assert compared.returncode == 1, compared.stderr
    assert "first.snapshot.players.ca" in compared.stdout
    assert "median=" not in compared.stdout
    assert str(tmp_path) not in compared.stdout


@pytest.mark.parametrize("failure", ["missing", "protected", "existing", "timeout"])
def test_cli_fails_before_writing_or_marks_failed_child(tmp_path, failure):
    out = tmp_path / "report.json"
    args = []
    if failure == "missing":
        args = ["--snapshot", tmp_path / "private missing.fm"]
    if failure == "protected":
        (tmp_path / "games").mkdir()
        out = tmp_path / "games" / "report.json"
    if failure == "existing":
        out.write_bytes(b"keep existing")
    if failure == "timeout":
        args = ["--timeout", "0.000001"]
    proc = cli("run", "--out", out, *args)
    assert proc.returncode != 0
    assert str(tmp_path) not in proc.stdout + proc.stderr
    if failure == "existing":
        assert out.read_bytes() == b"keep existing"
    elif failure == "timeout":
        failed = report(out)
        assert failed["failures"] == [{"case": "first", "status": "timeout"}]
        compared = cli("compare", out, out)
        assert compared.returncode != 0 and "median=" not in compared.stdout
    else:
        assert not out.exists()
    assert not list(out.parent.glob("kitshot-sync-*"))


def test_real_reader_phase_hooks_and_cleanup(monkeypatch):
    from contextlib import ExitStack

    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_benchmark as bench

    class Raw:
        def players(self):
            return [1]

        def fixtures(self):
            return []

        def staff(self):
            return [3]

    def fake_open(self, path, library, reader, read):
        return read(Raw())

    adapter = bench.fmsave_source.FmsaveDataSource
    monkeypatch.setattr(adapter, "_pass", fake_open)
    measured = bench.Collector()
    with ExitStack() as stack:
        bench.instrument(stack, measured, {})
        source = adapter()
        with measured.phase("sync"):
            assert source._pass(None, None, None, lambda save: save.fixtures()) == []
            assert source._pass(None, None, None, lambda save: (save.players(), save.staff())) == (
                [1],
                [3],
            )
    phases = measured.metrics()["phases"]
    for name in ("league_pass", "people_pass", "fixture_read", "player_read", "staff_read"):
        assert phases[name]["calls"] == 1
    assert adapter._pass is fake_open


def test_normalization_preserves_actual_db_values_and_pack_mappings(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_benchmark as b

    db = tmp_path / "bench.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, created_at TEXT, reason TEXT)")
        conn.execute("INSERT INTO jobs VALUES(1,'yesterday','reason')")
        conn.commit()
        baseline = b.database_state(db, tmp_path)
        conn.execute("UPDATE jobs SET created_at='today'")
        conn.commit()
        assert b.database_state(db, tmp_path) == baseline
        conn.execute("UPDATE jobs SET reason='changed'")
        conn.commit()
        assert b.database_state(db, tmp_path) != baseline
    mapping = tmp_path / "fm" / "graphics" / "kitshot" / "fixture" / "config.xml"
    mapping.parent.mkdir(parents=True)
    mapping.write_text('<list><record from="7" to="graphics/pictures/person/7/portrait"/></list>')
    a = b.pack_state(tmp_path)
    mapping.write_text(mapping.read_text().replace("person/7/", "person/r-7/"))
    assert b.pack_state(tmp_path) != a


def test_pair_observes_candidate_gc_only_during_load(tmp_path, monkeypatch):
    monkeypatch.setenv("KITSHOT_BENCH_SYNC_GC", "bounded")
    a, b = tmp_path / "control.json", tmp_path / "candidate.json"
    done = cli(
        "run",
        "--out",
        a,
        "--paired-python",
        sys.executable,
        "--paired-root",
        ROOT,
        "--paired-out",
        b,
        "--paired-gc",
        "bounded",
    )
    assert done.returncode == 0, (done.stdout, done.stderr)
    for data, policy in ((report(a), "default"), (report(b), "bounded")):
        assert data["gc_policy"] == policy
        for sample in data["samples"]:
            measured = sample["load"]
            if sample["case"] == "replay":
                assert measured is None
                continue
            before = measured["thresholds_before"]
            during = measured["thresholds_during"]
            assert measured["thresholds_after"] == before
            assert 0 < measured["elapsed_ns"] <= sample["lifetime"]["sync_ns"]
            if policy == "bounded":
                assert during[0] > before[0] and during[1:] == before[1:]
                assert measured["gc"][2]["count"] >= 1 and measured["gc"][2]["elapsed_ns"] > 0
            else:
                assert during == before
    compared = cli("compare", a, b)
    assert compared.returncode == 0 and "baseline=default, candidate=bounded" in compared.stdout


def test_benchmark_uses_the_snapshot_actually_ingested_and_replayed(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_benchmark as bench

    names = []

    def reader(self, path):
        names.append(path.name)
        snapshot = bench.synthetic(path)
        name = path.name if path.name.startswith("kitshot-") else "meaningful-reader-name.fm"
        return replace(snapshot, meta=replace(snapshot.meta, file_name=name))

    monkeypatch.setattr(bench.fmsave_source.FmsaveDataSource, "load", reader)
    fields = []
    for case in ("one", "two", "meaningful"):
        root = tmp_path / case
        root.mkdir()
        config = bench.write_config(root)
        source = root / "input" / "career.fm"
        source.parent.mkdir()
        source.write_bytes(b"3")
        if case != "meaningful":
            copies = bench.settings.load_paths(config).snapshots_dir
            copies.mkdir(parents=True)
            (copies / source.name).write_bytes(b"unmanaged")
        result = bench.child(root, bench.FIRST, "local", bench.CLOCK())
        expected = bench.synthetic(source)
        expected = replace(
            expected,
            meta=replace(
                expected.meta,
                file_name="career.fm" if case != "meaningful" else "meaningful-reader-name.fm",
            ),
        )
        fields.append(result["result"]["fields"]["snapshot"])
        assert fields[-1] == bench.fingerprint(expected)
        with (root / "snapshot.bin").open("rb") as stream:
            assert bench.SnapshotReader(stream).load() == expected
    assert names[0] != names[1] and all(n.startswith("kitshot-") for n in names[:2])
    assert names[2] == "career.fm" and fields[0] == fields[1]
    assert {k for k in fields[0] if fields[2][k] != fields[0][k]} == {"$.meta.file_name"}


def test_restored_repeat_reuses_the_owned_copy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_benchmark as bench

    config = bench.write_config(tmp_path)
    paths = bench.settings.load_paths(config)
    save = tmp_path / "input" / "career.fm"
    save.parent.mkdir()
    save.write_bytes(b"3")
    bench.child(tmp_path, bench.FIRST, "synthetic", bench.CLOCK())
    (paths.snapshots_dir / "unmanaged.fm").write_bytes(b"private test fixture")
    committed = tmp_path / "committed"
    committed.mkdir()
    paths.data_dir.rename(committed / "state")
    bench.restore(tmp_path, True, bench.file_hash(save))
    managed = bench.op.snapshots_io.read_manifest(paths.data_dir / "snapshots-manifest.json")
    assert set(managed) == {save.name}
    assert managed[save.name].matches((paths.snapshots_dir / save.name).lstat())
    assert managed[save.name].source == str(save.resolve())
    assert (paths.snapshots_dir / "unmanaged.fm").read_bytes() == b"private test fixture"
    monkeypatch.setattr(
        bench.op.snapshots_io,
        "_copy_if_stable",
        lambda *_: pytest.fail("unchanged save was copied"),
    )
    bench.child(tmp_path, "repeat", "synthetic", bench.CLOCK())

    # Even in-place corruption with the original size/mtime must not be accepted
    # as an unchanged repeat. No real save or production manifest is touched.
    sealed = committed / "state" / "snapshots" / save.name
    mtime = sealed.stat().st_mtime_ns
    sealed.write_bytes(b"4")
    os.utime(sealed, ns=(mtime, mtime))
    with pytest.raises(ValueError, match="committed snapshot bytes changed"):
        bench.restore(tmp_path, True, bench.file_hash(save))


def test_unexpected_same_metadata_change_to_staged_input_is_rejected(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import sync_benchmark as bench

    source = tmp_path / "original.fm"
    source.write_bytes(b"3")
    expected = bench.file_hash(source)
    stamp = source.stat().st_mtime_ns
    source.write_bytes(b"4")
    os.utime(source, ns=(stamp, stamp))
    with pytest.raises(ValueError, match="staged input bytes changed"):
        bench.stage_input(source, tmp_path / "stage.fm", expected, expected)
