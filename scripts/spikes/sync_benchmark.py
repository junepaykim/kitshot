"""Isolated, serial CPU sync benchmark. See the sync performance research note for examples."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack, closing, contextmanager
from copy import copy
from dataclasses import replace
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sync_metrics import VERSION, Collector, lifetime, process_memory, validate_report
from sync_parity import compare_reports, fingerprint, result_digests

from kitshot.core import leagues, records
from kitshot.datasource import fmsave_source
from kitshot.locations import PROJECT_ROOT
from kitshot.persistence import settings
from kitshot.pipeline import sync
from kitshot.pipeline import sync_operation as op
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.procs import run_quiet
from kitshot.runtime.contracts import SYNCED, SyncRequest

SCRIPT = Path(__file__).resolve()
CLOCK = time.perf_counter_ns
FIRST = "first"
REPLAY = "replay"
STAMPS = {
    "careers": {"created_at", "updated_at"},
    "sync_runs": {"started_at", "finished_at"},
    "jobs": {"created_at", "updated_at"},
    "photo_scan": {"scanned_at", "changed_at"},
}
FIXED_MTIME = 1_700_000_000


def safe_output(out: Path, protected: list[Path]) -> Path:
    """A fresh JSON in an existing directory; check lexical and physical FM/data roots."""
    if out.suffix.lower() != ".json" or out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("output must be a new JSON file in an existing directory")
    for root in protected:
        require_outside_fm(root, out)
    for folder in (out.absolute(), out.resolve()):
        if any(
            p.name.casefold() in {"games", "graphics", "football manager 27", "fm_data"}
            or (p / "facegen.db").exists()
            or (p / "fm_Data").is_dir()
            or (p / "games").is_dir()
            and (p / "graphics").is_dir()
            for p in folder.parents
        ):
            raise ValueError("protected output directory")
    return out.resolve()


def protected_roots() -> list[Path]:
    values, _, _ = settings._load_defaults(None, detect=False)
    return [
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "config",
        *(PROJECT_ROOT / v for k, v in values.items() if k.startswith("paths.") and v),
    ]


def write_config(root: Path) -> Path:
    conf = root / "defaults.toml"
    shutil.copyfile(settings.DEFAULTS_PATH, conf)
    paths = {
        "fm_user_dir": "fm",
        "fm_install_dir": "install",
        "fm_cloud_dir": "cloud",
        "data_dir": "state",
    }
    (root / "local.toml").write_text(
        "[paths]\n"
        + "".join(
            f"{key} = {json.dumps(str(root / value), ensure_ascii=False)}\n"
            for key, value in paths.items()
        ),
        encoding="utf-8",
    )
    return conf


def synthetic(path: Path) -> records.Snapshot:
    size = int(path.read_bytes())
    if not 1 <= size <= 10000:
        raise ValueError("synthetic fixture size must be 1 to 10000")
    players = tuple(
        records.PlayerRecord(
            unique_id=2_100_000_000 + i,
            name=f"Fixture {i}",
            birth_date=date(2008, 1, 1),
            age=18,
            ca=135,
            pa=155,
            height_cm=180,
            club_id=1,
            loan_parent_club_id=None,
            home_grown_club_ids=(),
            club_join_date=None,
            is_goalkeeper=False,
            strength=12,
        )
        for i in range(size)
    )
    return records.Snapshot(
        records.SaveMeta("FM27", "synthetic", True, date(2026, 8, 1), "fixture", path.name),
        1,
        {1: records.ClubRecord(1, "Fixture Club", records.Gender.MEN, 1)},
        players,
        league_tables=(records.LeagueTableRecord(7, (1,)),),
    )


class SnapshotReader(pickle.Unpickler):
    """Only replay the snapshot generated in this invocation's private temporary directory."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("datetime", "date"):
            return date
        for source in (records, leagues):
            cls = getattr(source, name, None)
            if source.__name__ == module and isinstance(cls, type) and cls.__module__ == module:
                return cls
        raise ValueError("unsupported snapshot replay record")


def instrument(stack: ExitStack, metrics: Collector, captured: dict) -> None:
    def timed(module, attr, phase, capture=None):
        original = getattr(module, attr)

        def call(*args, **kw):
            with metrics.phase(phase):
                result = original(*args, **kw)
            if capture:
                capture(result)
            return result

        stack.enter_context(patch.object(module, attr, call))

    run_sync = op.run_sync

    def measured_sync(conn, snapshot, *args, **kwargs):
        # execute_sync can rename a collision-safe reader copy back to the real
        # source name. Replay and compare exactly what enters the production sync.
        captured["snapshot"] = snapshot
        return run_sync(conn, snapshot, *args, **kwargs)

    stack.enter_context(patch.object(op, "run_sync", measured_sync))
    timed(op.snapshots_io, "copy_snapshot", "copy")
    timed(op.photos, "scan", "photo_scan")
    timed(sync, "prepare_ingest", "ingest_preparation")
    timed(
        sync, "_plan_ingested", "planning", lambda result: captured.setdefault("plan", result.plan)
    )
    timed(op, "publish_active", "publication")
    for name in (
        "convert_players",
        "convert_clubs",
        "convert_staff",
        "convert_fixtures",
        "convert_league_tables",
        "convert_media",
        "convert_outlets",
    ):
        timed(fmsave_source, name, "conversion")

    passes = iter(("league_pass", "people_pass"))
    original_pass = fmsave_source.FmsaveDataSource._pass

    def measured_pass(self, path, library, reader, read):
        def read_timed(save):
            # Decorate calls made by this adapter; the reader may call its own cached methods.
            class Proxy:
                def __getattr__(self, key):
                    method = getattr(save, key)
                    phase = {
                        "players": "player_read",
                        "fixtures": "fixture_read",
                        "staff": "staff_read",
                    }.get(key)
                    if phase is None:
                        return method

                    def call(*args, **kwargs):
                        with metrics.phase(phase):
                            return method(*args, **kwargs)

                    return call

            return read(Proxy())

        with metrics.phase(next(passes)):
            return original_pass(self, path, library, reader, read_timed)

    stack.enter_context(patch.object(fmsave_source.FmsaveDataSource, "_pass", measured_pass))

    original_lock, original_transaction = op.file_lock, sync.transaction

    @contextmanager
    def lock(*args, **kw):
        with ExitStack() as held:
            with metrics.phase("lock_wait"):
                result = held.enter_context(original_lock(*args, **kw))
            yield result

    @contextmanager
    def transaction(*args, **kw):
        tx = original_transaction(*args, **kw)
        with metrics.phase("lock_wait"):
            result = tx.__enter__()
        with metrics.phase("writer_hold"):
            try:
                yield result
            except BaseException:
                if not tx.__exit__(*sys.exc_info()):
                    raise
            else:
                with metrics.phase("commit"):
                    tx.__exit__(None, None, None)

    stack.enter_context(patch.object(op, "file_lock", lock))
    stack.enter_context(patch.object(sync, "transaction", transaction))


def normalize_text(value: str, root: Path) -> str:
    return value.replace(str(root), "<work>").replace(root.as_posix(), "<work>")


def column_value(table: str, col: str, value: Any, root: Path) -> Any:
    if value is None:
        return None
    if col in STAMPS.get(table, ()):
        return "<timestamp>"
    if isinstance(value, bytes):
        return {"blob_sha256": hashlib.sha256(value).hexdigest()}
    if not isinstance(value, str):
        return value
    if table == "photo_scan" and col in {"warnings", "state"}:
        value = json.loads(value)
        if col == "warnings":
            return [normalize_text(warning, root) for warning in value]
        for k in ("roots", "native_source"):
            if k in value:
                value[k] = [normalize_text(v, root) if isinstance(v, str) else v for v in value[k]]
        for item in value.get("folders", {}).values():
            for k in ("mtime", "file_id"):
                if k in item:
                    item[k] = "<filesystem>"
        return value
    return normalize_text(value, root)


def database_state(path: Path, root: Path) -> dict[str, str]:
    """Hash every column of every table in deterministic row order, one row at a time."""
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        result = {}
        for table in tables:
            if not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", table):
                raise ValueError("unsupported table name")
            info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            columns = [r[1] for r in info]
            pk = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]
            order = ", ".join('"' + c.replace('"', '""') + '"' for c in (pk or columns))
            h = hashlib.sha256(json.dumps(columns).encode())
            for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY {order}'):
                vals = [
                    column_value(table, col, v, root) for col, v in zip(columns, row, strict=True)
                ]
                h.update(
                    json.dumps(
                        vals, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                    + b"\n"
                )
            result[table] = h.hexdigest()
        return result


def pack_state(root: Path) -> dict[str, list]:
    pack = root / "fm" / "graphics" / "kitshot"
    return {
        p.relative_to(pack).as_posix(): [
            sorted(node.attrib.items()) for node in ET.parse(p).iter("record")
        ]
        for p in sorted(pack.rglob("config.xml"))
    }


def info() -> dict:
    from importlib.util import find_spec

    expected = os.environ.get("KITSHOT_BENCH_SOURCE")
    package = Path(records.__file__).resolve().parents[1]
    if expected and package != Path(expected).resolve() / "src" / "kitshot":
        raise ValueError("child imported an unexpected Kitshot")
    code = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        code.update(source.relative_to(package).as_posix().encode() + b"\0")
        code.update(bytes.fromhex(file_hash(source)))
    revision = "unknown"
    if shutil.which("git"):
        git = run_quiet(
            ["git", "rev-parse", "HEAD"], cwd=package, timeout=10, capture_output=True, text=True
        )
        if git.returncode == 0:
            revision = git.stdout.strip()
    return {
        "gc_policy": os.environ.get("KITSHOT_BENCH_SYNC_GC", "default"),
        "platform": platform.system() + "-" + platform.machine(),
        "interpreter": platform.python_implementation() + " " + platform.python_version(),
        "reader": metadata.version("fmsave"),
        "extension": metadata.version("kitshot-native") if find_spec("kitshot_native") else None,
        "revision": revision,
        "source_sha256": code.hexdigest(),
    }


def child(root: Path, case: str, mode: str, ready: int) -> dict:
    conf, save, replay = root / "defaults.toml", root / "input" / "career.fm", root / "snapshot.bin"
    paths = settings.load_paths(conf)
    captured = {}
    metrics = Collector()
    snap = None
    if case == REPLAY:
        with replay.open("rb") as file:
            snap = SnapshotReader(file).load()
        if not isinstance(snap, records.Snapshot):
            raise ValueError("invalid snapshot replay")

    class Source:
        def load(self, copy):
            captured["thresholds"] = gc.get_threshold()
            captured["enabled"] = gc.isenabled()
            return (
                synthetic(copy)
                if mode == "synthetic"
                else fmsave_source.FmsaveDataSource().load(copy)
            )

    class MeasuredSource:
        def load(self, path):
            source = Source()
            if os.environ.get("KITSHOT_BENCH_SYNC_GC") == "bounded":
                from kitshot.runtime.sync_process import BoundedGCSource

                source = BoundedGCSource(source)
            before = gc.get_threshold()
            enabled = gc.isenabled()
            stats = [dict(row) for row in metrics.gc_stats]
            start = CLOCK()
            snapshot = source.load(path)
            elapsed = CLOCK() - start
            captured["load"] = {
                "elapsed_ns": elapsed,
                "thresholds_before": before,
                "enabled_before": enabled,
                "enabled_during": captured.pop("enabled"),
                "enabled_after": gc.isenabled(),
                "thresholds_during": captured.pop("thresholds"),
                "thresholds_after": gc.get_threshold(),
                "gc": [
                    {k: row[k] - prior[k] for k in row}
                    for row, prior in zip(metrics.gc_stats, stats, strict=True)
                ],
            }
            return snapshot

    with ExitStack() as stack:
        instrument(stack, metrics, captured)
        if case == REPLAY:
            conn = stack.enter_context(closing(op.db.connect(paths.db_path)))
            initial = settings.load_settings(conn, conf)
        with metrics.observe_gc(), metrics.phase("sync"):
            if case == REPLAY:
                report = sync.run_sync(
                    conn,
                    snap,
                    initial,
                    save_file="career.fm",
                    save_mtime=FIXED_MTIME,
                    trigger="benchmark",
                    preview=0,
                    read_settings=lambda: settings.load_settings(conn, conf),
                )
                numbers, warnings = op.sync_numbers(report), report.warnings
            else:
                result = op.execute_sync(
                    SyncRequest(str(paths.db_path), str(conf), str(save), "benchmark"),
                    MeasuredSource,
                )
                if result.outcome != SYNCED or result.error:
                    raise ValueError("sync failed")
                numbers, warnings = result.numbers, result.warnings
    peak_private = process_memory(peak_private=True)["peak_private_commit_bytes"]
    if case != REPLAY:
        snap = captured["snapshot"]
    if case == FIRST:
        with replay.open("wb") as file:
            pickle.dump(snap, file, protocol=5)
    normalized = tuple(normalize_text(w, root) for w in snap.meta.warnings)
    if normalized != snap.meta.warnings:
        # Do not run the variant's Snapshot.__post_init__ again during comparison.
        snap = copy(snap)
        object.__setattr__(snap, "meta", replace(snap.meta, warnings=normalized))
    state = database_state(paths.db_path, root)
    digests = result_digests(
        snapshot=snap,
        database=state,
        queue=captured["plan"],
        sync_counts=numbers,
        warnings=tuple(normalize_text(w, root) for w in warnings),
        pack=pack_state(root),
    )
    event = metrics.events[-1]
    return {
        "load": captured.get("load"),
        "sync_peak_private_commit_bytes": peak_private,
        "result": digests,
        "metrics": metrics.metrics(),
        "state": fingerprint(state)["$"],
        "counts": {
            "players": len(snap.players),
            "staff": len(snap.staff),
            "media": len(snap.media),
            "warnings": len(warnings),
            **numbers,
        },
        "marks": [ready, event["start_ns"], event["end_ns"], CLOCK()],
        "pid": os.getpid(),
        "post_hash_memory": process_memory(),
    }


def spawn(python: str, root: Path, case: str, mode: str, timeout: float, env: dict) -> dict:
    launch = CLOCK()
    try:
        proc = run_quiet(
            [python, str(SCRIPT), "_child", case, mode],
            cwd=root,
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            input=root.name + "\n",
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "case": case, "exit_code": None}
    end = CLOCK()
    if proc.returncode:
        return {"status": "crashed", "case": case, "exit_code": proc.returncode}
    try:
        data = json.loads(proc.stdout)
        data["lifetime"] = lifetime(launch, *data.pop("marks"), end)
        return {**data, "case": case, "exit_code": 0, "status": "ok"}
    except (KeyError, TypeError, ValueError):
        return {"status": "partial", "case": case, "exit_code": 0}


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stage_input(source: Path, save: Path, expected_hash: str, control_hash: str) -> None:
    shutil.copyfile(source, save)
    if file_hash(save) != expected_hash:
        raise ValueError("staged input bytes changed")
    # The production reader reuses size/mtime-matched managed snapshots. Give
    # different content a distinct stable signature even at identical size.
    mtime = FIXED_MTIME + (2 if expected_hash != control_hash else 0)
    os.utime(save, (mtime, mtime))


def restore(root: Path, baseline: bool, control_hash: str) -> None:
    for name in ("state", "fm"):
        destination = root / name
        if destination.exists():
            shutil.rmtree(destination)
        source = root / "committed" / name
        if baseline and source.exists():
            shutil.copytree(source, destination)

    if not baseline:
        return
    source = root / "committed" / "state"
    destination = root / "state"
    manifest = "snapshots-manifest.json"
    managed = op.snapshots_io.read_manifest(source / manifest)
    if not managed:
        return
    # The sealed seed retains its inode, whereas copytree creates a different one.
    # Rebind only proven managed files; never adopt a colliding unmanaged file.
    restored = {}
    for filename, record in managed.items():
        original = source / "snapshots" / filename
        if original.is_file() and record.matches(original.lstat()):
            clone = destination / "snapshots" / filename
            if (
                record.source == str((root / "input" / "career.fm").resolve())
                and file_hash(clone) != control_hash
            ):
                raise ValueError("committed snapshot bytes changed")
            restored[filename] = op.snapshots_io.ManagedSnapshot.of(
                clone,
                source=Path(record.source) if record.source else None,
            )
    op.snapshots_io.write_manifest(destination / manifest, restored)


def benchmark(args) -> int:
    protected = protected_roots()
    outputs = [safe_output(args.out, protected)]
    if bool(args.paired_python) != bool(args.paired_out):
        raise ValueError("supply both paired interpreter and report")
    if args.paired_out:
        outputs.append(safe_output(args.paired_out, protected))
    if len(set(outputs)) != len(outputs) or args.candidate_first and len(outputs) == 1:
        raise ValueError("invalid pair configuration")
    inputs = [p for p in (args.snapshot, args.changed_snapshot) if p]
    if args.changed_snapshot and not args.snapshot:
        raise ValueError("changed snapshot needs an initial snapshot")
    for p in inputs:
        if (
            not p.is_file()
            or p.suffix.lower() != ".fm"
            or any(part.lower() == "games" for part in (*p.absolute().parts, *p.resolve().parts))
        ):
            raise ValueError("an explicit local snapshot copy is required")
    if (
        not math.isfinite(args.timeout)
        or args.timeout <= 0
        or not re.fullmatch(r"[A-Za-z0-9._-]{1,48}", args.variant)
    ):
        raise ValueError("invalid timeout or variant label")
    have_changed = not args.snapshot or bool(args.changed_snapshot)
    cases = [FIRST, "repeat", *(["changed"] if have_changed else []), REPLAY]
    mode = "synthetic" if args.synthetic or not args.snapshot else "snapshot"
    runners = [sys.executable]
    envs = [{**os.environ, "KITSHOT_BENCH_SOURCE": str(PROJECT_ROOT)}]
    envs[0].pop("KITSHOT_BENCH_SYNC_GC", None)
    if (args.paired_root or args.paired_gc == "bounded") and not args.paired_python:
        raise ValueError("candidate source needs paired interpreter")
    if args.paired_python:
        if not args.paired_python.is_file():
            raise ValueError("candidate interpreter missing")
        runners.append(str(args.paired_python.absolute()))
        env = dict(os.environ)
        env["KITSHOT_BENCH_SYNC_GC"] = args.paired_gc
        env.pop("PYTHONPATH", None)
        env.pop("KITSHOT_BENCH_SOURCE", None)
        if args.paired_root:
            candidate = args.paired_root.resolve()
            if not (candidate / "src" / "kitshot" / "__init__.py").is_file():
                raise ValueError("candidate Standard source missing")
            env.update(PYTHONPATH=str(candidate / "src"), KITSHOT_BENCH_SOURCE=str(candidate))
        envs.append(env)
    reports = [
        {
            "version": VERSION,
            "variant": args.variant if i == 0 else "candidate",
            "cases": cases,
            "sample_count": 0,
            "samples": [],
            "failures": [],
            "mode": mode,
        }
        for i in range(len(outputs))
    ]
    order = list(range(len(outputs)))
    if args.candidate_first:
        order.reverse()
    with tempfile.TemporaryDirectory(prefix="kitshot-sync-", dir=outputs[0].parent) as folder:
        root = Path(folder)
        (root / "input").mkdir()
        original, changed = root / "original.fm", root / "changed.fm"
        for source, destination, size in (
            (args.snapshot, original, 3),
            (args.changed_snapshot, changed, 4),
        ):
            if source:
                shutil.copyfile(source, destination)
            elif mode == "synthetic":
                destination.write_bytes(str(size).encode())
        hashes = {False: file_hash(original)}
        if have_changed:
            hashes[True] = file_hash(changed)
        for report in reports:
            report["inputs"] = {"original": hashes[False], "changed": hashes.get(True)}
        write_config(root)
        committed = root / "committed"
        committed.mkdir()
        baseline = fingerprint({})["$"]
        # The control's first sync supplies the identical committed database for every
        # repeat/changed/replay in a pair, even when the candidate is timed first.
        save = root / "input" / "career.fm"

        def run_case(i: int, case: str) -> dict:
            restore(root, case != FIRST, hashes[False])
            if case == REPLAY:
                shutil.copyfile(committed / "snapshot.bin", root / "snapshot.bin")
                save.unlink(missing_ok=True)
            else:
                stage_input(
                    changed if case == "changed" else original,
                    save,
                    hashes[case == "changed"],
                    hashes[False],
                )
            result = spawn(runners[i], root, case, mode, args.timeout, envs[i])
            result.update(
                input=hashes[case == "changed"],
                baseline=fingerprint({})["$"] if case == FIRST else baseline,
            )
            if result["status"] == "ok":
                identity = result.pop("environment")
                if "source_sha256" in reports[i] and any(
                    reports[i][k] != v for k, v in identity.items()
                ):
                    raise ValueError("child environment changed within run")
                reports[i].update(identity)
            return result

        def preserve(sample: dict) -> str:
            for name in ("state", "fm"):
                if (root / name).exists():
                    # Moving the sealed seed preserves the managed snapshot identities.
                    (root / name).rename(committed / name)
            shutil.copyfile(root / "snapshot.bin", committed / "snapshot.bin")
            return sample["state"]

        if order[0] != 0:
            seed = run_case(0, FIRST)
            if seed["status"] != "ok":
                reports[0]["failures"].append({"case": "baseline", "status": seed["status"]})
            else:
                baseline = preserve(seed)
        if not reports[0]["failures"]:
            for position, i in enumerate(order):
                report = reports[i]
                report["order"] = position
                for case in cases:
                    sample = run_case(i, case)
                    report["samples"].append(sample)
                    report["sample_count"] += 1
                    if sample["status"] != "ok":
                        report["failures"].append({"case": case, "status": sample["status"]})
                        break
                    if i == 0 and case == FIRST and not (committed / "snapshot.bin").exists():
                        baseline = preserve(sample)
                if report["failures"]:
                    break
                validate_run(report)
        for output, report in zip(outputs, reports, strict=True):
            with output.open("x", encoding="utf-8") as file:
                json.dump(report, file, indent=2, allow_nan=False)
    if any(r["failures"] or r["sample_count"] != len(cases) for r in reports):
        print("Incomplete benchmark; see child status in the report.")
        return 2
    print(f"{len(reports)} run(s), {len(cases)} completed child processes per run.")
    return 0


def validate_load(sample: dict, policy: str) -> None:
    peak = sample["sync_peak_private_commit_bytes"]
    if policy not in {"default", "bounded"} or (
        peak is not None and (type(peak) is not int or peak < 0)
    ):
        raise ValueError("invalid read policy or memory metric")
    measured = sample["load"]
    if sample["case"] == REPLAY:
        if measured is not None:
            raise ValueError("replay included a save read")
        return
    before = measured["thresholds_before"]
    if (
        len(before) != 3
        or not all(type(v) is int and v >= 0 for v in before)
        or not all(
            type(measured[k]) is bool for k in ("enabled_before", "enabled_after", "enabled_during")
        )
        or measured["enabled_before"] != measured["enabled_after"]
        or measured["enabled_before"] != measured["enabled_during"]
        or measured["thresholds_after"] != before
        or type(measured["elapsed_ns"]) is not int
        or not 0 <= measured["elapsed_ns"] <= sample["lifetime"]["sync_ns"]
    ):
        raise ValueError("incomplete save read measurement")
    young = before[0]
    if policy == "bounded":
        young = max(young, min(young * 4, 2800))
    if (
        tuple(measured["thresholds_during"]) != (young, *before[1:])
        or len(measured["gc"]) != 3
        or not all(
            type(row[k]) is int and row[k] >= 0
            for row in measured["gc"]
            for k in ("count", "elapsed_ns")
        )
    ):
        raise ValueError("invalid measured read policy")


def validate_run(report: dict) -> None:
    if not isinstance(report, dict):
        raise TypeError("incomplete benchmark report")
    validate_report(report)
    inputs = report.get("inputs", {})
    if (
        report.get("mode") not in {"synthetic", "snapshot"}
        or set(inputs) != {"original", "changed"}
        or not re.fullmatch("[0-9a-f]{64}", report.get("source_sha256", ""))
    ):
        raise ValueError("incomplete run identity")
    expected = [FIRST, "repeat", *(["changed"] if inputs["changed"] is not None else []), REPLAY]
    if report["cases"] != expected:
        raise ValueError("incomplete run scenarios")
    for s in report["samples"]:
        if "gc_policy" in report:
            validate_load(s, report["gc_policy"])
        required = {"sync", "writer_hold", "commit", "planning", "ingest_preparation", "lock_wait"}
        if s["case"] != REPLAY:
            required.update(("photo_scan", "publication", "copy"))
            if report["mode"] == "snapshot":
                required.update(("league_pass", "people_pass", "player_read", "conversion"))
        if (
            any(s["metrics"]["phases"][key] is None for key in required)
            or s["input"] != inputs["changed" if s["case"] == "changed" else "original"]
            or set(s.get("post_hash_memory", {})) != set(s["metrics"]["events"][-1]["after"])
        ):
            raise ValueError("incomplete child measurements")


def compare(paths: list[Path]) -> int:
    if not paths or len(paths) % 2:
        raise ValueError("comparison needs baseline/candidate report pairs")
    measurements = {}
    gc_samples = {}
    reference = None
    identities = None
    for index in range(0, len(paths), 2):
        pair = [json.loads(path.read_text(encoding="utf-8")) for path in paths[index : index + 2]]
        for report in pair:
            validate_run(report)
        environments = [
            tuple(
                r[k]
                for k in (
                    "platform",
                    "interpreter",
                    "reader",
                    "extension",
                    "revision",
                    "source_sha256",
                    "variant",
                    "mode",
                )
            )
            + (r.get("gc_policy", "default"),)
            for r in pair
        ]
        if identities is not None and identities != environments:
            raise ValueError("cannot pool different variant environments")
        identities = environments
        differences = compare_reports(*pair)
        if reference is not None:
            differences.extend(compare_reports(reference, pair[0]))
        reference = pair[0]
        if differences:
            print("Different fields: " + ", ".join(sorted(set(differences))))
            return 1
        for side, report in zip(("baseline", "candidate"), pair, strict=True):
            for sample in report["samples"]:
                group = measurements.setdefault((side, sample["case"]), [])
                peak = sample["metrics"]["events"][-1]["after"]["peak_working_set_bytes"]
                group.append((sample["lifetime"]["sync_ns"] / 1e6, peak))
                if "gc_policy" in report:
                    gc_samples.setdefault((side, sample["case"]), []).append(sample)
    print("Result parity passed.")
    print(
        f"Read GC policy: baseline={pair[0].get('gc_policy', 'default')}, candidate={pair[1].get('gc_policy', 'default')}"
    )
    for (side, case), samples in measurements.items():
        times = [t for t, _ in samples]
        peaks = [p for _, p in samples if p is not None]
        peak = f"{max(peaks) / 2**20:.2f} MiB" if len(peaks) == len(samples) else "unavailable"
        print(
            f"{side} {case}: n={len(times)} median={statistics.median(times):.3f} ms "
            f"range={min(times):.3f}..{max(times):.3f} ms peak={peak}"
        )
        trial = gc_samples.get((side, case), [])
        if trial and len(trial) == len(samples):
            private = [s["sync_peak_private_commit_bytes"] for s in trial]
            high = (
                f"{max(private) / 2**20:.2f} MiB"
                if all(v is not None for v in private)
                else "unavailable"
            )
            child_ms = statistics.median(s["lifetime"]["child_ns"] for s in trial) / 1e6
            load = ""
            if case != REPLAY:
                read_ms = statistics.median(s["load"]["elapsed_ns"] for s in trial) / 1e6
                load = f" load-median={read_ms:.3f} ms"
            print(f"  child-median={child_ms:.3f} ms{load} peak-private={high}")
    return 0


def main() -> int:
    if sys.argv[1:2] == ["_child"]:
        ready = CLOCK()
        cwd = Path.cwd()
        if (
            not cwd.name.startswith("kitshot-sync-")
            or sys.stdin.readline().strip() != cwd.name
            or len(sys.argv) != 4
            or sys.argv[2] not in {FIRST, "repeat", "changed", REPLAY}
            or sys.argv[3] not in {"synthetic", "snapshot"}
        ):
            return 2
        logging.disable(logging.CRITICAL)
        environment = info()
        result = child(cwd, *sys.argv[2:], ready)
        result["environment"] = environment
        print(json.dumps(result))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    run = cmds.add_parser("run", help="run isolated serial children and write a fresh local JSON")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--variant", default="baseline")
    run.add_argument("--snapshot", type=Path)
    run.add_argument(
        "--synthetic",
        action="store_true",
        help="read decimal roster sizes from synthetic .fm fixtures",
    )
    run.add_argument(
        "--paired-gc",
        choices=("default", "bounded"),
        default="default",
        help="candidate-only source.load GC trial",
    )
    run.add_argument("--paired-root", type=Path, help="explicit candidate Standard checkout")
    run.add_argument("--changed-snapshot", type=Path)
    run.add_argument("--timeout", type=float, default=900)
    run.add_argument(
        "--paired-python", type=Path, help="interpreter with the candidate Kitshot installed"
    )
    run.add_argument("--paired-out", type=Path)
    run.add_argument("--candidate-first", action="store_true")
    diff = cmds.add_parser("compare", help="compare one or more baseline/candidate report pairs")
    diff.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    return compare(args.reports) if args.cmd == "compare" else benchmark(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError):
        # Reader exceptions and filesystem errors may include personal paths and save values.
        print("Benchmark input, output, or report validation failed.", file=sys.stderr)
        sys.exit(2)
