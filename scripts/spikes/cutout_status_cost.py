"""Measure the real cutout status routes against an entirely disposable SQLite/file fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from kitshot.persistence import db, masks
from kitshot.persistence.settings import DEFAULTS_PATH, load_settings, set_overrides
from kitshot.setup.models import ModelsStatus, files_for
from kitshot.web.app import AppContext, create_app

ROUTES = {
    "basic": "/settings/basic",
    "quality": "/settings/advanced/panels/quality",
    "status": "/settings/cutout/status",
}
SIZES = {"small": 1, "large": 96}
CASES = (
    "new",
    "queued",
    "running",
    "valid",
    "touched",
    "changed",
    "missing_mask",
    "missing_master",
    "absent",
    "failed",
    "rejected",
    "qc_failed",
    "history",
    "custom",
    "replaced",
)
PAYLOAD = b"synthetic file for source identity checks\n" * 1600


@dataclass
class Fixture:
    config: Path
    database: Path
    data: Path
    ready: bool = True

    def models(self, key: str) -> ModelsStatus:
        files = files_for(key)
        missing = files[:1] if key == masks.MODEL and not self.ready else ()
        return ModelsStatus(key, self.data / "model-cache", files, missing, None)

    def background(self, name: str) -> None:
        with closing(db.connect(self.database)) as conn:
            set_overrides(conn, {"picture.background": name}, self.config)

    def client(self) -> TestClient:
        return TestClient(
            create_app(AppContext(self.database, self.config, models=self.models)),
            base_url="http://127.0.0.1:8765",
            follow_redirects=False,
        )


def fixture(root: Path) -> Fixture:
    config = root / "fixture.toml"
    source = DEFAULTS_PATH.read_text(encoding="utf-8")
    for key, default, folder in (
        ("fm_user_dir", "", "fm"),
        ("fm_install_dir", "", "fm-install"),
        ("fm_cloud_dir", "", "fm-cloud"),
        ("data_dir", "data", "data"),
    ):
        old = f'{key} = "{default}"'
        assert source.count(old) == 1
        source = source.replace(old, f"{key} = " + json.dumps((root / folder).as_posix()))
    config.write_text(source, encoding="utf-8")
    paths = load_settings(defaults_path=config).paths
    return Fixture(config, paths.db_path, paths.data_dir)


def add_career(conn, career: int) -> None:
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
        " VALUES(?,?,'Synthetic','fixture','0','0',?)",
        (career, f"fixture-{career}", career),
    )


def populate(fx: Fixture, copies: int) -> None:
    """Each cohort has the same independent identity, file and queue cases."""
    with closing(db.connect(fx.database)) as conn, db.transaction(conn):
        add_career(conn, 1)
        for copy in range(copies):
            for folder in ("masters", "masks"):
                (fx.data / folder / str(copy)).mkdir(parents=True)
            for index, case in enumerate(CASES):
                uid = copy * len(CASES) + index + 1
                suffix = "-rejected" if case == "rejected" else ""
                master = f"masters/{copy}/{case}{suffix}.png"
                src = fx.data / master
                if case != "absent":
                    src.write_bytes(PAYLOAD)
                conn.execute(
                    """INSERT INTO images(id,career_id,unique_id,version,reason,group_name,model,prompt,
                        negative_prompt,seed,master_path,check_result,is_current,created_at)
                    VALUES(?,1,?,1,'initial','a','fixture','','',1,?,?,?,'0')""",
                    (
                        uid,
                        uid,
                        master,
                        json.dumps({"passed": case != "qc_failed"}),
                        case != "history",
                    ),
                )
                if case == "custom":
                    conn.execute(
                        "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,?,'fixture',X'01')",
                        (uid,),
                    )
                if case == "failed":
                    conn.execute(
                        "INSERT INTO image_masks(image_id,master_path,model,status) VALUES(?,?,?,'failed')",
                        (uid, master, masks.MODEL),
                    )
                if case not in (
                    "valid",
                    "touched",
                    "changed",
                    "missing_mask",
                    "missing_master",
                    "replaced",
                ):
                    continue
                mask = f"masks/{copy}/{case}.png"
                if case != "missing_mask":
                    (fx.data / mask).write_bytes(b"fixture mask")
                meta = src.stat()
                conn.execute(
                    """INSERT INTO image_masks(image_id,master_path,model,status,source_sha256,
                        source_size,source_mtime_ns,mask_path) VALUES(?,?,?,'done',?,?,?,?)""",
                    (
                        uid,
                        master,
                        masks.MODEL,
                        hashlib.sha256(PAYLOAD).hexdigest(),
                        meta.st_size,
                        meta.st_mtime_ns,
                        mask,
                    ),
                )
                if case == "touched":
                    os.utime(src, ns=(meta.st_atime_ns, meta.st_mtime_ns - 10_000_000_000))
                elif case == "changed":
                    with src.open("ab") as stream:
                        stream.write(b"replaced contents")
                elif case == "missing_master":
                    src.unlink()
                elif case == "replaced":
                    new = f"masters/{copy}/replacement.png"
                    (fx.data / new).write_bytes(PAYLOAD)
                    conn.execute("UPDATE images SET master_path=? WHERE id=?", (new, uid))


def start_work(fx: Fixture) -> None:
    with closing(db.connect(fx.database)) as conn, db.transaction(conn):
        for state in ("queued", "running"):
            conn.execute(
                "INSERT INTO image_masks(image_id,master_path,model,status)"
                " SELECT id,master_path,?,? FROM images WHERE master_path LIKE ?",
                (masks.MODEL, state, f"%/{state}.png"),
            )


@contextmanager
def operations(fx: Fixture) -> Iterator[Counter]:
    """Instrument a separate GET; timings run with all hooks removed.

    stat counts pathlib metadata calls beneath the two portrait folders (including
    is_file and resolve internals). Count digest reads and bytes independently.
    SQL reads exclude connection setup/migrations. Candidate tuples are observed on
    the actual mutation planner. W1 display calls discarded its candidate list.
    """
    counts = Counter(
        dict.fromkeys(
            (
                "sql_reads",
                "source_queries",
                "data_file",
                "data_root_resolves",
                "stat",
                "digest",
                "digest_bytes",
                "candidate_lists",
                "candidate_tuples",
            ),
            0,
        )
    )
    # Observe the same containment check on either revision of the implementation.
    resolver_name = "_resolved_file" if hasattr(masks, "_resolved_file") else "data_file"
    resolve = Path.resolve
    connect, batch, stat, digest, data_file = (
        db.connect,
        masks._batch,
        Path.stat,
        masks.digest,
        getattr(masks, resolver_name),
    )

    def trace(sql):
        if sql.lstrip().upper().startswith(("SELECT", "WITH")):
            counts["sql_reads"] += 1
            if "LEFT JOIN image_masks" in sql:
                counts["source_queries"] += 1

    def traced_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(trace)
        return conn

    def traced_batch(*args, **kwargs):
        result = batch(*args, **kwargs)
        counts["candidate_lists"] += 1
        counts["candidate_tuples"] += len(result[1])
        return result

    folders = (fx.data / "masters", fx.data / "masks")

    def traced_resolve(path, *args, **kwargs):
        if path == fx.data:
            counts["data_root_resolves"] += 1
        return resolve(path, *args, **kwargs)

    def traced_stat(path, *args, **kwargs):
        if any(path.is_relative_to(folder) for folder in folders):
            counts["stat"] += 1
        return stat(path, *args, **kwargs)

    def traced_digest(path):
        counts["digest"] += 1
        counts["digest_bytes"] += stat(path).st_size
        return digest(path)

    def traced_file(*args):
        counts["data_file"] += 1
        return data_file(*args)

    with ExitStack() as stack:
        for target, key, replacement in (
            (db, "connect", traced_connect),
            (masks, "_batch", traced_batch),
            (Path, "stat", traced_stat),
            (Path, "resolve", traced_resolve),
            (masks, "digest", traced_digest),
            (masks, resolver_name, traced_file),
        ):
            stack.enter_context(patch.object(target, key, replacement))
        yield counts


def get(client, route):
    response = client.get(ROUTES[route])
    response.raise_for_status()
    status = response.context.get("mask_batch")
    return asdict(status) if status is not None else None


def measure(fx, client, route, repeats):
    def timed():
        started = time.perf_counter()
        result = get(client, route)
        return result, round((time.perf_counter() - started) * 1000, 3)

    result, first = timed()
    samples = []
    for _ in range(repeats):
        again, elapsed = timed()
        assert again == result
        samples.append(elapsed)
    with operations(fx) as counts:
        assert get(client, route) == result
    return {
        "route": route,
        "status": result,
        "first_ms": first,
        "warm_median_ms": statistics.median(samples),
        "operations": dict(counts),
    }


def poll(fx, client, interval, seconds):
    """Replay actual per-completion scheduling if requested; no forced eviction or GC."""
    samples = []
    elapsed = 0.0
    start = time.perf_counter()
    while time.perf_counter() - start + interval <= seconds + 0.05:
        time.sleep(interval)
        began = time.perf_counter()
        get(client, "status")
        samples.append(round((time.perf_counter() - began) * 1000, 3))
        elapsed = time.perf_counter() - start
    return {
        "interval_s": interval,
        "window_s": seconds,
        "last_completion_s": round(elapsed, 3),
        "status_ms": samples,
    }


def probe(size: str, repeats: int, poll_window: int = 0) -> dict:
    copies = SIZES[size]
    rows = []
    with tempfile.TemporaryDirectory(prefix="kitshot-cutout-") as temporary:
        # Windows may supply an 8.3 temp path while the scanner uses resolved paths.
        fx = fixture(Path(temporary).resolve())
        fx.background("cutout")
        with fx.client() as client:
            rows.append({"state": "no_career", **measure(fx, client, "status", repeats)})
            populate(fx, copies)
            for state in ("idle", "progress"):
                if state == "progress":
                    start_work(fx)
                for background in ("cutout", "gunzo"):
                    fx.background(background)
                    for route in ROUTES:
                        row = {
                            "state": state,
                            "background": background,
                            **measure(fx, client, route, repeats),
                        }
                        if route == "status":
                            interval = 3 if state == "progress" else 30
                            row["poll_interval_s"] = interval
                            if poll_window:
                                row["poll"] = poll(fx, client, interval, poll_window)
                        rows.append(row)

            fx.ready = False
            rows.append({"state": "missing_model", **measure(fx, client, "status", repeats)})
            fx.ready = True
            fx.background("studio")
            for route in ("basic", "quality"):
                rows.append({"state": "ordinary_background", **measure(fx, client, route, repeats)})

            fx.background("cutout")
            # A previously valid matte loses its source, then the source is replaced.
            # Check the live route between transitions before activating another career.
            source = fx.data / "masters/0/valid.png"
            source.unlink()
            rows.append({"state": "removed_file", **measure(fx, client, "status", repeats)})
            source.write_bytes(b"changed full-size source")
            rows.append({"state": "replaced_file", **measure(fx, client, "status", repeats)})
            with closing(db.connect(fx.database)) as conn:
                add_career(conn, 2)
            rows.append({"state": "new_career", **measure(fx, client, "status", repeats)})
            files = sum(
                1
                for folder in ("masters", "masks")
                for f in (fx.data / folder).rglob("*")
                if f.is_file()
            )
    return {
        "size": size,
        "cohorts": copies,
        "image_rows": copies * len(CASES),
        "portrait_files": files,
        "source_payload_bytes": len(PAYLOAD),
        "python": platform.python_version(),
        "platform": platform.system(),
        "timing": "first GET in each condition, then warm median; OS cache uncontrolled; timings exclude instrumentation",
        "warm_repeats": repeats,
        "measurements": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--poll-window",
        type=int,
        default=0,
        help="additional real seconds per background/idle or progress phase; 30 samples one idle interval",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.poll_window < 0:
        parser.error("repeats must be positive; poll-window must be nonnegative")
    print(json.dumps(probe(args.size, args.repeats, args.poll_window), indent=2))


if __name__ == "__main__":
    main()
