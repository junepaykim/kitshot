"""Opt-in synthetic web profiling. Importing this module does not instrument Kitshot."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import math
import os
import socket
import sqlite3
import statistics
import threading
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

PAGES = ("/", "/club", "/players", "/gallery", "/settings")
ROWS = (25, 60, 120, 240)
STAGES = (
    "connect",
    "close",
    "sql",
    "snapshot",
    "handler",
    "fragment_handler",
    "setup",
    "models",
    "template",
)
BROWSER_STAGES = ("first_byte", "first_paint", "images", "navigation")
request_id = contextvars.ContextVar("profile_request", default=0)
request_route = contextvars.ContextVar("profile_route", default="")


@dataclass(frozen=True)
class Workload:
    rows: int
    review: int = 5
    wal_mib: int = 0
    writes: bool = False

    @property
    def key(self):
        return f"{self.rows}-{self.review}-{self.wal_mib}-{int(self.writes)}"


def workloads():
    # Compare one stress factor at a time at the same roster size, then combine them.
    return [
        *(Workload(n) for n in ROWS),
        Workload(120, review=100),
        Workload(120, wal_mib=16),
        Workload(120, writes=True),
        Workload(120, review=100, wal_mib=16, writes=True),
    ]


def summarize(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "stdev": None}
    return {
        "n": len(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "stdev": statistics.pstdev(ordered),
    }


class Recorder:
    """Exclusive wall spans in milliseconds, with separate request and episode attribution."""

    def __init__(self, clock=time.perf_counter, ledger=None, *, capture=True):
        self.clock = clock
        self.lock = threading.Lock()
        self.local = threading.local()
        self.episode = "startup"
        self.spans = []
        self.requests = []
        self.events = []
        self.active = set()
        self.serial = 0
        self.ledger = ledger
        self.capture = capture
        self.template_auto_reload = None

    @contextmanager
    def span(self, stage):
        if not self.capture:
            yield
            return
        started = self.clock()
        episode = self.episode
        ident = request_id.get()
        stack = getattr(self.local, "stack", [])
        self.local.stack = stack
        child = [0.0]
        stack.append(child)
        try:
            yield
        finally:
            elapsed = self.clock() - started
            stack.pop()
            if stack:
                stack[-1][0] += elapsed
            with self.lock:
                self.spans.append(
                    {
                        "episode": episode,
                        "request": ident,
                        "stage": stage,
                        "ms": max(0, (elapsed - child[0]) * 1000),
                        "inclusive_ms": elapsed * 1000,
                    }
                )

    def wrap(self, stage, fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            with self.span(stage):
                return fn(*args, **kwargs)

        return wrapped

    def middleware(self, app):
        async def observe(scope, receive, send):
            if scope["type"] != "http":
                await app(scope, receive, send)
                return
            path = scope["path"]
            # Never record query strings, headers, filesystem paths or identifiers.
            route = (
                path
                if path in (*PAGES, "/review", "/events", "/status", "/gallery/part")
                else (
                    "/static/*"
                    if path.startswith("/static/")
                    else "/image/*"
                    if path.startswith(("/thumb", "/picture", "/image"))
                    else "/club/actions"
                    if path.startswith("/club/") and path.endswith("/actions")
                    else "/other"
                )
            )
            if path == "/club":
                if b"actions=" in scope.get("query_string", b""):
                    route = "/club/actions"
                elif (b"accept", b"application/json") in scope.get("headers", []):
                    route = "/club/part"
            with self.lock:
                self.serial += 1
                ident = self.serial
                self.active.add(ident)
                row = {
                    "id": ident,
                    "episode": self.episode,
                    "route": route,
                    "method": scope.get("method", "GET")
                    if scope.get("method", "GET") in ("GET", "POST", "HEAD")
                    else "other",
                    "status": None,
                    "first_byte_ms": None,
                    "duration_ms": None,
                }
                self.requests.append(row)
            prior_id = request_id.set(ident)
            route_token = request_route.set(route)
            start = self.clock()

            async def measured_receive():
                message = await receive()
                if message["type"] == "http.disconnect":
                    row["disconnected"] = True
                return message

            async def measured(message):
                if message["type"] == "http.response.start":
                    row["status"] = message["status"]
                    row["first_byte_ms"] = (self.clock() - start) * 1000
                await send(message)

            try:
                await app(scope, measured_receive, measured)
            except asyncio.CancelledError:
                row["disconnected"] = True
                raise
            finally:
                row["duration_ms"] = (self.clock() - start) * 1000
                with self.lock:
                    self.active.remove(ident)
                if self.ledger is not None:
                    self.record_event({"kind": "request_end", "request": ident, "route": route})
                request_id.reset(prior_id)
                request_route.reset(route_token)

        return observe

    def record_event(self, row):
        with self.lock:
            self.events.append(row)
            if self.ledger is not None:
                with self.ledger.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row) + "\n")

    def report(self):
        groups = defaultdict(list)
        background = defaultdict(list)
        for span in self.spans:
            (groups if span["request"] else background)[(span["episode"], span["stage"])].append(
                span["ms"]
            )
        request_groups = defaultdict(list)
        request_totals = defaultdict(float)
        for span in self.spans:
            if span["request"]:
                request_totals[(span["request"], span["stage"])] += span["ms"]
        by_id = {row["id"]: row for row in self.requests}
        for (ident, stage), elapsed in request_totals.items():
            route = by_id.get(ident, {}).get("route", "/other")
            request_groups[(route, stage + "_exclusive_ms")].append(elapsed)
        for row in self.requests:
            if row["first_byte_ms"] is not None:
                request_groups[(row["route"], "first_byte_ms")].append(row["first_byte_ms"])
            if row["duration_ms"] is not None:
                request_groups[(row["route"], "duration_ms")].append(row["duration_ms"])
        return {
            "request_summary": {
                f"{route}/{metric}": summarize(values)
                for (route, metric), values in request_groups.items()
            },
            "request_counts": dict(Counter(row["route"] for row in self.requests)),
            "non_request_stage_ms": {
                f"{ep}/{stage}": summarize(values) for (ep, stage), values in background.items()
            },
            "stage_ms": {
                episode: {
                    stage: summarize(values)
                    for (ep, stage), values in groups.items()
                    if ep == episode
                }
                for episode in sorted({ep for ep, _ in groups})
            },
            "spans": self.spans,
            "requests": self.requests,
            "events": self.events,
            "active_requests": len(self.active),
            "template_auto_reload": self.template_auto_reload,
        }


@contextmanager
def instrument(recorder):
    """Wrap actual setup, connection, SQL, render and live boundaries for this process only."""
    from jinja2 import Template

    from kitshot.web import live
    from kitshot.web.context import AppContext
    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.presentation import Presentation

    class Cursor(sqlite3.Cursor):
        def execute(self, *args, **kwargs):
            with recorder.span("sql"):
                return super().execute(*args, **kwargs)

        def executemany(self, *args, **kwargs):
            with recorder.span("sql"):
                return super().executemany(*args, **kwargs)

        def fetchone(self):
            with recorder.span("sql"):
                return super().fetchone()

        def fetchall(self):
            with recorder.span("sql"):
                return super().fetchall()

        def fetchmany(self, *args):
            with recorder.span("sql"):
                return super().fetchmany(*args)

        def __next__(self):
            with recorder.span("sql"):
                return super().__next__()

    class Connection(sqlite3.Connection):
        def cursor(self, factory=Cursor):
            return super().cursor(factory)

        def execute(self, *args, **kwargs):
            return self.cursor().execute(*args, **kwargs)

        def executemany(self, *args, **kwargs):
            return self.cursor().executemany(*args, **kwargs)

        def commit(self):
            with recorder.span("sql"):
                return super().commit()

        def rollback(self):
            with recorder.span("sql"):
                return super().rollback()

        def __exit__(self, *args):
            with recorder.span("sql"):
                return super().__exit__(*args)

        def close(self):
            with recorder.span("close"):
                return super().close()

    connect = sqlite3.connect

    def sql_connect(*args, **kwargs):
        return connect(*args, **{"factory": Connection, **kwargs})

    def snapshot(*args, **kwargs):
        episode = recorder.episode
        with recorder.span("snapshot"):
            result = original_snapshot(*args, **kwargs)
        recorder.record_event(
            {
                "episode": episode,
                "request": request_id.get(),
                "kind": "tick",
                "topics": sorted(result),
            }
        )
        return result

    def event(topic, data):
        recorder.record_event(
            {
                "episode": recorder.episode,
                "request": request_id.get(),
                "kind": "changed",
                "topic": topic,
            }
        )
        return original_event(topic, data)

    original_snapshot, original_event = live.snapshot, live.event
    original_render = Template.render

    def render(template, *args, **kwargs):
        recorder.template_auto_reload = template.environment.auto_reload
        with recorder.span("template"):
            return original_render(template, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sqlite3, "connect", sql_connect))
        for owner, name, stage in (
            (AppDependencies, "connect", "connect"),
            (AppContext, "setup", "setup"),
            (AppContext, "inspect_models", "models"),
            (Presentation, "fragment", "fragment"),
        ):
            stack.enter_context(
                patch.object(owner, name, recorder.wrap(stage, getattr(owner, name)))
            )
        stack.enter_context(patch.object(Template, "render", render))
        stack.enter_context(patch.object(live, "snapshot", snapshot))
        stack.enter_context(patch.object(live, "event", event))
        yield


def wrap_handlers(app, recorder):
    # FastAPI's current router includes are lazy. Resolve each inclusion before
    # wrapping its effective dependant; older versions expose APIRoutes directly.
    def contexts(routes):
        for route in routes:
            effective = getattr(route, "effective_route_contexts", None)
            if effective is not None:
                yield from effective()
            else:
                yield route

    for route in contexts(app.routes):
        dependant = getattr(route, "dependant", None)
        if dependant is None:
            continue
        fn = dependant.call
        if asyncio.iscoroutinefunction(fn):
            # Async handlers may suspend; their inclusive duration is measured by middleware.
            continue

        def timed_handler(fn):
            @functools.wraps(fn)
            def call(*args, **kwargs):
                # JSON club rows/actions are fragments too, even though they do
                # not use Presentation.fragment.
                stage = (
                    "fragment_handler"
                    if request_route.get()
                    in ("/status", "/gallery/part", "/club/part", "/club/actions")
                    else "handler"
                )
                with recorder.span(stage):
                    return fn(*args, **kwargs)

            return call

        dependant.call = timed_handler(fn)


def world(workload):
    from factories import NEWGEN, player

    return [player(NEWGEN + 10000 + i, name=f"Synthetic {i:04d}") for i in range(workload.rows)]


def seed(root, db_path, workload):
    from PIL import Image

    from kitshot.persistence import db
    from kitshot.web.queries.review import review_count
    from support.portrait_fixtures import insert_portrait

    with closing(db.connect(db_path)) as conn:
        ids = conn.execute(
            "SELECT unique_id FROM players WHERE at_my_club=1 ORDER BY unique_id"
        ).fetchall()
        assert len(ids) == workload.rows
        review = min(workload.review, workload.rows)
        for index, (uid,) in enumerate(ids):
            insert_portrait(
                conn,
                root / "data",
                {
                    "career_id": 1,
                    "unique_id": uid,
                    "version": 1,
                    "master_path": f"masters/synthetic-{index}.png",
                    "is_current": 1,
                },
                Image.new("RGB", (120, 160), (index % 256, 80, 140)),
            )
            if index < review:
                conn.execute(
                    "UPDATE jobs SET status='failed', error='synthetic' WHERE unique_id=?", (uid,)
                )
        counts = {
            "club_rows": len(ids),
            "jobs": conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0],
            "images": conn.execute("SELECT COUNT(*) FROM images").fetchone()[0],
            "review": review_count(conn, 1),
        }
        assert counts["review"] == review, counts
        return counts


def seed_model_markers(cache, style):
    """Synthetic upstream cache layout. Real inspection runs; no weights exist."""
    from kitshot.setup.models import HubCache, files_for, hub_cache_root, status_for_style

    hub = HubCache(hub_cache_root(model_cache_dir=cache))
    for model in style.active_models():
        for file in files_for(model):
            if file.revision != "main" or file.sha256 is not None:
                raise ValueError("profile cache requires unpinned upstream metadata")
            repo = hub.repo_dir(file.repo)
            ref = repo / "refs" / "main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text("synthetic", encoding="utf-8")
            marker = repo / "snapshots" / "synthetic" / file.filename
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("synthetic marker; no model weights", encoding="utf-8")
    assert status_for_style(style, model_cache_dir=cache).ready
    return sum(path.is_file() for path in hub.root.rglob("*"))


class Writer:
    """Keep a connection open to control WAL retention and optionally commit sync activity."""

    def __init__(self, path, workload):
        self.path = path
        self.workload = workload
        self.stop = threading.Event()
        self.thread = None
        self.reader = None
        self.error = False
        self.commits = 0

    def __enter__(self):
        self.conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        try:
            self.conn.execute("PRAGMA busy_timeout=5000")
            # Preallocate before checkpointing. Growing the database here
            # rewrites page one and mixes schema verification with WAL size.
            if self.workload.wal_mib:
                # Review creates its optional table on first acknowledgement.
                # Start with an existing empty table, keeping every item unseen.
                from kitshot.persistence import db, review_seen

                with db.transaction(self.conn):
                    review_seen.mark_seen(self.conn, 1, {"job:0"})
                    review_seen.mark_seen(self.conn, 1, set())
                self.conn.execute("CREATE TABLE profile_padding (payload BLOB)")
                self.conn.execute(
                    "INSERT INTO profile_padding VALUES(zeroblob(?))",
                    (self.workload.wal_mib * 1024**2,),
                )
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if self.workload.wal_mib:
                # Hold a pre-padding read transaction only in the stress case.
                # Keeping active frames prevents another connection's ordinary
                # automatic checkpoint from silently resetting the workload.
                self.reader = sqlite3.connect(self.path, isolation_level=None)
                self.reader.execute("BEGIN")
                self.reader.execute("SELECT COUNT(*) FROM careers").fetchone()
                self.conn.execute("PRAGMA wal_autocheckpoint=0")
                with self.conn.blobopen("profile_padding", "payload", 1) as blob:
                    blob.write(b"x" * (self.workload.wal_mib * 1024**2))
            if self.workload.writes:
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()
            return self
        except BaseException:
            if self.reader is not None:
                self.reader.close()
            self.conn.close()
            raise

    def run(self):
        try:
            while not self.stop.wait(0.75):
                # Advance a synthetic sync revision without growing the table
                # or rewriting page one during a controlled data-only WAL run.
                self.advance_sync()
                self.commits += 1
        except sqlite3.Error:
            self.error = True

    def advance_sync(self):
        if not hasattr(self, "sync_id"):
            self.sync_id = self.conn.execute(
                "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file,counts)"
                " VALUES(1,'2026-12-30T12:00:00','2026-12-30T12:00:00','synthetic.fm','{}')"
            ).lastrowid
        else:
            self.conn.execute("UPDATE sync_runs SET id=id+1 WHERE id=?", (self.sync_id,))
            self.sync_id += 1

    def wal_bytes(self):
        path = Path(str(self.path) + "-wal")
        return path.stat().st_size if path.exists() else 0

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        if self.reader is not None:
            self.reader.close()
        self.conn.close()


# Read only numeric browser signals and fixed route names. The image metric refers
# to admitted visible images, not intentionally inert offscreen gallery URLs.
BROWSER_SIGNAL = r"""(() => {
  const nav = performance.getEntriesByType('navigation')[0];
  const paints = performance.getEntriesByName('first-paint');
  const images = [...document.images].filter(img => {
    const r = img.getBoundingClientRect();
    const source = img.currentSrc || img.dataset.gallerySrc;
    return !img.hidden && source && !source.startsWith("data:") && r.bottom > 0 && r.top < innerHeight;
  });
  if (!nav || !nav.loadEventEnd || !paints.length ||
      images.some(img => !img.currentSrc || !img.complete || !img.naturalWidth)) return null;
  const resources = performance.getEntriesByType('resource');
  const imageResources = resources.filter(r => images.some(img => img.currentSrc === r.name));
  if (images.some(img => !imageResources.some(r => img.currentSrc === r.name))) return null;
  return {viewport_width: innerWidth, viewport_height: innerHeight, dpr: devicePixelRatio,
    engine_version: navigator.userAgent.match(/(?:Edg|Chrome)\/([0-9.]+)/)?.[1] || null,
    first_byte: nav.responseStart, first_paint: paints[0].startTime,
    images: images.length ? Math.max(...imageResources.map(r => r.responseEnd)) : null,
    navigation: nav.loadEventEnd, time_origin: performance.timeOrigin,
    image_count: images.length, resource_count: resources.length,
    transfer_bytes: resources.reduce((n, r) => n + r.transferSize, 0),
    cached_resources: resources.filter(r => r.transferSize === 0).length,
    native: !!window.chrome?.webview, path: location.pathname};
})()"""


def validate_browser(signal, path, *, native):
    if not signal or signal.get("path") != path or signal.get("native") != native:
        raise ValueError("missing or incorrect browser navigation signal")
    for stage in BROWSER_STAGES:
        if stage not in signal:
            raise ValueError(f"missing browser stage {stage}")
        value = signal[stage]
        if stage == "images" and signal.get("image_count") == 0 and value is None:
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"missing browser stage {stage}")
    return {
        key: signal[key]
        for key in (*BROWSER_STAGES, "image_count", "resource_count", "transfer_bytes")
    }


def validate_report(report):
    stages = {row["stage"] for row in report["spans"] if row.get("request", 1)}
    missing = set(STAGES) - stages
    if missing:
        raise ValueError("missing server stages: " + ", ".join(sorted(missing)))
    if report["active_requests"] or any(
        (row["status"] is None and not row.get("disconnected")) or (row["status"] or 0) >= 400
        for row in report["requests"]
    ):
        raise ValueError("unfinished or failed request")


def validate_live_attribution(report):
    """Check completed real browser requests by ID, including long-lived streams."""
    stages = defaultdict(set)
    for span in report["spans"]:
        stages[span["request"]].add(span["stage"])
    tick_requests = {event["request"] for event in report["events"] if event["kind"] == "tick"}
    checked = set()
    for row in report["requests"]:
        route = row["route"]
        measured = stages[row["id"]]
        if route == "/events":
            assert "fragment_handler" not in measured, "SSE measured as a fragment handler"
            if row["id"] in tick_requests:
                assert {"connect", "snapshot"} <= measured, "missing SSE connection or snapshot"
                checked.add(route)
        elif route in ("/status", "/club/part", "/club/actions"):
            if row["status"] == 200:
                assert {"connect", "fragment_handler"} <= measured, f"missing {route} stage"
                assert "handler" not in measured, f"misclassified {route} handler"
                checked.add(route)
        elif route != "/gallery/part":
            assert "fragment_handler" not in measured, f"unexpected fragment handler for {route}"
    assert checked == {"/events", "/status", "/club/part", "/club/actions"}, checked
    assert report["active_requests"] == 0


def process_metrics(handle=None):
    """Windows process counters; logical reads measure process I/O operations/transfers."""
    if os.name != "nt":
        return {
            "cpu_ms": time.process_time() * 1000,
            "logical_read_operations": None,
            "logical_read_bytes": None,
            "private_bytes": None,
        }
    import ctypes
    from ctypes import wintypes

    class IO(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in (
                "read_ops",
                "write_ops",
                "other_ops",
                "read_bytes",
                "write_bytes",
                "other_bytes",
            )
        ]

    class Memory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak_working",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
                "private",
            )
        ]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    local = handle is None
    handle = wintypes.HANDLE(kernel.GetCurrentProcess() if local else handle)
    io, memory = IO(), Memory()
    memory.cb = ctypes.sizeof(memory)
    try:
        io_ok = kernel.GetProcessIoCounters(handle, ctypes.byref(io))
    except (AttributeError, OSError):
        io_ok = False
    try:
        mem_ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb)
    except (AttributeError, OSError):
        mem_ok = False
    cpu = time.process_time() * 1000 if local else None
    creation = None
    if not local:
        created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        if kernel.GetProcessTimes(
            handle,
            ctypes.byref(created),
            ctypes.byref(exited),
            ctypes.byref(kernel_time),
            ctypes.byref(user_time),
        ):
            ticks = sum(
                (part.dwHighDateTime << 32) + part.dwLowDateTime
                for part in (kernel_time, user_time)
            )
            cpu = ticks / 10_000
            creation = (created.dwHighDateTime << 32) + created.dwLowDateTime
    result = {
        "cpu_ms": cpu,
        "logical_read_operations": io.read_ops if io_ok else None,
        "logical_read_bytes": io.read_bytes if io_ok else None,
        "private_bytes": memory.private if mem_ok else None,
    }
    if not local:
        result["creation_ticks"] = creation
    return result


class EdgeSampler:
    """Best effort WebView2 descendants of this disposable host, with report-local IDs."""

    def __init__(self):
        self.ids = {}

    def read(self):
        if os.name != "nt":
            return None
        try:
            return self._read_windows()
        except (AttributeError, OSError, ValueError):
            return None

    def _read_windows(self):
        import ctypes
        from ctypes import wintypes

        class Entry(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("usage", wintypes.DWORD),
                ("pid", wintypes.DWORD),
                ("heap", ctypes.c_size_t),
                ("module", wintypes.DWORD),
                ("threads", wintypes.DWORD),
                ("parent", wintypes.DWORD),
                ("priority", wintypes.LONG),
                ("flags", wintypes.DWORD),
                ("name", wintypes.WCHAR * 260),
            ]

        kernel = ctypes.windll.kernel32
        kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel.OpenProcess.restype = wintypes.HANDLE
        snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            return None
        entry = Entry()
        entry.size = ctypes.sizeof(entry)
        children = {}
        edge_ids = set()
        try:
            more = kernel.Process32FirstW(wintypes.HANDLE(snapshot), ctypes.byref(entry))
            while more:
                children.setdefault(entry.parent, []).append(entry.pid)
                if entry.name.casefold() == "msedgewebview2.exe":
                    edge_ids.add(entry.pid)
                more = kernel.Process32NextW(wintypes.HANDLE(snapshot), ctypes.byref(entry))
        finally:
            kernel.CloseHandle(wintypes.HANDLE(snapshot))

        descendants = set()
        pending = [os.getpid()]
        while pending:
            child = pending.pop()
            for pid in children.get(child, []):
                if pid not in descendants:
                    descendants.add(pid)
                    pending.append(pid)
        result = {}
        for pid in sorted(edge_ids & descendants):
            handle = kernel.OpenProcess(0x1010, False, pid)
            if not handle:
                handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                continue
            try:
                metrics = process_metrics(handle)
                created = metrics.pop("creation_ticks")
                if created is None:
                    continue
                number = self.ids.setdefault((pid, created), len(self.ids) + 1)
                result[f"edge-{number}"] = metrics
            finally:
                kernel.CloseHandle(wintypes.HANDLE(handle))
        # Some runtimes are launched by an OS broker and are not descendants.
        return result or None


def browser_regression(session):
    """Real server checks for tick/fragment attribution and hidden stream ownership."""
    from urllib.parse import urlsplit

    from playwright.sync_api import expect

    from support.browser_cases.gallery_metadata import database, sync_revision
    from support.browser_cases.page_scripts import SCRIPT_PROBE

    page = session.page
    status_requests = []
    page.on(
        "request",
        lambda request: (
            status_requests.append(request) if urlsplit(request.url).path == "/status" else None
        ),
    )
    page.add_init_script(f"({SCRIPT_PROBE})()")
    page.add_init_script(
        "window.profileMerges = 0; "
        "document.addEventListener('live:after', () => window.profileMerges++);"
    )
    with session.wait_response("/events"):
        session.goto("/")
    page.wait_for_function("window.activeStreams.size === 1")
    page.wait_for_function(f"!!{BROWSER_SIGNAL}")
    validate_browser(page.evaluate(BROWSER_SIGNAL), "/", native=False)
    from tempfile import gettempdir

    ledger = Path(gettempdir()) / "profile-events.jsonl"

    def events():
        if not ledger.exists():
            return []
        return [
            json.loads(line)
            for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.endswith("}")
        ]

    def ticks():
        return [event for event in events() if event["kind"] == "tick"]

    def await_server(predicate):
        # Pump real browser callbacks while waiting for actual server work.
        deadline = time.monotonic() + 10
        while not predicate():
            assert time.monotonic() < deadline
            page.wait_for_timeout(50)

    def await_ticks(count):
        await_server(lambda: len(ticks()) >= count)

    await_ticks(2)
    before = len(status_requests)
    await_ticks(len(ticks()) + 2)
    assert len(status_requests) == before
    merges = page.evaluate("window.profileMerges")
    with session.wait_response("/status") as changed, database() as conn:
        sync_revision(conn)
    changed.value.finished()
    page.wait_for_function("previous => window.profileMerges > previous", arg=merges)
    expect(page.locator("[data-refresh='/status']")).to_have_count(1)
    page.evaluate(
        "window.dispatchEvent(new CustomEvent('kitshot:native-visibility',{detail:false}))"
    )
    assert page.evaluate("window.activeStreams.size") == 0
    # Observe the server actually ending the stream, then measure the quiet interval.
    stream = ticks()[-1]["request"]
    await_server(
        lambda: any(
            event["kind"] == "request_end" and event["request"] == stream for event in events()
        )
    )
    before_ticks = len(ticks())
    before = len(session.responses)
    with database() as conn:
        sync_revision(conn)
    page.wait_for_timeout(2200)
    assert len(ticks()) == before_ticks
    assert len(session.responses) == before
    merges = page.evaluate("window.profileMerges")
    with session.wait_response("/events"), session.wait_response("/status") as changed:
        page.evaluate(
            "window.dispatchEvent(new CustomEvent('kitshot:native-visibility',{detail:true}))"
        )
    changed.value.finished()
    page.wait_for_function("previous => window.profileMerges > previous", arg=merges)
    assert page.evaluate("window.activeStreams.size") == 1
    await_ticks(before_ticks + 2)
    assert len({tick["request"] for tick in ticks()[before_ticks:]}) == 1
    assert all(tick["topics"] == ["status"] for tick in ticks())

    # Measure the same navigation signals for the other pages, and real club
    # expansion/bulk selection with a reproducible 25-row roster.
    def finish_images():
        page.evaluate("""async () => {
            await Promise.all(Array.from(document.querySelectorAll('img[src]'), image => {
                image.loading = 'eager';
                return image.decode();
            }));
        }""")

    for path in PAGES[1:]:
        finish_images()
        with session.wait_response("/events"):
            session.goto(path)
        page.wait_for_function(f"!!{BROWSER_SIGNAL}")
        validate_browser(page.evaluate(BROWSER_SIGNAL), path, native=False)
        if path == "/club":
            expect(page.locator("[data-club-row]")).to_have_count(25)
            # Wait for this document's initial SSE snapshot before changing its revision.
            await_server(lambda: ticks()[-1]["topics"] == ["club", "status"])
            with (
                page.expect_response(
                    lambda response: (
                        response.status == 200
                        and urlsplit(response.url).path == "/club"
                        and response.request.headers.get("accept") == "application/json"
                    )
                ) as refreshed,
                database() as conn,
            ):
                conn.execute(
                    "UPDATE players SET name='Profile Changed' WHERE name='Synthetic 0000'"
                )
                sync_revision(conn)
            assert len(refreshed.value.json()["rows"]) == 25
            expect(
                page.locator("[data-club-row]").filter(has_text="Profile Changed")
            ).to_have_count(1)
            with page.expect_response(
                lambda response: response.status == 200 and "/club?actions=" in response.url
            ) as response:
                page.locator("[data-club-disclosure]").first.click()
            assert response.value.json()["html"]
            expect(page.locator("[data-club-editor] .club-row-actions")).to_be_visible()
            page.locator("[data-club-tick-all]").check()
            expect(page.locator("input[form=club-bulk]:checked")).to_have_count(25)

    finish_images()


def wait_until(read, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = read()
        if value:
            return value
        time.sleep(0.05)
    raise TimeoutError("required browser or server signal missing")


def metric_delta(before, after):
    return {
        key: after[key] - before[key]
        if after[key] is not None and before[key] is not None
        else None
        for key in before
    }


def episode(recorder, name, action, writer, *, baseline=None, edges=None):
    recorder.episode = name
    edge_before = edges.read() if edges is not None and baseline is None else None
    initial, start, wal_before = baseline or (
        process_metrics(),
        time.perf_counter(),
        writer.wal_bytes(),
    )
    result = action()
    duration = (time.perf_counter() - start) * 1000
    final = process_metrics()
    wal_after = writer.wal_bytes()
    edge_after = edges.read() if edges is not None else None
    edge_delta = (
        {
            key: metric_delta(edge_before[key], edge_after[key])
            for key in edge_before.keys() & edge_after.keys()
        }
        if edge_before and edge_after
        else None
    )
    return {
        "name": name,
        "duration_ms": duration,
        "wal_bytes_before": wal_before,
        "wal_bytes_after": wal_after,
        "edge_start": edge_before,
        "edge_end": edge_after,
        "edge_delta": edge_delta,
        "process_start": initial,
        "process_end": final,
        "process_delta": metric_delta(initial, final),
        "result": result,
    }


def episode_samples(item):
    values = {"episode_duration_ms": item["duration_ms"]}
    for metric, value in item["result"].items():
        if isinstance(value, (int, float)):
            values[metric] = value
    for route, count in item["result"].get("requests", {}).items():
        values[f"requests/{route}"] = count
    for metric, value in item["process_delta"].items():
        if value is not None:
            values[f"host_delta/{metric}"] = value
    if item["process_end"]["private_bytes"] is not None:
        values["host_private_bytes"] = item["process_end"]["private_bytes"]
    for processes, prefix in (
        (item["edge_delta"], "edge_matched_delta"),
        (item["edge_end"], "edge_end"),
    ):
        if processes:
            for metric in (
                "cpu_ms",
                "logical_read_operations",
                "logical_read_bytes",
                "private_bytes",
            ):
                counters = [p[metric] for p in processes.values()]
                if all(counter is not None for counter in counters):
                    values[f"{prefix}/{metric}"] = sum(counters)
    return values


def native_windows(root, workload, repeats, dwell):
    import ctypes

    import webview

    from kitshot.desktop.app_window import AppWindow
    from kitshot.web.presentation import HERE, static_version
    from support.web_browser import served_app

    recorder = Recorder(capture=False)
    edges = EdgeSampler()
    counts = {}
    episodes = []
    errors = []
    start = time.perf_counter()
    with (
        socket.socket() as sink,
        instrument(recorder),
        served_app(root, workload=workload, recorder=recorder, counts=counts) as url,
        Writer(root / "data" / "facegen.db", workload) as writer,
    ):
        # Both window profiles are in the disposable storage directory. Block DNS
        # and refuse nonlocal traffic at a reserved, non-listening loopback
        # port. Sending background proxy CONNECTs to the measured application
        # would add unrelated requests and trigger its origin protection.
        sink.bind(("127.0.0.1", 0))
        blocked_proxy = f"http://127.0.0.1:{sink.getsockname()[1]}"
        args = (
            f"--disable-background-networking --proxy-server={blocked_proxy} "
            f'--proxy-bypass-list="<-loopback>;{url.removeprefix("http://")}" '
            '--host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"'
        )
        with patch.dict(
            os.environ,
            {
                "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": args,
                "WEBVIEW2_USER_DATA_FOLDER": str(root / "webview-profile"),
            },
        ):
            recorder.episode = "cold-dashboard"
            cold_baseline = (process_metrics(), time.perf_counter(), writer.wal_bytes())
            # Give both documents the same viewport in every episode and keep
            # them physically side by side during the two-window case.
            screen_width = ctypes.windll.user32.GetSystemMetrics(0)
            screen_height = ctypes.windll.user32.GetSystemMetrics(1)
            width, height = min(1280, screen_width // 2), min(860, screen_height - 60)
            if width < 640 or height < 480:
                raise ValueError("screen cannot hold two diagnostic windows")
            create_window = webview.create_window

            def positioned(x):
                def create(*args, **kwargs):
                    return create_window(
                        *args, **{**kwargs, "width": width, "height": height, "x": x, "y": 0}
                    )

                return create

            with patch.object(webview, "create_window", positioned(0)):
                first = AppWindow(url, theme="light")
            with patch.object(webview, "create_window", positioned(width)):
                second = AppWindow("about:blank", theme="light", hidden=True)

            def evaluate(window, script):
                return window.window.evaluate_js(script)

            def navigation(window, path, *, initial=False):
                old = None if initial else evaluate(window, "performance.timeOrigin")
                if not initial:
                    # A WebView2 Source assignment to the current URL is a no-op.
                    if evaluate(window, "location.pathname") == path:
                        evaluate(window, "setTimeout(() => location.reload(), 0)")
                    else:
                        window.window.load_url(url + path)

                def ready():
                    try:
                        signal = evaluate(window, BROWSER_SIGNAL)
                    except Exception:  # noqa: BLE001 - document may be between navigations
                        return None
                    if signal and signal.get("time_origin") != old and signal.get("path") == path:
                        return signal
                    return None

                signal = wait_until(ready)
                result = validate_browser(signal, path, native=True)
                result.update(
                    {
                        key: signal[key]
                        for key in (
                            "engine_version",
                            "viewport_width",
                            "viewport_height",
                            "dpr",
                            "cached_resources",
                        )
                    }
                )
                return result

            def click(window, selector, condition):
                # Measure in the document clock from input dispatch through two
                # animation frames after the observable DOM result becomes true.
                script = f"""(() => {{
                    const target = document.querySelector({json.dumps(selector)});
                    if (!target) return false;
                    window.__profileClick = null;
                    target.scrollIntoView({{block: "center"}});
                    const started = performance.now();
                    target.click();
                    const check = () => {{
                        if ({condition}) requestAnimationFrame(() => requestAnimationFrame(() => {{
                            window.__profileClick = performance.now() - started;
                        }}));
                        else requestAnimationFrame(check);
                    }};
                    requestAnimationFrame(check);
                    return true;
                }})()"""
                if not evaluate(window, script):
                    raise ValueError("required click target absent")
                value = wait_until(lambda: evaluate(window, "window.__profileClick"))
                return {"input_to_visible_ms": value}

            def run_episode(name, action):
                episodes.append(episode(recorder, name, action, writer, edges=edges))

            def active_streams():
                with recorder.lock:
                    return sum(
                        row["id"] in recorder.active and row["route"] == "/events"
                        for row in recorder.requests
                    )

            def traffic(expected):
                wait_until(lambda: active_streams() == expected)
                if expected == 0:
                    wait_until(lambda: not recorder.active)
                before = len(recorder.events)
                request_before = len(recorder.requests)
                time.sleep(dwell)
                after = recorder.events[before:]
                requests = recorder.requests[request_before:]
                if expected == 0 and (after or requests):
                    raise ValueError("hidden documents generated traffic")
                if expected and not any(e["kind"] == "tick" for e in after):
                    raise ValueError("visible documents produced no ticks")
                if active_streams() != expected:
                    raise ValueError("duplicate or missing live streams")
                route_counts = Counter(r["route"] for r in requests)
                fragment_paths = ("/status", "/gallery/part", "/club/part")
                for path in fragment_paths:
                    route_counts.setdefault(path, 0)
                return {
                    "streams": expected,
                    "ticks": sum(e["kind"] == "tick" for e in after),
                    "changed_events": sum(e["kind"] == "changed" for e in after),
                    "fragment_gets": sum(
                        r["route"] in fragment_paths and r["method"] == "GET" for r in requests
                    ),
                    "request_count": len(requests),
                    "requests": dict(route_counts),
                }

            def drive():
                try:
                    episodes.append(
                        episode(
                            recorder,
                            "cold-dashboard",
                            lambda: navigation(first, "/", initial=True),
                            writer,
                            baseline=cold_baseline,
                            edges=edges,
                        )
                    )
                    for path in PAGES[1:]:
                        run_episode("cold-" + path[1:], lambda p=path: navigation(first, p))
                    for repeat in range(repeats):
                        for path in PAGES:
                            run_episode(
                                f"warm-{repeat}-{path[1:] or 'dashboard'}",
                                lambda p=path: navigation(first, p),
                            )
                            run_episode(
                                f"idle-{repeat}-{path[1:] or 'dashboard'}", lambda: traffic(1)
                            )
                        run_episode(f"club-{repeat}", lambda: navigation(first, "/club"))
                        if (
                            evaluate(first, "document.querySelectorAll('[data-club-row]').length")
                            != workload.rows
                        ):
                            raise ValueError("club row count differs from workload")
                        run_episode(
                            f"expand-{repeat}",
                            lambda: click(
                                first,
                                "[data-club-disclosure]",
                                "!!document.querySelector('[data-club-editor] .club-row-actions')",
                            ),
                        )
                        run_episode(
                            f"bulk-{repeat}",
                            lambda: click(
                                first,
                                "[data-club-tick-all]",
                                f"document.querySelectorAll('input[form=club-bulk]:checked').length === {workload.rows}",
                            ),
                        )
                        run_episode(f"review-{repeat}", lambda: navigation(first, "/review"))
                        run_episode(f"dashboard-{repeat}", lambda: navigation(first, "/"))
                        run_episode(f"visible-{repeat}", lambda: traffic(1))

                        def generating():
                            from dataclasses import replace
                            from datetime import UTC, datetime

                            from factories import NEWGEN

                            from kitshot.core.job_records import Job

                            job = Job(
                                id=99,
                                unique_id=NEWGEN + 10000,
                                kind="redraw",
                                group="a",
                                target_club_id=None,
                                target_band=None,
                                name="Synthetic 0000",
                                at_my_club=True,
                                goalkeeper=False,
                                height_cm=180,
                                strength=12,
                                age=29,
                            )
                            status = replace(
                                recorder.worker.status(),
                                current=job,
                                paused=False,
                                state="running",
                                reason="drawing",
                                since=datetime.now(UTC).isoformat(),
                                values={"name": job.name, "kind": "redraw", "group": "A"},
                            )
                            with patch.object(recorder.worker, "status", return_value=status):
                                wait_until(
                                    lambda: evaluate(
                                        first, "!!document.querySelector('#now .now-clock')"
                                    )
                                )
                                return traffic(1)

                        run_episode(f"generating-{repeat}", generating)

                        def transition(window, visible, expected, initial=False):
                            if initial:
                                second.window.load_url(url)
                            (window.show if visible else window.hide)()
                            return traffic(expected)

                        run_episode(f"hidden-{repeat}", lambda: transition(first, False, 0))
                        run_episode(f"restored-{repeat}", lambda: transition(first, True, 1))
                        run_episode(
                            f"two-visible-{repeat}",
                            lambda initial=repeat == 0: transition(second, True, 2, initial),
                        )
                        run_episode(f"one-visible-{repeat}", lambda: transition(second, False, 1))
                except Exception as exc:  # noqa: BLE001 - sanitized failure type only
                    errors.append(f"{recorder.episode}: {type(exc).__name__}")
                finally:
                    first.destroy()
                    second.destroy()

            webview.start(
                drive,
                gui="edgechromium",
                private_mode=False,
                storage_path=str(root / "webview-profile"),
            )
        writer_commits = writer.commits
        writer_error = writer.error
    report = recorder.report()
    counts["thumbnail_files"] = sum(
        path.is_file() for path in (root / "data" / "thumb-cache").rglob("*")
    )
    try:
        validate_report(report)
    except ValueError as exc:
        errors.append(str(exc))
    if workload.wal_mib and any(
        item["wal_bytes_before"] < workload.wal_mib * 1024**2
        or item["wal_bytes_after"] < workload.wal_mib * 1024**2
        for item in episodes
    ):
        errors.append("controlled WAL did not retain target size")
    if writer_error or (workload.writes and not writer_commits):
        errors.append("synthetic writer failed or produced no commits")
    for item in episodes:
        name = item["name"]
        if "navigation" not in item["result"]:
            continue
        route_name = (
            name.split("-")[-1] if name.startswith(("warm-", "cold-")) else name.split("-")[0]
        )
        path = "/" if route_name == "dashboard" else "/" + route_name
        request_ids = {
            row["id"]
            for row in report["requests"]
            if row["episode"] == name and row["route"] == path and row["status"] == 200
        }
        nav_stages = {span["stage"] for span in report["spans"] if span["request"] in request_ids}
        if not request_ids or not {"connect", "sql", "handler", "template"}.issubset(nav_stages):
            errors.append(f"{name}: incomplete navigation measurements")
    samples = defaultdict(list)
    for item in episodes:
        name = item["name"]
        category = name.split("-")[0]
        if category in ("warm", "idle"):
            category += "-" + name.split("-")[-1]
        elif category == "cold":
            category = name
        for metric, value in episode_samples(item).items():
            samples[(category, metric)].append(value)
    summaries = {
        f"{category}/{metric}": summarize(values) for (category, metric), values in samples.items()
    }
    expected_episodes = len(PAGES) + repeats * (2 * len(PAGES) + 11)
    if len(episodes) != expected_episodes:
        errors.append("missing required episodes")
    return {
        "static_version": static_version(HERE / "static"),
        "episode_summary": summaries,
        "episode_count": len(episodes),
        "expected_episode_count": expected_episodes,
        "workload": asdict(workload),
        "counts": counts,
        "episodes": episodes,
        "duration_ms": (time.perf_counter() - start) * 1000,
        "writer_commits": writer_commits,
        "failures": errors,
        "skip_count": 0,
        "server": report,
        "engine": "WebView2",
        "engine_verified": any("navigation" in item["result"] for item in episodes),
        "profile": "fresh per workload",
        "metrics_scope": "Python server/native window host plus discovered WebView2 descendants; brokered or inaccessible Edge processes unavailable",
        "metric_availability": {
            "edge_child_process": any(item["edge_end"] is not None for item in episodes),
            **{
                name: any(item["process_end"][name] is not None for item in episodes)
                for name in process_metrics()
            },
        },
    }


def self_test(root):
    """No socket, GUI, GPU, network or clock-based assertions."""
    from starlette.requests import Request

    from kitshot.persistence.settings import load_settings
    from kitshot.web import live
    from kitshot.web.context import AppContext
    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.presentation import Presentation, create_templates
    from kitshot.web.routes import live as live_route
    from kitshot.web.routes.live import ClubStreamReader, create_router
    from support.config import write_config
    from support.web import synced

    clock = [0.0]
    recorder = Recorder(lambda: clock[0])
    workload = Workload(25)
    config = write_config(root, style=True, hide_abilities=True)
    db_path = synced(config, world(workload))
    counts = seed(root, db_path, workload)
    assert counts["club_rows"] == counts["images"] == 25
    assert counts["review"] == 5
    assert seed_model_markers(root / "models", load_settings(defaults_path=config).style) > 0
    ctx = AppContext(db_path, config)
    deps = AppDependencies(ctx)
    reader = ClubStreamReader(deps)
    actual = AppDependencies.connect
    original_snapshot = live.snapshot
    original_fragment = Presentation.fragment

    def delayed_connect(self):
        clock[0] += 0.025
        return actual(self)

    def delayed_snapshot(*args, **kwargs):
        clock[0] += 0.007
        return original_snapshot(*args, **kwargs)

    def delayed_fragment(*args, **kwargs):
        clock[0] += 0.011
        return original_fragment(*args, **kwargs)

    with (
        patch.object(AppDependencies, "connect", delayed_connect),
        patch.object(live, "snapshot", delayed_snapshot),
        patch.object(Presentation, "fragment", delayed_fragment),
        instrument(recorder),
    ):
        recorder.episode = "visible"
        with (
            patch.object(
                live, "_current_pictures", side_effect=AssertionError("unrelated pictures")
            ),
            patch.object(live, "manager_revision", side_effect=AssertionError("unrelated manager")),
            patch.object(
                live, "dashboard_revision", side_effect=AssertionError("unrelated dashboard")
            ),
            patch.object(live, "log_revision", side_effect=AssertionError("unrelated log")),
        ):
            first = reader.read()
            second = reader.read()
        assert first == second
        assert set(first) == {"status", "club"}
        with closing(deps.connect()) as conn:
            conn.execute(
                "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file,counts)"
                " VALUES(1,'2026-12-30','2026-12-30','synthetic.fm','{}')"
            )
        third = reader.read()
        assert first["club"]["rev"] != third["club"]["rev"]
        reader.close()
        recorder.episode = "fragment"
        present = Presentation(deps, create_templates())
        request = Request(
            {"type": "http", "method": "GET", "path": "/status", "headers": [], "query_string": b""}
        )
        with closing(deps.connect()) as conn:
            response = present.fragment(request, "_side_update.html", conn, update=None)
            assert response.status_code == 200
        recorder.episode = "hidden"
        before = len(recorder.spans)
        assert reader.read() is None
        assert len(recorder.spans) == before
    assert [round(s["ms"]) for s in recorder.spans if s["stage"] == "fragment"] == [11]
    assert [round(s["ms"]) for s in recorder.spans if s["stage"] == "snapshot"] == [7, 7, 7]
    assert all(s["episode"] == "visible" for s in recorder.spans if s["stage"] == "snapshot")
    assert live.snapshot.__module__ == "kitshot.web.live"
    assert len([e for e in recorder.events if e["kind"] == "tick"]) == 3
    assert [round(s["ms"]) for s in recorder.spans if s["stage"] == "connect"] == [25, 25, 25]

    # Drive the real SSE generator without a socket. Its unchanged second tick
    # must emit nothing; only the changed third revision may emit another topic.
    async def stream_check():
        endpoint = next(
            route.endpoint for route in create_router(deps).routes if route.path == "/events"
        )
        request = Request(
            {"type": "http", "method": "GET", "path": "/events", "headers": [], "query_string": b""}
        )
        readings = iter([first, second, {"status": first["status"], "club": third["club"]}])

        async def disconnected():
            return False

        request.is_disconnected = disconnected

        async def inline(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch.object(live_route, "run_in_threadpool", inline),
            patch.object(ClubStreamReader, "read", lambda reader: next(readings, None)),
            patch.object(live, "TICK_SECONDS", 0),
            instrument(recorder),
        ):
            response = await endpoint(request, mode="club")
            try:
                messages = [item async for item in response.body_iterator]
            finally:
                response.reader.close()
        assert messages[0].startswith("retry:")
        assert [message.splitlines()[0] for message in messages[1:]] == [
            "event: status",
            "event: club",
            "event: club",
        ]

    asyncio.run(stream_check())
    assert [e["topic"] for e in recorder.events if e["kind"] == "changed"] == [
        "status",
        "club",
        "club",
    ]
    with recorder.span("parent"):
        clock[0] += 0.001
        with recorder.span("child"):
            clock[0] += 0.002
    assert round(recorder.spans[-1]["ms"]) == 1
    assert summarize([1, 2, 3, 4, 100]) == {
        "n": 5,
        "p50": 3,
        "p95": 100,
        "stdev": statistics.pstdev([1, 2, 3, 4, 100]),
    }
    assert [w.rows for w in workloads()[:4]] == list(ROWS)
    assert len({w.key for w in workloads()}) == len(workloads())
    tested_sizes = {(workload.rows, workload.review)}
    for item in workloads():
        records = world(item)
        assert len(records) == item.rows
        assert records == world(item)
        size = (item.rows, item.review)
        if size in tested_sizes:
            continue
        tested_sizes.add(size)
        fixture = root / f"workload-{item.rows}-{item.review}"
        fixture.mkdir()
        fixture_config = write_config(fixture, style=True, hide_abilities=True)
        fixture_db = synced(fixture_config, records)
        assert seed(fixture, fixture_db, item) == {
            "club_rows": item.rows,
            "jobs": item.rows,
            "images": item.rows,
            "review": item.review,
        }
    from kitshot.persistence import db

    with Writer(db_path, Workload(25, wal_mib=16)) as writer:
        assert writer.wal_bytes() >= 16 * 1024**2
        for _ in range(150):
            writer.advance_sync()
        from kitshot.persistence import review_seen

        with db.transaction(writer.conn):
            assert not review_seen.seen_keys(writer.conn, 1)
            review_seen.mark_seen(writer.conn, 1, {f"job:{i}" for i in range(100)})
        assert db._wal_page_one(Path(str(db_path) + "-wal")) is None
    assert writer.stop.is_set() and writer.thread is None
    assert writer.reader is not None
    for connection in (writer.conn, writer.reader):
        try:
            connection.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            pass
        else:
            raise AssertionError("profile connection remained open")
    try:
        validate_browser({}, "/", native=True)
    except ValueError:
        pass
    else:
        raise AssertionError("missing browser signal accepted")
    report = recorder.report()
    assert str(root) not in str(report)
    try:
        validate_report(report)
    except ValueError as exc:
        assert "missing server stages" in str(exc)
    else:
        raise AssertionError("incomplete profile accepted")
    return counts
