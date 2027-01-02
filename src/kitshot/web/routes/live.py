"""The live events stream (Phase 12d)."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from contextlib import closing
from typing import Any

from anyio import CancelScope
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.web import live
from kitshot.web.dependencies import AppDependencies
from kitshot.web.messages import side_line


def _look(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    view: bool,
    mode: str | None,
    club_cache: live.ClubRevisionCache | None = None,
    jobs_cache: live.ActiveJobsRevisionCache | None = None,
) -> dict[str, dict[str, Any]]:
    extra = deps.live_extra() if mode in (None, "status") else None
    parts = live.snapshot(
        deps.ctx, conn, extra, mode=mode, view=view, club_cache=club_cache, jobs_cache=jobs_cache
    )
    if mode in ("pictures", "status", "club", "queue"):
        parts[mode]["portrait_instance"] = deps.thumbnail_namespace
    return parts


class StreamReader:
    """One exclusive connection owned by a scoped SSE request."""

    def __init__(self, deps: AppDependencies, mode: str, view: bool) -> None:
        self.deps = deps
        self.mode = mode
        self.view = view
        self.conn: sqlite3.Connection | None = None
        self.identity: tuple[int, int] | None = None
        self.cache = live.ClubRevisionCache() if mode == "club" else None
        self.jobs_cache = live.ActiveJobsRevisionCache() if mode in ("status", "queue") else None
        # A cancelled asyncio task can leave its blocking call running. Serialize
        # close with that call too, and prevent a queued read from reopening.
        self.lock = threading.Lock()
        self.closed = False

    def _identity(self) -> tuple[int, int] | None:
        try:
            stat = self.deps.ctx.db_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_dev, stat.st_ino

    def read(self) -> dict[str, dict[str, Any]] | None:
        with self.lock:
            if self.closed:
                return None
            identity = self._identity()
            if self.conn is None:
                if self.mode == "status" and identity is None:
                    return None
                try:
                    self.conn = self.deps.connect()
                except db.UnsupportedSchemaError:
                    if self.mode == "status":
                        return None
                    raise
                self.identity = self._identity()
                if identity is not None and identity != self.identity:
                    return None
                if self.jobs_cache is not None:
                    self.conn.execute("PRAGMA query_only=ON")
            elif self.identity != identity:
                # End the stream if the database was replaced. Reconnect opens and
                # validates the new file through the usual dependency.
                return None
            conn = self.conn
            with conn:
                conn.execute("BEGIN")
                if self.mode == "status" and (
                    db.schema_version(conn) != db.LATEST_VERSION
                    or conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal"
                ):
                    # A reconnect must use the regular opening/migration checks.
                    return None
                parts = _look(self.deps, conn, self.view, self.mode, self.cache, self.jobs_cache)
            if self.identity != self._identity():
                return None
            return parts

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.conn is not None:
                self.conn.close()
                self.conn = None


class ClubStreamReader(StreamReader):
    """One connection and revision fingerprint, owned by one club SSE request."""

    def __init__(self, deps: AppDependencies) -> None:
        super().__init__(deps, "club", True)


class ClubStreamResponse(StreamingResponse):
    """Close on completion, disconnect, or send failure (including between yields)."""

    def __init__(self, content: AsyncIterator[str], reader: StreamReader, **kwargs: Any):
        super().__init__(content, media_type="text/event-stream", **kwargs)
        self.reader = reader

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await run_in_threadpool(self.reader.close)


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()

    async def _pause(seconds: float) -> None:
        """Wait between looks, but notice at once when the server stops."""
        end = time.monotonic() + seconds
        while not deps.closing.is_set() and (left := end - time.monotonic()) > 0:
            await asyncio.sleep(min(0.1, left))

    def localize(data: dict[str, Any], t: Translator) -> None:
        if data.get("state"):
            data["label"] = t(f"worker.state.{data['state']}")
            data["short"] = side_line(data, t)

    def look(view: bool, mode: str | None) -> dict[str, dict[str, Any]]:
        with closing(deps.connect()) as conn, conn:
            if view or mode is not None:
                conn.execute("BEGIN")
            return _look(deps, conn, view, mode)

    @router.get("/events")
    async def events(
        request: Request, view: bool = False, once: bool = False, mode: str | None = None
    ) -> Response:
        """Server-sent events: one per topic whenever its part of a page has changed, the
        first at once. Ends when the page goes, when the server stops (deps.closing), or
        after live.STREAM_SECONDS; the page then reconnects by itself."""

        if mode is not None and mode not in live.VIEW_MODES:
            raise HTTPException(400, "Unknown live subscription mode")
        t = await run_in_threadpool(deps.translator, request)

        if once:
            parts = await run_in_threadpool(look, view, mode)
            localize(parts["status"], t)
            return JSONResponse(parts, headers={"Cache-Control": "no-store"})

        reader: StreamReader | None = None
        if mode == "club":
            reader = ClubStreamReader(deps)
        elif mode in ("status", "queue"):
            reader = StreamReader(deps, mode, view)

        async def stream() -> AsyncIterator[str]:
            try:
                yield f"retry: {live.RETRY_MS}\n\n"
                sent: dict[str, str] = {}
                started = last_ping = time.monotonic()
                while not deps.closing.is_set():
                    if await request.is_disconnected():
                        return
                    now = time.monotonic()
                    if now - started >= live.STREAM_SECONDS:
                        return
                    if reader is not None:
                        snapshot = await run_in_threadpool(reader.read)
                        if snapshot is None:
                            return
                    else:
                        snapshot = await run_in_threadpool(look, view, mode)
                    for topic, data in snapshot.items():
                        if sent.get(topic) != data["rev"]:
                            sent[topic] = data["rev"]
                            localize(data, t)
                            yield live.event(topic, data)
                            last_ping = now
                    if now - last_ping >= live.PING_SECONDS:
                        yield ": ping\n\n"
                        last_ping = now
                    await _pause(live.TICK_SECONDS)
            finally:
                if reader is not None:
                    with CancelScope(shield=True):
                        await run_in_threadpool(reader.close)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if reader is not None:
            return ClubStreamResponse(stream(), reader, headers=headers)
        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    return router
