"""The live events stream (Phase 12d)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from kitshot.i18n import Translator
from kitshot.web import live
from kitshot.web.dependencies import AppDependencies
from kitshot.web.messages import side_line


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx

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
        conn = deps.connect()
        try:
            if view or mode is not None:
                conn.execute(
                    "BEGIN"
                )  # Identity, sidebar and fragment belong to one committed state.
            extra = deps.live_extra() if mode in (None, "status") else None
            parts = live.snapshot(ctx, conn, extra, mode=mode, view=view)
            if mode in ("pictures", "status"):
                parts[mode]["portrait_instance"] = deps.thumbnail_namespace
            return parts
        finally:
            conn.close()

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

        async def stream() -> AsyncIterator[str]:
            yield f"retry: {live.RETRY_MS}\n\n"
            sent: dict[str, str] = {}
            started = last_ping = time.monotonic()
            while not deps.closing.is_set():
                if await request.is_disconnected():
                    return
                now = time.monotonic()
                if now - started >= live.STREAM_SECONDS:
                    return
                for topic, data in (await run_in_threadpool(look, view, mode)).items():
                    if sent.get(topic) != data["rev"]:
                        sent[topic] = data["rev"]
                        localize(data, t)
                        yield live.event(topic, data)
                        last_ping = now
                if now - last_ping >= live.PING_SECONDS:
                    yield ": ping\n\n"
                    last_ping = now
                await _pause(live.TICK_SECONDS)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
