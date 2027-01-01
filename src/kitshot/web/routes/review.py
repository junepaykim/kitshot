"""Review routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, Response

from kitshot.persistence import db, review_seen
from kitshot.persistence.jobs import load_career
from kitshot.web.dependencies import AppDependencies
from kitshot.web.messages import check_failure_text, review_problem
from kitshot.web.presentation import Presentation
from kitshot.web.queries import review as review_reads

_RETRY_INTERVAL = 0.1
_RETRY_SECONDS = 5.0


def _try_acknowledge(path: Path, career_id: int, displayed: set[str]) -> bool:
    """Use a fresh, non-waiting writer on the database the page already opened."""
    try:
        with closing(
            sqlite3.connect(
                path.absolute().as_uri() + "?mode=rw", uri=True, timeout=0, isolation_level=None
            )
        ) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with db.transaction(conn):
                active = load_career(conn)
                if active is not None and active.id == career_id:
                    current = {key for _, key in review_reads.review_entries(conn, career_id)}
                    saved = review_seen.seen_keys(conn, career_id)
                    # Keep a newer visit's acknowledgements and leave unshown arrivals unread.
                    review_seen.replace_keys(conn, career_id, saved, current & (displayed | saved))
        return True
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return False
        raise


class _ReviewVisits:
    """One pending acknowledgement per app. A subsequent visit supersedes the old snapshot."""

    def __init__(self, deps: AppDependencies) -> None:
        self.path = deps.ctx.db_path
        self.closing = deps.closing
        self.lock = threading.Lock()
        self.generation = 0
        self.pending: tuple[int, set[str], float] | None = None
        self.worker: threading.Thread | None = None

    def begin(self) -> int:
        with self.lock:
            self.generation += 1
            self.pending = None
            return self.generation

    def acknowledge(self, generation: int, career_id: int, keys: set[str]) -> None:
        with self.lock:
            if generation != self.generation or self.closing.is_set():
                return
            if _try_acknowledge(self.path, career_id, keys):
                return
            self.pending = (career_id, keys, time.monotonic() + _RETRY_SECONDS)
            if self.worker is None:
                self.worker = threading.Thread(
                    target=self._retry, name="kitshot-review", daemon=True
                )
                self.worker.start()

    def _retry(self) -> None:
        while True:
            self.closing.wait(_RETRY_INTERVAL)
            with self.lock:
                try:
                    if self.pending is not None and not self.closing.is_set():
                        career_id, keys, deadline = self.pending
                        if time.monotonic() < deadline and not _try_acknowledge(
                            self.path, career_id, keys
                        ):
                            continue
                except sqlite3.Error:
                    # The page was delivered. Leave entries unread if its database became unavailable.
                    pass
                self.pending = None
                self.worker = None
                return

    def close(self) -> None:
        self.closing.set()
        with self.lock:
            worker = self.worker
        if worker is not None:
            worker.join()


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    visits = _ReviewVisits(deps)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            visits.close()

    router = APIRouter(lifespan=lifespan)
    Conn = deps.connection
    page = presentation.page

    @router.get("/review", response_class=HTMLResponse)
    def review(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        generation = visits.begin()
        keys: set[str] = set()
        conn.execute("BEGIN")
        try:
            career = load_career(conn)
            items = review_reads.review_items(conn, career.id, keys=keys) if career else []
            saved = review_seen.seen_keys(conn, career.id) if career else set()
        finally:
            conn.rollback()
        if career and keys != saved:
            visits.acknowledge(generation, career.id, keys)
        t = deps.translator(request, conn)
        for it in items:
            it["problem"] = review_problem(f"review-{it['unique_id']}", it.get("error"), t)
            for c in it["image"]["check"].get("candidates", []) if it["image"] else []:
                c["why"] = [check_failure_text(f, t) for f in c.get("failures", [])]
        return page(request, "review.html", conn, career=career, items=items)

    return router
