"""Process due portrait cleanup and resumable backfill on a dedicated SQLite connection."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from kitshot.persistence import db, retention_events
from kitshot.persistence.retention_backfill import backfill_batch
from kitshot.pipeline.retention_cleanup import run_due_batch

logger = logging.getLogger("kitshot")
FALLBACK_SECONDS = 30.0
BATCH_PAUSE_SECONDS = 0.05


class RetentionService:
    def __init__(
        self,
        db_path: Path,
        data_dir: Path,
        fm_user_dir: Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        fallback_seconds: float = FALLBACK_SECONDS,
    ) -> None:
        self._db_path = db_path
        self._data_dir = data_dir
        self._fm_user_dir = fm_user_dir
        self._clock = clock
        self._fallback = fallback_seconds
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="kitshot-retention", daemon=True)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        """Coalesce committed sync/portrait changes and manual requests."""
        self._wake.set()

    def stop(self) -> None:
        self._stop.set()
        self.wake()
        if self._thread.ident is not None:
            self._thread.join()

    def _work(self, conn: sqlite3.Connection) -> None:
        while True:
            # Clear before reading the durable queue. A commit between query and wait
            # then leaves the event set; a commit before clear is already visible.
            self._wake.clear()
            if self._stop.is_set():
                return
            migrating = backfill_batch(conn)
            run_due_batch(
                conn,
                self._data_dir,
                fm_user_dir=self._fm_user_dir,
                clock=self._clock,
                stopping=self._stop.is_set,
            )
            if migrating:
                self._stop.wait(BATCH_PAUSE_SECONDS)
                continue
            due = conn.execute(
                "SELECT scheduled_at FROM portrait_cleanup ORDER BY scheduled_at,image_id LIMIT 1"
            ).fetchone()
            delay = self._fallback
            if due is not None:
                delay = min(delay, max(BATCH_PAUSE_SECONDS, due[0] - self._clock()))
            self._wake.wait(delay)

    def _run(self) -> None:
        with retention_events.listen(self._db_path, self._wake):
            while not self._stop.is_set():
                self._wake.clear()
                try:
                    with closing(db.connect(self._db_path, busy_timeout_ms=500)) as conn:
                        self._work(conn)
                except Exception:  # A failed pass must not silently end the service thread.
                    logger.exception("Portrait cleanup could not complete this pass")
                    if not self._stop.is_set():
                        self._wake.wait(self._fallback)
