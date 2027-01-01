"""Per-app paths and request/blocking-work connection ownership."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import closing
from dataclasses import replace
from typing import Any
from uuid import uuid4

from fastapi import Depends, HTTPException, Request

from kitshot.core.job_records import Career
from kitshot.core.settings_values import Settings
from kitshot.i18n import Translator, negotiate
from kitshot.persistence import db
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings, load_settings_values, picture_background
from kitshot.pipeline.manual import CareerChanged, RemovalUndoStore
from kitshot.runtime.policy import BUSY_TIMEOUT_MS
from kitshot.runtime.update_service import offer_state
from kitshot.setup.hardware import Hardware
from kitshot.web.context import AppContext
from kitshot.web.queries.dashboard import DashboardRosterCache
from kitshot.web.thumb_cache import ThumbCache


class CardProbe:
    """The graphics card, asked once per app: a child process imports torch for it, which
    takes a few seconds, so the dashboard asks in the background (Phase 12f) and the GPU page
    waits for the same answer."""

    def __init__(self, ask: Callable[[], Hardware] | None) -> None:
        self._ask = ask
        self._lock = threading.Lock()
        self._attempt: Future[Hardware] | None = None

    @property
    def available(self) -> bool:
        """This process can ask the card (the GPU worker's setup is part of it)."""
        return self._ask is not None

    def _begin(self, again: bool = False) -> Future[Hardware] | None:
        if self._ask is None:
            return None
        with self._lock:
            if self._attempt is None or (again and self._attempt.done()):
                attempt = Future[Hardware]()
                threading.Thread(
                    target=self._detect, args=(self._ask, attempt), name="kitshot-card", daemon=True
                ).start()
                self._attempt = attempt
            return self._attempt

    @staticmethod
    def _detect(ask: Callable[[], Hardware], attempt: Future[Hardware]) -> None:
        try:
            card = ask()
        except Exception as exc:  # noqa: BLE001 - detector failures are shown in the guide
            card = Hardware(reason=str(exc) or type(exc).__name__)
        attempt.set_result(card)

    def get(self, again: bool = False) -> Hardware | None:
        """Wait for the shared answer, starting a new check on an explicit retry."""
        attempt = self._begin(again)
        return attempt.result() if attempt is not None else None

    def start(self) -> None:
        """Ask in the background, once."""
        self._begin()

    def wait(self, timeout: float) -> Hardware | None:
        """The answer, asking if nobody has; None if it takes longer than `timeout` seconds
        (the Log page's report, Phase 17i)."""
        attempt = self._begin()
        if attempt is None:
            return None
        try:
            return attempt.result(timeout)
        except TimeoutError:
            return None

    def known(self) -> Hardware | None:
        """The answer if there is one yet; never waits."""
        with self._lock:
            attempt = self._attempt
            return attempt.result() if attempt is not None and attempt.done() else None

    def state(self) -> tuple[Any, ...]:
        """For the live fingerprint: not asked, asking, or the answer."""
        with self._lock:
            if self._attempt is None:
                return ("not asked",)
            if not self._attempt.done():
                return ("asking",)
            card = self._attempt.result()
            return ("known", card.name, card.total_bytes, card.reason)


class AppDependencies:
    """Keep one stable request dependency per app, never a shared live connection."""

    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        self.dashboard_roster = DashboardRosterCache()
        self.removal_undo = RemovalUndoStore()
        self.thumbnail_namespace = uuid4().hex
        self.portrait_plugin_root: str | None = None
        self.data_dir = load_settings(defaults_path=ctx.defaults_path).paths.data_dir
        self.masters_dir = self.data_dir / "masters"
        # Bounded two-generation cache; the pre-upgrade flat folder retires on first use.
        self.thumbs = ThumbCache(self.data_dir / "thumb-cache", legacy=self.data_dir / "thumbs")
        self.connection = Depends(self.get_conn)
        self.card = CardProbe(ctx.hardware)
        self.closing = threading.Event()
        """Set when the server stops (web.app.close_streams): live event streams end."""

    def connect(self) -> sqlite3.Connection:
        """The caller owns this connection and must close it in its work unit."""
        return db.connect(self.ctx.db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)

    def get_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def live_extra(self) -> tuple[Any, ...]:
        """State outside the services and the database that live pages show: the card's
        answer and whether the first-run guide was closed (web.live, Phase 12f)."""
        from kitshot.web import guide  # the guide's module needs nothing from here

        return (self.card.state(), guide.closed(self.data_dir))

    def update_offer(self, *, enabled: bool | None = None) -> dict[str, Any] | None:
        """The update check's state for the pages (Phase 13), and how this Kitshot is updated:
        "app" (the dashboard's button), "git" (a checkout) or "manual" (Start.bat --update).
        None where nothing looks for releases."""
        if self.ctx.updates is None:
            return None
        status = self.ctx.updates.status(enabled=enabled)
        if status.checkout:
            how = "git"
        else:
            how = "app" if self.ctx.install_update is not None else "manual"
        checked = (
            time.strftime("%Y-%m-%d %H:%M", time.localtime(status.checked_at))
            if status.checked_at is not None
            else None
        )
        return {
            "status": status,
            "how": how,
            "checked": checked,
            "state": offer_state(status),
            "settled": offer_state(replace(status, checking=False)),
            "failed": status.error is not None,
        }

    def settings_now(self, conn: sqlite3.Connection) -> Settings:
        return load_settings(conn, self.ctx.defaults_path)

    def picture_background(self, conn: sqlite3.Connection) -> str:
        return picture_background(conn, self.ctx.defaults_path)

    def translator(self, request: Request, conn: sqlite3.Connection | None = None) -> Translator:
        """Read the language even when Undo needs to repair another setting."""
        if conn is None:
            with closing(self.connect()) as own:
                return self.translator(request, own)
        values, _, _ = load_settings_values(conn, self.ctx.defaults_path)
        return _translator_for_language(request, values["display.language"])

    def wake(self) -> None:
        if self.ctx.worker is not None:
            self.ctx.worker.wake()

    def wake_publication(self) -> None:
        """Apply a committed pack change without starting a draw."""
        if self.ctx.poller is not None:
            self.ctx.poller.wake()
        elif self.ctx.syncer is not None:
            self.ctx.syncer.recover_if_pending()


def translator_for(request: Request, settings: Settings) -> Translator:
    """The request's language: the setting, or for "auto" the window's (Accept-Language)."""
    return _translator_for_language(request, settings.display.language)


def _translator_for_language(request: Request, language: str) -> Translator:
    return Translator(negotiate(language, request.headers.get("accept-language")))


def need_career(conn: sqlite3.Connection, t: Translator | None = None) -> Career:
    career = load_career(conn)
    if career is None:
        raise HTTPException(409, t("msg.no_career") if t else "No career yet: sync a save first.")
    return career


def form_career(conn: sqlite3.Connection, posted_id: object, t: Translator) -> Career:
    """Resolve the form's career. Mutations check it again inside their write transaction."""
    career = need_career(conn, t)
    if posted_id != str(career.id):
        raise CareerChanged()
    return career
