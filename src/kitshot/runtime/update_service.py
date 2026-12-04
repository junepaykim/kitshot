"""The update check in the background (Phase 13; setup/update.py does the asking).

While `updates.check` is on, the app asks GitHub for the newest release a minute after it
starts and then once a day (six hours after a failed check), keeping the answer in
data/app/update-check.json so a restart does not ask again. "Check now" asks at once.
Later puts off the offer of that version; a newer one is offered again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from kitshot.locations import PROJECT_ROOT
from kitshot.setup import update

logger = logging.getLogger("kitshot")

FIRST_DELAY = 60.0
"""Seconds after the app starts: its start is not slowed, and a quick restart asks nothing."""
CHECK_EVERY = 24 * 3600.0
RETRY_EVERY = 6 * 3600.0
"""After a failed check (no network, say)."""
LOOK_EVERY = 3600.0
"""How often the thread looks whether a check is due (and whether the switch is on)."""


@dataclass(frozen=True, slots=True)
class UpdateStatus:
    enabled: bool
    current: str
    latest: str | None = None
    page: str | None = None
    """The newest release's page (what is new)."""
    available: bool = False
    """The newest release is newer than this folder's version."""
    offered: bool = False
    """Available and not put off with Later."""
    checked_at: float | None = None
    error: str | None = None
    checking: bool = False
    checkout: bool = False
    """A git checkout: updated with git pull, not in place."""
    failed_at: float | None = None
    """Time of the last failed check, cleared after a successful check."""
    deferred: bool = False
    """The user put off the available release with Later."""


def offer_state(status: UpdateStatus) -> str:
    """Choose the displayed state, keeping a known newer release visible after a failure."""
    if status.checking:
        return "checking"
    if status.available:
        return "deferred" if status.deferred else "available"
    if status.error is not None:
        return "failed"
    return "latest" if status.checked_at is not None else "never"


@dataclass
class _Flight:
    manual: bool
    later_count: int
    result: Future[UpdateStatus] = field(default_factory=Future)


class UpdateService:
    """See the module docstring. `enabled` reads the setting each time it is asked."""

    def __init__(
        self,
        data_dir: Path,
        enabled: Callable[[], bool],
        *,
        root: Path = PROJECT_ROOT,
        fetch: Callable[[str], Any] | None = None,
        clock: Callable[[], float] = time.time,
        first_delay: float = FIRST_DELAY,
        look_every: float = LOOK_EVERY,
    ) -> None:
        self.data_dir = data_dir
        self._enabled = enabled
        self.root = root
        self._fetch = fetch
        self._clock = clock
        self._first_delay = first_delay
        self._look_every = look_every
        self._lock = threading.Lock()
        self._flight: _Flight | None = None
        self._later_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self.current = update.installed_version(root)
        except update.UpdateError:
            self.current = "0.0.0"
        self.checkout = update.is_checkout(root)

    def enabled(self) -> bool:
        try:
            return bool(self._enabled())
        except Exception as exc:  # noqa: BLE001 - the database busy, say: ask next time
            logger.warning("could not read updates.check: %s", exc)
            return False

    def status(self, *, enabled: bool | None = None) -> UpdateStatus:
        """Use the caller's current updates.check value when it has already read settings."""
        enabled = self.enabled() if enabled is None else enabled
        with self._lock:
            return self._status(
                update.load_record(self.data_dir), enabled, self._flight is not None
            )

    def _status(
        self, record: update.CheckRecord | None, enabled: bool, checking: bool
    ) -> UpdateStatus:
        latest = record.latest if record else None
        available = update.is_newer(latest, self.current)
        deferred = bool(available and record and latest and record.dismissed == latest.version)
        return UpdateStatus(
            enabled=enabled,
            current=self.current,
            latest=latest.version if latest else None,
            page=latest.page if latest else None,
            available=available,
            offered=available and not deferred,
            deferred=deferred,
            checked_at=record.checked_at if record else None,
            failed_at=record.failed_at if record else None,
            error=record.error if record else None,
            checking=checking,
            checkout=self.checkout,
        )

    def due(self) -> bool:
        with self._lock:
            record = update.load_record(self.data_dir)
        if record is None:
            return True
        success, failure = record.checked_at, record.failed_at
        if failure is not None and (success is None or failure >= success):
            return self._clock() - failure >= RETRY_EVERY
        return success is None or self._clock() - success >= CHECK_EVERY

    def check_now(self, *, manual: bool = False) -> UpdateStatus:
        """Start a fresh check or share the answer to the one already in flight."""
        with self._lock:
            flight = self._flight
            if flight is None:
                self._flight = current = _Flight(manual, self._later_count)
            elif manual:
                flight.manual = True
        if flight is not None:
            return flight.result.result()

        try:
            try:
                latest = update.latest_release(self._fetch)
                error = None
                logger.info(
                    "update check: newest release %s (this is %s)",
                    latest.version if latest else "none",
                    self.current,
                )
            except (update.UpdateError, OSError) as exc:
                latest, error = None, str(exc)
                logger.info("update check failed: %s", exc)
            enabled = self.enabled()
            with self._lock:
                old = update.load_record(self.data_dir) or update.CheckRecord(None, None)
                dismissed = old.dismissed
                if current.manual and current.later_count == self._later_count:
                    dismissed = None
                now = self._clock()
                if error is None:
                    record = update.CheckRecord(now, latest, dismissed=dismissed)
                else:
                    record = replace(old, error=error, failed_at=now, dismissed=dismissed)
                update.save_record(self.data_dir, record)
                status = self._status(record, enabled, checking=False)
                current.result.set_result(status)
                self._flight = None
            return status
        except BaseException as exc:
            with self._lock:
                current.result.set_exception(exc)
                self._flight = None
            raise

    def later(self, version: str | None = None) -> None:
        """Put off the displayed offer, provided it is still current."""
        with self._lock:
            self._later_count += 1
            record = update.load_record(self.data_dir)
            if record is None or record.latest is None:
                return
            if version is None or version == record.latest.version:
                update.save_record(self.data_dir, replace(record, dismissed=record.latest.version))

    def reveal(self) -> None:
        with self._lock:
            record = update.load_record(self.data_dir)
            if record and record.dismissed is not None:
                update.save_record(self.data_dir, replace(record, dismissed=None))

    def _main(self) -> None:
        if self._stop.wait(self._first_delay):
            return
        while True:
            try:
                if self.enabled() and self.due():
                    self.check_now()
            except Exception as exc:
                logger.error("the update check failed", exc_info=exc)
            if self._stop.wait(self._look_every):
                return

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._main, name="kitshot-update", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
