"""Policy for watching the newest save until it stops changing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kitshot.core.problems import diagnose, problem_values
from kitshot.core.settings_values import Paths
from kitshot.datasource.snapshots import SaveVersion, copy_snapshot, find_latest_save, list_saves
from kitshot.pipeline.sync_operation import (
    UNSUPPORTED_ADVICE,
    FolderNotSetError,
    NoSaveError,
    SaveUnreadableError,
    no_save_message,
    sync_save,
)

__all__ = [
    "SETTLE_SECONDS",
    "UNSUPPORTED_ADVICE",
    "FolderNotSetError",
    "NoSaveError",
    "SaveUnreadableError",
    "SaveVersion",
    "SaveWatcher",
    "WatchDecision",
    "copy_snapshot",
    "find_latest_save",
    "list_saves",
    "sync_save",
]

SETTLE_SECONDS = 10.0
"""A changed save must stay unchanged this long before it is copied."""


@dataclass(frozen=True, slots=True)
class WatchDecision:
    due: SaveVersion | None
    """Sync this save now; None: nothing to do yet."""
    wait: float
    """Seconds until the watcher should look again."""
    state: str
    """'no save', 'synced', 'settling' or 'due'."""
    detail: str
    """The English line, for the report and the log file."""
    reason: str = ""
    """The code the Log page words (contracts.WATCHER_REASONS, Phase 17i)."""
    values: dict[str, Any] = field(default_factory=dict)
    """The searched folders or save name and, once synced, when it was saved."""


class SaveWatcher:
    """Decides when the newest save in FM27's games and cloud folders is due for a sync.

    The caller finds the newest save and asks the database whether that version is already
    synced. When paths are supplied, missing saves include read-only folder diagnostics.
    """

    def __init__(self, settle_seconds: float = SETTLE_SECONDS) -> None:
        self.settle_seconds = settle_seconds
        self._pending: tuple[SaveVersion, float] | None = None

    def look(
        self,
        newest: SaveVersion | None,
        already_synced: bool,
        now: float,
        interval: float,
        *,
        paths: Paths | None = None,
    ) -> WatchDecision:
        if newest is None:
            self._pending = None
            if paths is not None and paths.games_dir is not None:
                detail = no_save_message(paths)
                reason = diagnose(detail)
                return WatchDecision(
                    None, interval, "no save", detail, reason, problem_values(reason, detail)
                )
            return WatchDecision(
                None, interval, "no save", "no save in FM27's games or cloud folders yet", "no_save"
            )
        name = newest.path.name
        if already_synced:
            self._pending = None
            saved = newest.saved_at()
            detail = f"newest save {name} (saved {saved}) is synced"
            return WatchDecision(
                None, interval, "synced", detail, "synced", {"name": name, "saved": saved}
            )
        settling = f"{name} changed; it is synced once it stops changing"
        if self._pending is None or self._pending[0] != newest:
            self._pending = (newest, now)
            return WatchDecision(
                None, self.settle_seconds, "settling", settling, "settling", {"name": name}
            )
        waited = now - self._pending[1]
        if waited < self.settle_seconds:
            return WatchDecision(
                None,
                self.settle_seconds - waited,
                "settling",
                settling,
                "settling",
                {"name": name},
            )
        return WatchDecision(newest, 0.0, "due", f"reading {name}", "reading", {"name": name})

    def done(self) -> None:
        """The due save was synced, or failed in a way the database records."""
        self._pending = None
