"""The What's new window: the bundled notes, the last version the user saw, and what a page shows.

The notes ship with this version (kitshot/data/whats_new.toml), so the window works offline and
always matches what is installed. The last version seen is app state, not a setting
(data/app/whats-new.json): Undo, Redo or Reset in Settings never brings an old window back.
`core.whats_new` decides what to show.
"""

from __future__ import annotations

import json
import logging
import os
import tomllib
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from kitshot.core import whats_new
from kitshot.core.whats_new import Release
from kitshot.setup.update import RELEASES_PAGE

logger = logging.getLogger("kitshot")

STATE_FILE = "whats-new.json"
NOTES = "whats_new.toml"


def _release(raw: Any) -> Release | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("version"), str):
        return None
    notes: dict[str, dict[str, tuple[str, ...]]] = {}
    for lang in ("en", "ko"):
        by_kind = raw.get(lang)
        if not isinstance(by_kind, dict):
            continue
        notes[lang] = {
            kind: tuple(str(line) for line in by_kind.get(kind) or () if str(line).strip())
            for kind in whats_new.CATEGORIES
        }
    date = raw.get("date")
    return Release(raw["version"], str(date) if date else None, notes)


def parse_notes(text: str) -> tuple[Release, ...]:
    data = tomllib.loads(text)
    found = (_release(raw) for raw in data.get("release") or ())
    return tuple(r for r in found if r is not None)


@lru_cache(maxsize=1)
def bundled_notes() -> tuple[Release, ...]:
    try:
        text = resources.files("kitshot").joinpath("data", NOTES).read_text(encoding="utf-8")
        return parse_notes(text)
    except (OSError, ValueError) as exc:
        logger.warning("could not read the What's new notes: %s", exc)
        return ()


def state_path(data_dir: Path) -> Path:
    return data_dir / "app" / STATE_FILE


def last_seen(data_dir: Path) -> str | None:
    try:
        raw = json.loads(state_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    seen = raw.get("last_seen") if isinstance(raw, dict) else None
    return seen if isinstance(seen, str) else None


def mark_seen(data_dir: Path, version: str) -> None:
    """Remember `version` as seen, unless a newer one already is (another tab, a downgrade)."""
    now = whats_new.parse_version(version)
    if now is None:
        return
    seen = whats_new.parse_version(last_seen(data_dir))
    if seen is not None and seen >= now:
        return
    path = state_path(data_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps({"last_seen": version}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("could not save the What's new state: %s", exc)


def view(
    data_dir: Path,
    current: str,
    lang: str,
    *,
    enabled: bool,
    can_open: bool,
    releases: tuple[Release, ...] | None = None,
) -> dict[str, Any] | None:
    """The window for a page, or None when there is nothing to show.

    `enabled` is `updates.show_whats_new`; `can_open` is False while Kitshot is being set up or
    on the updating page, where the window waits for a later page. A first install, a release
    without notes or the switch off records the version quietly.
    """
    notes = bundled_notes() if releases is None else releases
    plan = whats_new.plan(last_seen(data_dir), current, notes)
    auto = False
    if plan.action == "record" or (plan.action == "show" and not enabled):
        mark_seen(data_dir, current)
    elif plan.action == "show" and can_open:
        auto = True
    if not auto:
        plan = whats_new.recent(current, notes)
    if plan.action != "show":
        return None
    return {
        "auto": auto,
        "current": current,
        "hide": not enabled,
        "more": plan.more,
        "page": RELEASES_PAGE,
        "releases": [
            {"version": r.version, "date": r.date, "groups": r.lines(lang)} for r in plan.releases
        ],
    }
