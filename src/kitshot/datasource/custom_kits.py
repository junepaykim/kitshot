"""The user's My Club kits: data/custom-kits.json, keyed by the game's unique club ID.

The My Club page (`/club`) writes it; kit lookups read it before config/kits.toml, FM27's
database and the estimates (kits.py). It lives in the data folder, so in-app updates keep it,
and holds only the fixed kit vocabulary (core.kit_values), never free text.

A file that cannot be read is left out with a warning in the log, never an error: the other kit
sources still apply. Saving over such a file keeps a copy of it beside the new one.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

from kitshot.core.kit_values import (
    ClubKits,
    KitError,
    custom_kits_data,
    parse_custom_kits,
)

logger = logging.getLogger("kitshot")

CUSTOM_KITS_NAME = "custom-kits.json"
"""The user's My Club kits, in the data folder."""
BAD_NAME = "custom-kits.bad.json"
"""Where an unreadable file goes when a save replaces it."""

_write_lock = threading.Lock()


def custom_kits_path(data_dir: Path) -> Path:
    return data_dir / CUSTOM_KITS_NAME


def custom_stamp(data_dir: Path) -> tuple[int, int, int] | None:
    """The file's time, size and inode: a save replaces the file, so the inode changes even
    when two saves land within one clock tick with the same size. None when there is none."""
    try:
        stat = custom_kits_path(data_dir).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def read_custom_kits(path: Path) -> dict[int, ClubKits]:
    """Every club's custom kits; {} when there is no file. Raises KitError when the file
    cannot be read or holds something the vocabulary does not cover."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise KitError(f"custom kits {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise KitError(f"custom kits {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise KitError(f"custom kits {path}: not a JSON object")
    return parse_custom_kits(data)


@lru_cache(maxsize=4)
def _cached(path: Path, _stamp: tuple[int, int, int] | None) -> dict[int, ClubKits]:
    try:
        return read_custom_kits(path)
    except KitError as exc:
        logger.warning("My Club kits are not used: %s", exc)
        return {}


def load_custom_kits(data_dir: Path) -> dict[int, ClubKits]:
    """Every club's custom kits, read again only when the file changes; {} for no file or an
    unreadable one (logged)."""
    return dict(_cached(custom_kits_path(data_dir), custom_stamp(data_dir)))


def custom_club_kit(data_dir: Path, club_id: int | None) -> ClubKits | None:
    """One club's custom kits, or None."""
    if club_id is None:
        return None
    return _cached(custom_kits_path(data_dir), custom_stamp(data_dir)).get(club_id)


def _current_for_edit(path: Path) -> dict[int, ClubKits]:
    try:
        return read_custom_kits(path)
    except KitError as exc:
        logger.warning("Replacing unreadable My Club kits (kept as %s): %s", BAD_NAME, exc)
        try:
            os.replace(path, path.with_name(BAD_NAME))
        except OSError:
            logger.warning("Could not keep a copy of %s", path, exc_info=True)
        return {}


def _write(path: Path, clubs: dict[int, ClubKits]) -> None:
    data = custom_kits_data(clubs)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if parse_custom_kits(json.loads(text)) != clubs:  # never store what reads back otherwise
        raise KitError("custom kits: the saved kits would not read back the same")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not clubs:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_custom_kit(data_dir: Path, club_id: int, kits: ClubKits) -> bool:
    """Set one club's kits; False when they were already these."""
    path = custom_kits_path(data_dir)
    with _write_lock:
        clubs = _current_for_edit(path)
        if clubs.get(club_id) == kits:
            return False
        clubs[club_id] = kits
        _write(path, clubs)
        return True


def remove_custom_kit(data_dir: Path, club_id: int) -> bool:
    """Forget one club's kits, so its automatic kit applies again; False when it had none."""
    path = custom_kits_path(data_dir)
    with _write_lock:
        clubs = _current_for_edit(path)
        if club_id not in clubs:
            return False
        del clubs[club_id]
        _write(path, clubs)
        return True
