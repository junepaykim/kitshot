"""Read installed 2D home-kit mappings, with a disposable local metadata cache."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Any

from kitshot.core.kit_values import GameShirt
from kitshot.datasource.photos import OUR_PACKS, _walk

logger = logging.getLogger(__name__)

CACHE_DIR = "kit-packs"
INDEX_FORMAT = 1
MAX_CONFIG_BYTES = 16 * 1024 * 1024
MAX_PNG_BYTES = 16 * 1024 * 1024
_HOME = re.compile(r"graphics/pictures/team/([0-9]{1,10})/kits/home", re.IGNORECASE)


def _parts(relative: str) -> list[str]:
    parts = relative.replace("\\", "/").split("/")
    if any(
        not part
        or part.endswith((" ", "."))
        or ":" in part
        or "\x00" in part
        or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError("unsafe pack path")
    return parts


def _safe_file(graphics: Path, relative: str, limit: int) -> tuple[Path, list[int]]:
    parts = _parts(relative)
    if parts[0].lower() in OUR_PACKS:
        raise ValueError("Kitshot pack path")
    path = graphics
    for part in parts:
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise ValueError("linked pack path")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError("invalid pack file size or type")
    return path, [info.st_size, info.st_mtime_ns, info.st_ino]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if not path.is_symlink():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
    except (OSError, ValueError):
        pass
    return {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".pack-", delete=False
        ) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, separators=(",", ":"))
        os.replace(temp, path)
    except (OSError, TypeError, ValueError):
        logger.warning("Could not keep the local kit-pack cache")
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove a temporary kit-pack cache file")


def _cache_folder(graphics: Path, data_dir: Path | None) -> Path | None:
    if data_dir is None:
        return None
    path = data_dir / CACHE_DIR
    try:
        if (
            not path.resolve().is_relative_to(graphics.resolve().parent)
            and not path.is_symlink()
            and not path.is_junction()
        ):
            return path
    except (OSError, RuntimeError):
        pass
    logger.warning("Unsafe kit-pack cache location")
    return None


def _previous_folders(value: Any) -> dict[str, Any]:
    """Only pass well-formed directory entries back to the shared walker."""
    if not isinstance(value, dict):
        return {}
    folders = {}
    for name, row in value.items():
        try:
            if name:
                _parts(name)
            if not isinstance(row, dict):
                continue
            subdirs, config = row["subdirs"], row["config"]
            if not isinstance(subdirs, list) or any(
                not isinstance(child, str) or _parts(child) != [child] for child in subdirs
            ):
                continue
            if config is not None and (
                not isinstance(config, str) or config.lower() != "config.xml"
            ):
                continue
            folders[name] = row
        except (KeyError, ValueError):
            continue
    return folders


def _parse_config(path: Path, stamp: list[int]) -> dict[str, str]:
    with path.open("rb") as stream:
        contents = stream.read(MAX_CONFIG_BYTES + 1)
    info = path.stat()
    if len(contents) > MAX_CONFIG_BYTES or [info.st_size, info.st_mtime_ns, info.st_ino] != stamp:
        raise ValueError("config changed during read")
    # Standard FM mappings are XML without a DTD. Disallow entity declarations.
    encoding = "utf-16" if contents.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    xml = contents.decode(encoding)
    if "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper():
        raise ValueError("unsupported XML declaration")
    mappings = {}
    for record in ET.fromstring(xml).iter("record"):
        match = _HOME.fullmatch(record.get("to", ""))
        if match is None:
            continue
        try:
            parts = _parts(record.get("from", ""))
        except ValueError:
            continue
        if not parts[-1].lower().endswith(".png"):
            parts[-1] += ".png"
        mappings[str(int(match[1]))] = "/".join(parts)
    return mappings


def _scan(graphics: Path, cache: Path | None) -> dict[int, tuple[Path, list[int]]]:
    index_path = cache / "index.json" if cache is not None else None
    previous = _read_json(index_path) if index_path is not None else {}
    root = str(graphics.absolute())
    if previous.get("format") != INDEX_FORMAT or previous.get("root") != root:
        previous = {}
    try:
        folders, configs = _walk(graphics, _previous_folders(previous.get("folders")))
    except OSError:
        logger.warning("Could not scan external kit packs")
        return {}

    old = previous.get("configs")
    if not isinstance(old, dict):
        old = {}
    current = {}
    selected = {}
    # Newest config wins; equal timestamps are resolved by the relative config path.
    for relative, *stamp in sorted(configs, key=lambda row: (-row[2], row[0])):
        try:
            path, actual_stamp = _safe_file(graphics, relative, MAX_CONFIG_BYTES)
            if actual_stamp != stamp:
                raise ValueError("config changed during scan")
            cached = old.get(relative)
            if (
                isinstance(cached, dict)
                and cached.get("stamp") == stamp
                and isinstance(cached.get("mappings"), dict)
            ):
                mappings = cached["mappings"]
            else:
                mappings = _parse_config(path, stamp)
        except (OSError, ValueError, KeyError, ET.ParseError):
            logger.warning("Could not read external kit-pack config")
            continue
        current[relative] = {"stamp": stamp, "mappings": mappings}
        for club, source in mappings.items():
            if not isinstance(club, str) or not re.fullmatch(r"[0-9]{1,10}", club):
                continue
            if int(club) in selected or not isinstance(source, str):
                continue
            try:
                _parts(source)
                png = path.parent / source
                selected[int(club)] = _safe_file(
                    graphics, png.relative_to(graphics).as_posix(), MAX_PNG_BYTES
                )
            except (OSError, ValueError):
                logger.warning("Could not read mapped external kit PNG")
    state = {"format": INDEX_FORMAT, "root": root, "folders": folders, "configs": current}
    if index_path is not None and state != previous:
        _write_json(index_path, state)
    return selected


def scan_kit_packs(graphics_dir: Path | None, data_dir: Path | None) -> dict[int, Path]:
    """Find the newest safe home PNG for each club, using the incremental folder index."""
    if graphics_dir is None or graphics_dir.is_symlink() or graphics_dir.is_junction():
        return {}
    cache = _cache_folder(graphics_dir, data_dir)
    return {club: path for club, (path, _) in _scan(graphics_dir, cache).items()}


def load_pack_shirts[T](
    graphics_dir: Path | None,
    data_dir: Path | None,
    *,
    extract: Callable[[Path, GameShirt | None], T | None],
    encode: Callable[[T], dict[str, Any]],
    decode: Callable[[dict[str, Any]], T],
    extractor_version: int,
    hints: Mapping[int, GameShirt] | None = None,
    only: frozenset[int] | None = None,
) -> dict[int, T]:
    """Read selected home shirts, caching the extractor's structured metadata per club.

    The caller supplies the reader and its metadata codec, keeping this module independent
    of the pixel analyzer. A None result is cached as well. The caller owns data_dir, which
    must be outside the FM user folder.
    """
    if graphics_dir is None or graphics_dir.is_symlink() or graphics_dir.is_junction():
        return {}
    cache = _cache_folder(graphics_dir, data_dir)
    results = {}
    for club, (path, stamp) in _scan(graphics_dir, cache).items():
        if only is not None and club not in only:
            continue
        hint = hints.get(club) if hints is not None else None
        key = {
            "path": str(path.absolute()),
            "stamp": stamp,
            "extractor": extractor_version,
            "hint": json.loads(json.dumps(asdict(hint))) if hint is not None else None,
        }
        entry = cache / f"{club}.json" if cache is not None else None
        previous = _read_json(entry) if entry is not None else {}
        if previous.get("key") == key and "shirt" in previous:
            try:
                value = previous["shirt"]
                if value is not None:
                    if not isinstance(value, dict):
                        raise TypeError("invalid cached shirt")
                    results[club] = decode(value)
                continue
            except (TypeError, ValueError, KeyError):
                pass
        try:
            shirt = extract(path, hint)
            _, after = _safe_file(
                graphics_dir, path.relative_to(graphics_dir).as_posix(), MAX_PNG_BYTES
            )
            if after != stamp:
                raise ValueError("PNG changed during extraction")
        except (OSError, ValueError):
            logger.warning("Could not extract external kit PNG")
            continue
        if shirt is not None:
            results[club] = shirt
        else:
            logger.warning("Unrecognized external kit PNG")
        if entry is not None:
            _write_json(entry, {"key": key, "shirt": encode(shirt) if shirt is not None else None})
    return results
