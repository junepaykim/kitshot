"""Filesystem boundary for FM27 portrait packs under graphics/kitshot/ (Hard Rule 2).

Every write and deletion is guarded against escaping <FM27 user dir>/graphics/kitshot/,
following symbolic links or junctions, or touching other packs. Atomic replacement and
skipping unchanged config.xml files keep writes idempotent.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

from kitshot.platform.locking import file_lock


class PublishError(RuntimeError):
    """Publishing needs a valid destination under FM27's graphics/kitshot/."""


PACKS = "kitshot"
"""Our folder in FM27's graphics folder (AGENTS.md rule 2)."""
CUSTOM_PACK = "!Kitshot_Custom"
"""The first pack inside graphics/kitshot/, showing only the active career's custom pictures."""
PUBLISH_LOCK = "publish.lock"


def packs_root(fm_user_dir: Path) -> Path:
    return fm_user_dir / "graphics" / PACKS


def pack_dir(fm_user_dir: Path, career_key: str) -> Path:
    """This career's pack folder. Refuses any key that would leave graphics/kitshot/."""
    root = packs_root(fm_user_dir)
    if (
        not career_key
        or career_key in (".", "..")
        or career_key.casefold() == CUSTOM_PACK.casefold()
        or any(c in career_key for c in "/\\:")
    ):
        raise PublishError(f"bad career key {career_key!r}")
    folder = root / career_key
    _guard(folder, fm_user_dir)
    return folder


def _guard(path: Path, fm_user_dir: Path) -> None:
    # Resolve the configured FM directory, then keep writes under its graphics/kitshot/.
    root = packs_root(fm_user_dir.resolve())
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise PublishError(f"refusing to write outside {root}: {path}")


def config_xml(ids: Iterable[int], *, custom_names: Mapping[int, str] | None = None) -> str:
    """Map each picture in both FM person namespaces.

    Database people use the numeric ID; generated players and staff use ``r-<ID>``.
    The save adapter does not expose an authoritative graphics-ID flag, and the
    eligibility ``is_newgen`` flag is not one (staff can be first seen mid-career).
    Keep both aliases to the same PNG rather than guess from age, role or ID range.
    Both records point to the same filename, including content-versioned custom pictures.
    """
    records = "".join(
        f'\t\t<record from="{custom_names[i] if custom_names else i}"'
        f' to="graphics/pictures/person/{prefix}{i}/portrait"/>\n'
        for i in sorted(set(ids))
        for prefix in ("", "r-")
    )
    return (
        "<record>\n"
        '\t<boolean id="preload" value="false"/>\n'
        '\t<boolean id="amap" value="false"/>\n'
        '\t<list id="maps">\n'
        f"{records}"
        "\t</list>\n"
        "</record>\n"
    )


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.part")
    # The publish lock is held. Discard any interrupted write before opening a fresh file.
    tmp.unlink(missing_ok=True)
    stream = tmp.open("xb")
    try:
        with stream:
            stream.write(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _published_png(path: Path) -> bool:
    from PIL import Image

    if not path.is_file() or _is_link(path):
        return False
    try:
        with Image.open(path) as picture:
            if picture.format != "PNG":
                return False
            picture.verify()
    except OSError as exc:
        if exc.errno is not None:
            raise
        return False
    except SyntaxError:
        return False
    return True


def write_config(
    folder: Path,
    ids: Iterable[int],
    fm_user_dir: Path,
    *,
    custom_names: Mapping[int, str] | None = None,
) -> bool:
    """Write config.xml if its content would change. Returns whether it was written."""
    path = folder / "config.xml"
    _guard(path, fm_user_dir)
    text = config_xml(ids, custom_names=custom_names).encode("utf-8")
    if path.is_file() and path.read_bytes() == text:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, text)
    return True


def deactivate_packs(fm_user_dir: Path, keep: str | None) -> tuple[str, ...]:
    """Make every pack but `keep` map nothing; their pictures stay. Returns those changed.

    Only folders under graphics/kitshot/ that have a config.xml are touched.
    """
    root = packs_root(fm_user_dir)
    if not root.is_dir():
        return ()
    changed = []
    for folder in sorted(root.iterdir()):
        if (
            (keep is not None and folder.name in (keep, CUSTOM_PACK))
            or folder.is_symlink()
            or not folder.is_dir()
        ):
            continue
        if (folder / "config.xml").is_file() and write_config(folder, (), fm_user_dir):
            changed.append(folder.name)
    return tuple(changed)


def remove_packs(fm_user_dir: Path, data_dir: Path) -> bool:
    """Delete graphics/kitshot/ and everything in it, which the uninstaller offers: FM27
    shows its own photos again from its next start or Reload Skin. Return False when there
    was nothing to remove. A later publish writes the pictures again.

    Refuses (PublishError) when FM27's graphics folder leads elsewhere (a junction or a
    symbolic link): publishing refuses to write there too, so a folder of ours found there
    is not ours. A link or junction with our name is removed, not what it leads to."""
    with file_lock(data_dir / PUBLISH_LOCK):
        return _remove_root(packs_root(fm_user_dir), fm_user_dir)


def _remove_root(root: Path, fm_user_dir: Path) -> bool:
    if not root.exists() and not _is_link(root):
        return False
    graphics, expected = root.parent, fm_user_dir.resolve() / "graphics"
    if graphics.resolve() != expected:
        raise PublishError(
            f"refusing to delete outside {expected}: {graphics} leads to {graphics.resolve()}"
        )
    if _is_link(root):
        root.unlink()
        return True
    shutil.rmtree(root)
    return True


def _is_link(path: Path) -> bool:
    """A symbolic link or (on Windows) a junction: removing it leaves what it leads to."""
    return path.is_symlink() or path.is_junction()
