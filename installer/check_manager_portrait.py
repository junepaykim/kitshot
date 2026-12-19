"""Check the optional distribution against the release decision and the rebuilt binary.

Run after staging, before signing or distributing the app. An unqualified development
candidate may live under installer/, but cannot become an installable app resource.
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from kitshot.setup import update
from kitshot.setup.portrait_plugin_payload import (
    DLL_NAME,
    MANIFEST_NAME,
    RESOURCE_DIR,
    RESOURCE_PATH,
    read_payload,
    read_qualified_payload,
)


def _check_files(names: list[str], resource: str) -> None:
    for name in names:
        path = PurePosixPath(name.lower())
        if path.parts[0] in {"installer", "plugin"}:
            raise ValueError("development project leaked into the app distribution")
        if {"personal", "personal-public-base", "personal-refresh.json"} & set(path.parts):
            raise ValueError("private files leaked into the app distribution")
        if path.suffix == ".dll" and name != f"{resource}/{DLL_NAME}":
            raise ValueError("unexpected DLL in app distribution")


def check(source: Path, stage: Path, wheel: Path, rebuilt: Path | None, archive: Path) -> None:
    payload = read_qualified_payload(source)
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(wheel) as package:
        # Check the actual tagged archive through the updater independently of the installer.
        temp = Path(folder)
        installed = temp / "installed"
        installed.mkdir()
        files = update.unpack_payload(archive, temp / "unpacked")
        update.apply_payload(installed, temp / "unpacked", files, temp / "backup")
        wheel_dir = zipfile.Path(package, at=f"kitshot/data/{RESOURCE_DIR}/")
        _check_files(package.namelist(), wheel_dir.at.rstrip("/"))
        for tree in (stage, installed):
            _check_files(
                [p.relative_to(tree).as_posix() for p in tree.rglob("*")], RESOURCE_PATH.as_posix()
            )
        for directory in (stage / RESOURCE_PATH, installed / RESOURCE_PATH, wheel_dir):
            if payload is None:
                if directory.exists():
                    raise ValueError("unqualified manager portrait plugin in app distribution")
                continue
            if read_payload(directory) != payload or (
                directory.joinpath(MANIFEST_NAME).read_bytes()
                != (source / RESOURCE_PATH / MANIFEST_NAME).read_bytes()
            ):
                raise ValueError("distribution resources differ from tagged source")
        if payload is None:
            return
        if rebuilt is None:
            raise ValueError("release requires an independent plugin rebuild")
        if rebuilt.read_bytes() != payload.data:
            raise ValueError("rebuilt plugin differs from tagged source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--rebuilt", type=Path)
    args = parser.parse_args()
    check(args.source, args.stage, args.wheel, args.rebuilt, args.archive)
