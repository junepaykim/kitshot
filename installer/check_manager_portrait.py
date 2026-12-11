"""Check the optional distribution against the release decision and the rebuilt binary.

Run after staging, before signing or distributing the app. An unqualified development
candidate may live under installer/, but cannot become an installable app resource.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from kitshot.setup.portrait_plugin_payload import DLL_NAME, RESOURCE_DIR, read_payload


def check(source: Path, stage: Path, wheel: Path, rebuilt: Path | None) -> None:
    decision = json.loads(
        (source / "installer/plugin/manager-portrait/distribution.json").read_text("utf-8")
    )
    qualified = decision["qualified_version"]
    app_relative = Path("src/kitshot/data") / RESOURCE_DIR
    with zipfile.ZipFile(wheel) as archive:
        wheel_dir = zipfile.Path(archive, at=f"kitshot/data/{RESOURCE_DIR}/")
        source_dir, stage_dir = source / app_relative, stage / app_relative
        if (stage / "installer").exists() or any(
            name.startswith(("installer/", "plugin/")) for name in archive.namelist()
        ):
            raise ValueError("development project leaked into the app distribution")
        # The Standard source payload currently ships no other raw DLLs. Catch misplaced
        # candidates and game/loader/interop assemblies anywhere in either distribution.
        stage_dlls = {p.relative_to(stage) for p in stage.rglob("*") if p.suffix.lower() == ".dll"}
        wheel_dlls = {name for name in archive.namelist() if name.lower().endswith(".dll")}
        if stage_dlls - {app_relative / DLL_NAME} or wheel_dlls - {wheel_dir.at + DLL_NAME}:
            raise ValueError("unexpected DLL in app distribution")
        if qualified is None:
            if source_dir.exists() or stage_dir.exists() or wheel_dir.exists():
                raise ValueError("unqualified manager portrait plugin in app distribution")
            return
        source_payload = read_payload(source_dir)
        manifest = json.loads(source_dir.joinpath("manifest.json").read_text("utf-8"))
        if (
            source_payload.version != qualified
            or source_payload.sha256 != decision["sha256"]
            or manifest["tested"] != decision["tested"]
        ):
            raise ValueError("plugin identity or support matrix differs from qualification")
        for directory in (stage_dir, wheel_dir):
            if read_payload(directory) != source_payload or (
                directory.joinpath("manifest.json").read_bytes()
                != source_dir.joinpath("manifest.json").read_bytes()
            ):
                raise ValueError("staged or wheel resources differ from tagged source")
        if rebuilt is None:
            raise ValueError("release requires an independent plugin rebuild")
        if rebuilt.read_bytes() != source_payload.data:
            raise ValueError("rebuilt plugin differs from tagged source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--rebuilt", type=Path)
    args = parser.parse_args()
    check(args.source, args.stage, args.wheel, args.rebuilt)
