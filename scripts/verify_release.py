"""Verify the Windows release inputs and downloaded assets without running their contents."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
SHA256 = r"[0-9a-f]{64}"
RELEASE_NOTES = "release-notes.md"
CHECKSUMS = "SHA256SUMS.txt"
LANGUAGES = (("en", "English"), ("ko", "한국어"))
WHEEL_RESOURCES = ("data/kit_catalog.json", "data/whats_new.toml", "i18n/en.toml", "i18n/ko.toml")


def read_toml(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def project_version(source: Path) -> str:
    version = read_toml(source / "pyproject.toml")["project"]["version"]
    if not re.fullmatch(VERSION, version):
        raise ValueError(f"Invalid project version: {version!r}")
    return version


def check_digest(path: Path, expected: str) -> str:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if not re.fullmatch(SHA256, expected) or expected != actual:
        raise ValueError(f"{path.name}: SHA-256 {actual} does not match {expected!r}")
    return actual


def files_at(folder: Path) -> set[str]:
    files = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Unexpected link: {path}")
        if path.is_file():
            files.add(path.relative_to(folder).as_posix())
    return files


def check_stage(archive: Path, stage: Path, uv_zip: Path, version: str) -> None:
    from installer.stage import ICO, stage_uv
    from kitshot.desktop.app_icon import ICO_SIZES
    from kitshot.setup.release_payload import unpack_payload

    # The archive and stage must each have the complete installer inputs and the same bytes.
    with tempfile.TemporaryDirectory() as folder:
        unpacked = Path(folder)
        files = unpack_payload(archive, unpacked)
        paths = {path.as_posix() for path in files}
        required = {
            "Start.bat",
            "pyproject.toml",
            "uv.lock",
            "config/default.toml",
            "src/kitshot/__init__.py",
            *(f"src/kitshot/{path}" for path in WHEEL_RESOURCES),
            *(f"src/kitshot/data/icon/kitshot-{size}.png" for size in ICO_SIZES),
        }
        if missing := required - paths:
            raise ValueError(f"Missing archive resources: {sorted(missing)}")
        if project_version(unpacked) != version:
            raise ValueError("Source archive version differs from the checkout")
        packages = read_toml(unpacked / "uv.lock")["package"]
        if [
            package["version"]
            for package in packages
            if package["name"] == "kitshot" and package.get("source") == {"editable": "."}
        ] != [version]:
            raise ValueError("uv.lock Kitshot version differs from pyproject.toml")
        if len(files) != len(paths):
            raise ValueError("Duplicate archive entries")
        if files_at(stage) != paths | {".bin/uv.exe", ICO}:
            raise ValueError("Stage files differ from the source archive and installer resources")
        for path in files:
            if (stage / path).read_bytes() != (unpacked / path).read_bytes():
                raise ValueError(f"Staged file differs from the source archive: {path}")
        uv_exe = stage_uv(uv_zip, unpacked)
        check_digest(stage / ".bin/uv.exe", hashlib.sha256(uv_exe.read_bytes()).hexdigest())
        if (stage / ICO).read_bytes()[:4] != b"\x00\x00\x01\x00":
            raise ValueError("Invalid staged installer icon")


def check_wheel(wheel: Path, stage: Path, version: str) -> None:
    from kitshot.desktop.app_icon import ICO_SIZES

    with zipfile.ZipFile(wheel) as package:
        names = package.namelist()
        if len(names) != len(set(names)) or package.testzip() is not None:
            raise ValueError("Invalid or duplicate wheel entries")
        (metadata,) = (name for name in names if re.fullmatch(r"[^/]+\.dist-info/METADATA", name))
        info = BytesParser().parsebytes(package.read(metadata))
        if info.get_all("Name") != ["kitshot"] or info.get_all("Version") != [version]:
            raise ValueError("Wheel identity differs from pyproject.toml")
        resources = (*WHEEL_RESOURCES, *(f"data/icon/kitshot-{size}.png" for size in ICO_SIZES))
        for path in resources:
            entry = f"kitshot/{path}"
            if entry not in names or package.read(entry) != (stage / "src" / entry).read_bytes():
                raise ValueError(f"Missing or mismatched wheel resource: {entry}")


def verify_inputs(
    source: Path,
    archive: Path,
    stage: Path,
    wheel: Path,
    uv_zip: Path,
    tag: str,
    rebuilt: Path | None,
) -> None:
    from installer.check_manager_portrait import check as check_portrait

    version = project_version(source)
    if tag and tag != f"v{version}":
        raise ValueError(f"Release tag must match pyproject.toml (v{version})")
    check_stage(archive, stage, uv_zip, version)
    check_wheel(wheel, stage, version)
    check_portrait(source, stage, wheel, rebuilt, archive)


def installer_name(version: str) -> str:
    if not re.fullmatch(VERSION, version):
        raise ValueError(f"Invalid installer version: {version!r}")
    return f"Kitshot-setup-{version}.exe"


def write_release_notes(stage: Path, output: Path, version: str) -> None:
    package = stage / "src/kitshot"
    data = read_toml(package / "data/whats_new.toml")
    releases = [entry for entry in data.get("release", []) if entry["version"] == version]
    if len(releases) != 1:
        raise ValueError(f"Expected one release notes entry for {version}")
    lines = []
    for lang, heading in LANGUAGES:
        groups = releases[0].get(lang)
        if not groups:
            raise ValueError(f"Missing {heading} release notes for {version}")
        titles = read_toml(package / f"i18n/{lang}.toml")["whats_new"]["kind"]
        lines.extend([f"## {heading}", ""])
        for kind, notes in groups.items():
            if (
                not isinstance(notes, list)
                or not notes
                or any(
                    not isinstance(note, str) or not note.strip() or len(note.splitlines()) != 1
                    for note in notes
                )
            ):
                raise ValueError(f"Empty or invalid {lang}.{kind} release notes")
            lines.extend([f"### {titles[kind]}", "", *(f"- {note}" for note in notes), ""])
    lines.extend(
        [
            "## Installation",
            "",
            (
                f"Download {installer_name(version)} and run it. Windows SmartScreen warns "
                "about it because it is not signed: choose More info, then Run anyway. "
                "Already installed? Choose Check for updates in the Kitshot sidebar."
            ),
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_artifact(dist: Path, version: str) -> tuple[Path, Path, Path]:
    name = installer_name(version)
    installer, sums, notes = (dist / path for path in (name, CHECKSUMS, RELEASE_NOTES))
    entries = list(dist.iterdir())
    if {path.name for path in entries} != {name, CHECKSUMS, RELEASE_NOTES} or any(
        not path.is_file() or path.is_symlink() for path in entries
    ):
        raise ValueError(f"Expected exactly {name}, {CHECKSUMS} and {RELEASE_NOTES}")
    entry = re.fullmatch(rf"({SHA256})  {re.escape(name)}\n", sums.read_bytes().decode("ascii"))
    if entry is None:
        raise ValueError(f"{CHECKSUMS} must contain one checksum for {name}")
    if installer.stat().st_size == 0:
        raise ValueError(f"Empty installer: {name}")
    check_digest(installer, entry[1])
    text = notes.read_text(encoding="utf-8")
    for _, heading in LANGUAGES:
        if not re.search(rf"^## {heading}\n(?:(?!^## )[\s\S])*?^- \S", text, re.MULTILINE):
            raise ValueError(f"Missing {heading} release notes in the artifact")
    if f"\n## Installation\n\nDownload {name} and run it." not in text:
        raise ValueError("Release notes do not match the installer version")
    return installer, sums, notes


def package_artifact(dist: Path, stage: Path, version: str) -> None:
    name = installer_name(version)
    installer = dist / name
    if list(dist.iterdir()) != [installer] or not installer.is_file() or installer.is_symlink():
        raise ValueError(f"Compilation must produce exactly {name}")
    if installer.stat().st_size == 0:
        raise ValueError(f"Empty installer: {name}")
    with installer.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    (dist / CHECKSUMS).write_bytes(f"{checksum}  {name}\n".encode("ascii"))
    write_release_notes(stage, dist / RELEASE_NOTES, version)
    verify_artifact(dist, version)


def assert_tag_commit(tag: str, commit: str, repository: str) -> None:
    ref = f"refs/tags/{tag}"
    peeled = f"{ref}^{{}}"
    matches = subprocess.run(
        ["git", "ls-remote", "--tags", f"https://github.com/{repository}.git", ref, peeled],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    refs = {name: sha for sha, name in (line.split("\t") for line in matches.stdout.splitlines())}
    if refs.get(peeled, refs.get(ref)) != commit:
        raise ValueError(f"{tag} no longer points at the built commit")


def publish(dist: Path, tag: str, commit: str, installer_result: str, repository: str) -> None:
    if not re.fullmatch(rf"v{VERSION}", tag):
        raise ValueError("Publication requires a version tag")
    if installer_result != "success":
        raise ValueError("Publication requires a successful installer job")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Publication requires the built commit")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", repository):
        raise ValueError("Invalid GitHub repository")

    version = tag[1:]
    installer, sums, notes = verify_artifact(dist, version)
    assert_tag_commit(tag, commit, repository)
    subprocess.run(
        [
            "gh",
            "release",
            "create",
            tag,
            str(installer),
            str(sums),
            "--repo",
            repository,
            "--verify-tag",
            "--latest",
            "--title",
            f"Kitshot {version}",
            "--notes-file",
            str(notes),
        ],
        check=True,
        timeout=300,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    digest = commands.add_parser("digest")
    digest.add_argument("file", type=Path)
    digest.add_argument("sha256")

    inputs = commands.add_parser("inputs")
    for flag in ("archive", "stage", "wheel", "uv-zip"):
        inputs.add_argument(f"--{flag}", type=Path, required=True)
    inputs.add_argument("--source", type=Path, default=Path("."))
    inputs.add_argument("--tag", default="")
    inputs.add_argument("--rebuilt", type=Path)

    package = commands.add_parser("package")
    package.add_argument("--dist", type=Path, required=True)
    package.add_argument("--stage", type=Path, required=True)

    release = commands.add_parser("publish")
    release.add_argument("--dist", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "digest":
        check_digest(args.file, args.sha256)
    elif args.command == "inputs":
        verify_inputs(
            args.source, args.archive, args.stage, args.wheel, args.uv_zip, args.tag, args.rebuilt
        )
    elif args.command == "package":
        package_artifact(args.dist, args.stage, project_version(args.stage))
    else:
        publish(
            args.dist,
            os.environ["RELEASE_TAG"],
            os.environ["BUILT_COMMIT"],
            os.environ["INSTALLER_RESULT"],
            os.environ["GITHUB_REPOSITORY"],
        )


if __name__ == "__main__":
    main()
