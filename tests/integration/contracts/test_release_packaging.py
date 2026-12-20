"""Offline contracts for staging, tool inputs, the installer artifact and release handoff."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest
from support.paths import ROOT
from support.portrait_distribution import qualified_source

from kitshot.desktop.app_icon import ICO_SIZES
from kitshot.setup.portrait_plugin_payload import DLL_NAME, QUALIFICATION_PATH, RESOURCE_PATH
from kitshot.setup.release_payload import UpdateError

VERSION = "1.2.3"
TAG = f"v{VERSION}"
COMMIT = "a" * 40
REPO = "owner/kitshot"
NAME = f"Kitshot-setup-{VERSION}.exe"
NOTES = """[[release]]
version = "1.2.3"

[release.en]
improved = ["Verified installer"]

[release.ko]
improved = ["설치 파일 검증"]
"""


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from installer import stage
    from scripts import verify_release

    return stage, verify_release


@pytest.fixture(params=[True, False], ids=["qualified", "unqualified"])
def inputs(tmp_path, monkeypatch, tools, request):
    stage_script, release = tools
    source = tmp_path / "source"
    if request.param:
        pair = qualified_source(source)
        rebuilt = tmp_path / DLL_NAME
        shutil.copyfile(pair / DLL_NAME, rebuilt)
    else:
        record = source / QUALIFICATION_PATH
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"qualified_version": None}), encoding="utf-8")
        rebuilt = None
    (source / "pyproject.toml").write_text(f'[project]\nversion = "{VERSION}"\n', encoding="utf-8")
    (source / "uv.lock").write_text(
        f'[[package]]\nname = "kitshot"\nversion = "{VERSION}"\nsource = {{ editable = "." }}\n',
        encoding="utf-8",
    )
    files = (
        "Start.bat",
        "config/default.toml",
        "src/kitshot/__init__.py",
        *(f"src/kitshot/{name}" for name in release.WHEEL_RESOURCES),
        *(f"src/kitshot/data/icon/kitshot-{size}.png" for size in ICO_SIZES),
    )
    for name in files:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    (source / "src/kitshot/data/whats_new.toml").write_text(NOTES, encoding="utf-8")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as package:
        for path in source.rglob("*"):
            if path.is_file():
                package.write(path, f"kitshot/{path.relative_to(source).as_posix()}")
    uv_zip = tmp_path / stage_script.UV_ZIP
    with zipfile.ZipFile(uv_zip, "w") as package:
        package.writestr("uv/uv.exe", b"synthetic uv")
    sums = tmp_path / "uv.sha256"
    sums.write_text(
        f"{hashlib.sha256(uv_zip.read_bytes()).hexdigest()}  {stage_script.UV_ZIP}\n",
        encoding="ascii",
    )
    monkeypatch.setattr(stage_script, "UV_SUMS", sums)
    stage = tmp_path / "stage"
    assert (
        stage_script.main(
            ["--archive", str(archive), "--out", str(stage), "--uv-zip", str(uv_zip), "--tag", TAG]
        )
        == 0
    )
    wheel = tmp_path / f"kitshot-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as package:
        base = source / "src"
        for path in base.rglob("*"):
            if path.is_file():
                package.write(path, path.relative_to(base).as_posix())
        package.writestr(
            f"kitshot-{VERSION}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: kitshot\nVersion: {VERSION}\n",
        )
    return {
        "source": source,
        "archive": archive,
        "stage": stage,
        "wheel": wheel,
        "uv_zip": uv_zip,
        "tag": TAG,
        "rebuilt": rebuilt,
    }


def replace_zip(package: Path, name: str, data: bytes | None) -> None:
    with zipfile.ZipFile(package) as original:
        entries = {entry: original.read(entry) for entry in original.namelist()}
    if data is None:
        del entries[name]
    else:
        entries[name] = data
    with zipfile.ZipFile(package, "w") as modified:
        for entry, content in entries.items():
            modified.writestr(entry, content)


def test_real_staging_and_packaging_gate(inputs, tools):
    _, release = tools
    release.verify_inputs(**inputs)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("tag", "tag must match"),
        ("archive version", "archive version differs"),
        ("lock version", "uv.lock Kitshot version"),
        ("archive corruption", "cannot be read"),
        ("archive resource", "Missing archive resources"),
        ("stage corruption", "Staged file differs"),
        ("stage resource", "Stage files differ"),
        ("stage uv corruption", "SHA-256"),
        ("uv corruption", "SHA-256"),
        ("wheel corruption", "not a zip file"),
        ("wheel version", "Wheel identity differs"),
        ("wheel resource", "wheel resource"),
        ("wheel stray dll", "unexpected DLL"),
    ],
)
def test_packaging_rejects_bad_inputs(inputs, tools, fault, error):
    _, release = tools
    stage = inputs["stage"]
    wheel = inputs["wheel"]
    archive = inputs["archive"]
    if fault == "tag":
        inputs["tag"] = "v1.2.4"
    elif fault == "archive version":
        replace_zip(archive, "kitshot/pyproject.toml", b'[project]\nversion = "1.2.4"\n')
    elif fault == "lock version":
        replace_zip(archive, "kitshot/uv.lock", b"package = []\n")
    elif fault == "archive corruption":
        archive.write_bytes(b"not an archive")
    elif fault == "archive resource":
        replace_zip(archive, "kitshot/config/default.toml", None)
    elif fault == "stage corruption":
        (stage / "config/default.toml").write_bytes(b"changed")
    elif fault == "stage resource":
        (stage / "kitshot.ico").unlink()
    elif fault == "stage uv corruption":
        (stage / ".bin/uv.exe").write_bytes(b"changed")
    elif fault == "uv corruption":
        inputs["uv_zip"].write_bytes(b"changed")
    elif fault == "wheel corruption":
        wheel.write_bytes(b"changed")
    elif fault == "wheel version":
        replace_zip(
            wheel, f"kitshot-{VERSION}.dist-info/METADATA", b"Name: kitshot\nVersion: 1.2.4"
        )
    elif fault == "wheel resource":
        replace_zip(wheel, "kitshot/i18n/ko.toml", None)
    elif fault == "wheel stray dll":
        replace_zip(wheel, "kitshot/data/unexpected.dll", b"candidate")

    exception = {
        "archive corruption": UpdateError,
        "uv corruption": SystemExit,
        "wheel corruption": zipfile.BadZipFile,
    }.get(fault, ValueError)
    with pytest.raises(exception, match=error):
        release.verify_inputs(**inputs)


@pytest.mark.parametrize("inputs", [True], indirect=True)
@pytest.mark.parametrize("failure", ["missing rebuild", "different rebuild", "missing wheel DLL"])
def test_qualified_rebuild_and_resource_checks_are_mandatory(inputs, tools, failure):
    _, release = tools
    if failure == "missing rebuild":
        inputs["rebuilt"] = None
        exception, error = ValueError, "requires an independent plugin rebuild"
    elif failure == "different rebuild":
        inputs["rebuilt"].write_bytes(b"changed")
        exception, error = ValueError, "rebuilt plugin differs"
    else:
        replace_zip(inputs["wheel"], f"kitshot/data/{RESOURCE_PATH.name}/{DLL_NAME}", None)
        exception, error = ValueError, "expected exactly the manager portrait DLL and manifest"
    with pytest.raises(exception, match=error):
        release.verify_inputs(**inputs)


def test_verify_pinned_inno_input_then_reject_modified_bytes(tmp_path, tools):
    _, release = tools
    setup = tmp_path / "innosetup.exe"
    setup.write_bytes(b"synthetic Inno Setup binary")
    pin = hashlib.sha256(setup.read_bytes()).hexdigest()
    assert release.check_digest(setup, pin) == pin
    setup.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        release.check_digest(setup, pin)


@pytest.fixture
def artifact(tmp_path, tools):
    _, release = tools
    stage = tmp_path / "stage"
    package = stage / "src/kitshot"
    (package / "i18n").mkdir(parents=True)
    (package / "data").mkdir()
    (package / "data/whats_new.toml").write_text(NOTES, encoding="utf-8")
    for lang in ("en", "ko"):
        shutil.copyfile(ROOT / f"src/kitshot/i18n/{lang}.toml", package / f"i18n/{lang}.toml")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / NAME).write_bytes(b"synthetic installer")
    release.package_artifact(dist, stage, VERSION)
    return dist, stage


@pytest.mark.parametrize(
    "failure", ["version", "missing English", "missing Korean", "empty Korean"]
)
def test_notes_with_missing_release_or_language_fail(artifact, tools, failure):
    _, release = tools
    dist, stage = artifact
    notes = stage / "src/kitshot/data/whats_new.toml"
    invalid = {
        "version": NOTES.replace(VERSION, "1.2.4"),
        "missing English": NOTES.replace("[release.en]", "[release.fr]"),
        "missing Korean": NOTES.replace("[release.ko]", "[release.fr]"),
        "empty Korean": NOTES.replace('["설치 파일 검증"]', '[" "]'),
    }
    notes.write_text(invalid[failure], encoding="utf-8")
    for name in ("SHA256SUMS.txt", "release-notes.md"):
        (dist / name).unlink()
    with pytest.raises(ValueError, match="release notes"):
        release.package_artifact(dist, stage, VERSION)


@pytest.mark.parametrize(
    "failure", ["missing installer", "wrong installer", "extra installer", "empty installer"]
)
def test_packaging_requires_exactly_one_compiled_installer(tmp_path, tools, failure):
    _, release = tools
    if failure == "empty installer":
        (tmp_path / NAME).touch()
    if failure in {"wrong installer", "extra installer"}:
        (tmp_path / "Kitshot-setup-1.2.4.exe").write_bytes(b"wrong build")
    if failure == "extra installer":
        (tmp_path / NAME).write_bytes(b"synthetic installer")
    with pytest.raises(ValueError, match="Compilation must produce|Empty installer"):
        release.package_artifact(tmp_path, tmp_path / "stage", VERSION)


def test_checksum_uses_the_same_portable_record_on_every_platform(artifact):
    dist, _ = artifact
    digest = hashlib.sha256((dist / NAME).read_bytes()).hexdigest()
    assert (dist / "SHA256SUMS.txt").read_bytes() == f"{digest}  {NAME}\n".encode("ascii")


@pytest.fixture
def download(artifact, tmp_path, monkeypatch, tools):
    _, release = tools
    dist, _ = artifact
    unpacked = shutil.copytree(dist, tmp_path / "download")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"{COMMIT}\trefs/tags/{TAG}\n"))
    monkeypatch.setattr(release.subprocess, "run", run)
    return unpacked, run


@pytest.mark.parametrize("annotated", [False, True])
def test_valid_tagged_download_supplies_verified_installer_checksum_and_bilingual_notes(
    download, tools, annotated
):
    _, release = tools
    dist, run = download
    if annotated:
        run.return_value.stdout = f"{'b' * 40}\trefs/tags/{TAG}\n{COMMIT}\trefs/tags/{TAG}^{{}}\n"
    release.publish(dist, TAG, COMMIT, "success", REPO)

    release_calls = [call.args[0] for call in run.call_args_list if call.args[0][0] == "gh"]
    (command,) = release_calls
    assert command == [
        "gh",
        "release",
        "create",
        TAG,
        str(dist / NAME),
        str(dist / "SHA256SUMS.txt"),
        "--repo",
        REPO,
        "--verify-tag",
        "--latest",
        "--title",
        f"Kitshot {VERSION}",
        "--notes-file",
        str(dist / "release-notes.md"),
    ]
    notes = (dist / "release-notes.md").read_text(encoding="utf-8")
    assert "## English\n" in notes and "- Verified installer\n" in notes
    assert "## 한국어\n" in notes and "- 설치 파일 검증\n" in notes
    assert NAME in notes


@pytest.mark.parametrize(
    "failure",
    [
        "untagged",
        "tag injection",
        "failed",
        "skipped",
        "missing notes",
        "one language",
        "wrong release notes version",
        "digest",
        "checksum wrong name",
        "checksum second record",
        "checksum CRLF",
        "nested download",
        "extra executable",
        "moved tag",
        "absent tag",
    ],
)
def test_publication_stays_closed_on_failed_jobs_and_bad_downloads(download, tools, failure):
    _, release = tools
    dist, run = download
    tag, result = TAG, "success"
    sums = dist / "SHA256SUMS.txt"
    if failure == "untagged":
        tag = ""
    elif failure == "tag injection":
        tag = f"{TAG}\nref=refs/heads/main"
    elif failure in {"failed", "skipped"}:
        result = "failure" if failure == "failed" else "skipped"
    elif failure == "missing notes":
        (dist / "release-notes.md").unlink()
    elif failure == "one language":
        (dist / "release-notes.md").write_text(
            "## English\n\n- English\n\n## 한국어\n", encoding="utf-8"
        )
    elif failure == "wrong release notes version":
        notes = dist / "release-notes.md"
        notes.write_text(
            notes.read_text(encoding="utf-8").replace(NAME, "Kitshot-setup-1.2.4.exe"),
            encoding="utf-8",
        )
    elif failure == "digest":
        (dist / NAME).write_bytes(b"changed after packaging")
    elif failure == "checksum wrong name":
        sums.write_bytes(
            sums.read_bytes().replace(NAME.encode("ascii"), f"../{NAME}".encode("ascii"))
        )
    elif failure == "checksum second record":
        sums.write_bytes(sums.read_bytes() * 2)
    elif failure == "checksum CRLF":
        sums.write_bytes(sums.read_bytes().replace(b"\n", b"\r\n"))
    elif failure == "nested download":
        nested = dist / "installer-1"
        entries = list(dist.iterdir())
        nested.mkdir()
        for entry in entries:
            entry.rename(nested / entry.name)
    elif failure == "extra executable":
        (dist / "extra.exe").write_bytes(b"unexpected executable")
    elif failure == "moved tag":
        run.return_value.stdout = f"{COMMIT}\trefs/tags/{TAG}\n{'b' * 40}\trefs/tags/{TAG}^{{}}\n"
    elif failure == "absent tag":
        run.return_value.stdout = ""

    with pytest.raises(ValueError):
        release.publish(dist, tag, COMMIT, result, REPO)
    assert not any(call.args[0][0] == "gh" for call in run.call_args_list)


def test_release_workflow_keeps_packaging_on_the_success_path():
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    installer = workflow.split("\n  installer:\n")[1].split("\n  release:\n")[0]
    steps = re.split(r"(?m)^      - ", installer)
    gates = [
        next(step for step in steps if marker in step)
        for marker in (
            "python installer/stage.py",
            "-m scripts.verify_release inputs",
            "-m scripts.verify_release digest",
            "-m scripts.verify_release package",
            "id: upload",
        )
    ]
    assert gates == sorted(gates, key=steps.index)
    assert "uses: actions/upload-artifact@v4" in gates[-1]
    for step in gates:
        assert not re.search(r"(?m)^        (if|continue-on-error):", step)
    rebuild = gates[1]
    assert "Get-BuildInput '" in rebuild and "Get-FileHash $zip -Algorithm SHA256" in rebuild
    assert (
        rebuild.index("-File ./installer/plugin/manager-portrait/test.ps1")
        < rebuild.index("-File ./installer/plugin/manager-portrait/build.ps1")
        < rebuild.index("-m scripts.verify_release inputs")
    )
    assert (
        gates[2].index("-m scripts.verify_release digest")
        < gates[2].index("if ($LASTEXITCODE)")
        < gates[2].index("Start-Process")
        < gates[2].index("& $iscc")
    )
    release = workflow.split("\n  release:\n")[1]
    approval = workflow.split("\n  approval:\n")[1].split("\n  release:\n")[0]
    assert "needs: [source, installer]" in approval
    assert (
        "!cancelled() && needs.source.result == 'success' && needs.installer.result == 'success'"
        in approval
    )
    assert "needs.source.outputs.tag != ''" in approval
    assert "needs: [installer, approval]" in release
    assert (
        "!cancelled() && needs.approval.result == 'success' && needs.installer.result == 'success'"
        in release
    )
    assert "needs.installer.outputs.tag != ''" in release
    release_steps = re.split(r"(?m)^      - ", release)
    guard = next(
        step for step in release_steps if step.startswith("name: Require the installer artifact ID")
    )
    download = next(
        step for step in release_steps if step.startswith("uses: actions/download-artifact@v4")
    )
    publication = next(
        step for step in release_steps if "-m scripts.verify_release publish" in step
    )
    assert (
        release_steps.index(guard)
        < release_steps.index(download)
        < release_steps.index(publication)
    )
    for step in (guard, download, publication):
        assert not re.search(r"(?m)^        (if|continue-on-error):", step)
    artifact_id = "${{ needs.installer.outputs.artifact-id }}"
    assert f"          INSTALLER_ARTIFACT_ID: {artifact_id}" in guard
    assert 'if [[ ! "$INSTALLER_ARTIFACT_ID" =~ ^[1-9][0-9]*$ ]]; then' in guard
    assert "exit 1" in guard
    download_inputs = dict(
        line.strip().split(": ", 1)
        for line in download.split("        with:\n", 1)[1].splitlines()
        if line.strip()
    )
    assert download_inputs == {
        "artifact-ids": artifact_id,
        "path": "dist",
        "merge-multiple": "true",
    }
    assert "-m scripts.verify_release publish --dist dist" in publication
