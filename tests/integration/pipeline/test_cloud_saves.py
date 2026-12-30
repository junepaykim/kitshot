"""Cloud saves (FEAT-023): the newest of the local and the Steam/Epic cloud saves is read, and
the Xbox app's cloud saves, which are not read, are named in the no-save message."""

from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from factories import player, snapshot

from kitshot.core.problems import diagnose, problem_values
from kitshot.core.records import Snapshot
from kitshot.datasource.snapshots import find_latest_save, list_saves
from kitshot.i18n import Translator
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import sync_operation
from kitshot.platform import fm_paths
from kitshot.platform.fm_paths import xbox_save_names
from kitshot.runtime.contracts import SyncRequest
from kitshot.web.messages import problem, problem_line


@pytest.fixture(autouse=True)
def synthetic_xbox_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fm_paths, "_info_cache", {})
    monkeypatch.setattr(fm_paths, "system_info", lambda kind, disk: fm_paths.WindowsInfo())


XBOX_PACKAGE = "SportsInteractive.FootballManager27_8wekyb3d8bbwe"


def write_save(folder: Path, name: str, mtime: int, data: bytes | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data if data is not None else f"{name} {mtime}".encode())
    os.utime(path, (mtime, mtime))
    return path


def utf16(text: str) -> bytes:
    """A string as the Xbox app writes one in containers.index: its length, then UTF-16."""
    return struct.pack("<I", len(text)) + text.encode("utf-16-le")


def xbox_containers(local_app_data: Path, *names: str, package: str = XBOX_PACKAGE) -> Path:
    """A containers.index naming `names`, among other strings and numbers."""
    folder = local_app_data / "Packages" / package / "SystemAppData" / "wgs" / "000900000_0000"
    folder.mkdir(parents=True, exist_ok=True)
    data = struct.pack("<II", 14, len(names)) + utf16(package) + struct.pack("<Q", 1 << 60)
    for name in names:
        data += utf16(name) + utf16(name) + utf16('"0x8DD1A2B3C4D5E6F"') + bytes(range(16))
    index = folder / "containers.index"
    index.write_bytes(data)
    return index


@pytest.fixture
def cloud(tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """FM27's folder in Local AppData, as detection finds it: the test defaults leave the
    setting empty here (`write_config` points it at tmp_path) and tests/conftest.py finds none."""
    folder = tmp_path / "AppData" / "Local" / "Sports Interactive" / "Football Manager 27"
    folder.mkdir(parents=True)
    text = config_file.read_text(encoding="utf-8")
    line = f'fm_cloud_dir = "{(tmp_path / "fm-cloud").as_posix()}"'
    assert text.count(line) == 1
    config_file.write_text(text.replace(line, 'fm_cloud_dir = ""'), encoding="utf-8")
    found = {"paths.fm_cloud_dir": folder}
    monkeypatch.setattr("kitshot.persistence.settings.detect_folder", found.get)
    return folder


class Source:
    def __init__(self) -> None:
        self.read: list[bytes] = []

    def load(self, path: Path) -> Snapshot:
        self.read.append(path.read_bytes())
        return snapshot([player(1001)])


# --- which save ------------------------------------------------------------------------------


def test_the_newest_save_of_every_folder_is_read_first(tmp_path: Path) -> None:
    local, steam, epic = tmp_path / "games", tmp_path / "cloud", tmp_path / "epic"
    write_save(local, "local.fm", 100)
    write_save(steam, "steam.fm", 300)
    write_save(epic, "epic.fm", 200)
    write_save(steam, "Last Save Overwrite Backup.fm", 400)
    saves = list_saves([local, steam, epic, tmp_path / "missing"])
    assert [p.name for p in saves] == ["steam.fm", "epic.fm", "local.fm"]
    assert find_latest_save([local, steam]) == steam / "steam.fm"
    assert find_latest_save(local) == local / "local.fm"  # one folder, as before
    assert find_latest_save([tmp_path / "missing"]) is None


def test_of_two_equally_new_saves_the_local_one_wins(tmp_path: Path) -> None:
    local, steam = tmp_path / "games", tmp_path / "cloud"
    write_save(steam, "steam.fm", 100)
    write_save(local, "local.fm", 100)
    assert find_latest_save([local, steam]) == local / "local.fm"


def test_the_settings_list_the_local_folder_then_steams_and_epics(
    config_file: Path, cloud: Path
) -> None:
    paths = load_settings(defaults_path=config_file).paths
    assert paths.fm_cloud_dir == cloud
    assert paths.save_dirs == (
        paths.games_dir,
        cloud / "cloud" / "games",
        cloud / "epic_cloud" / "games",
    )
    assert paths.describe("paths.fm_cloud_dir") == f"{cloud} (found on this PC)"


def test_without_fm27s_folder_no_folder_counts(config_file: Path, cloud: Path) -> None:
    paths = load_settings(defaults_path=config_file).paths
    assert replace(paths, fm_user_dir=None).save_dirs == ()


def test_a_sync_reads_a_newer_cloud_save_and_leaves_it_as_it_was(
    config_file: Path, cloud: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    assert settings.paths.games_dir is not None
    write_save(settings.paths.games_dir, "local.fm", 1_800_000_000, b"the local save")
    steam = write_save(cloud / "cloud" / "games", "steam.fm", 1_800_000_100, b"the cloud save")
    before = steam.stat()
    source = Source()
    sync_operation.sync_save(conn, settings, source)
    assert source.read == [b"the cloud save"]
    after = steam.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert steam.read_bytes() == b"the cloud save"
    assert sorted(p.name for p in steam.parent.iterdir()) == ["steam.fm"]
    assert (settings.paths.snapshots_dir / "steam.fm").read_bytes() == b"the cloud save"


def test_a_newer_local_save_beats_an_older_cloud_save(
    config_file: Path, cloud: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    assert settings.paths.games_dir is not None
    write_save(cloud / "epic_cloud" / "games", "epic.fm", 1_800_000_000, b"the cloud save")
    write_save(settings.paths.games_dir, "local.fm", 1_800_000_100, b"the local save")
    source = Source()
    sync_operation.sync_save(conn, settings, source)
    assert source.read == [b"the local save"]


# --- the Xbox app's cloud saves --------------------------------------------------------------


def test_the_xbox_apps_save_names_are_read_from_its_containers_index(cloud: Path) -> None:
    local = cloud.parents[1]
    xbox_containers(
        local, "Evan Kim - Telford 2 (before skin QA).fm", "Last Save Overwrite Backup.fm"
    )
    xbox_containers(local, "games\\Career.fm", package="SportsInteractive.FootballManager26_x")
    assert xbox_save_names(cloud) == ["Evan Kim - Telford 2 (before skin QA).fm"]


def test_no_xbox_saves_without_containers_or_outside_local_app_data(
    cloud: Path, tmp_path: Path
) -> None:
    assert xbox_save_names(cloud) == []
    (cloud.parents[1] / "Packages" / XBOX_PACKAGE / "SystemAppData" / "wgs").mkdir(parents=True)
    assert xbox_save_names(cloud) == []
    xbox_containers(tmp_path, "Career.fm")
    assert xbox_save_names(tmp_path / "Football Manager 27") == []  # not in Sports Interactive


def test_no_save_but_an_xbox_cloud_save_says_to_save_locally(
    config_file: Path, cloud: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    xbox_containers(cloud.parents[1], "Career (2027).fm")
    (cloud / "cloud" / "games").mkdir(parents=True)  # Steam's, empty; no Epic folder
    with pytest.raises(sync_operation.NoSaveError) as caught:
        sync_operation.sync_save(conn, settings, Source())
    raw = str(caught.value)
    assert raw.startswith(
        f"No save found in {settings.paths.games_dir}, {cloud / 'cloud' / 'games'}."
    )
    assert "epic_cloud" not in raw
    assert diagnose(raw) == "cloud_save"
    assert problem_values("cloud_save", raw) == {"name": "Career (2027).fm"}
    ko = problem("sync", "동기화", raw, Translator("ko"))
    assert ko is not None
    assert ko.cause == "클라우드 세이브(Career (2027).fm)가 감지되었습니다."
    assert ko.todo == "FM27에서 ‘로컬’로 저장하면 Kitshot이 자동으로 읽습니다."
    assert "Career (2027).fm" in problem_line(raw, Translator("en"))


def test_no_save_at_all_keeps_the_old_message(
    config_file: Path, cloud: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    with pytest.raises(sync_operation.NoSaveError) as caught:
        sync_operation.sync_save(conn, settings, Source())
    raw = str(caught.value)
    assert raw == f"No save found in {settings.paths.games_dir}"
    assert diagnose(raw) == "no_save"
    assert problem_values("no_save", raw) == {"folders": str(settings.paths.games_dir)}


@pytest.mark.parametrize(
    ("evidence", "kind", "notice"),
    [
        ("none", "no_save", ""),
        ("package", "no_save", ". Xbox / PC Game Pass"),
        ("unnamed", "cloud_save_unnamed", ". Xbox cloud containers detected."),
        ("named", "cloud_save", ". The Xbox app's cloud save (Synthetic.fm)"),
    ],
)
def test_missing_save_sync_warns_without_recording_or_writing_to_fm(
    config_file: Path, cloud: Path, evidence: str, kind: str, notice: str
) -> None:
    from contextlib import closing

    from kitshot.persistence import db

    settings = load_settings(defaults_path=config_file)
    paths = settings.paths
    assert paths.games_dir is not None
    paths.games_dir.mkdir(parents=True)
    (cloud / "epic_cloud" / "games").mkdir(parents=True)
    if evidence == "package":
        (cloud.parents[1] / "Packages" / XBOX_PACKAGE).mkdir(parents=True)
    elif evidence == "unnamed":
        xbox_containers(cloud.parents[1])
    elif evidence == "named":
        xbox_containers(cloud.parents[1], "Synthetic.fm")

    def tree() -> dict:
        return {
            str(path): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for root in (paths.fm_user_dir, cloud.parents[1])
            for path in (root, *root.rglob("*"))
        }

    before = tree()
    source = Source()
    with closing(db.connect(paths.db_path)) as conn:
        with pytest.raises(sync_operation.NoSaveError) as caught:
            sync_operation.sync_save(conn, settings, source)
        raw = str(caught.value)
    folders = ", ".join(map(str, paths.searched_save_dirs))
    assert raw.startswith(f"No save found in {folders}{notice}")
    assert diagnose(raw) == kind
    if kind == "no_save":
        assert problem_values(kind, raw) == {"folders": folders}
    if evidence != "none":
        assert "Local" in raw
    entries = []
    result = sync_operation.execute_sync(
        SyncRequest(str(paths.db_path), str(config_file)),
        lambda: source,
        log=lambda line, level: entries.append((line, level)),
    )
    assert result.error == raw and result.outcome == "failed"
    assert entries == [(raw, "warning")]
    with closing(db.connect(paths.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM sync_runs").fetchone()[0] == 0
    assert source.read == []
    assert tree() == before


def test_folder_names_do_not_imply_xbox_cloud_saves(cloud: Path, config_file: Path) -> None:
    paths = load_settings(defaults_path=config_file).paths
    paths = replace(paths, fm_user_dir=cloud / "Xbox cloud containers detected")
    raw = sync_operation.no_save_message(paths)
    assert diagnose(raw) == "no_save"
    assert problem_values("no_save", raw) == {"folders": str(paths.games_dir)}
