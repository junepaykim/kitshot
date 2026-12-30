"""FEAT-015: a folder or drive of the user's choice for the downloaded model files.

The chosen folder is Hugging Face's HF_HOME (hub/, xet/ and assets/ inside it), written to
config/local.toml as `[paths] model_cache_dir`, checked before it is saved, and handed to every
process that checks, downloads, loads or deletes the model files.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tomllib
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

import pytest

from kitshot.persistence.settings import (
    MODEL_CACHE_KEY,
    SettingsError,
    load_model_cache_dir,
    load_paths,
    local_path,
)
from kitshot.platform import platform_info
from kitshot.setup import cleanup, folder_setup, launch, model_download, models
from kitshot.setup.folder_setup import RealDisk, check_model_folder, write_local_path
from kitshot.setup.model_download import ModelDownload

NATIVE = platform_info.current()
HF_KEYS = ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE")


@pytest.fixture
def hf_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No HF_* folder set, and whatever `apply_cache_env` sets undone after the test."""
    for key in (*HF_KEYS, "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setenv(key, "")  # recorded, so the value before is put back
        monkeypatch.delenv(key)


# --- the check ------------------------------------------------------------------------------


class WindowsDisk:
    """A Windows PC's folders, by their lower-cased paths; some cannot be written."""

    def __init__(
        self,
        folders: set[str],
        files: set[str] = frozenset(),  # type: ignore[assignment]
        read_only: set[str] = frozenset(),  # type: ignore[assignment]
    ) -> None:
        self.folders = {f.lower() for f in folders}
        self.files = {f.lower() for f in files}
        self.read_only = {f.lower() for f in read_only}

    def is_dir(self, path: PurePath) -> bool:
        return str(path).lower() in self.folders

    def is_file(self, path: PurePath) -> bool:
        return str(path).lower() in self.files

    def can_write(self, path: PurePath) -> bool:
        return str(path).lower() not in self.read_only

    def names(self, path: PurePath) -> list[str]:
        inside = str(path).lower() + "\\"
        return [
            f[len(inside) :]
            for f in self.folders
            if f.startswith(inside) and "\\" not in f[len(inside) :]
        ]


FM_WIN = r"C:\Users\me\Documents\Sports Interactive\Football Manager 27"
DISK = WindowsDisk(
    {
        "C:\\",
        "D:\\",
        "E:\\",
        r"D:\Models",
        r"D:\Models\hub",
        r"D:\Models\hub\models--org--name",
        FM_WIN,
    },
    files={r"D:\notes.txt"},
    read_only={"E:\\"},
)


def check(text: str) -> folder_setup.ModelFolderCheck:
    return check_model_folder(text, "windows", DISK, fm_user_dir=PureWindowsPath(FM_WIN))


def test_an_existing_folder_or_a_new_one_on_a_drive_that_is_there_is_taken() -> None:
    assert check(r"D:\Models").folder == PureWindowsPath(r"D:\Models")
    made_later = check(r'  "D:\KitshotModels\New"  ')  # pasted with quotes; made on save
    assert made_later.ok and made_later.folder == PureWindowsPath(r"D:\KitshotModels\New")
    assert made_later.problem == ""


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "empty"),
        ("Models", "not_full"),
        (r"D:\notes.txt", "file"),
        (r"D:\notes.txt\inside", "file"),
        (r"F:\Models", "no_drive"),
        (r"E:\Models", "not_writable"),
        (FM_WIN, "inside_fm"),
        (FM_WIN.upper() + r"\graphics\models", "inside_fm"),  # hard rule 2, whatever the case
        (FM_WIN + r"\games", "inside_fm"),  # hard rule 1
    ],
)
def test_refusals(text: str, problem: str) -> None:
    found = check(text)
    assert not found.ok and found.problem == problem


def test_a_picked_hub_folder_is_corrected_to_the_folder_above() -> None:
    found = check(r"D:\Models\hub")
    assert found.ok and found.folder == PureWindowsPath(r"D:\Models") and found.problem == "hub"
    # A folder named hub with no models in it is taken as it is.
    empty = WindowsDisk({"D:\\", r"D:\Empty\hub"})
    taken = check_model_folder(r"D:\Empty\hub", "windows", empty)
    assert taken.folder == PureWindowsPath(r"D:\Empty\hub") and taken.problem == ""


def test_on_this_system_links_into_fm27s_folder_are_refused(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    (fm / "games").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(fm, target_is_directory=True)
    except OSError:
        pytest.skip("this system cannot make links")
    found = check_model_folder(str(link / "models"), NATIVE, RealDisk(), fm_user_dir=fm)
    assert found.problem == "inside_fm"
    fine = check_model_folder(str(tmp_path / "models"), NATIVE, RealDisk(), fm_user_dir=fm)
    assert fine.ok


def test_the_real_disk_tries_writing(tmp_path: Path) -> None:
    disk = RealDisk()
    assert disk.can_write(tmp_path)
    assert not disk.can_write(tmp_path / "missing")
    assert list(tmp_path.iterdir()) == []  # the test file is gone again
    (tmp_path / "hub" / "models--a--b").mkdir(parents=True)
    assert disk.names(tmp_path / "hub") == ["models--a--b"]
    assert disk.names(tmp_path / "missing") == []


# --- the local file and the settings --------------------------------------------------------


def test_the_local_file_writes_and_clears_the_folder_and_keeps_the_rest(
    config_file: Path,
) -> None:
    local = local_path(config_file)
    local.write_text(
        "# mine\n[paths]\nfm_user_dir = '/somewhere' # keep\n# end\n", encoding="utf-8"
    )
    folder = config_file.parent / "models"
    write_local_path(local, "model_cache_dir", str(folder))
    text = local.read_text(encoding="utf-8")
    assert "# mine" in text and "# keep" in text and "# end" in text
    assert tomllib.loads(text)["paths"] == {
        "fm_user_dir": "/somewhere",
        "model_cache_dir": str(folder),
    }
    local.write_text(text.replace("fm_user_dir = '/somewhere' # keep\n", ""), encoding="utf-8")
    paths = load_paths(config_file)
    assert paths.model_cache_dir == folder
    assert paths.origins[MODEL_CACHE_KEY] == str(local)
    assert str(folder) in paths.describe(MODEL_CACHE_KEY)
    assert load_model_cache_dir(config_file) == folder
    write_local_path(local, "model_cache_dir", "")  # Reset
    assert tomllib.loads(local.read_text(encoding="utf-8"))["paths"]["model_cache_dir"] == ""
    paths = load_paths(config_file)
    assert paths.model_cache_dir is None and load_model_cache_dir(config_file) is None
    assert paths.describe(MODEL_CACHE_KEY) == "Hugging Face's own cache (not set)"


def test_an_older_defaults_file_without_the_key_still_takes_it_from_the_local_file(
    config_file: Path,
) -> None:
    text = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        "\n".join(line for line in text.splitlines() if not line.startswith("model_cache_dir")),
        encoding="utf-8",
    )
    assert load_paths(config_file).model_cache_dir is None
    folder = config_file.parent / "models"
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    assert load_paths(config_file).model_cache_dir == folder


def test_a_folder_inside_fm27s_folder_set_by_hand_is_refused(config_file: Path) -> None:
    fm = load_paths(config_file).fm_user_dir
    assert fm is not None
    write_local_path(local_path(config_file), "model_cache_dir", str(fm / "graphics" / "m"))
    with pytest.raises(SettingsError, match="model_cache_dir"):
        load_paths(config_file)


def test_the_windows_launch_offers_a_wsl_model_folder_in_windows_form(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text("[paths]\nmodel_cache_dir = '/mnt/d/KitshotModels'\n", encoding="utf-8")
    assert launch.wsl_paths(local, "windows") == {
        "model_cache_dir": ("/mnt/d/KitshotModels", r"D:\KitshotModels")
    }
    assert (
        folder_setup.value_to_write(PurePosixPath("/mnt/d/KitshotModels"), "wsl")
        == r"D:\KitshotModels"
    )


# --- the Hugging Face environment -----------------------------------------------------------


def test_cache_env_points_every_hf_folder_into_the_chosen_one(tmp_path: Path) -> None:
    base = {
        "HF_HOME": "C:/hf",
        "HUGGINGFACE_HUB_CACHE": "C:/old",
        "HF_XET_CACHE": "C:/x",
        "PATH": "p",
    }
    env = models.cache_env(tmp_path, base)
    assert {k: env[k] for k in HF_KEYS} == {
        "HF_HOME": str(tmp_path),
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_XET_CACHE": str(tmp_path / "xet"),
        "HF_ASSETS_CACHE": str(tmp_path / "assets"),
    }
    assert "HUGGINGFACE_HUB_CACHE" not in env and env["PATH"] == "p"
    assert base["HF_HOME"] == "C:/hf"  # the base is not changed
    assert models.cache_env(None, base) == base  # none chosen: as it was


def test_the_chosen_folder_wins_over_the_environment(tmp_path: Path) -> None:
    env = {"HF_HUB_CACHE": "/elsewhere/hub"}
    assert models.hub_cache_root(env) == Path("/elsewhere/hub")
    assert models.hub_cache_root(env, model_cache_dir=tmp_path) == tmp_path / "hub"
    assert models.hub_cache_root(models.cache_env(tmp_path, env)) == tmp_path / "hub"


def test_apply_cache_env_changes_this_process_only_when_a_folder_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hf_env: None
) -> None:
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "/old")
    models.apply_cache_env(None)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == "/old" and "HF_HOME" not in os.environ
    models.apply_cache_env(tmp_path)
    assert "HUGGINGFACE_HUB_CACHE" not in os.environ
    assert os.environ["HF_XET_CACHE"] == str(tmp_path / "xet")
    assert models.hub_cache_root() == tmp_path / "hub"


def test_status_and_ready_now_look_in_the_chosen_folder(tmp_path: Path) -> None:
    now = models.status(models.CUTOUT_MODEL, model_cache_dir=tmp_path)
    assert now.cache == tmp_path / "hub" and not now.ready
    assert not models.ready_now(models.CUTOUT_MODEL, model_cache_dir=tmp_path)


# --- the processes --------------------------------------------------------------------------


def test_the_download_child_gets_the_folder_as_it_is_when_it_starts(tmp_path: Path) -> None:
    chosen: list[Path | None] = [None]
    download = ModelDownload(
        ["x"], env={"PATH": "p", "HF_HUB_OFFLINE": "1"}, cache_dir=lambda: chosen[0]
    )
    env = download._child_env()
    assert "HF_HOME" not in env and "HF_HUB_OFFLINE" not in env  # online, default cache
    chosen[0] = tmp_path
    env = download._child_env()
    assert env["HF_HOME"] == str(tmp_path) and env["HF_XET_CACHE"] == str(tmp_path / "xet")


def test_kitshot_models_child_downloads_into_the_chosen_folder(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, hf_env: None
) -> None:
    from kitshot.cli import main

    folder = config_file.parent / "models"
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    snapshot = models.status(models.CUTOUT_MODEL, model_cache_dir=folder)
    manifest = model_download.manifest_id(snapshot.cache, snapshot.missing, required=snapshot.files)
    seen: dict[str, Any] = {}

    def run_child(out: io.StringIO, *, files: object, approved_manifest: str) -> int:
        seen["hub"] = models.hub_cache_root()
        seen["xet"] = os.environ.get("HF_XET_CACHE")
        assert files == snapshot.files and approved_manifest == manifest
        return 0

    monkeypatch.setattr(models, "run_child", run_child)
    args = ["--config", str(config_file), "models", "--child", "--model", models.CUTOUT_MODEL]
    assert main(args, out=io.StringIO()) == 2
    assert not seen
    models.apply_cache_env(folder)  # the approved child inherits the controller's cache environment
    assert main([*args, "--approved-manifest", manifest], out=io.StringIO()) == 0
    assert seen == {"hub": folder / "hub", "xet": str(folder / "xet")}


def test_approved_child_completes_in_the_shown_custom_folder_after_config_changes(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, hf_env: None
) -> None:
    from support.hub import put

    from kitshot.cli import main

    approved = config_file.parent / "approved cache"
    later = config_file.parent / "later cache"
    cache = models.HubCache(approved / "hub")
    files = models.files_for("realvis")
    for f in files[1:]:
        put(cache.root, f)
    models.apply_cache_env(approved)  # the child inherits the controller's frozen environment
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    write_local_path(local_path(config_file), "model_cache_dir", str(later))
    attempted: list[models.ModelFile] = []

    def fetch(f: models.ModelFile, report: object) -> None:
        attempted.append(f)
        assert models.hub_cache_root() == cache.root
        assert os.environ["HF_XET_CACHE"] == str(approved / "xet")
        put(cache.root, f)

    monkeypatch.setattr(model_download, "hf_fetch", fetch)
    token = model_download.manifest_id(cache.root, files[:1], required=files)
    args = [
        "--config",
        str(config_file),
        "models",
        "--child",
        "--approved-manifest",
        token,
        "--model",
        "realvis",
    ]
    out = io.StringIO()
    assert main(args, out=out) == 0
    assert attempted == list(files[:1]) and models.status("realvis", cache).ready
    assert '"type":"done"' in out.getvalue().replace(" ", "")
    assert not later.exists()


def test_kitshot_models_reports_the_chosen_folder(config_file: Path) -> None:
    from kitshot.cli import main

    folder = config_file.parent / "models"
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    out = io.StringIO()
    main(["--config", str(config_file), "models", "--model", models.CUTOUT_MODEL], out=out)
    assert f"Cache        {folder / 'hub'}" in out.getvalue()


def test_the_first_run_console_says_another_folder_can_be_chosen(tmp_path: Path) -> None:
    from kitshot.setup import operations

    lines: list[str] = []
    asked: list[str] = []
    code = operations.prepare_models(
        model=models.CUTOUT_MODEL,
        download=True,
        confirmed=False,
        report=lambda line, flush=False: lines.append(line),
        ask=lambda q: asked.append(q) or "n",
        interactive=lambda: True,
        run_download=lambda m: models.DownloadStatus(),
        cache=models.HubCache(tmp_path / "hub"),
        folder_tip=True,
    )
    assert code == 3 and asked
    assert lines[-2] == operations.FOLDER_TIP and lines[-1] == "Not downloaded."


def test_the_worker_and_its_companion_start_from_the_folder_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.platform import procs
    from kitshot.runtime import companion_process
    from kitshot.runtime.worker_process import WorkerProxy

    chosen: list[Path | None] = [tmp_path / "a"]
    proxy = WorkerProxy(
        ["kitshot", "worker"],
        db_path=tmp_path / "facegen.db",
        environment=lambda: models.cache_env(chosen[0]),
    )
    envs: list[dict[str, str]] = []

    def popen(command: list[str], **kw: Any) -> object:
        envs.append(kw["env"])
        raise OSError("not started in this test")

    monkeypatch.setattr(procs, "popen_json", popen)
    with pytest.raises(OSError):
        proxy._spawn()
    chosen[0] = tmp_path / "b"
    with pytest.raises(OSError):
        companion_process.CompanionChild(
            ["kitshot", "companion"], tmp_path / "facegen.db", env=proxy._base_env()
        )
    assert envs[0]["HF_HOME"] == str(tmp_path / "a")
    assert envs[1]["HF_HOME"] == str(tmp_path / "b")


def test_a_broken_setting_while_running_raises_without_environment_fallback(
    tmp_path: Path,
) -> None:
    from kitshot.runtime.worker_process import WorkerProxy

    def broken() -> dict[str, str]:
        raise SettingsError("local.toml cannot be read")

    proxy = WorkerProxy(["x"], db_path=tmp_path / "facegen.db", environment=broken)
    with pytest.raises(models.CacheInspectionError, match="local.toml cannot be read"):
        proxy._base_env()


def test_reload_environment_asks_a_live_worker_to_leave_between_jobs(tmp_path: Path) -> None:
    from support.desktop import status

    from kitshot.runtime.worker_process import WorkerProxy

    proxy = WorkerProxy(["x"], db_path=tmp_path / "facegen.db", start_paused=True)
    sent: list[str] = []
    proxy._send_to = lambda child, cmd, **kw: sent.append(cmd) or True  # type: ignore[method-assign]
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    proxy._child = child  # type: ignore[assignment]
    proxy._child_status = status("running", current=object())
    # Never "pause", which ends a draw at once and which Resume or Generate now undoes.
    assert proxy.reload_environment() and sent == ["reload"]
    assert proxy._recycle_cpu.is_set()  # the companion is closed before the next start
    proxy._child = None
    proxy._restart_at = proxy._clock() + 100
    assert proxy.reload_environment()
    assert proxy._restart_at <= proxy._clock()  # a pending restart starts now


def test_a_reload_asked_just_before_a_start_closes_the_companion_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from kitshot.runtime.worker_process import WorkerProxy

    class LateEvent(threading.Event):
        """Not set at the first look, set at the next: reload_environment ran in between."""

        looks = 0

        def is_set(self) -> bool:
            LateEvent.looks += 1
            return LateEvent.looks > 1

    proxy = WorkerProxy(["x"], db_path=tmp_path / "facegen.db")
    proxy._recycle_cpu = LateEvent()
    proxy._cpu = object()  # type: ignore[assignment]
    spawned: list[int] = []
    monkeypatch.setattr(proxy, "_spawn", lambda: spawned.append(1))
    proxy._run_child()
    assert spawned == []  # the supervisor closes the old companion on its next pass


def test_a_worker_process_asked_to_reload_leaves_between_jobs_whatever_follows(
    config_file: Path,
) -> None:
    from factories import player
    from support.web import fake_worker, synced

    db_path = synced(config_file, [player(1001, name="Mine")])
    svc = fake_worker(config_file, db_path)
    assert not svc._leave_if_paused()

    class Link:  # as in a worker process: what it is told goes nowhere
        def __getattr__(self, name: str) -> Any:
            return lambda *a, **kw: None

    svc._link = Link()  # type: ignore[assignment]
    svc.request_reload()
    svc.resume()  # Resume (or Generate now) does not undo it
    assert svc._leave_if_paused()
    assert svc.exit is not None and svc.exit.reason == "reloaded"


def test_the_worker_process_reads_the_reload_command() -> None:
    from kitshot.runtime.worker_child import _read_commands

    class Svc:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def request_reload(self) -> None:
            self.calls.append("reload")

        def stop_now(self, exit_now: object) -> None:
            self.calls.append("stop")

    svc = Svc()
    _read_commands(['{"cmd": "reload"}\n'], svc, exit_now=lambda code: None)  # type: ignore[arg-type]
    assert svc.calls == ["reload", "stop"]


def test_the_download_child_is_given_the_parents_defaults_file(tmp_path: Path) -> None:
    from kitshot.setup import model_download

    config = tmp_path / "other.toml"
    command = model_download.child_command(("python", "-m", "kitshot.cli"), config)
    assert command == ["python", "-m", "kitshot.cli", "--config", str(config), "models", "--child"]
    assert ModelDownload(config=config)._command[-4:] == [
        "--config",
        str(config),
        "models",
        "--child",
    ]


def test_the_folder_reader_refuses_a_folder_inside_fm27s_set_by_hand(config_file: Path) -> None:
    fm = load_paths(config_file).fm_user_dir
    assert fm is not None
    inside = fm / "graphics" / "m"
    write_local_path(local_path(config_file), "model_cache_dir", str(inside))
    with pytest.raises(SettingsError, match="model_cache_dir"):
        load_model_cache_dir(config_file)
    assert load_model_cache_dir(config_file, check=False) == inside  # Reset still reads it


def test_on_wsl_a_missing_drive_is_refused_not_looked_for_in_mnt() -> None:
    class WslDisk:
        def is_dir(self, path: PurePath) -> bool:
            return str(path) in {"/", "/mnt", "/mnt/c", "/mnt/d"}

        def is_file(self, path: PurePath) -> bool:
            return False

        def can_write(self, path: PurePath) -> bool:
            return True  # as root, /mnt could be written

        def names(self, path: PurePath) -> list[str]:
            return []

    assert check_model_folder(r"F:\Models", "wsl", WslDisk()).problem == "no_drive"
    found = check_model_folder(r"D:\Models\New", "wsl", WslDisk())
    assert found.ok and str(found.folder) == "/mnt/d/Models/New"


def test_cleanup_lists_and_deletes_only_kitshots_models_in_the_chosen_folder(
    config_file: Path,
) -> None:
    folder = config_file.parent / "models"
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    hub = models.HubCache(folder / "hub")
    mine = hub.repo_dir(models.TAGGER)
    (mine / "snapshots" / "abc").mkdir(parents=True)
    (mine / "snapshots" / "abc" / "model.onnx").write_bytes(b"x" * 1000)
    locks = folder / "hub" / ".locks" / mine.name
    locks.mkdir(parents=True)
    other = hub.repo_dir("someone/else")
    other.mkdir(parents=True)
    places = cleanup.Places(load_paths(config_file), root=config_file.parent, uv=lambda: None)
    assert places.hub().root == folder / "hub"
    found = {i.key: i for i in cleanup.inventory(places)}
    assert found[cleanup.MODELS].where == folder / "hub"
    outcomes = cleanup.remove([cleanup.MODELS], places)
    assert all(o.removed for o in outcomes)
    assert not mine.exists() and not locks.exists()
    assert other.is_dir() and folder.is_dir()  # never the folder itself or another model


def test_the_custom_portrait_cutout_runs_with_the_folders_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from kitshot.pipeline import custom_portraits

    seen: dict[str, Any] = {}

    def run(args: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen["env"] = kw["env"]
        return subprocess.CompletedProcess(args, 2, b"", b"")

    monkeypatch.setattr(custom_portraits, "run_quiet", run)
    with pytest.raises(custom_portraits.CustomPortraitError):
        custom_portraits._remove_background(Image.new("RGB", (8, 8)), tmp_path)
    assert seen["env"]["HF_HOME"] == str(tmp_path)
