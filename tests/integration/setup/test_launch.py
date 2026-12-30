"""`kitshot launch`, what Start.bat runs after `uv sync` (Phase 11): Start.bat stays thin and
its decisions are here."""

from __future__ import annotations

import io
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
from support.config import write_config

from kitshot.cli import main
from kitshot.core.settings_values import MODEL_CHOICES
from kitshot.desktop import instance
from kitshot.setup import launch


def test_tee_writes_the_console_and_the_log_without_progress_lines() -> None:
    console, log = io.StringIO(), io.StringIO()
    tee = launch.Tee(console, log)
    print("Rust code   in use", file=tee)
    print("   42%  4.9 GB of 11.6 GB  file 3 of 24: unet", file=tee)
    tee.write("partial")
    tee.flush()
    assert console.getvalue().splitlines() == [
        "Rust code   in use",
        "   42%  4.9 GB of 11.6 GB  file 3 of 24: unet",
        "partial",
    ]
    lines = log.getvalue().splitlines()
    assert len(lines) == 1 and lines[0].endswith(" Rust code   in use")  # time-stamped


def test_a_large_log_is_set_aside(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "start.log"
    f = launch.open_log(path)
    assert f is not None
    f.write("x" * (launch.LOG_LIMIT + 1))
    f.close()
    f = launch.open_log(path)
    assert f is not None
    f.close()
    assert (tmp_path / "logs" / "start.log.1").stat().st_size > launch.LOG_LIMIT
    assert path.stat().st_size == 0
    assert launch.open_log(None) is None


def test_open_running_says_nothing_runs(tmp_path: Path) -> None:
    out = io.StringIO()
    assert launch.open_running(tmp_path, out) == launch.NOT_RUNNING
    assert out.getvalue() == "" and not (tmp_path / instance.OPEN_REQUEST_NAME).exists()


def test_open_running_asks_the_running_app_for_its_window(tmp_path: Path) -> None:
    lock = instance.InstanceLock(tmp_path)
    assert lock.acquire()
    taken = threading.Event()

    def running_app() -> None:  # what desktop.Refresher does every second
        for _ in range(100):
            if instance.take_open_request(tmp_path):
                taken.set()
                return
            time.sleep(0.05)

    threading.Thread(target=running_app).start()
    out = io.StringIO()
    try:
        assert launch.open_running(tmp_path, out, timeout=5) == launch.OPENED
    finally:
        lock.release()
    assert taken.is_set() and "its window opens" in out.getvalue()


def test_open_running_reports_an_app_that_does_not_answer(tmp_path: Path) -> None:
    lock = instance.InstanceLock(tmp_path)
    assert lock.acquire()
    out = io.StringIO()
    try:
        assert launch.open_running(tmp_path, out, timeout=0.2) == launch.NO_ANSWER
    finally:
        lock.release()
    assert "did not answer" in out.getvalue()


def test_prepare_goes_on_after_a_missing_wheel_and_declined_models() -> None:
    out = io.StringIO()
    steps: list[str] = []

    def native(o: io.StringIO) -> int:
        steps.append("native")
        return 3

    def models(o: io.StringIO) -> int:
        steps.append("models")
        return 3

    assert launch.prepare(out, native_step=native, models_step=models) == 0  # type: ignore[arg-type]
    assert steps == ["native", "models"]
    text = out.getvalue()
    assert "Warning: the prebuilt Rust extension is not installed" in text
    assert "The dashboard offers the download" in text


def test_an_unexpected_error_in_a_step_is_a_warning() -> None:
    out = io.StringIO()

    def broken(o: io.StringIO) -> int:
        raise ConnectionResetError("the network went away")

    assert launch.prepare(out, native_step=broken, models_step=lambda o: 0) == 0  # type: ignore[arg-type]
    assert "Warning: ConnectionResetError: the network went away" in out.getvalue()


def test_prepare_is_quiet_when_all_is_there() -> None:
    out = io.StringIO()
    assert launch.prepare(out, native_step=lambda o: 0, models_step=lambda o: 0) == 0
    assert "Warning" not in out.getvalue() and "not downloaded" not in out.getvalue()


def test_the_download_question_and_its_answer_reach_the_log() -> None:
    console, log = io.StringIO(), io.StringIO()
    tee = launch.Tee(console, log)
    ask = launch.asker(tee, read=lambda: "y")  # type: ignore[arg-type]
    assert ask("Download 11.6 GB from Hugging Face? [y/N] ") == "y"
    assert console.getvalue() == "Download 11.6 GB from Hugging Face? [y/N] "
    assert "answer: 'y'" in log.getvalue()


def test_kitshot_launch_open_running_from_the_command_line(config_file: Path) -> None:
    out = io.StringIO()
    log = config_file.parent / "data" / "logs" / "start.log"
    code = main(
        ["--config", str(config_file), "launch", "--open-running", "--log", str(log)], out=out
    )
    assert code == launch.NOT_RUNNING
    assert log.is_file()  # opened for appending, nothing to say
    assert not (config_file.parent / "data" / "facegen.db").exists()  # no database needed


def cache_upstream_animagine(cache: Path) -> None:
    """Keep the console model step active, independent of the machine's model cache."""
    from support.hub import put

    from kitshot.setup import models

    for f in models.files_for("animagine"):
        put(cache, f)


def test_kitshot_launch_runs_the_wheel_and_the_models_steps(config_file: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from kitshot.setup import operations as setup_operations

    cache = config_file.parent / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    cache_upstream_animagine(cache)
    seen: list[tuple[str, object]] = []

    def fake_native(*, install, report):  # type: ignore[no-untyped-def]
        seen.append(("native", install))
        report("Rust code   not in use")
        return 3

    def fake_models(  # type: ignore[no-untyped-def]
        *, model, download, confirmed, report, ask, interactive, run_download, cache, folder_tip
    ):
        seen.append(("models", (model, download, confirmed)))
        assert folder_tip  # the console says another drive can be chosen (FEAT-015)
        return 0

    monkeypatch.setattr(setup_operations, "prepare_native", fake_native)
    monkeypatch.setattr(setup_operations, "prepare_models", fake_models)
    log = config_file.parent / "start.log"
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch", "--log", str(log)], out=out) == 0
    # The custom model in the defaults file is offered before a database exists.
    assert seen == [("native", True), ("models", ("animagine", True, False))]
    assert "Rust code   not in use" in log.read_text(encoding="utf-8")
    assert "Warning: the prebuilt Rust extension" in out.getvalue()
    assert not (config_file.parent / "data" / "facegen.db").exists()


@pytest.mark.parametrize("restart", [False, True])
def test_default_first_launch_defers_model_download(
    tmp_path: Path, monkeypatch, restart: bool
) -> None:  # type: ignore[no-untyped-def]
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, read_model_onboarding, read_overrides
    from kitshot.setup import operations

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    if restart:
        with closing(db.connect(path)) as conn:
            assert read_model_onboarding(conn).pending
    native: list[bool] = []
    monkeypatch.setattr(
        operations, "prepare_native", lambda *, install, **kw: native.append(install) or 0
    )
    monkeypatch.setattr(
        operations, "prepare_models", lambda **kw: pytest.fail("premature model step")
    )
    monkeypatch.setattr(launch.sys, "stdin", Console())
    out = io.StringIO()
    assert main(["--config", str(config), "launch"], out=out) == 0
    assert native == [True]
    assert "The dashboard will recommend a model and offer the download" in out.getvalue()
    assert path.exists() == restart
    if restart:
        with closing(db.connect(path)) as conn:
            assert read_model_onboarding(conn).pending
            assert read_overrides(conn) == {}


def test_kitshot_launch_offers_the_model_chosen_in_settings(config_file: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 15e: only the selected model's files are offered."""
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, set_override
    from kitshot.setup import operations as setup_operations

    conn = db.connect(load_settings(defaults_path=config_file).paths.db_path)
    set_override(conn, "style.model", "realvis", config_file)
    conn.close()
    chosen: list[str] = []
    monkeypatch.setattr(setup_operations, "prepare_native", lambda **kwargs: 0)
    monkeypatch.setattr(
        setup_operations, "prepare_models", lambda *, model, **kwargs: chosen.append(model) or 0
    )
    assert main(["--config", str(config_file), "launch"], out=io.StringIO()) == 0
    assert chosen == ["realvis"]


@pytest.mark.parametrize("cached", [True, False])
def test_pending_first_launch_preserves_custom_role_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, read_model_onboarding, set_override
    from kitshot.setup import operations

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    with closing(db.connect(path)) as conn:
        set_override(conn, "style.staff_model", "animagine", config)
        assert read_model_onboarding(conn).pending
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    if cached:
        cache_upstream_animagine(cache)
    seen: list[tuple[str, ...]] = []
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(
        operations, "prepare_models", lambda *, model, **kw: seen.append(model.role_models()) or 0
    )
    out = io.StringIO()
    assert main(["--config", str(config), "launch"], out=out) == 0
    if cached:
        assert seen == [("realvis", "animagine", "realvis")]
    else:
        assert seen == []
        assert (
            "Review the compact model terms and confirm the download on the dashboard"
            in out.getvalue()
        )
    with closing(db.connect(path)) as conn:
        assert load_settings(conn, config).style.role_models() == (
            "realvis",
            "animagine",
            "realvis",
        )
        assert read_model_onboarding(conn).pending


@pytest.mark.parametrize("origin", ["new", "upgrade"])
def test_established_default_model_still_prompts(tmp_path: Path, monkeypatch, origin: str) -> None:  # type: ignore[no-untyped-def]
    import sqlite3

    from fixtures.db.supported import finish_fixture, install_supported

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, read_model_onboarding, set_override
    from kitshot.setup import models, operations

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    if origin == "upgrade":
        path.parent.mkdir()
        with closing(sqlite3.connect(path)) as conn:
            install_supported(conn)
            finish_fixture(conn)
            conn.commit()
    with closing(db.connect(path)) as conn:
        if origin == "new":
            set_override(conn, "style.model", "realvis", config)
        state = read_model_onboarding(conn)
        assert state.origin == origin
        assert state.pending == (origin == "upgrade")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(launch.sys, "stdin", Console())
    asked: list[str] = []
    monkeypatch.setattr(launch, "asker", lambda _: lambda question: asked.append(question) or "n")
    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("unapproved download"))
    out = io.StringIO()
    assert main(["--config", str(config), "launch"], out=out) == 0
    assert len(asked) == 1 and "Download" in asked[0]
    assert "Image model  realvis" in out.getvalue()
    assert "The models are not downloaded yet" in out.getvalue()
    with closing(db.connect(path)) as conn:
        assert read_model_onboarding(conn) == state


def test_first_run_offers_the_missing_secondary_and_opens_after_decline(
    config_file: Path, tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from support.hub import put

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, set_override
    from kitshot.setup import models, operations

    conn = db.connect(load_settings(defaults_path=config_file).paths.db_path)
    set_override(conn, "style.journalist_model", "realvis", config_file)
    conn.close()
    for f in models.files_for("animagine"):
        put(tmp_path, f)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(operations, "prepare_native", lambda **kwargs: 0)
    monkeypatch.setattr(launch, "refresh_shortcuts", lambda *args: None)
    monkeypatch.setattr(launch.sys, "stdin", Console())
    asked: list[str] = []
    monkeypatch.setattr(launch, "asker", lambda _: lambda question: asked.append(question) or "n")

    downloads: list[object] = []
    monkeypatch.setattr(models, "wait_and_print", lambda *args: downloads.append(args))
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 0
    assert len(asked) == 1 and "6.9 GB" in asked[0] and str(tmp_path) in asked[0]
    assert downloads == []
    assert "Image models  animagine, realvis" in out.getvalue()
    assert "The models are not downloaded yet" in out.getvalue()
    assert operations.FOLDER_TIP in out.getvalue()


@pytest.mark.parametrize(
    "state", ["compact_missing", "compact_ready", "legacy_ready", "legacy_missing", "legacy_drift"]
)
def test_established_launch_review_compact_terms_in_custom_cache(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    import hashlib
    import json

    from support.hub import put

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, read_model_onboarding, set_override
    from kitshot.setup import model_catalog, models, operations
    from kitshot.setup.folder_setup import write_local_path

    folder = tmp_path / "custom-models"
    cache = models.HubCache(folder / "hub")
    write_local_path(config_file.with_name("local.toml"), "model_cache_dir", str(folder))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "other-cache"))
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        set_override(conn, "style.model", "realvis", config_file)
        set_override(conn, "style.staff_model", "animagine", config_file)
        onboarding = read_model_onboarding(conn)
        assert not onboarding.pending

    repo = "synthetic/animagine"
    payloads = []

    def pin(name: str, data: bytes) -> models.ModelFile:
        f = models.ModelFile(
            repo, f"unet/{name}", len(data), "a" * 40, hashlib.sha256(data).hexdigest()
        )
        payloads.append((f, data))
        return f

    weight = pin("weights.safetensors", b"synthetic weights")
    pin("config.json", b"{}")
    pin(
        "manifest.json",
        json.dumps(
            {
                "format_version": 1,
                "source_repo": models.ANIMAGINE,
                "source_revision": model_catalog.COMPACT_SOURCE_REVISIONS["animagine"],
                "component": "unet",
                "codec": "int8",
                "dtype": "torch.float16",
                "source_dtype": "torch.float16",
                "layer_count": 700,
                "layers": {str(i): {} for i in range(700)},
                "tensors": {"fixture": {}},
                "parameters": {"axis": 0, "maximum": 127, "minimum_scale": 1e-8},
                "file": {
                    "name": "weights.safetensors",
                    "bytes": weight.size,
                    "sha256": weight.sha256,
                },
            }
        ).encode(),
    )
    pins = tuple(f for f, _ in payloads)
    monkeypatch.setitem(model_catalog.COMPACT_PINS, "animagine", pins)
    monkeypatch.setitem(models.REPOS, repo, "Synthetic compact model")
    for f in models.files_for("realvis"):
        put(cache.root, f)
    if state.startswith("legacy"):
        for f in models.files_for("animagine"):
            if state == "legacy_drift" and f.repo == models.TAGGER:
                continue
            if state != "legacy_missing" or f.filename != "model_index.json":
                put(cache.root, f)
    else:
        for f in model_catalog.compact_files("animagine"):
            if f not in pins:
                put(cache.root, f)
        for f, data in payloads:
            if state == "compact_missing" and f == weight:
                continue
            target = cache.pinned_path(f)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    if state == "legacy_drift":
        tagger = next(f for f in models.files_for("animagine") if f.repo == models.TAGGER)
        (cache.snapshot(tagger.repo) / tagger.filename).unlink()
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(launch, "refresh_shortcuts", lambda *args: None)
    monkeypatch.setattr(launch.sys, "stdin", Console())
    asked: list[str] = []

    def confirm(question: str) -> str:
        asked.append(question)
        if state == "legacy_drift":
            upstream = next(
                f for f in models.files_for("animagine") if f.filename.startswith("unet/")
            )
            (cache.snapshot(upstream.repo) / upstream.filename).unlink()
            return "y"
        return "n"

    monkeypatch.setattr(launch, "asker", lambda _: confirm)
    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("unapproved download"))
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 0
    if state == "legacy_drift":
        assert len(asked) == 1
        assert "changed" in out.getvalue()
        assert model_catalog.COMPACT_PINS["animagine"][0] in models.status("animagine", cache).files
    elif state == "compact_missing":
        assert (
            "Review the compact model terms and confirm the download on the dashboard"
            in out.getvalue()
        )
        assert not asked
    elif state == "legacy_missing":
        assert len(asked) == 1 and str(cache.root) in asked[0]
        assert "Review the compact model terms" not in out.getvalue()
    else:
        assert "nothing to download" in out.getvalue()
        assert not asked
    if state == "compact_ready":
        assert models.status("animagine", cache).ready
        assert all(cache.has(f) for f in pins)
        cli_out = io.StringIO()
        assert (
            main(["--config", str(config_file), "models", "--download", "--yes"], out=cli_out) == 0
        )
        assert "nothing to download" in cli_out.getvalue()
        assert "pre-quantized files" in cli_out.getvalue()
        assert models.gigabytes(models.status("animagine", cache).total_bytes) in cli_out.getvalue()
    with closing(db.connect(path)) as conn:
        assert read_model_onboarding(conn) == onboarding
        assert load_settings(conn, config_file).style.role_models() == (
            "realvis",
            "animagine",
            "realvis",
        )


# -- a local file copied from WSL onto Windows ---------------------------------------------------

WSL_LOCAL = """# This PC's own folders.
[paths]
fm_user_dir = "/mnt/c/Users/me/Documents/Sports Interactive/Football Manager 27"
"""
WINDOWS_FORM = r"C:\Users\me\Documents\Sports Interactive\Football Manager 27"


class Console(io.StringIO):
    """stdin of a console window: a tty, with the user's answer typed in."""

    def isatty(self) -> bool:
        return True


def on_windows_with_a_wsl_local_file(config_file: Path, monkeypatch) -> Path:  # type: ignore[no-untyped-def]
    from kitshot.setup import operations as setup_operations

    monkeypatch.setattr("kitshot.platform.platform_info.current", lambda: "windows")
    monkeypatch.setattr(setup_operations, "prepare_native", lambda **kwargs: 0)
    monkeypatch.setattr(setup_operations, "prepare_models", lambda **kwargs: 0)
    local = config_file.with_name("local.toml")
    local.write_text(WSL_LOCAL, encoding="utf-8")
    return local


def test_wsl_paths_are_found_on_windows_only(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text(WSL_LOCAL, encoding="utf-8")
    found = {"fm_user_dir": (WSL_LOCAL.split('"')[1], WINDOWS_FORM)}
    assert launch.wsl_paths(local, "windows") == found
    assert launch.wsl_paths(local, "wsl") == {}
    local.write_text(f"[paths]\nfm_user_dir = '{WINDOWS_FORM}'\n", encoding="utf-8")
    assert launch.wsl_paths(local, "windows") == {}
    local.write_text("[paths\n", encoding="utf-8")
    assert launch.wsl_paths(local, "windows") == {}
    assert launch.wsl_paths(tmp_path / "missing.toml", "windows") == {}


def test_a_wsl_path_copied_to_windows_is_rewritten_after_one_yes(
    config_file: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    local = on_windows_with_a_wsl_local_file(config_file, monkeypatch)
    monkeypatch.setattr("sys.stdin", Console("\n"))  # Enter: the default, yes
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 0
    text = out.getvalue()
    assert "names a folder as WSL sees it" in text and WINDOWS_FORM in text
    assert "Write it in Windows's form" in text and "Written in" in text
    written = local.read_text(encoding="utf-8")
    assert f"fm_user_dir = '{WINDOWS_FORM}'" in written
    assert written.startswith("# This PC's own folders.")  # the rest of the file kept
    assert "Traceback" not in text


def test_a_no_leaves_the_file_and_says_why_without_a_traceback(
    config_file: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    local = on_windows_with_a_wsl_local_file(config_file, monkeypatch)
    monkeypatch.setattr("sys.stdin", Console("n\n"))
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 2
    assert local.read_text(encoding="utf-8") == WSL_LOCAL
    assert "Kitshot's settings cannot be read" in out.getvalue()
    assert f"on Windows write it as '{WINDOWS_FORM}'" in out.getvalue()


def test_without_a_console_nothing_is_asked_or_changed(config_file: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    local = on_windows_with_a_wsl_local_file(config_file, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))  # not a tty
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 2
    assert local.read_text(encoding="utf-8") == WSL_LOCAL
    assert "Write it in Windows's form" not in out.getvalue()


def test_open_running_says_nothing_about_settings_it_cannot_read(
    config_file: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    on_windows_with_a_wsl_local_file(config_file, monkeypatch)
    log = config_file.parent / "start.log"
    out = io.StringIO()
    code = main(
        ["--config", str(config_file), "launch", "--open-running", "--log", str(log)], out=out
    )
    assert code == launch.NOT_RUNNING and out.getvalue() == ""  # the next step explains it
    assert "settings cannot be read" in log.read_text(encoding="utf-8")


def test_the_apps_message_box_says_a_settings_error_plainly() -> None:
    from kitshot.desktop import shell as desktop
    from kitshot.persistence.settings import SettingsError

    error = SettingsError("config/local.toml, paths.fm_user_dir: write it as 'C:\\x'")
    assert desktop.explain(error) == "config/local.toml, paths.fm_user_dir: write it as 'C:\\x'"


@pytest.mark.parametrize("model", [*MODEL_CHOICES, None], ids=[*MODEL_CHOICES, "first-run"])
@pytest.mark.parametrize("failure", ["missing_drive", "denied"])
def test_launch_reports_cache_error_without_offering_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str | None, failure: str
) -> None:
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, set_override
    from kitshot.setup import models, operations
    from kitshot.setup.folder_setup import write_local_path

    config = write_config(tmp_path, style=True)
    drive = tmp_path / "drive"
    folder = drive / "models"
    write_local_path(config.with_name("local.toml"), "model_cache_dir", str(folder))
    path = load_settings(defaults_path=config).paths.db_path
    if model is not None:
        with closing(db.connect(path)) as conn:
            set_override(conn, "style.model", model, config)
    if failure == "missing_drive":
        monkeypatch.setattr(
            models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
        )
        diagnosis = "drive is unavailable"
    else:
        folder.mkdir(parents=True)
        diagnosis = "synthetic denied"

        def denied(cache: models.HubCache, repo: str) -> None:
            assert cache.root == folder / "hub"
            raise PermissionError(diagnosis)

        monkeypatch.setattr(models.HubCache, "snapshot", denied)

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "other-cache"))
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(launch, "refresh_shortcuts", lambda *args: None)
    monkeypatch.setattr(launch.sys, "stdin", Console())
    monkeypatch.setattr(launch, "asker", lambda _: lambda question: pytest.fail(question))
    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("unexpected transfer"))
    out = io.StringIO()
    assert main(["--config", str(config), "launch"], out=out) == 0
    text = out.getvalue()
    assert diagnosis in text
    assert "Check the model folder and retry" in text
    assert "download" not in text.lower()
    assert "file(s) missing" not in text.lower()
    assert path.exists() == (model is not None)


@pytest.mark.parametrize("failure", ["missing_drive", "partial_cache", "configuration"])
def test_launch_rechecks_folder_before_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from support.hub import put

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, set_override
    from kitshot.setup import models, operations
    from kitshot.setup.folder_setup import write_local_path

    config = write_config(tmp_path, style=True)
    drive = tmp_path / "drive"
    drive.mkdir()
    local = config.with_name("local.toml")
    write_local_path(local, "model_cache_dir", str(drive / "models"))
    if failure == "partial_cache":
        put(drive / "models" / "hub", models.files_for("realvis")[0])
    with closing(db.connect(load_settings(defaults_path=config).paths.db_path)) as conn:
        set_override(conn, "style.model", "realvis", config)
    monkeypatch.setattr(
        models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
    )
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(launch, "refresh_shortcuts", lambda *args: None)
    monkeypatch.setattr(launch.sys, "stdin", Console())

    def confirm(question: str) -> str:
        assert str(drive / "models" / "hub") in question
        if failure == "configuration":
            local.write_text("[paths", encoding="utf-8")
        else:
            drive.rename(tmp_path / "detached")
        return "y"

    monkeypatch.setattr(launch, "asker", lambda _: confirm)
    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("unexpected transfer"))
    out = io.StringIO()
    assert main(["--config", str(config), "launch"], out=out) == 0
    text = out.getvalue()
    assert ("local.toml" if failure == "configuration" else "drive is unavailable") in text
    assert "Check the model folder and retry" in text
    assert "not downloaded yet" not in text
    assert "dashboard offers the download" not in text


@pytest.mark.parametrize("drift", ["roles", "destination", "compact", "none"])
def test_launch_rechecks_legacy_plan_after_confirmation(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    from support.hub import put

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings, set_override
    from kitshot.setup import model_catalog, models, operations
    from kitshot.setup.folder_setup import write_local_path

    cache = models.HubCache(tmp_path / "hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        set_override(conn, "style.model", "realvis", config_file)
        style = load_settings(conn, config_file).style
    for f in models.files_for("realvis"):
        if f.repo != models.TAGGER:
            put(cache.root, f)
    # A completed upstream model body retains the legacy plan even with compact
    # publication enabled. Leave the shared tagger missing for the consent drift.
    if drift == "roles":
        for f in models.files_for("zimage_turbo"):
            if f.repo != models.TAGGER:
                put(cache.root, f)
    assert model_catalog.COMPACT_PINS["animagine"]
    assert model_catalog.COMPACT_PINS["zimage_turbo"]
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    shown = models.resolve_download_plan(style, cache)
    monkeypatch.setattr(operations, "prepare_native", lambda **kw: 0)
    monkeypatch.setattr(launch, "refresh_shortcuts", lambda *args: None)
    monkeypatch.setattr(launch.sys, "stdin", Console())

    def confirm(question: str) -> str:
        assert str(cache.root) in question
        if drift in ("roles", "compact"):
            with closing(db.connect(path)) as conn:
                set_override(
                    conn,
                    "style.staff_model",
                    "animagine" if drift == "compact" else "zimage_turbo",
                    config_file,
                )
        elif drift == "destination":
            write_local_path(
                config_file.with_name("local.toml"), "model_cache_dir", str(tmp_path / "other")
            )
        return "y"

    monkeypatch.setattr(launch, "asker", lambda _: confirm)
    captured = []

    def transfer(controller, plan, output):
        captured.append(plan)
        return models.DownloadStatus(finished=True)

    monkeypatch.setattr(models, "wait_and_print", transfer)
    out = io.StringIO()
    assert main(["--config", str(config_file), "launch"], out=out) == 0
    if drift == "none":
        assert captured == [shown]
    else:
        assert not captured
        assert (
            "Review the compact model terms" if drift == "compact" else "changed"
        ) in out.getvalue()


def test_recovery_command_uses_configured_database_without_migrating(config_file, tmp_path):
    import sqlite3
    from contextlib import closing

    from fixtures.db.supported import populate_fixture
    from fixtures.db.v18 import install_v18

    path = tmp_path / "data" / "facegen.db"
    path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        install_v18(conn)
        populate_fixture(conn)
    out = io.StringIO()
    args = ["--config", str(config_file), "recovery-backup", "--standard"]
    assert main(args, out=out) == 0, out.getvalue()
    saved = list(path.parent.glob("facegen.db.before-v18-*/facegen.db"))
    assert len(saved) == 1
    assert str(saved[0]) in out.getvalue()
    for file in (path, saved[0]):
        with closing(sqlite3.connect(file)) as conn:
            assert conn.execute("PRAGMA user_version").fetchone() == (18,)
            assert conn.execute("SELECT name FROM players").fetchone() == ("Fixture Player",)


@pytest.mark.parametrize("command", ["launch", "status", "worker"])
def test_launch_blocks_startup_on_failed_migration_backup(
    config_file, tmp_path, monkeypatch, command
):
    import json
    import sqlite3
    from contextlib import closing

    from fixtures.db.supported import finish_fixture, install_supported

    from kitshot.persistence import db_backup
    from kitshot.setup import operations as setup_operations

    path = tmp_path / "data" / "facegen.db"
    path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        install_supported(conn)
        finish_fixture(conn)
        conn.commit()
    monkeypatch.setattr(setup_operations, "prepare_native", lambda **kwargs: 0)

    def fail(*args):
        raise db_backup.BackupError("synthetic backup failure")

    monkeypatch.setattr(db_backup, "verify_copy", fail)
    out = io.StringIO()
    assert main(["--config", str(config_file), command], out=out) == 2
    if command == "worker":
        exit_event = json.loads(out.getvalue())
        assert exit_event["type"] == "exit"
        assert exit_event["reason"] == "configuration"
    assert "synthetic backup failure" in out.getvalue()
    assert "README.md" in out.getvalue()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (40,)


def test_recovery_command_does_not_create_a_missing_database(config_file, tmp_path):
    out = io.StringIO()
    assert main(["--config", str(config_file), "recovery-backup", "--standard"], out=out) == 2
    assert "database does not exist" in out.getvalue()
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("command", ["launch", "status", "worker"])
@pytest.mark.parametrize("version", [0, *range(1, 40), 44])
def test_startup_refuses_unsupported_schema_without_mutation(
    config_file, tmp_path, monkeypatch, command, version
):
    import json
    import sqlite3

    from kitshot.setup import operations

    path = tmp_path / "data" / "facegen.db"
    path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE fictional (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO fictional VALUES (1)")
        conn.execute(f"PRAGMA user_version={version}")
        conn.commit()
    original = {file.name: file.read_bytes() for file in path.parent.iterdir()}

    def unexpected(**kwargs):
        pytest.fail("native preparation ran before schema refusal")

    monkeypatch.setattr(operations, "prepare_native", unexpected)
    out = io.StringIO()
    assert main(["--config", str(config_file), command], out=out) == 2
    assert original == {file.name: file.read_bytes() for file in path.parent.iterdir()}
    if command == "worker":
        event = json.loads(out.getvalue())
        assert event["type"] == "exit"
        assert event["reason"] == "configuration"
    assert ("recovery-backup --standard" in out.getvalue()) == (18 <= version < 40)
