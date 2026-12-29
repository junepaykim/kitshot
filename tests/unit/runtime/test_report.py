"""The Log page's report (Phase 17i, D11): what it says, the home folder hidden in every path,
and the worker's log oldest first with its levels."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PureWindowsPath

import pytest

from kitshot.core.job_records import Job
from kitshot.core.settings_values import Settings
from kitshot.persistence.photo_index import PhotoStatus
from kitshot.platform.fm_paths import XboxCloudStatus
from kitshot.runtime import bug_report
from kitshot.runtime.contracts import LogLine, PollerStatus, SyncStatus, WorkerStatus
from kitshot.runtime.logging import LOG_FILE
from kitshot.runtime.report import ReportFacts, build, log_line, redact
from kitshot.runtime.worker_wire import status_from_json, status_to_json
from kitshot.setup.hardware import Hardware

HOME = r"C:\Users\Sam Lee"
FM = HOME + r"\Documents\Sports Interactive\Football Manager 27"


def job() -> Job:
    return Job(
        id=7,
        unique_id=1002,
        kind="initial",
        group="a",
        target_club_id=None,
        target_band=None,
        name="Mine Two",
        at_my_club=True,
        goalkeeper=False,
        height_cm=None,
        strength=None,
        age=None,
    )


def facts(settings: Settings, **kw: object) -> ReportFacts:
    paths = replace(
        settings.paths,
        fm_user_dir=PureWindowsPath(FM),  # type: ignore[arg-type]
        data_dir=PureWindowsPath(HOME + r"\AppData\Local\kitshot\data"),  # type: ignore[arg-type]
    )
    worker = WorkerStatus(
        state="running",
        detail="Mine Two: initial A",
        current=job(),
        paused=False,
        gpu_fault=False,
        generate_now=False,
        models_loaded=True,
        done=12,
        failed=1,
        last_error=None,
        log=(
            LogLine("18:55:01", "Loading the image model..."),
            LogLine("18:55:09", "  attempt 1 failed the check: blurry", "warning"),
            LogLine("18:55:10", f"Publishing failed: cannot write {FM}\\graphics", "error"),
            LogLine("18:55:11", "Published 1 picture(s)."),
        ),
        reason="drawing",
        cpu_stage="publish",
        cpu_pending=2,
        cpu_last_error="Disk full",
        values={"name": "Mine Two", "kind": "initial", "group": "A"},
        since="2026-11-23T09:55:01+00:00",
    )
    base: dict[str, object] = {
        "made_at": "2026-11-23 18:56:00",
        "version": "0.1.6",
        "install": "installed",
        "system": "Windows 11 (10.0.26100)",
        "python": "3.12.8",
        "card": Hardware(
            "NVIDIA GeForce RTX 4080", 16 * 2**30, torch="2.9.0", cuda="13.2", capability="8.9"
        ),
        "card_asked": True,
        "settings": replace(settings, paths=paths),
        "models_ready": {"realvis": True},
        "career": "Sam Lee - Redwood",
        "worker": worker,
        "poller": PollerStatus(
            "synced",
            "newest save Sam Lee - 레드우드.fm (saved 2026-11-22 18:19) is synced",
            "18:55:10",
            "synced",
            {"name": "Sam Lee - 레드우드.fm", "saved": "2026-11-22 18:19"},
        ),
        "watching": True,
        "last_sync": {
            "save_file": "Sam Lee - 레드우드.fm",
            "finished_at": "2026-11-22T18:20:02",
            "build": "27.1.0",
            "game_date": "2027-08-01",
            "trigger": "poller",
            "error": None,
        },
        "sync": SyncStatus(message="Synced Sam Lee - 레드우드.fm", warnings=["2 kits unknown"]),
        "homes": [HOME],
    }
    base.update(kw)
    return ReportFacts(**base)  # type: ignore[arg-type]


def test_the_report_says_what_helps_and_hides_the_home_folder(settings: Settings) -> None:
    text = build(facts(settings))
    lines = text.splitlines()
    assert lines[0] == "Kitshot report, 2026-11-23 18:56:00"
    for expected in (
        "Version: 0.1.6 (installed)",
        "System: Windows 11 (10.0.26100); Python 3.12.8",
        "Graphics card: NVIDIA GeForce RTX 4080, 16.0 GiB (sm_89, torch 2.9.0, CUDA 13.2)",
        (
            "Image model: RealVisXL V5.0 (fp16, INT8 UNet blocks); files on this PC"
            " [realvis · Players, Staff, Journalists]"
        ),
        "Portrait gender: players in_game, staff and media in_game",
        "Portrait face realism: realistic",
        "Portrait framing: face; background: studio",
        "Picture shape: 1:1, rendered at 1024x1024",
        "  Detailed (A): published 1024 px, 3 candidate(s), detail pass x1.5 (1536x1536)",
        "Drawn automatically: A, B, C",
        "Draw while FM27 runs: off",
        "VAE tiling: off",
        "Keep quality tagger on GPU while drawing: on",
        "SDXL late CFG skip: on",
        "Career: Sam Lee - Redwood",
        "  Drawing: Mine Two (1002), initial A",
        "  This run: 12 made, 1 sent to review; models loaded",
        "  CPU: publish (2 pending)",
        "  Last CPU error: Disk full",
        "Last sync: Sam Lee - 레드우드.fm at 2026-11-22T18:20:02",
        "  Warning: 2 kits unknown",
        r"FM27 folder: %USERPROFILE%\Documents\Sports Interactive\Football Manager 27",
        r"Data folder: %USERPROFILE%\AppData\Local\kitshot\data",
    ):
        assert expected in lines, expected
    assert any(line.startswith("Save watcher: synced (checked 18:55:10)") for line in lines)
    # The Windows user's folder is gone from every path, the log's too; names stay.
    assert "Users" not in text and "%USERPROFILE%\\Documents" in text
    assert "Sam Lee - 레드우드.fm" in text
    # The worker's log last, oldest first, each line with its level.
    log = lines[lines.index("Worker log, oldest first (4 line(s)):") + 1 :]
    assert log == [
        "18:55:01 INFO    Loading the image model...",
        "18:55:09 WARNING   attempt 1 failed the check: blurry",
        (
            r"18:55:10 ERROR   Publishing failed: cannot write %USERPROFILE%\Documents\Sports"
            r" Interactive\Football Manager 27\graphics"
        ),
        "18:55:11 INFO    Published 1 picture(s).",
    ]
    assert ".png" not in text  # no pictures


def test_the_report_keeps_club_changes_after_a_restart(settings: Settings) -> None:
    previous = facts(settings, sync=None)
    assert previous.last_sync is not None
    counts = {
        "club_changes": {"signings": 2, "loan_arrivals": 1, "loan_returns": 1, "departures": 1}
    }
    after_restart = replace(previous, last_sync={**previous.last_sync, "counts": counts})
    assert (
        "  My club: 2 signings, 1 loan arrival, 1 loan return, 1 departure."
        in build(after_restart).splitlines()
    )


@pytest.mark.parametrize(
    ("last_error", "expected_lines"),
    [
        (None, ["  Active CPU error: Cutout failed"]),
        ("Cutout failed", ["  Last CPU error: Cutout failed"]),
        ("Disk full", ["  Last CPU error: Disk full", "  Active CPU error: Cutout failed"]),
    ],
)
def test_restored_cpu_error_in_report(
    settings: Settings, last_error: str | None, expected_lines: list[str]
) -> None:
    report = facts(settings)
    assert report.worker is not None
    worker = replace(
        report.worker,
        cpu_stage=None,
        cpu_pending=0,
        cpu_last_error=last_error,
        cpu_active_error="Cutout failed",
    )
    lines = build(replace(report, worker=worker)).splitlines()
    assert [line for line in lines if "CPU error:" in line] == expected_lines


def test_the_report_without_a_worker_card_or_sync(settings: Settings) -> None:
    text = build(
        facts(
            settings,
            card=None,
            card_asked=False,
            models_ready=None,
            worker=None,
            poller=None,
            watching=False,
            last_sync=None,
            sync=None,
            career=None,
        )
    )
    for expected in (
        "Graphics card: not asked in this process",
        (
            "Image model: RealVisXL V5.0 (fp16, INT8 UNet blocks); files not checked in this process"
            " [realvis · Players, Staff, Journalists]"
        ),
        "Worker: not in this process",
        "Save watcher: off",
        "Last sync: none yet",
        "Career: none yet",
        "Worker log, oldest first (0 line(s)):",
    ):
        assert expected in text.splitlines(), expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"C:\Users\Sam Lee\Documents\x.fm", r"%USERPROFILE%\Documents\x.fm"),
        ("C:/Users/Sam Lee/Documents", "%USERPROFILE%/Documents"),
        ("/mnt/c/Users/evan/AppData/Local", "%USERPROFILE%/AppData/Local"),
        ("cannot look at C:\\\\Users\\\\evan\\\\games", "cannot look at %USERPROFILE%\\\\games"),
        (r"in c:\users\evan", r"in %USERPROFILE%"),
        (r"D:\Games\Football Manager 27", r"D:\Games\Football Manager 27"),
        ("/home/joon/projects/kitshot/data", "~/projects/kitshot/data"),
        ("/home/joonp/x", "/home/joonp/x"),  # another folder that starts alike
    ],
)
def test_redaction(text: str, expected: str) -> None:
    assert redact(text, ["/home/joon", "/", "C:"]) == expected


def photo_status(**kw: object) -> PhotoStatus:
    base: dict[str, object] = {
        "game_known": True,
        "facepack_complete": True,
        "game": 41234,
        "facepack": 1500,
        "facepack_files": 3,
        "scanned_at": "2026-12-09T10:00:00+00:00",
        "changed_at": "2026-12-09T10:00:00+00:00",
        "warnings": (),
    }
    base.update(kw)
    return PhotoStatus(**base)  # type: ignore[arg-type]


def test_the_report_names_the_install_folder_and_the_photo_scan(settings: Settings) -> None:
    """BUG-019: a missing install folder and a failed photo scan show in a pasted report."""
    report = facts(settings, photos=photo_status())
    install = HOME + r"\XboxGames\Football Manager 27\Content"
    paths = replace(report.settings.paths, fm_install_dir=PureWindowsPath(install))
    lines = build(replace(report, settings=replace(report.settings, paths=paths))).splitlines()
    assert r"FM27 install folder: %USERPROFILE%\XboxGames\Football Manager 27\Content" in lines
    assert (
        "Photo scan: 41,234 FM27 photo(s); 1,500 facepack photo(s) in 3 file(s);"
        " scanned 2026-12-09T10:00:00+00:00"
    ) in lines
    assert "  People without a photo known: yes" in lines

    not_found = (
        "FM27's install folder was not found: no player counts as without a photo;"
        " set paths.fm_install_dir in config/local.toml"
    )
    missing = facts(
        settings,
        photos=photo_status(
            game_known=False,
            facepack_complete=False,
            game=0,
            warnings=(not_found, rf"Could not scan external facepacks: {FM}\graphics\faces"),
        ),
    )
    paths = replace(missing.settings.paths, fm_install_dir=None)
    text = build(replace(missing, settings=replace(missing.settings, paths=paths)))
    lines = text.splitlines()
    assert "FM27 install folder: not set / not found" in lines
    start = lines.index(
        "Photo scan: FM27's photo list not read; 1,500 facepack photo(s) in 3 file(s),"
        " incomplete; scanned 2026-12-09T10:00:00+00:00"
    )
    facepacks = r"%USERPROFILE%\Documents\Sports Interactive\Football Manager 27\graphics\faces"
    assert lines[start + 1 : start + 4] == [
        "  People without a photo known: no",
        f"  Warning: {not_found}",
        f"  Warning: Could not scan external facepacks: {facepacks}",
    ]
    assert "Users" not in text


def test_the_report_before_any_photo_scan(settings: Settings) -> None:
    lines = build(facts(settings)).splitlines()
    assert "Photo scan: none yet" in lines


def test_a_log_line_in_the_report() -> None:
    assert log_line(LogLine("09:00:00", "x", "error")) == "09:00:00 ERROR   x"
    assert str(LogLine("09:00:00", "x", "error")) == "09:00:00  x"


def test_report_records_standard_face_realism(settings: Settings) -> None:
    settings = replace(settings, style=replace(settings.style, face_realism="standard"))
    assert "Portrait face realism: standard" in build(facts(settings)).splitlines()


def test_the_report_keeps_model_readiness_distinct_and_groups_shared_roles(
    settings: Settings,
) -> None:
    configured = replace(
        settings, style=replace(settings.style, staff_model="animagine", journalist_model="same")
    )
    text = build(facts(configured, models_ready={"animagine": False}))
    lines = [line for line in text.splitlines() if line.startswith("Image model: ")]
    assert lines == [
        (
            "Image model: RealVisXL V5.0 (fp16, INT8 UNet blocks); files not checked in this process"
            " [realvis · Players, Journalists]"
        ),
        "Image model: Animagine XL 4.0 (fp16, INT8 UNet blocks); files missing [animagine · Staff]",
    ]


@pytest.mark.parametrize("payload", [None, [], 1, "old", {"private": "secret"}])
def test_report_without_worker_evidence(settings: Settings, payload: object) -> None:
    report = facts(settings)
    assert report.worker is not None
    data = status_to_json(report.worker)
    assert "rocm" not in data
    for worker in (None, status_from_json(data), status_from_json(dict(data, rocm=payload))):
        text = build(replace(report, worker=worker))
        assert "GPU attention: no worker result available" in text
        assert "ROCm attention" not in text and "AOTRITON" not in text


def test_partial_rocm_status_bounds_and_filters_untrusted_fields(settings: Settings) -> None:
    report = facts(settings, card=None)
    assert report.worker is not None
    data = status_to_json(report.worker)
    data["rocm"] = {
        "index": True,
        "name": ["secret"],
        "arch": "gfx1101",
        "torch": {},
        "flash": "failed",
        "flash_reason": "broken\x00 probe\nsecret",
        "efficient": ["passed"],
        "efficient_reason": 43,
        "origin": "secret",
        "flash_enabled": "yes",
        "efficient_enabled": 1,
        "slicing": {},
        "aotriton": "secret",
        "environment": {"hidden": "secret"},
        "eligible": ["flash", "efficient", "secret"],
        "detail_tiling": "yes",
    }
    worker = status_from_json(data)
    assert worker.rocm is not None and worker.rocm.index is None
    assert "secret" not in str(status_to_json(worker))
    text = build(replace(report, worker=worker))
    assert "secret" not in text and "\x00" not in text
    assert "Flash: failed (broken probe)" in text and "Efficient: unavailable" in text
    assert "Flash unavailable, Efficient unavailable, math unavailable" in text
    assert "Eligible backends for tested inputs: none" in text
    assert "SDXL slicing: unavailable" in text
    assert "VAE tiling (effective detail): unavailable" in text
    assert "(default)" not in text and "(override)" not in text


@pytest.mark.parametrize(
    ("xbox", "summary"),
    [
        (XboxCloudStatus(False, False, ()), None),
        (XboxCloudStatus(True, False, ()), "package or install detected, no readable containers"),
        (XboxCloudStatus(True, True, ()), "containers detected, save names unavailable"),
        (XboxCloudStatus(True, True, ("synthetic.fm",)), "1 named save(s) detected"),
    ],
)
def test_cloud_diagnostics_redact_all_paths(
    settings: Settings, tmp_path: Path, xbox: XboxCloudStatus, summary: str | None
) -> None:
    home = tmp_path / "synthetic-home"
    cloud = home / "fm-cloud"
    steam = cloud / "cloud" / "games"
    steam.mkdir(parents=True)
    report = facts(settings, homes=[str(home), HOME], xbox_cloud=xbox)
    paths = replace(report.settings.paths, fm_cloud_dir=cloud, data_dir=home / "data")
    warning = f"No save found in {paths.games_dir}, {steam}"
    assert report.worker is not None
    report = replace(
        report,
        settings=replace(report.settings, paths=paths),
        poller=PollerStatus("no save", warning, None, "no_save"),
        worker=replace(report.worker, log=(LogLine("09:00:00", warning, "warning"),)),
        sync=SyncStatus(error=warning),
    )
    text = build(report)
    marker = "%USERPROFILE%" if home.drive else "~"
    cloud_display = str(Path(marker) / "fm-cloud")
    steam_display = str(Path(marker) / "fm-cloud" / "cloud" / "games")
    redacted_folders = (
        r"%USERPROFILE%\Documents\Sports Interactive\Football Manager 27\games"
        f", {steam_display}"
    )
    assert f"FM27 cloud folder: {cloud_display}" in text
    assert f"Save folders checked: {redacted_folders}" in text
    assert text.count(f"No save found in {redacted_folders}") == 3
    assert str(home) not in text and HOME not in text
    if summary is None:
        assert "Xbox cloud saves:" not in text
    else:
        assert f"Xbox cloud saves: {summary}" in text
    assert "synthetic.fm" not in text
    log = paths.data_dir / LOG_FILE
    log.parent.mkdir(parents=True)
    log.write_text(f"WARNING {warning}\n", encoding="utf-8")
    preview = bug_report.preview(report)
    assert f"WARNING No save found in {redacted_folders}" in preview
    assert str(home) not in preview and HOME not in preview
    assert text.strip() in preview


def test_report_without_save_folders(settings: Settings) -> None:
    report = facts(settings)
    paths = replace(report.settings.paths, fm_user_dir=None, fm_cloud_dir=None)
    text = build(replace(report, settings=replace(report.settings, paths=paths)))
    assert "FM27 cloud folder: not set / not found" in text
    assert "Save folders checked: none" in text
