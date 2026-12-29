"""The Log page (Phase 17i): Copy report and Open log folder in its header, the report itself,
the worker's log oldest first with its levels and the toggle, the save watcher as a badge and
a short line in both languages, and the Reload Skin note on the dashboard."""

from __future__ import annotations

import builtins
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from factories import NEWGEN, RIVAL, player
from fastapi.testclient import TestClient
from support.desktop import FakeWorker, status
from support.web import KOREAN_WINDOWS, Opener, client_for, fake_worker, synced

from kitshot.persistence.settings import load_settings
from kitshot.platform import fm_paths
from kitshot.render import rocm_attention, rocm_probe
from kitshot.render.rocm_diagnostics import RocmSnapshot
from kitshot.runtime.contracts import LogLine, PollerStatus
from kitshot.setup import model_catalog, models


@pytest.fixture(autouse=True)
def synthetic_xbox_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fm_paths, "_info_cache", {})
    monkeypatch.setattr(fm_paths, "system_info", lambda kind, disk: fm_paths.WindowsInfo())


TODAY = datetime.now().strftime("%Y-%m-%d")
LINES = (
    LogLine("18:55:01", "Loading the image model..."),
    LogLine("18:55:09", "  attempt 1 failed the check: blurry", "warning"),
    LogLine("18:55:10", r"Publishing failed: cannot write C:\Users\Sam Lee\x", "error"),
    LogLine("18:55:11", "Published 1 picture(s)."),
)


@dataclass
class StubPoller:
    s: PollerStatus

    def status(self) -> PollerStatus:
        return self.s


@pytest.fixture
def db_path(config_file: Path) -> Path:
    return synced(config_file, [player(1001, name="Mine"), player(NEWGEN + 2, club_id=RIVAL)])


def client(config_file: Path, db_path: Path, **kw: Any) -> TestClient:
    kw.setdefault("worker", FakeWorker(status("running", log=LINES)))
    return client_for(config_file, db_path, **kw)


@pytest.fixture
def opener() -> Opener:
    return Opener()


@pytest.fixture
def log_client(config_file: Path, db_path: Path, opener: Opener) -> Iterator[TestClient]:
    c = client(config_file, db_path, open_folder=opener)
    yield c
    c.close()


def head(page: str) -> str:
    return page[page.index('<header class="page-head">') : page.index("</header>")]


def test_the_log_reads_oldest_first_with_levels_and_a_toggle(log_client: TestClient) -> None:
    page = log_client.get("/log").text
    assert '<main class="fill">' in page  # the log fills the window
    pre = re.search(
        r'<pre class="log" data-log data-problems="2"[^>]*>(.*?)</pre>', page, re.DOTALL
    )
    assert pre is not None
    lines = re.findall(r'<span class="ll ll-(\w+)">([^<]*)\n</span>', pre[1])
    assert lines == [
        ("info", "18:55:01  Loading the image model..."),
        ("warning", "18:55:09    attempt 1 failed the check: blurry"),
        ("error", r"18:55:10  Publishing failed: cannot write C:\Users\Sam Lee\x"),
        ("info", "18:55:11  Published 1 picture(s)."),
    ]
    card = page[page.index('id="log-worker"') :]
    assert 'data-log-filter="all" aria-pressed="true">All</button>' in card
    assert (
        'data-log-filter="problems" aria-pressed="false">Errors and warnings'
        ' <span class="badge badge-count tone-bad">2</span></button>'
    ) in card
    assert '<p class="muted small" data-log-none hidden>No errors or warnings.</p>' in card
    # The live part is the same, with its sections by id so unchanged ones are kept.
    part = log_client.get("/log/part").text
    assert 'id="log-sync"' in part and 'id="log-worker"' in part and "ll-warning" in part


def test_no_problem_lines_no_count(config_file: Path, db_path: Path) -> None:
    quiet = FakeWorker(status("idle", log=(LogLine("09:00:00", "Worker started."),)))
    with client(config_file, db_path, worker=quiet) as c:
        page = c.get("/log").text
    assert 'data-problems="0"' in page and "badge-count tone-bad" not in page


def test_copy_report_and_open_log_folder_in_the_header(log_client: TestClient) -> None:
    h = head(log_client.get("/log").text)
    assert '<button type="button" data-copy-report="/log/report" hidden>Copy report</button>' in h
    form = re.search(r'<form method="post" action="/folders/open" data-open-folder>(.*?)</form>', h)
    assert form is not None
    assert 'name="csrf_token"' in form[1] and 'name="name" value="logs"' in form[1]
    assert "<button>Open log folder</button>" in form[1]
    assert "data-report-note" in h
    ko = head(log_client.get("/log", headers=KOREAN_WINDOWS).text)
    assert ">보고서 복사</button>" in ko and "<button>기록 폴더 열기</button>" in ko


def test_without_explorer_there_is_no_open_folder(config_file: Path, db_path: Path) -> None:
    """WSL's `kitshot serve` and Linux: no Explorer, so no button, and the route says so."""
    with client(config_file, db_path) as c:
        assert "/folders/open" not in head(c.get("/log").text)
        r = c.post("/folders/open", data={"name": "logs"}, headers={"Accept": "application/json"})
        assert r.json() == {"ok": False, "error": "Folders open in Explorer on Windows only."}


def test_open_folder_opens_known_folders_only(
    log_client: TestClient, opener: Opener, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    logs = settings.paths.data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    json = {"Accept": "application/json"}
    assert log_client.post("/folders/open", data={"name": "logs"}, headers=json).json() == {
        "ok": True,
        "error": None,
    }
    # A plain form goes back where it came from.
    r = log_client.post("/folders/open", data={"name": "data", "next": "/log"})
    assert r.status_code == 303 and r.headers["location"] == "/log"
    assert opener.opened == [logs, settings.paths.data_dir]
    # Never a path from the request: an unknown name, or a path, is refused.
    for name in ("", "x", "..", str(logs), "logs/.."):
        assert log_client.post("/folders/open", data={"name": name}).status_code == 404
    # FM27's own folders (Phase 17k) by name too; the pack folder may not be there yet.
    fm = settings.paths.fm_user_dir
    assert fm is not None
    fm.mkdir(parents=True, exist_ok=True)
    assert log_client.post("/folders/open", data={"name": "fm"}, headers=json).json()["ok"]
    assert opener.opened[-1] == fm
    r = log_client.post("/folders/open", data={"name": "pack"}, headers=json)
    assert r.json() == {"ok": False, "error": "That folder is not there yet."}
    assert opener.opened[-1] == fm


def test_open_folder_needs_the_token_and_says_when_it_fails(
    config_file: Path, db_path: Path, opener: Opener
) -> None:
    with client(config_file, db_path, open_folder=opener) as c:
        load_settings(defaults_path=config_file).paths.data_dir.mkdir(parents=True, exist_ok=True)
        r = c.post("/folders/open", data={"name": "data"}, headers={"X-CSRF-Token": "wrong"})
        assert r.status_code == 403 and opener.opened == []
        opener.fail = True
        r = c.post("/folders/open", data={"name": "data"}, headers={"Accept": "application/json"})
        assert r.json() == {"ok": False, "error": "The folder could not be opened."}
        r = c.post("/folders/open", data={"name": "data"}, headers=KOREAN_WINDOWS)
        assert r.status_code == 303 and "err=" in r.headers["location"]


def test_the_report_is_plain_text_from_the_running_app(log_client: TestClient) -> None:
    saved = log_client.post("/settings/save", data={"style.palette_mode": "stylized"}).json()
    assert saved["ok"]
    r = log_client.get("/log/report")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert r.headers["cache-control"] == "no-store"
    text = r.text
    assert text.startswith("Kitshot report, ")
    for expected in (
        "Graphics card: not asked in this process",
        (
            "Image model: Animagine XL 4.0 (fp16, INT8 UNet blocks); files not checked in this process"
            " [animagine · Players, Staff, Journalists]"
        ),
        "Portrait appearance: stylized",
        "Save watcher: off",
        "Last sync: career.fm at ",
        "Worker log, oldest first (4 line(s)):",
        r"18:55:10 ERROR   Publishing failed: cannot write %USERPROFILE%\x",
    ):
        assert expected in text, expected
    assert "Sam Lee" not in text


def test_copy_report_uses_only_worker_attention_evidence(
    config_file: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flag = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
    monkeypatch.setenv(flag, "0")
    monkeypatch.setenv("PRIVATE_VALUE", "parent secret")
    worker = FakeWorker(
        status(
            "running",
            rocm=RocmSnapshot(
                index=3,
                name="Radeon RX 7800 XT",
                arch="gfx1101",
                torch="2.15",
                hip="10.2",
                aotriton="1",
                origin="override",
                flash="passed",
                efficient="failed",
                efficient_reason=r"error at C:\Users\Sam Lee\cache " + "z" * 500 + "tail",
                eligible=("flash",),
                flash_enabled=False,
                efficient_enabled=False,
                math_enabled=True,
                renderer="SDXL",
                slicing=True,
                base_tiling=True,
                detail_tiling=True,
            ),
        )
    )
    imports = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] == "torch":
            pytest.fail("the report imported torch")
        return imports(name, *args, **kwargs)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the report started a probe")

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(rocm_attention, "initialize", unexpected)
    monkeypatch.setattr(rocm_probe.ProbeSession, "run", unexpected)
    with client(config_file, db_path, worker=worker) as c:
        assert c.get("/log").status_code == 200
        response = c.get("/log/report")
    assert response.status_code == 200
    text = response.text
    assert f"{flag}=1 (override)" in text and f"{flag}=0" not in text
    assert "GPU 3: Radeon RX 7800 XT (gfx1101), torch 2.15, HIP 10.2" in text
    assert "parent secret" not in text and "Sam Lee" not in text
    assert r"Efficient: failed (error at %USERPROFILE%\cache " in text
    assert "z" * 160 not in text and "ztail" not in text
    assert "Eligible backends for tested inputs: flash" in text
    assert "SDPA switches outside scoped calls: Flash off, Efficient off, math on" in text
    # A passing probe alone cannot establish whether slicing was applied.
    assert "SDXL slicing: on (sliced fallback)" in text
    assert "VAE tiling (configured base): on" in text
    assert "VAE tiling (effective detail): on" in text


def watcher(page: str) -> str:
    found = re.search(r'<p class="watcher">(.*?)</p>', page, re.DOTALL)
    assert found is not None
    return re.sub(r"\s+", " ", found[1]).strip()


def test_the_save_watcher_as_a_badge_and_a_short_line(config_file: Path, db_path: Path) -> None:
    poller = StubPoller(
        PollerStatus(
            "synced",
            "newest save Sam Lee - 레드우드.fm (saved ...) is synced",
            "18:55:10",
            "synced",
            {"name": "Sam Lee - 레드우드.fm", "saved": f"{TODAY} 18:19"},
        )
    )
    with client(config_file, db_path, poller=poller) as c:
        en = watcher(c.get("/log").text)
        ko = watcher(c.get("/log", headers=KOREAN_WINDOWS).text)
        poller.s = PollerStatus(
            "synced", "", "18:55:10", "synced", {"name": "a.fm", "saved": "2026-01-02 18:19"}
        )
        older = watcher(c.get("/log").text)
        poller.s = PollerStatus(
            "error",
            "database is locked; trying again shortly",
            "18:56:00",
            "sync_failed",
            {"error": "database is locked"},
        )
        failed = c.get("/log").text
        poller.s = PollerStatus("settling", "an English line", None, "new_code", {})
        unknown = watcher(c.get("/log").text)
    assert en == (
        '<span class="watcher-label">Save watcher</span> <span class="badge badge-status tone-ok"'
        ' data-watcher="synced">Synced</span> <span>Sam Lee - 레드우드.fm (18:19)</span>'
        ' <span class="muted">· checked 18:55:10</span>'
    )
    assert ">동기화됨</span> <span>Sam Lee - 레드우드.fm (18:19)</span>" in ko
    assert "· 확인 18:55:10" in ko
    assert "<span>a.fm (2026-01-02 18:19)</span>" in older  # not today: the date too
    line = watcher(failed)
    assert 'tone-bad" data-watcher="error">Error</span>' in line
    assert "<span>The sync failed; trying again shortly.</span>" in line
    assert "database is locked" not in line  # the raw error is folded away
    assert re.search(
        r'<details class="problem-detail" id="watcher-detail"><summary>Technical details</summary>'
        r"<pre>database is locked</pre></details>",
        failed,
    )
    assert "<span>an English line</span>" in unknown  # an unknown code: the English line


def test_without_a_watcher(log_client: TestClient) -> None:
    assert "not watching" in watcher(log_client.get("/log").text)


def test_the_dashboard_says_reload_skin_once_after_new_pictures(
    config_file: Path, db_path: Path
) -> None:
    worker = fake_worker(config_file, db_path)
    note = "New pictures show in FM27 after Settings → Reload Skin."
    with client_for(config_file, db_path, worker) as c:
        assert note not in c.get("/").text  # nothing made yet
        worker.step()  # draws and publishes one picture
        page = c.get("/").text
        recent = page[page.index('id="recent"') :]
        assert recent.count(note) == 1
        assert f'<p class="muted small recent-note" data-note>{note}</p>' in recent
        assert (
            "새 그림은 FM27에서 설정 → 스킨 다시 불러오기를 하면 보입니다."
            in c.get("/", headers=KOREAN_WINDOWS).text
        )
    # Another run that has made nothing yet shows the pictures without the note.
    with client_for(config_file, db_path, fake_worker(config_file, db_path)) as c:
        page = c.get("/").text
        assert 'id="recent"' in page and note not in page


def test_copy_report_checks_distinct_configured_models_even_with_targets_off(
    config_file: Path, db_path: Path, tmp_path: Path
) -> None:
    checked: list[str] = []

    def readiness(key: str) -> models.ModelsStatus:
        checked.append(key)
        required = models.files_for(key)
        missing = tuple(f for f in required if f.repo == models.ZIMAGE_TURBO)
        return models.ModelsStatus(key, tmp_path / "cache-for-report", required, missing, None)

    with client(config_file, db_path, models=readiness) as c:
        saved = c.post(
            "/settings/save",
            data={
                "style.model": "realvis",
                "style.staff_model": "zimage_turbo",
                "style.journalist_model": "zimage_turbo",
                "staff.enabled": "",
                "media.press_officers": "",
                "media.journalists": "",
            },
        ).json()
        assert saved["ok"]
        checked.clear()
        report = c.get("/log/report")
        assert report.status_code == 200
    assert checked == ["realvis", "zimage_turbo"]
    lines = [line for line in report.text.splitlines() if line.startswith("Image model: ")]
    assert lines == [
        "Image model: RealVisXL V5.0 (fp16, INT8 UNet blocks); files on this PC [realvis · Players]",
        (
            "Image model: Z-Image-Turbo (BF16, NF4 transformer blocks, INT8 text encoder); files missing"
            " [zimage_turbo · Staff, Journalists]"
        ),
    ]
    assert r"cannot write %USERPROFILE%\x" in report.text
    assert "Sam Lee" not in report.text and "cache-for-report" not in report.text


def test_copy_report_lists_all_models_as_unchecked_without_model_service(
    config_file: Path, db_path: Path
) -> None:
    with client(config_file, db_path, worker=None) as c:
        saved = c.post(
            "/settings/save",
            data={"style.staff_model": "realvis", "style.journalist_model": "zimage_turbo"},
        ).json()
        assert saved["ok"]
        report = c.get("/log/report")
    lines = [line for line in report.text.splitlines() if line.startswith("Image model: ")]
    assert len(lines) == 3
    for line, label in zip(
        lines, ("animagine · Players", "realvis · Staff", "zimage_turbo · Journalists"), strict=True
    ):
        assert line.endswith(f"files not checked in this process [{label}]")
    assert "Worker: not in this process" in report.text


def test_copy_report_uses_the_same_aggregate_provider_as_setup(
    config_file: Path, db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Iterable

    from kitshot.web.context import ModelStatusProvider

    checked: list[tuple[models.ModelFile, ...]] = []

    def missing(
        _cache: models.HubCache, files: Iterable[models.ModelFile]
    ) -> list[models.ModelFile]:
        checked.append(tuple(files))
        return [f for f in checked[-1] if f.repo == models.REALVIS]

    monkeypatch.setattr(models.HubCache, "missing_files", missing)
    with client(config_file, db_path, models=ModelStatusProvider(lambda: tmp_path)) as c:
        saved = c.post("/settings/save", data={"style.staff_model": "realvis"}).json()
        assert saved["ok"]
        checked.clear()
        report = c.get("/log/report")
    assert report.status_code == 200
    manifest = models.unique_files((*models.files_for("animagine"), *models.files_for("realvis")))
    # Variant selection checks the original body before the single aggregate scan.
    compact = model_catalog.compact_files("animagine")
    body_checks = (
        [tuple(f for f in models.files_for("animagine") if f not in compact)] if compact else []
    )
    assert checked == [*body_checks, manifest]
    assert "files on this PC [animagine · Players, Journalists]" in report.text
    assert "files missing [realvis · Staff]" in report.text


def test_missing_save_watcher_messages_in_both_languages(config_file: Path, db_path: Path) -> None:
    folders = "synthetic/games, synthetic/cloud/games"
    poller = StubPoller(
        PollerStatus(
            "no save", f"No save found in {folders}", None, "no_save", {"folders": folders}
        )
    )
    with client(config_file, db_path, poller=poller) as c:
        assert f"No save in the folders checked ({folders}) yet." in watcher(c.get("/log").text)
        assert f"확인한 폴더({folders})에" in watcher(c.get("/log", headers=KOREAN_WINDOWS).text)
        poller.s = PollerStatus(
            "no save", "Xbox cloud containers detected.", None, "cloud_save_unnamed"
        )
        assert "Xbox cloud save containers were detected." in watcher(c.get("/log").text)
        ko = watcher(c.get("/log", headers=KOREAN_WINDOWS).text)
        assert "Xbox 클라우드 세이브 컨테이너가 감지되었습니다." in ko and "로컬" in ko
        poller.s = PollerStatus("no save", "", None, "no_save")
        assert "No save in FM27" in watcher(c.get("/log").text)
