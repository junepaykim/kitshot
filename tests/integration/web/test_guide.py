"""The first run as one guided flow on the dashboard (Phase 12f)."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from factories import player, snapshot
from fastapi.testclient import TestClient
from support.config import old_style, write_config
from support.web import KOREAN_WINDOWS, autosave, client_for, fake_worker

from kitshot.core.records import Snapshot
from kitshot.core.settings_values import StyleSettings
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.settings import (
    DEFAULTS_PATH,
    load_defaults,
    load_settings,
    read_model_onboarding,
)
from kitshot.pipeline import settings_history
from kitshot.runtime.contracts import WorkerStatus
from kitshot.runtime.sync_service import SyncService
from kitshot.runtime.worker_service import WorkerService
from kitshot.setup import hardware
from kitshot.setup.hardware import Hardware
from kitshot.setup.models import (
    CUTOUT_MODEL,
    DownloadStatus,
    ModelsStatus,
    files_for,
    status_for_style,
)
from kitshot.web import guide
from kitshot.web.messages import worker_sentence

GIB = 2**30
NOW = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


def status(reason: str, **values: object) -> WorkerStatus:
    return WorkerStatus(
        "idle", "", None, False, False, False, False, 0, 0, None, (), reason=reason, values=values
    )


def facts(**changes: object) -> guide.Facts:
    """A fresh install: no folder, the card not asked yet, the models missing, no save read."""
    base = guide.Facts(
        folder_ok=False,
        folder=None,
        folder_gone=False,
        models=status_for_style(
            StyleSettings("animagine"),
            status_provider=lambda key: ModelsStatus(
                key, Path("hub"), files_for(key), files_for(key), 100 * GIB
            ),
        ),
        download=None,
        card_available=True,
        card=None,
        current_values=dict(load_defaults()),
        career=None,
        game_date=None,
        syncing=False,
        can_sync=True,
        watching=True,
        worker=status("no_career"),
        pictures=0,
        first_picture_at=None,
        closed=False,
        now=NOW,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def states(g: guide.Guide | None) -> dict[str, str]:
    assert g is not None
    return {s.key: s.state for s in g.steps}


def test_a_fresh_install_asks_only_what_it_cannot_work_out() -> None:
    g = guide.build(facts())
    assert states(g) == {
        "folder": "ask", "gpu": "working", "models": "ask", "sync": "wait", "pictures": "wait",
    }  # fmt: skip
    assert g is not None and g.current == "folder" and not g.complete


def test_role_model_progress_and_optional_cutout_are_separate() -> None:
    download = DownloadStatus(running=True, model_keys=("animagine", "realvis"))
    f = facts(download=download)
    assert f.models is not None
    assert states(guide.build(f))["models"] == "working"
    ready = replace(f.models, missing=())  # files can appear before the transfer exits
    assert states(guide.build(replace(f, models=ready)))["models"] == "working"
    cutout = DownloadStatus(running=True, model=CUTOUT_MODEL, model_keys=(CUTOUT_MODEL,))
    assert states(guide.build(replace(f, download=cutout)))["models"] == "ask"
    assert states(guide.build(replace(f, download=cutout, models=ready)))["models"] == "done"
    assert "models" not in states(guide.build(replace(f, models=None)))


def test_the_card_is_fine_needs_a_change_or_cannot_draw() -> None:
    big = guide.build(facts(card=Hardware("RTX 4080", 16 * GIB)))
    assert states(big)["gpu"] == "done"
    small = guide.build(facts(card=Hardware("Fake 8 GB", 8 * GIB)))
    step = next(s for s in small.steps if s.key == "gpu")  # type: ignore[union-attr]
    assert step.state == "ask" and {c.key for c in step.data["changes"]} == {
        "groups.a.candidates", "groups.a.detail_size", "render.vae_tiling", "render.tagger_keep_on_gpu",
    }  # fmt: skip
    none = guide.build(facts(card=Hardware(reason="no CUDA device")))
    assert states(none)["gpu"] == "problem"
    assert "gpu" not in states(guide.build(facts(card_available=False)))


def test_the_first_pictures_step_says_what_holds_it() -> None:
    ready = facts(folder_ok=True, models=None, career="Colchester", card_available=False)
    for reason, expected in (
        ("drawing", ("working", {"name": "Mine"})),
        ("fm_running", ("ask", {"why": "fm_running"})),
        ("held", ("ask", {"why": "held"})),
        ("paused", ("ask", {"why": "paused"})),
        ("queue_empty", ("ask", {"why": "nobody"})),
        ("job_error", ("problem", {})),
    ):
        g = guide.build(replace(ready, worker=status(reason, name="Mine")))
        step = next(s for s in g.steps if s.key == "pictures")  # type: ignore[union-attr]
        assert (step.state, step.data) == expected, reason


def test_finished_guide_remains_reopenable_for_old_and_dismissed_installs() -> None:
    done = facts(
        folder_ok=True, folder="/fm", models=None, career="Colchester", pictures=3,
        card=Hardware("Fake 8 GB", 8 * GIB),  # a suggestion left open holds nothing up
        first_picture_at=(NOW - timedelta(hours=2)).isoformat(),
    )  # fmt: skip
    g = guide.build(done)
    assert g is not None and g.complete and states(g)["gpu"] == "ask"
    assert guide.build(replace(done, closed=True)).complete
    old = (NOW - timedelta(days=5)).isoformat()
    assert guide.build(replace(done, first_picture_at=old)).complete
    # A folder that went missing on an old install brings the guide back for it.
    assert (
        states(guide.build(replace(done, first_picture_at=old, folder_ok=False)))["folder"] == "ask"
    )


# --- Through the web app ---------------------------------------------------------------------


class Source:
    def load(self, path: Path) -> Snapshot:
        return snapshot([player(1001, name="Mine Player", age=29)], file_name=path.name)


def make_client(
    tmp: Path, detect: Callable[[], Hardware] | None
) -> tuple[TestClient, Path, WorkerService]:
    text = old_style(DEFAULTS_PATH.read_text(encoding="utf-8"))
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp / "data").as_posix()}"')
    config = tmp / "config" / "test.toml"
    config.parent.mkdir()
    config.write_text(text, encoding="utf-8")
    settings = load_settings(defaults_path=config)
    worker = fake_worker(config, settings.paths.db_path)
    syncer = SyncService(settings.paths.db_path, Source, defaults_path=config)
    client = client_for(
        config,
        settings.paths.db_path,
        worker,
        syncer=syncer,
        hardware=detect,
        token_path="/settings/advanced",
        # Real temporary folders: this system's path rules (Linux's on Linux and WSL).
        platform="windows" if os.name == "nt" else "linux",
    )
    return client, settings.paths.data_dir, worker


def fm27(root: Path) -> Path:
    folder = root / "Documents" / "Sports Interactive" / "Football Manager 27"
    (folder / "games").mkdir(parents=True)
    save = folder / "games" / "career.fm"
    save.write_bytes(b"save")
    os.utime(save, (1_700_000_000, 1_700_000_000))
    return folder


def step_head(page: str, title: str) -> str:
    match = re.search(rf"<strong>{re.escape(title)}</strong>(.*?)</p>", page, re.DOTALL)
    assert match is not None, title
    return " ".join(match[1].split())


def test_from_nothing_to_the_first_picture_on_one_page(tmp_path: Path) -> None:
    client, data_dir, worker = make_client(tmp_path, lambda: Hardware("RTX 4080", 16 * GIB))
    page = client.get("/").text
    assert "Getting started" in page and 'id="now"' not in page  # the guide stands alone
    assert step_head(page, "FM27's folder") == "Not found. Choose it below."
    page = client.get("/status").text  # the card has answered in the background meanwhile
    for _ in range(50):
        if "the settings suit it" in page:
            break
        page = client.get("/status").text
    assert step_head(page, "Graphics card") == "RTX 4080, 16 GB: the settings suit it."

    folder = fm27(tmp_path)
    r = client.post("/setup/folder", data={"folder": str(folder), "next": "/"})
    assert r.status_code == 303
    # The folder starts a sync in a thread; the page says when the save was read.
    for _ in range(100):
        page = client.get("/status").text
        if "in-game" in step_head(page, "Your save"):
            break
    assert step_head(page, "Your save") == "career · in-game 2026-03-01"
    worker.step()  # the first picture
    page = client.get("/status").text
    assert "Setup complete" in page and step_head(page, "First pictures").startswith(
        "1 picture made."
    )
    assert page.index('id="now"') < page.index('id="setup"')
    assert '<details id="setup-summary"><summary>Setup complete</summary>' in page
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert "준비 완료" in korean and "그림 1장을 만들었습니다." in korean

    r = client.post("/setup/guide")
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert (data_dir / guide.CLOSED).exists()
    assert '<details id="setup-summary"><summary>Setup complete</summary>' in client.get("/").text


def test_the_cards_suggestion_is_applied_from_the_guide(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, lambda: Hardware("Fake 8 GB", 8 * GIB))
    for _ in range(50):
        page = client.get("/status").text
        if "should change" in page:
            break
    assert "Fake 8 GB, 8 GB: 4 settings should change for this card." in page
    assert 'action="/settings/auto-configure"' in page and 'name="next" value="/"' in page
    r = client.post("/settings/auto-configure", data={"next": "/"})
    assert r.status_code == 303 and r.headers["location"].startswith("/?msg=")
    assert "Fake 8 GB, 8 GB: the settings suit it." in client.get("/status").text


def test_a_missing_vc_runtime_says_what_to_install(tmp_path: Path) -> None:
    """BUG-012: the guide, the card page and auto-configure name the runtime and its link."""
    card = Hardware(
        reason="the Microsoft Visual C++ runtime is missing or too old (no vcruntime140_threads.dll)",
        problem=hardware.VC_RUNTIME,
    )
    client, _, _ = make_client(tmp_path, lambda: card)
    for _ in range(50):
        page = client.get("/status").text
        if "Visual C++" in page:
            break
    head = step_head(page, "Graphics card")
    assert "Visual C++ runtime is missing or too old" in head and hardware.VC_RUNTIME_URL in head
    assert "No NVIDIA graphics card" not in head
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert "Microsoft Visual C++ 런타임이 없거나 오래되어" in korean
    shown = client.get("/hardware").text
    assert f'href="{hardware.VC_RUNTIME_URL}"' in shown and "vcruntime140_threads.dll" in shown
    r = client.post("/settings/auto-configure")
    assert r.status_code == 303 and r.headers["location"].startswith("/hardware?err=")
    assert hardware.VC_RUNTIME_URL in client.get(r.headers["location"]).text


@pytest.mark.parametrize(
    ("problem", "name", "capability", "gb", "en", "ko"),
    [
        (
            hardware.UNSUPPORTED_CARD,
            "GTX 1080",
            "6.1",
            8,
            "GTX 16 / RTX 20 series or newer",
            "GTX 16 / RTX 20 시리즈 이상",
        ),
        (hardware.SMALL_CARD, "GTX 1650", "7.5", 4, "at least 6 GB", "6GB 이상"),
    ],
)
def test_blocked_card_shows_the_same_reason_without_a_preset(
    tmp_path, problem, name, capability, gb, en, ko
):
    card = Hardware(name, gb * GIB, reason="Probe detail", problem=problem, capability=capability)
    client, _, _ = make_client(tmp_path, lambda: card)
    assert states(guide.build(facts(card=card)))["gpu"] == "problem"
    for lang, headers, expected in [("en", {}, en), ("ko", KOREAN_WINDOWS, ko)]:
        shown = client.get("/hardware", headers=headers).text
        page = client.get("/status", headers=headers).text
        head = step_head(page, "Graphics card" if lang == "en" else "그래픽카드")
        assert expected in head and name in head
        detail = (
            "sm_61" if problem == hardware.UNSUPPORTED_CARD else ("4 GB" if lang == "en" else "4GB")
        )
        assert detail in head
        assert head in shown and '<span class="muted small">Probe detail</span>' in shown
        assert 'action="/settings/auto-configure"' not in shown + page
        assert ("Preset:" if lang == "en" else "프리셋:") not in shown
        response = client.post("/settings/auto-configure", headers=headers)
        assert response.status_code == 303
        redirect = urlsplit(response.headers["location"])
        assert redirect.path == "/hardware" and head in parse_qs(redirect.query)["err"][0]
        blocked = status("card_blocked", problem=problem, **card.problem_values)
        assert worker_sentence(blocked, Translator(lang)) == head


def test_pages_share_one_background_card_check(tmp_path: Path) -> None:
    entered, release = Event(), Event()
    calls = 0

    def detect() -> Hardware:
        nonlocal calls
        calls += 1
        entered.set()
        if not release.wait(15):
            raise TimeoutError("test did not release the detector")
        return Hardware("Shared card", 16 * GIB)

    client, _, _ = make_client(tmp_path, detect)
    with ThreadPoolExecutor(max_workers=2) as requests:
        try:
            checking = requests.submit(client.get, "/").result(timeout=5)
            assert step_head(checking.text, "Graphics card") == "Checking the graphics card…"
            assert entered.wait(5)
            hardware = requests.submit(client.get, "/hardware")
            basic = requests.submit(client.get, "/settings/basic").result(timeout=5)
            assert basic.status_code == 200
            checking = requests.submit(client.get, "/").result(timeout=5)
            assert step_head(checking.text, "Graphics card") == "Checking the graphics card…"
            assert not hardware.done()
        finally:
            release.set()
        assert "Shared card" in hardware.result(timeout=5).text
    assert "Shared card" in step_head(client.get("/status").text, "Graphics card")
    assert calls == 1


def test_card_failure_updates_the_guide_until_an_explicit_retry(tmp_path: Path) -> None:
    calls = 0
    release = Event()

    def detect() -> Hardware:
        nonlocal calls
        calls += 1
        if calls == 1:
            if not release.wait(15):
                raise TimeoutError("test did not release the detector")
            raise RuntimeError("driver check interrupted")
        return Hardware("Recovered card", 16 * GIB)

    client, _, _ = make_client(tmp_path, detect)
    try:
        client.get("/settings/basic")
        checking = client.get("/").text
        assert step_head(checking, "Graphics card") == "Checking the graphics card…"
        checking_rev = re.search(r'data-rev="([^"]+)"', checking)[1]
    finally:
        release.set()
    assert "driver check interrupted" in client.get("/hardware").text
    failed = client.get("/").text
    assert "No NVIDIA graphics card" in step_head(failed, "Graphics card")
    assert "driver check interrupted" in failed
    assert re.search(r'data-rev="([^"]+)"', failed)[1] != checking_rev
    assert calls == 1

    assert "Recovered card" in client.get("/hardware?again=1").text
    assert "Recovered card" in step_head(client.get("/status").text, "Graphics card")
    assert "Recovered card" in client.get("/hardware").text
    assert calls == 2


def test_a_half_typed_folder_survives_a_live_update(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, None)
    script = client.get(
        re.search(r'src="(/static/app-live\.js[^"]*)"', client.get("/").text)[1]
    ).text
    assert "input.value !== input.defaultValue" in script and "refocus" in script


@pytest.mark.parametrize("closed", [False, True])
def test_the_live_fingerprint_follows_the_card_and_the_close(tmp_path: Path, closed: bool) -> None:
    client, data_dir, _ = make_client(tmp_path, lambda: Hardware("RTX 4080", 16 * GIB))
    if closed:
        guide.close(data_dir)
    first = re.search(r'data-rev="([^"]+)"', client.get("/").text)[1]
    for _ in range(50):
        again = re.search(r'data-rev="([^"]+)"', client.get("/").text)[1]
        if again != first:
            break
    assert again != first  # the card answered: the guide's part changed


@pytest.mark.parametrize(
    ("card", "show_hint"),
    [
        (Hardware(reason="torch finds no CUDA device", torch="2.15.0+cu132", cuda="13.2"), True),
        (Hardware("GTX 1650", 4 * GIB, problem=hardware.SMALL_CARD), True),
        (Hardware("RTX 4080", 16 * GIB), False),
        (Hardware("Radeon RX 9070", 16 * GIB, hip="7.2"), False),
        (Hardware(hip="7.2", problem=hardware.AMD_RUNTIME), False),
    ],
    ids=["no-cuda-device", "blocked-cuda", "usable-cuda", "usable-rocm", "blocked-rocm"],
)
def test_hardware_shows_amd_setup_hint(tmp_path: Path, card: Hardware, show_hint: bool) -> None:
    client, _, _ = make_client(tmp_path, lambda: card)
    for lang, headers in (("en", {}), ("ko", KOREAN_WINDOWS)):
        response = client.get("/hardware", headers=headers)
        assert response.status_code == 200
        hint = Translator(lang)("hardware.amd_setup_hint")
        assert (hint in response.text) is show_hint


@pytest.mark.parametrize("problem", [None, "amd_wrong_target", "amd_runtime", "unsupported_card"])
def test_radeon_hardware_page_and_dashboard_guide(tmp_path, problem):
    from kitshot.setup.gpu_backend import COMPATIBILITY_URL

    card = Hardware(
        "Radeon",
        16 * GIB,
        torch="2.15",
        hip="10.2",
        arch="gfx1100",
        device=1,
        problem=problem,
        reason="probe detail" if problem else None,
    )
    client, _, _ = make_client(tmp_path, lambda: card)
    for lang, headers in (("en", {}), ("ko", KOREAN_WINDOWS)):
        tr = Translator(lang)
        page = client.get("/hardware", headers=headers).text
        dash = client.get("/status", headers=headers).text
        assert "Radeon (gfx1100)" in page and "2.15, ROCm 10.2" in page
        assert tr("hardware.experimental") in page and tr("hardware.experimental") in dash
        if problem is None:
            assert (
                tr("hardware.experimental")
                in client.get("/settings/advanced", headers=headers).text
            )
        if problem:
            message = tr("hardware." + card.problem_key, **card.problem_values)
            assert message in dash and message in page
            assert 'action="/settings/auto-configure"' not in page + dash
            assert (
                worker_sentence(status("card_blocked", problem=problem, **card.problem_values), tr)
                == message
            )
        if problem == "amd_runtime":
            assert COMPATIBILITY_URL in page and COMPATIBILITY_URL in dash


@pytest.mark.parametrize("manual", [False, True])
def test_model_recommendation_after_delayed_probe(tmp_path: Path, manual: bool) -> None:
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    entered, release = Event(), Event()

    def detect() -> Hardware:
        entered.set()
        assert release.wait(15)
        return Hardware(
            "Synthetic Ampere", 16 * GIB, capability="8.6", native_bf16=True, free_bytes=14 * GIB
        )

    def provider(key: str) -> ModelsStatus:
        return ModelsStatus(key, tmp_path / "hub", files_for(key), files_for(key), 100 * GIB)

    with client_for(
        config, path, models=provider, hardware=detect, token_path="/settings/advanced"
    ) as client:
        try:
            client.get("/status")
            assert entered.wait(5)
            with closing(db.connect(path)) as conn:
                assert load_settings(conn, config).style.model == "realvis"
                assert read_model_onboarding(conn).pending
            if manual:
                assert autosave(client, **{"style.model": "animagine"})["ok"]
        finally:
            release.set()
        client.get("/hardware")
        client.get("/status")
        expected = "animagine" if manual else "zimage_turbo"
        with closing(db.connect(path)) as conn:
            assert load_settings(conn, config).style.model == expected
            assert not read_model_onboarding(conn).pending

    with client_for(config, path, models=provider, hardware=detect) as restarted:
        restarted.get("/hardware")
        restarted.get("/status")
        with closing(db.connect(path)) as conn:
            assert load_settings(conn, config).style.model == expected


def test_rejected_basic_post_does_not_preselect_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    release = Event()
    card = Hardware(
        "Synthetic Ampere", 16 * GIB, capability="8.6", native_bf16=True, free_bytes=14 * GIB
    )

    def detect() -> Hardware:
        assert release.wait(15)
        return card

    def provider(key: str) -> ModelsStatus:
        files = files_for(key)
        return ModelsStatus(key, tmp_path / "hub", files, files, 100 * GIB)

    preselect = Mock(wraps=guide.preselect_model)
    monkeypatch.setattr(guide, "preselect_model", preselect)
    try:
        client = client_for(
            config, path, models=provider, hardware=detect, token_path="/settings/basic"
        )
        deps = preselect.call_args.args[0]
        with closing(db.connect(path)) as conn:
            before = load_settings(conn, config)
            onboarding = read_model_onboarding(conn)
            history = settings_history.entries(conn)
            assert before.style.model == "realvis" and "style.model" not in before.overridden
            assert onboarding.origin == "new" and onboarding.pending
    finally:
        release.set()

    with client:
        assert deps.card.wait(5) == card
        preselect.reset_mock()
        wake = Mock(wraps=deps.wake)
        monkeypatch.setattr(deps, "wake", wake)
        rejected = client.post(
            "/settings",
            data={
                "action": "apply-some",
                "next": "/settings/basic",
                "picture.background": "invalid",
                "style.framing": "varied",
            },
        )
        assert rejected.status_code == 200
        assert rejected.template.name == "settings_basic.html"
        assert "picture.background" in rejected.context["errors"]
        assert rejected.context["values"]["style.framing"] == "varied"
        assert rejected.context["values"]["style.model"] == "realvis"
        preselect.assert_not_called()
        wake.assert_not_called()
        with closing(db.connect(path)) as conn:
            after = load_settings(conn, config)
            assert after.values == before.values and after.overridden == before.overridden
            assert read_model_onboarding(conn) == onboarding
            assert settings_history.entries(conn) == history

        response = client.get("/settings/basic")
        assert response.status_code == 200
        assert response.context["values"]["style.model"] == "zimage_turbo"
        preselect.assert_called_once_with(deps)
        wake.assert_called_once_with()
        with closing(db.connect(path)) as conn:
            assert load_settings(conn, config).style.model == "zimage_turbo"
            assert not read_model_onboarding(conn).pending
            assert len(settings_history.entries(conn)) == len(history) + 1


@pytest.mark.parametrize(
    ("card", "reason", "pending"),
    [
        (
            Hardware("Synthetic 8 GB", 8 * GIB, capability="8.6", native_bf16=True),
            "zimage_opt_in_required",
            False,
        ),
        (Hardware(reason="synthetic probe failure"), "no_gpu", True),
        (
            Hardware("Synthetic 4 GB", 4 * GIB, problem=hardware.SMALL_CARD),
            hardware.SMALL_CARD,
            True,
        ),
    ],
    ids=["ineligible", "failed", "blocked"],
)
def test_model_recommendation_fallbacks(
    tmp_path: Path, card: Hardware, reason: str, pending: bool
) -> None:
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path

    def provider(key: str) -> ModelsStatus:
        files = files_for(key)
        return ModelsStatus(key, tmp_path / "hub", files, files, 100 * GIB)

    with client_for(config, path, models=provider, hardware=lambda: card) as client:
        for route in ("/hardware", "/status", "/settings/advanced"):
            response = client.get(route)
            assert response.status_code == 200
            context = response.context
            assert context["model_choice"] == "realvis"
            assert context["model_choices"] == ("zimage_turbo", "realvis", "animagine")
            assert context["model_onboarding"].pending is pending
            assert not context["model_recommendation"].eligible
            assert context["model_recommendation"].reason == reason
            assert not context["model_upgrade_offer"]
            assert not context["model_probe_pending"]
        dashboard = client.get("/status").context
        assert states(dashboard["guide"])["gpu"] == ("ask" if card.has_gpu else "problem")
        assert dashboard["setup"].models.active_models == ("realvis",)
        with closing(db.connect(path)) as conn:
            assert load_settings(conn, config).style.model == "realvis"
            assert read_model_onboarding(conn).pending is pending


@pytest.mark.parametrize("manual", [False, True])
def test_preselection_uses_durable_choice_after_background_answer(
    tmp_path: Path, manual: bool
) -> None:
    from kitshot.pipeline.settings_history import save
    from kitshot.web.context import AppContext
    from kitshot.web.dependencies import AppDependencies

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    release = Event()

    def detect() -> Hardware:
        assert release.wait(5)
        return Hardware(
            "Synthetic Ampere",
            16 * GIB,
            capability="8.6",
            native_bf16=True,
            free_bytes=14 * GIB,
        )

    def provider(key: str) -> ModelsStatus:
        files = files_for(key)
        return ModelsStatus(key, tmp_path / "hub", files, files, 100 * GIB)

    deps = AppDependencies(AppContext(path, config, hardware=detect, models=provider))
    try:
        guide.preselect_model(deps)
        with closing(deps.connect()) as conn:
            assert read_model_onboarding(conn).pending
            if manual:
                save(conn, {"style.model": "animagine"}, defaults_path=config)
    finally:
        release.set()
    deps.card.get()
    guide.preselect_model(deps)
    with closing(deps.connect()) as conn:
        current = deps.settings_now(conn)
        assert current.style.model == ("animagine" if manual else "zimage_turbo")
        assert not read_model_onboarding(conn).pending
        assert "style.model" in current.overridden
        assert guide.model_plan(deps, current, current.style.model).snapshot.active_models == (
            current.style.model,
        )


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_first_run_model_choice_and_download_render_without_http(tmp_path: Path, lang: str) -> None:
    from types import SimpleNamespace

    from kitshot.core.settings_values import MODEL_CHOICES
    from kitshot.persistence.settings import ModelOnboarding
    from kitshot.web.presentation import create_templates, text_context

    config = write_config(tmp_path, style=True)
    settings = load_settings(defaults_path=config)
    t = Translator(lang)
    template = create_templates().env.get_template("_guide.html")
    card = Hardware(
        "Synthetic Ampere", 16 * GIB, capability="8.6", native_bf16=True, free_bytes=14 * GIB
    )

    def models(model: str, free: int, *, ready: bool = False):
        return status_for_style(
            StyleSettings(model),
            status_provider=lambda key: ModelsStatus(
                key, tmp_path / "hub", files_for(key), () if ready else files_for(key), free
            ),
        )

    def render(f: guide.Facts, model: str, *, pending: bool = False) -> str:
        return template.render(
            **text_context(t, settings),
            settings=settings,
            guide=guide.build(f),
            csrf_token="synthetic",
            model_choices=MODEL_CHOICES,
            model_choice=model,
            model_onboarding=ModelOnboarding("new", "pending" if pending else "accepted"),
            model_probe_pending=f.card is None,
            model_recommendation=hardware.recommend_zimage(f.card) if f.card else None,
            setup=SimpleNamespace(
                missing_model_names=t(f"settings.choice.model.{model}"),
                download=f.download,
                browse=False,
            ),
            download_token="synthetic-plan",
        )

    pending = facts(models=models("realvis", 100 * GIB))
    page = render(pending, "realvis", pending=True)
    assert t("model_choice.checking") in page
    assert '<option value="realvis" selected>' in page
    assert '<button class="primary" disabled>' in page

    selected = replace(pending, card=card, models=models("zimage_turbo", 100 * GIB))
    page = render(selected, "zimage_turbo")
    assert '<option value="zimage_turbo" selected>' in page
    assert page.index('value="zimage_turbo" selected') < page.index('<option value="realvis">')
    assert page.index('<option value="realvis">') < page.index('<option value="animagine">')
    assert t("model_choice.reason.zimage_normal") in page
    assert t("setup.models.download", size="34.1 GB") in page
    assert t("settings.note.style") in page
    assert 'name="action" value="choose"' in page
    assert 'name="confirm" value="download"' in page

    low_space = replace(selected, models=models("zimage_turbo", 2 * GIB))
    page = render(low_space, "zimage_turbo")
    assert t("model_choice.low_space") in page
    assert t("model_choice.use_low_spec", model=t("settings.choice.model.realvis")) in page
    assert 'name="model_choice" value="realvis"' in page
    assert 'action="/setup/model-folder"' in page
    assert '<button class="primary" disabled>' in page

    manual = replace(selected, models=models("realvis", 100 * GIB))
    page = render(manual, "realvis")
    assert '<option value="realvis" selected>' in page
    assert '<option value="zimage_turbo" selected>' not in page

    downloading = replace(selected, download=DownloadStatus(running=True, model="zimage_turbo"))
    page = render(downloading, "zimage_turbo")
    assert t("setup.models.stop_note") in page
    assert 'name="confirm" value="download"' not in page

    synced = replace(
        selected,
        folder_ok=True,
        folder="/synthetic/fm",
        models=models("zimage_turbo", 100 * GIB, ready=True),
        career="Synthetic career",
        game_date="2026-03-01",
    )
    page = render(synced, "zimage_turbo")
    assert t("guide.models.done") in page
    assert 'name="confirm" value="download"' not in page
    assert t("guide.sync.done", career="Synthetic career", date="2026-03-01") in page
    done = replace(synced, pictures=1, first_picture_at=NOW.isoformat())
    page = render(done, "zimage_turbo")
    assert t("guide.title_done") in page
    assert t("guide.pictures.done", count=1) in page
    assert '<details id="setup-summary">' in page


@pytest.mark.parametrize("origin", ["new", "upgrade"])
@pytest.mark.parametrize("gib", [10, 11, 12])
def test_onboarding_recommendation_requires_high_memory_tier(
    tmp_path: Path, origin: str, gib: int
) -> None:
    from kitshot.pipeline.settings_history import save
    from kitshot.web.context import AppContext
    from kitshot.web.dependencies import AppDependencies

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    card = Hardware(
        "Synthetic Ampere", gib * GIB, capability="8.6", native_bf16=True, free_bytes=9 * GIB
    )

    def provider(key: str) -> ModelsStatus:
        files = files_for(key)
        return ModelsStatus(key, tmp_path / "hub", files, files, 100 * GIB)

    deps = AppDependencies(AppContext(path, config, hardware=lambda: card, models=provider))
    with closing(deps.connect()) as conn:
        if origin == "upgrade":
            conn.execute("UPDATE model_onboarding SET origin='upgrade' WHERE id=1")
    assert deps.card.get() == card
    assert hardware.recommend_zimage(card).eligible
    guide.preselect_model(deps)
    with closing(deps.connect()) as conn:
        current = deps.settings_now(conn)
        context = guide.model_context(deps, conn, current)
        assert context["model_recommendation"].eligible is (gib >= 12)
        assert context["model_upgrade_offer"] is (origin == "upgrade" and gib >= 12)
        assert current.style.model == (
            "zimage_turbo" if origin == "new" and gib >= 12 else "realvis"
        )
        assert read_model_onboarding(conn).pending is (origin == "upgrade")
        assert "zimage_turbo" in context["model_choices"]
        if gib < 12:
            assert context["model_recommendation"].reason == "zimage_opt_in_required"
            save(conn, {"style.model": "zimage_turbo"}, defaults_path=config)
    if gib < 12:
        guide.preselect_model(deps)
        with closing(deps.connect()) as conn:
            assert deps.settings_now(conn).style.model == "zimage_turbo"
