"""FEAT-021 through Settings, setup consent, the companion, and published portraits."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from html import unescape
from pathlib import Path
from textwrap import dedent
from urllib.parse import parse_qs, urlsplit

import pytest
from factories import MY_CLUB, NEWGEN, media_person, player, snapshot, staff_member
from fakes import FakeRenderer, FakeTagger, FakeZImageRenderer
from fastapi.testclient import TestClient
from support.config import write_config
from support.hub import put
from support.paths import ROOT, TESTS
from support.web import autosave, client_for

from kitshot.core.job_records import JobFilter
from kitshot.core.records import Snapshot
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.datasource.kits import load_kits
from kitshot.i18n import Translator
from kitshot.persistence import db, jobs, publication
from kitshot.persistence.settings import load_model_cache_dir, load_settings, read_model_onboarding
from kitshot.pipeline.pack_files import pack_dir
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Preview, Worker
from kitshot.runtime.companion_process import companion_client
from kitshot.runtime.companion_rpc import RemoteCompanion
from kitshot.runtime.worker_service import WorkerService
from kitshot.setup import model_catalog, models
from kitshot.setup.hardware import Hardware
from kitshot.web.context import ModelStatusProvider

PLAYER, COACH, MANAGER, ASSISTANT, PRESS, JOURNALIST = tuple(NEWGEN + n for n in range(1, 7))
PEOPLE = (PLAYER, COACH, MANAGER, ASSISTANT, PRESS, JOURNALIST)
MIXED = {
    PLAYER: "realvis",
    COACH: "animagine",
    MANAGER: "animagine",
    ASSISTANT: "animagine",
    PRESS: "animagine",
    JOURNALIST: "zimage_turbo",
}


def _world(coach_age: int = 45) -> Snapshot:
    return snapshot(
        [player(PLAYER, name="Player of My Club")],
        staff=[
            staff_member(COACH, name="Coach of My Club", age=coach_age),
            staff_member(MANAGER, name="My Manager", job="manager", human=True),
        ],
        media=[
            media_person(ASSISTANT, role="personal assistant", club_id=MY_CLUB),
            media_person(PRESS, role="press officer", club_id=MY_CLUB),
            media_person(JOURNALIST),
        ],
    )


@pytest.fixture
def upstream_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the companion flow's complete original-path transfer and history coverage."""
    monkeypatch.setattr(model_catalog, "COMPACT_PINS", {})


def _upstream_transfer(
    trace: Path, cache_dir: Callable[[], Path | None], wake: Callable[[], None]
) -> models.ModelDownload:
    script = dedent("""
        import json
        import os
        import socket
        import sys
        from pathlib import Path

        def no_network(*args, **kwargs):
            raise AssertionError("the fake child must stay offline")

        socket.socket.connect = no_network
        socket.socket.connect_ex = no_network
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        from kitshot.cli import main
        from kitshot.setup import model_catalog, model_download, models

        # This transfer covers the original upstream catalog, matching the parent fixture.
        model_catalog.COMPACT_PINS.clear()
        from support.hub import put

        trace = Path(sys.argv[1])
        args = sys.argv[2:]
        root = models.hub_cache_root()

        def record(value):
            with trace.open("a", encoding="utf-8") as f:
                print(json.dumps(value), file=f)

        def fetch(f, _progress):
            put(root, f)
            record([f.repo, f.revision, f.filename])

        model_download.hf_fetch = fetch
        models.free_space = lambda _path: 10**12
        record({"args": args, "cache": str(root), "hf_home": os.environ["HF_HOME"]})
        sys.exit(main(["models", "--child", *args]))
    """)
    return models.ModelDownload(
        [sys.executable, "-c", script, str(trace)],
        cache_dir=cache_dir,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(TESTS)))},
        on_done=wake,
    )


def _confirmation(page: str) -> dict[str, str]:
    forms = re.findall(
        r'<form method="post" action="/setup/models" data-model-decision>(.*?)</form>',
        page,
        re.DOTALL,
    )
    confirmations = [
        form for form in forms if '<input type="hidden" name="confirm" value="download">' in form
    ]
    assert len(confirmations) == 1
    values = dict(
        re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)">', confirmations[0])
    )
    assert set(values) == {"csrf_token", "confirm", "download_token"}
    return values


def _storage_rows(page: str) -> dict[str, str]:
    table = re.search(r'<table class="kv storage-models">(.*?)</table>', unescape(page), re.DOTALL)
    assert table is not None
    return {
        name.split(",", 1)[0]: row
        for name, row in re.findall(r"<tr>\s*<th>(.*?)</th>(.*?)</tr>", table[1], re.DOTALL)
    }


def _state(path: Path) -> tuple[dict[str, list[tuple]], bool, bool]:
    with closing(db.connect(path)) as conn:
        tables = ("jobs", "traits", "images")
        rows = {
            table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table}")]
            for table in tables
        }
        return rows, publication.pending(conn), publication.worker_due(conn)


def _current(path: Path) -> dict[int, sqlite3.Row]:
    with closing(db.connect(path)) as conn:
        return {
            row["unique_id"]: row
            for row in conn.execute("SELECT * FROM images WHERE is_current = 1")
        }


def _drain(service: WorkerService, cpu: RemoteCompanion, path: Path, expected: int) -> None:
    for _ in range(expected + 2):
        delay = service.step()
        cpu.drain()
        with closing(db.connect(path)) as conn:
            active = conn.execute(
                "SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()[0]
        if not active:
            service.step()
            return
        assert delay == 0, service.status()
    pytest.fail(f"{active} jobs still active after {expected + 2} steps")


def _preview(path: Path, config: Path) -> dict[int, Preview]:
    def unexpected_renderer(_key: str) -> FakeRenderer:
        pytest.fail("A read-only preview constructed a renderer")

    with closing(db.connect(path)) as conn:
        current = load_settings(conn, config)
        career = jobs.load_career(conn)
        assert career is not None
        worker = Worker(
            conn,
            current,
            load_kits(),
            career,
            renderer_factory=unexpected_renderer,
            tagger_factory=FakeTagger,
        )
        return {p.job.unique_id: p for p in worker.preview(JobFilter())}


def _has_reference(client: TestClient, uid: int, *, queued: bool = True) -> bool:
    page = client.get(f"/players/{uid}").text
    button = "keeping the current face" in page
    if not queued:
        return button
    detail = "with the current face as a reference" in page
    assert detail is button
    dashboard = client.get("/status").text
    rows = re.findall(r"<tr[^>]*>.*?</tr>", dashboard, re.DOTALL)
    row = next(row for row in rows if f'href="/players/{uid}"' in row)
    assert (">reference picture</span>" in row) is detail
    return detail


def _selected(page: str, key: str, *, level: str) -> tuple[str, str]:
    escaped_key = re.escape(key)
    if level == "advanced":
        [selected] = re.findall(
            rf'<input type="radio" name="{escaped_key}" value="([^"]+)"[^>]* checked', page
        )
        [inherited] = re.findall(
            rf'<input type="radio" name="{escaped_key}" value="same"[^>]*>'
            r'<span data-role-inherit-title title="([^"]+)"',
            page,
        )
        return selected, unescape(inherited)
    select = re.search(rf'<select name="{escaped_key}"[^>]*>(.*?)</select>', page, re.DOTALL)
    assert select is not None
    [selected] = re.findall(r'<option value="([^"]+)" selected>', select[1])
    inherited = re.search(r'<option value="same"[^>]*>(.*?)</option>', select[1])
    assert inherited is not None
    return selected, unescape(inherited[1])


def test_role_models_flow_from_settings_to_companion_draws_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_catalog: None,
) -> None:
    config = write_config(tmp_path, style=True)
    # A user TOML written before the two override keys existed.
    text = config.read_text(encoding="utf-8")
    for option in ("staff_model", "journalist_model"):
        assert f'{option} = "same"\n' in text
        text = text.replace(f'{option} = "same"\n', "")
    config.write_text(text, encoding="utf-8")

    fm = tmp_path / "fm"
    (fm / "games").mkdir(parents=True)
    custom = tmp_path / "custom model cache"
    hub = models.HubCache(custom / "hub")
    primary_files = models.files_for("realvis")
    for f in primary_files:
        put(hub.root, f)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "unused default hub"))
    monkeypatch.setattr(models, "free_space", lambda _folder: 10**12)

    base = load_settings(defaults_path=config)
    path = base.paths.db_path
    with closing(db.connect(path)) as conn:
        run_sync(conn, _world(), base, save_file="career.fm")
        career = jobs.load_career(conn)
        assert career is not None

    def cache_dir() -> Path | None:
        return load_model_cache_dir(config)

    provider = ModelStatusProvider(cache_dir)
    renderers: list[FakeRenderer] = []

    def renderer(key: str) -> FakeRenderer:
        fake = FakeZImageRenderer(key) if key == "zimage_turbo" else FakeRenderer(key)
        renderers.append(fake)
        return fake

    with closing(db.connect(path)) as worker_conn, companion_client(path, config) as cpu:
        service = WorkerService(
            path,
            defaults_path=config,
            conn=worker_conn,
            renderer_factory=renderer,
            tagger_factory=FakeTagger,
            models_ready=lambda key: provider(key).ready,
            fm_check=lambda: False,
            companion=cpu,
        )
        trace = tmp_path / "transfers.jsonl"
        wakes = []

        def wake() -> None:
            wakes.append(True)
            service.wake()

        download = _upstream_transfer(trace, cache_dir, wake)
        with client_for(
            config,
            path,
            worker=service,
            models=provider,
            download=download,
            model_cache=lambda: models.HubCache(models.hub_cache_root(model_cache_dir=cache_dir())),
        ) as client:
            chosen = client.post("/setup/model-folder", data={"model_folder": str(custom)})
            assert chosen.status_code == 303 and "err" not in parse_qs(
                urlsplit(chosen.headers["location"]).query
            )
            assert cache_dir() == custom
            assert autosave(
                client,
                **{
                    "style.player_gender": "female",
                    "style.staff_gender": "female",
                    "groups.a.candidates": "1",
                    "reference.other_clubs": "on",
                },
            )["ok"]

            assert "download_token" not in client.get("/status").text
            with closing(db.connect(path)) as conn:
                saved = load_settings(conn, config)
                assert saved.style.role_models() == ("realvis",) * 3
                queued = jobs.queued_jobs(conn, career.id, JobFilter())
                assert {j.unique_id for j in queued} == set(PEOPLE)
            _drain(service, cpu, path, len(PEOPLE))
            baseline = _current(path)
            assert set(baseline) == set(PEOPLE)
            assert [r.key for r in renderers] == ["realvis"]
            assert all(
                row["model"] == models.REALVIS and row["published_path"]
                for row in baseline.values()
            )

            request = client.post(
                "/players/action",
                data={"career_id": career.id, "action": "new-picture", "uid": list(PEOPLE)},
            )
            assert request.status_code == 303 and "err=" not in request.headers["location"]
            unchanged = _state(path)
            assert len(_preview(path, config)) == len(PEOPLE) and _has_reference(client, PLAYER)
            invalid = autosave(
                client, **{"style.staff_model": "animagine", "style.journalist_model": "unknown"}
            )
            assert not invalid["ok"] and "style.journalist_model" in invalid["errors"]
            with closing(db.connect(path)) as conn:
                assert load_settings(conn, config).style.role_models() == ("realvis",) * 3

            overrides = {"style.staff_model": "animagine", "style.journalist_model": "zimage_turbo"}
            changed = autosave(client, **overrides)
            assert changed["ok"]
            with closing(db.connect(path)) as conn:
                mixed = load_settings(conn, config)
                assert ("animagine", "zimage_turbo") == (
                    mixed.style.staff_model,
                    mixed.style.journalist_model,
                )
            assert _state(path) == unchanged
            service.step()
            assert (
                service.status().reason == "models_missing" and not service.status().models_loaded
            )
            assert _state(path) == unchanged and not trace.exists()

            missing = provider.for_style(mixed)
            assert missing.active_models == ("realvis", "animagine", "zimage_turbo")
            assert len(missing.missing) == 36 and missing.missing_bytes == 39_789_493_345
            notice = changed["parts"]["role-model-status"]
            assert "Animagine XL 4.0, Z-Image-Turbo" in notice
            assert models.gigabytes(missing.missing_bytes) in notice and 'href="/#setup"' in notice
            dashboard = client.get("/status").text
            old_approval = _confirmation(dashboard)
            assert "Animagine XL 4.0, Z-Image-Turbo" in dashboard and str(hub.root) in dashboard
            assert models.gigabytes(missing.missing_bytes) in dashboard
            report = client.get("/log/report").text
            assert "files on this PC [realvis · Players]" in report
            assert "files missing [animagine · Staff]" in report
            assert "files missing [zimage_turbo · Journalists]" in report
            stored = _storage_rows(changed["parts"]["storage"])
            assert "Used for Players · Staff" in stored["IP-Adapter plus-face"]
            assert "Used for Players · Staff · Journalists" in stored["WD EVA02 tagger"]
            assert ">Used for Players</span>" in stored["RealVisXL V5.0"]

            assert autosave(
                client,
                **{"style.staff_model": "zimage_turbo", "style.journalist_model": "animagine"},
            )["ok"]
            stale = client.post("/setup/models", data=old_approval)
            assert stale.status_code == 303
            assert (
                "Review the current download details"
                in parse_qs(urlsplit(stale.headers["location"]).query)["err"][0]
            )
            assert not download.status().running and not trace.exists() and wakes == []
            assert autosave(client, **overrides)["ok"]
            approval = _confirmation(client.get("/status").text)
            accepted = client.post("/setup/models", data=approval)
            assert accepted.status_code == 303 and "err=" not in accepted.headers["location"]
            try:
                download.join(15)
                status = download.status()
            finally:
                if download.status().running:
                    download.stop()
                    download.join(5)
            assert status.finished and not status.running and wakes == [True]
            assert (status.model_keys, status.files, status.done_bytes) == (
                missing.active_models,
                len(missing.missing),
                missing.missing_bytes,
            )
            launch, *transferred = [
                json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()
            ]
            assert launch["args"][-4:] == ["--child-models", "realvis", "animagine", "zimage_turbo"]
            assert launch["cache"] == str(hub.root) and launch["hf_home"] == str(custom)
            assert transferred == [[f.repo, f.revision, f.filename] for f in missing.missing]
            assert provider.for_style(mixed).ready and _state(path) == unchanged
            assert "download_token" not in client.get("/status").text
            report = client.get("/log/report").text
            assert "files on this PC [animagine · Staff]" in report
            assert "files on this PC [zimage_turbo · Journalists]" in report

            advanced = client.get("/settings/advanced").text
            assert str(hub.root) in advanced and "Missing model files for" not in advanced
            stored = _storage_rows(advanced)
            assert ">Used for Staff</span>" in stored["Animagine XL 4.0"]
            assert ">Used for Journalists</span>" in stored["Z-Image-Turbo"]
            assert "Used for Players · Staff" in stored["IP-Adapter plus-face"]
            assert 'value="remove"' not in stored["Animagine XL 4.0"]
            refused = client.post(
                "/storage/models", data={"repo": models.ANIMAGINE, "action": "remove"}
            )
            assert "err=" in refused.headers["location"] and hub.repo_dir(models.ANIMAGINE).is_dir()

            previews = _preview(path, config)
            assert {uid: p.model_key for uid, p in previews.items()} == MIXED
            assert previews[PLAYER].reference_scale == 0.1 and _has_reference(client, PLAYER)
            assert previews[COACH].reference_scale is None and not _has_reference(client, COACH)
            assert previews[JOURNALIST].reference_scale is None and not _has_reference(
                client, JOURNALIST
            )
            assert _state(path) == unchanged
            _drain(service, cpu, path, len(PEOPLE))
            portraits = _current(path)
            for uid, key in MIXED.items():
                row = portraits[uid]
                render = json.loads(row["render"])
                prompt = previews[uid].prompt
                shot = previews[uid].shot
                assert prompt is not None and shot is not None
                assert row["id"] != baseline[uid]["id"] and row["published_path"]
                assert (
                    row["model"] == IMAGE_MODELS[key].repo
                    and render["capabilities"]["model"] == key
                )
                assert row["gender"] == "woman" and row["prompt"] == prompt.positive
                assert (row["negative_prompt"] or "") == (prompt.negative or "")
                assert {name: render["shot"][name] for name in shot.context()} == shot.context()
            assert (
                json.loads(portraits[PLAYER]["render"])["reference"]["image_id"]
                == baseline[PLAYER]["id"]
            )
            assert {r.key for r in renderers if r.renders} == set(MIXED.values())
            assert any(r.key == "animagine" and r.details for r in renderers)
            pack = pack_dir(fm, career.key)
            assert (pack / "config.xml").is_file()
            assert all((pack / f"{uid}.png").is_file() for uid in PEOPLE)

            studio = {
                "career_id": career.id,
                "gender": "woman",
                "drafts": "2",
                "face": "keep",
                "outfit_prompt": "navy suit",
                "appearance_prompt": "brown hair",
            }

            def studio_preview(key: str) -> str:
                assert (
                    f"New drafts use the Staff model ({IMAGE_MODELS[key].name})."
                    in client.get("/manager").text
                )
                r = client.post(f"/manager/{MANAGER}/preview", data=studio)
                assert r.status_code == 200 and r.json()["model_key"] == key
                return r.json()["assembled_prompt_preview"]

            before_studio = _state(path)
            preview_prompt = studio_preview("animagine")
            assert _state(path) == before_studio
            assert autosave(client, **{"style.journalist_model": "same"})["ok"]
            assert studio_preview("animagine") == preview_prompt
            assert _state(path) == before_studio
            assert autosave(client, **{"style.journalist_model": "zimage_turbo"})["ok"]
            drawn = client.post(
                f"/manager/{MANAGER}/draw", data=studio, headers={"Accept": "application/json"}
            )
            assert drawn.status_code == 200 and drawn.json()["ok"]
            _drain(service, cpu, path, 1)
            with closing(db.connect(path)) as conn:
                held = conn.execute(
                    "SELECT * FROM images WHERE unique_id=? AND held='studio'", (MANAGER,)
                ).fetchone()
                assert held is not None and held["prompt"] == preview_prompt
                assert held["model"] == models.ANIMAGINE and not held["published_path"]
                assert json.loads(held["render"])["reference"] is None
            assert _current(path)[MANAGER]["id"] == portraits[MANAGER]["id"]

            before_switch = _state(path)
            assert autosave(client, **{"style.staff_model": "realvis"})["ok"]
            service.step()
            assert _state(path) == before_switch
            assert studio_preview("realvis") != preview_prompt
            assert not _has_reference(client, COACH, queued=False)
            requested = client.post(f"/players/{COACH}/new-picture", data={"career_id": career.id})
            assert requested.status_code == 303 and "err=" not in requested.headers["location"]
            assert not _has_reference(client, COACH)
            assert _preview(path, config)[COACH].reference_scale is None
            _drain(service, cpu, path, 1)
            switched = _current(path)[COACH]
            assert switched["model"] == models.REALVIS and switched["id"] != portraits[COACH]["id"]
            reference = json.loads(switched["render"])["reference"]
            assert not reference["used"] and models.ANIMAGINE in reference["why"]
            assert _has_reference(client, COACH, queued=False)

            # A later normal sync-driven redraw now has a compatible master.
            with closing(db.connect(path)) as conn:
                current = load_settings(conn, config)
                run_sync(conn, _world(coach_age=75), current, save_file="career.fm")
                queued = jobs.queued_jobs(conn, career.id, JobFilter())
                assert [j.unique_id for j in queued] == [COACH] and queued[0].kind == "age"
            assert _has_reference(client, COACH)
            assert _preview(path, config)[COACH].reference_scale == 0.1
            _drain(service, cpu, path, 1)
            normal = _current(path)[COACH]
            reference = json.loads(normal["render"])["reference"]
            assert normal["model"] == models.REALVIS and reference["image_id"] == switched["id"]

            history_state = _state(path)
            for action, staff, journalist, key in (
                ("undo", "animagine", "zimage_turbo", "animagine"),
                ("redo", "realvis", "zimage_turbo", "realvis"),
                ("defaults", "same", "same", "realvis"),
            ):
                response = client.post(
                    "/settings", data={"action": action, "next": "/settings/advanced"}
                )
                assert response.status_code == 303 and "err=" not in response.headers["location"]
                with closing(db.connect(path)) as conn:
                    restored = load_settings(conn, config)
                    assert (restored.style.staff_model, restored.style.journalist_model) == (
                        staff,
                        journalist,
                    )
                assert provider.for_style(restored).ready and _state(path) == history_state
                for level in ("basic", "advanced"):
                    page = client.get(f"/settings/{level}").text
                    assert _selected(page, "style.staff_model", level=level) == (
                        staff,
                        "Same as players (Low-spec photo)",
                    )
                    assert _selected(page, "style.journalist_model", level=level) == (
                        journalist,
                        "Same as players (Low-spec photo)",
                    )
                studio_preview(key)
            assert autosave(client, **{"style.model": "animagine"})["ok"]
            advanced = client.get("/settings/advanced").text
            assert _selected(advanced, "style.staff_model", level="advanced") == (
                "same",
                "Same as players (Anime)",
            )
            assert _selected(advanced, "style.journalist_model", level="advanced") == (
                "same",
                "Same as players (Anime)",
            )
            studio_preview("animagine")
            assert _state(path) == history_state


@pytest.mark.parametrize("dismiss", [False, True])
def test_upgrade_preview_requires_current_role_choices_and_persists_decision(
    tmp_path: Path, dismiss: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    with closing(db.connect(path)) as conn:
        conn.execute("UPDATE model_onboarding SET origin='upgrade' WHERE id=1")
    hub = tmp_path / "hub"
    ready_keys = {"realvis"}

    def provider(key: str) -> models.ModelsStatus:
        files = models.files_for(key)
        return models.ModelsStatus(key, hub, files, () if key in ready_keys else files, 10**12)

    def detect() -> Hardware:
        return Hardware(
            "Synthetic Ampere",
            16 * 2**30,
            capability="8.6",
            native_bf16=True,
            free_bytes=14 * 2**30,
        )

    # No actual transfer: the proposal is either stale or entirely cached.
    download = models.ModelDownload(["unused"])

    def unexpected_transfer(plan: models.DownloadPlan) -> bool:
        pytest.fail("A stale or cached proposal must not start a transfer")

    monkeypatch.setattr(download, "start_approved", unexpected_transfer)
    with client_for(config, path, models=provider, hardware=detect, download=download) as client:
        client.get("/hardware")
        preview = {"action": "preview", "model_choice": "zimage_turbo"}
        first = client.post("/setup/models", data=preview).json()
        assert first["active_models"] == ["zimage_turbo"]
        assert first["missing_bytes"] > 0
        with closing(db.connect(path)) as conn:
            before = load_settings(conn, config)
            assert before.style.model == "realvis"
        for token in (None, "é" * 64, first["download_token"]):
            choose = {**preview, "action": "choose"}
            if token is not None:
                choose["download_token"] = token
            refused = client.post("/setup/models", data=choose)
            assert refused.status_code == 303
            assert parse_qs(urlsplit(refused.headers["location"]).query)["err"] == [
                Translator("en")("msg.models.stale")
            ]
            assert download.status() == models.DownloadStatus()
            with closing(db.connect(path)) as conn:
                after = load_settings(conn, config)
                assert after.values == before.values and after.overridden == before.overridden
                assert read_model_onboarding(conn).pending
        assert autosave(client, **{"style.staff_model": "realvis"})["ok"]
        select = {"action": "select", "model_choice": "zimage_turbo", "confirm": "download"}
        stale = client.post(
            "/setup/models", data={**select, "download_token": first["download_token"]}
        )
        assert "err=" in stale.headers["location"] and not download.status().running
        ready_keys.add("zimage_turbo")
        latest = client.post("/setup/models", data=preview).json()
        assert latest["ready"] and latest["active_models"] == ["zimage_turbo", "realvis"]
        if dismiss:
            assert client.post("/setup/models", data={"action": "dismiss"}).status_code == 303
        else:
            selected = client.post(
                "/setup/models", data={**select, "download_token": latest["download_token"]}
            )
            assert selected.status_code == 303 and "err=" not in selected.headers["location"]
            with closing(db.connect(path)) as conn:
                assert load_settings(conn, config).style.role_models() == (
                    "zimage_turbo",
                    "realvis",
                    "zimage_turbo",
                )
        stale = client.post(
            "/setup/models", data={**select, "download_token": latest["download_token"]}
        )
        assert "err=" in stale.headers["location"]
    with client_for(config, path, models=provider, hardware=detect, download=download) as restarted:
        restarted.get("/hardware")
        assert "err=" in restarted.post("/setup/models", data=preview).headers["location"]
        with closing(db.connect(path)) as conn:
            assert read_model_onboarding(conn).decision == ("dismissed" if dismiss else "accepted")
            assert load_settings(conn, config).style.model == (
                "realvis" if dismiss else "zimage_turbo"
            )
        if not dismiss:
            assert restarted.post("/settings", data={"action": "undo"}).status_code == 303
            with closing(db.connect(path)) as conn:
                assert load_settings(conn, config).style.model == "realvis"
                assert not read_model_onboarding(conn).pending


@pytest.mark.parametrize("action", ["choose", "select"])
def test_fresh_choice_after_failed_probe_survives_retry_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    calls = 0

    def detect() -> Hardware:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic probe failure")
        return Hardware(
            "Synthetic Ampere",
            16 * 2**30,
            capability="8.6",
            native_bf16=True,
            free_bytes=14 * 2**30,
        )

    def provider(key: str) -> models.ModelsStatus:
        files = models.files_for(key)
        return models.ModelsStatus(key, tmp_path / "hub", files, files, 10**12)

    download = models.ModelDownload(["unused"])
    plans: list[models.DownloadPlan] = []

    def start(plan: models.DownloadPlan) -> bool:
        plans.append(plan)
        return True

    monkeypatch.setattr(download, "start_approved", start)
    with client_for(config, path, models=provider, hardware=detect, download=download) as client:
        assert "synthetic probe failure" in client.get("/hardware").text
        with closing(db.connect(path)) as conn:
            assert read_model_onboarding(conn).pending
        model = "realvis" if action == "select" else "animagine"
        form = {"action": action, "model_choice": model}
        if action == "select":
            preview = client.post("/setup/models", data={**form, "action": "preview"}).json()
            assert preview["active_models"] == [model] and not preview["ready"]
            form.update(confirm="download", download_token=preview["download_token"])
        else:
            invalid = client.post("/setup/models", data={**form, "model_choice": "same"})
            assert "err=" in invalid.headers["location"]
        response = client.post("/setup/models", data=form)
        assert response.status_code == 303 and "err=" not in response.headers["location"]
        assert len(plans) == (1 if action == "select" else 0)
        with closing(db.connect(path)) as conn:
            current = load_settings(conn, config)
            assert current.style.model == model and "style.model" in current.overridden
            assert read_model_onboarding(conn).decision == "accepted"
        assert "Synthetic Ampere" in client.get("/hardware?again=1").text
        assert client.get("/status").context["model_choice"] == model
    with client_for(config, path, models=provider, hardware=detect) as restarted:
        restarted.get("/hardware")
        assert restarted.get("/status").context["model_choice"] == model
        with closing(db.connect(path)) as conn:
            assert load_settings(conn, config).style.model == model
            assert read_model_onboarding(conn).decision == "accepted"


@pytest.mark.parametrize("ending", ["complete", "cancel", "role-edit", "failure"])
def test_upgrade_transfer_keeps_current_style_until_matching_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    from threading import Event, Thread

    from kitshot.web.routes import setup

    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    with closing(db.connect(path)) as conn:
        conn.execute("UPDATE model_onboarding SET origin='upgrade' WHERE id=1")
    hub = tmp_path / "hub"
    ready = set(models.files_for("realvis"))

    def provider(key: str) -> models.ModelsStatus:
        files = models.files_for(key)
        return models.ModelsStatus(
            key, hub, files, tuple(file for file in files if file not in ready), 10**12
        )

    def detect() -> Hardware:
        return Hardware(
            "Synthetic Ampere",
            16 * 2**30,
            capability="8.6",
            native_bf16=True,
            free_bytes=14 * 2**30,
        )

    finished = Event()
    monitors: list[Thread] = []

    def monitor(*args, **kwargs) -> Thread:
        thread = Thread(*args, **kwargs)
        monitors.append(thread)
        return thread

    monkeypatch.setattr(setup, "Thread", monitor)

    class ControlledDownload(models.ModelDownload):
        def __init__(self) -> None:
            super().__init__(["unused"])
            self.plans: list[models.DownloadPlan] = []

        def start_approved(self, plan: models.DownloadPlan) -> bool:
            assert not self.status().running
            self.plans.append(plan)
            self._status = models.DownloadStatus(
                running=True, model="zimage_turbo", model_keys=plan.snapshot.active_models
            )
            return True

        def join(self, timeout: float | None = None) -> None:
            assert finished.wait(timeout or 15)

        def stop(self) -> None:
            self._status = models.DownloadStatus(error="cancelled")
            finished.set()

        def complete(self, success: bool) -> None:
            if success:
                ready.update(self.plans[0].snapshot.files)
            self._status = models.DownloadStatus(
                finished=success, model="zimage_turbo", model_keys=("zimage_turbo",)
            )
            finished.set()

    download = ControlledDownload()
    with client_for(config, path, hardware=detect, models=provider, download=download) as client:
        client.get("/hardware")
        preview = {"action": "preview", "model_choice": "zimage_turbo"}
        shown = client.post("/setup/models", data=preview).json()
        approval = {
            "action": "select",
            "model_choice": "zimage_turbo",
            "confirm": "download",
            "download_token": shown["download_token"],
        }
        try:
            accepted = client.post("/setup/models", data=approval)
            assert accepted.status_code == 303 and "err=" not in accepted.headers["location"]
            duplicate = client.post("/setup/models", data=approval)
            assert "err=" in duplicate.headers["location"] and len(download.plans) == 1
            with closing(db.connect(path)) as conn:
                assert load_settings(conn, config).style.model == "realvis"
                assert read_model_onboarding(conn).pending

            if ending == "cancel":
                response = client.post(
                    "/setup/models",
                    data={"action": "cancel", "download_token": shown["download_token"]},
                )
                assert "err=" not in response.headers["location"]
                # Even if files became ready concurrently, cancellation invalidates the switch.
                download.complete(True)
            elif ending == "role-edit":
                assert autosave(client, **{"style.staff_model": "animagine"})["ok"]
                download.complete(True)
            else:
                download.complete(ending == "complete")
        finally:
            finished.set()
            for thread in monitors:
                thread.join(5)
                assert not thread.is_alive()
        with closing(db.connect(path)) as conn:
            current = load_settings(conn, config)
            assert current.style.model == ("zimage_turbo" if ending == "complete" else "realvis")
            assert read_model_onboarding(conn).pending is (ending != "complete")


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_compact_upgrade_preview_terms_and_mixed_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lang: str
) -> None:
    from kitshot.setup import model_catalog

    for model, components in model_catalog.COMPACT_COMPONENTS.items():
        repo = f"synthetic/{model}"
        monkeypatch.setitem(
            model_catalog.COMPACT_PINS,
            model,
            tuple(
                models.ModelFile(repo, f"{component}/{name}", 17, "a" * 40, "b" * 64)
                for component in components
                for name in ("config.json", "manifest.json", "weights.safetensors")
            ),
        )
        monkeypatch.setitem(models.REPOS, repo, "Synthetic model")
    config = write_config(tmp_path, style=True)
    path = load_settings(defaults_path=config).paths.db_path
    with closing(db.connect(path)) as conn:
        conn.execute("UPDATE model_onboarding SET origin='upgrade' WHERE id=1")
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    for f in models.files_for("realvis"):
        put(hub, f)
    download = models.ModelDownload(["unused"])

    def no_transfer(plan: models.DownloadPlan) -> bool:
        pytest.fail("Unaccepted terms or changed files cannot start a download")

    monkeypatch.setattr(download, "start_approved", no_transfer)
    with client_for(
        config,
        path,
        models=ModelStatusProvider(lambda: None),
        download=download,
        hardware=lambda: Hardware(
            "Synthetic Ampere",
            16 * 2**30,
            capability="8.6",
            native_bf16=True,
            free_bytes=14 * 2**30,
        ),
    ) as client:
        client.headers["Accept-Language"] = lang
        assert autosave(client, **{"style.staff_model": "animagine"})["ok"]
        client.get("/hardware")
        model = {"model_choice": "zimage_turbo"}
        shown = client.post("/setup/models", data={**model, "action": "preview"}).json()
        assert shown["requires_terms"] and len(shown["terms"]) == 2
        assert {c["model"] for c in shown["artifact_choices"] if c["compact"]} == {
            "animagine",
            "zimage_turbo",
        }
        with closing(db.connect(path)) as conn:
            style = load_settings(conn, config).style
        snapshot = models.status_for_style(
            replace(style, model="zimage_turbo"), models.HubCache(hub)
        )
        assert shown["missing_bytes"] == snapshot.missing_bytes
        assert shown["total_bytes"] == snapshot.total_bytes
        page = client.post("/setup/models", data={**model, "action": "review"})
        assert page.status_code == 200
        assert "CreativeML Open RAIL++-M" in page.text
        assert Translator(lang)("model_choice.accept_terms") in page.text
        assert models.gigabytes(snapshot.missing_bytes) in page.text
        approval = {
            **model,
            "action": "select",
            "confirm": "download",
            "download_token": shown["download_token"],
        }
        refused = client.post("/setup/models", data=approval)
        assert "err=" in refused.headers["location"]
        for f in models.files_for("zimage_turbo"):
            put(hub, f)
        stale = client.post("/setup/models", data={**approval, "model_terms": "accept"})
        assert "err=" in stale.headers["location"]
        current = client.post("/setup/models", data={**model, "action": "preview"}).json()
        assert not next(c for c in current["artifact_choices"] if c["model"] == "zimage_turbo")[
            "compact"
        ]
        assert current["download_token"] != shown["download_token"]

        accepted_plans: list[models.DownloadPlan] = []

        def capture(plan: models.DownloadPlan) -> bool:
            accepted_plans.append(plan)
            return False  # simulate a busy controller without launching a child

        monkeypatch.setattr(download, "start_approved", capture)
        client.post(
            "/setup/models",
            data={**approval, "download_token": current["download_token"], "model_terms": "accept"},
        )
        [approved] = accepted_plans
        assert (
            approved.snapshot.files
            == models.status_for_style(
                replace(style, model="zimage_turbo"), models.HubCache(hub)
            ).files
        )
        assert approved.snapshot.missing_bytes == current["missing_bytes"]


def _synthetic_compact_pins(monkeypatch: pytest.MonkeyPatch) -> dict[models.ModelFile, bytes]:
    """Small on-disk artifacts with real digest and component-manifest validation."""
    import hashlib

    from kitshot.setup import model_catalog

    payloads: dict[models.ModelFile, bytes] = {}

    def pin(repo: str, filename: str, data: bytes) -> models.ModelFile:
        f = models.ModelFile(repo, filename, len(data), "a" * 40, hashlib.sha256(data).hexdigest())
        payloads[f] = data
        return f

    for model, components in model_catalog.COMPACT_COMPONENTS.items():
        repo = f"synthetic/{model}"

        for component in components:
            codec, dtype, source_dtype, count = {
                "transformer": ("nf4", "torch.bfloat16", "torch.float32", 238),
                "text_encoder": ("int8", "torch.bfloat16", "torch.bfloat16", 252),
                "unet": ("int8", "torch.float16", "torch.float16", 700),
            }[component]
            weight = pin(repo, f"{component}/weights.safetensors", b"synthetic weights")
            pin(repo, f"{component}/config.json", b"{}")
            parameters = (
                {"group_size": 64, "packing": "low-nibble-first", "codebook": list(range(16))}
                if codec == "nf4"
                else {"axis": 0, "maximum": 127, "minimum_scale": 1e-8}
            )
            pin(
                repo,
                f"{component}/manifest.json",
                json.dumps(
                    {
                        "format_version": 1,
                        "source_repo": models.files_for(model)[0].repo,
                        "source_revision": model_catalog.COMPACT_SOURCE_REVISIONS[model],
                        "component": component,
                        "codec": codec,
                        "dtype": dtype,
                        "source_dtype": source_dtype,
                        "layer_count": count,
                        "layers": {str(i): {} for i in range(count)},
                        "tensors": {"fixture": {}},
                        "parameters": parameters,
                        "file": {
                            "name": "weights.safetensors",
                            "bytes": weight.size,
                            "sha256": weight.sha256,
                        },
                    }
                ).encode(),
            )
        monkeypatch.setitem(
            model_catalog.COMPACT_PINS, model, tuple(f for f in payloads if f.repo == repo)
        )
        monkeypatch.setitem(models.REPOS, repo, "Synthetic compact model")
    return payloads


def _assert_compact_disclosures(html: str, lang: str, compact_keys: set[str]) -> None:
    t = Translator(lang)
    for model in compact_keys:
        url = f"https://huggingface.co/synthetic/{model}/blob/{'a' * 40}"
        assert t(f"model_choice.terms_{model}") in unescape(html)
        assert f'href="{url}/LICENSE"' in html
        if model == "animagine":
            assert f'href="{url}/TERMS.md"' in html
            for notice in (
                "CreativeML Open RAIL++-M",
                "Attachment A" if lang == "en" else "부록 A",
                "junpyungk",
                "700",
            ):
                assert notice in html
        else:
            assert "Apache-2.0" in html


@pytest.mark.parametrize("state", ["fresh", "legacy", "compact_ready", "mixed"])
@pytest.mark.parametrize("lang", ["en", "ko"])
def test_model_cache_agreement_across_setup_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, lang: str
) -> None:
    import argparse
    import io
    from dataclasses import asdict

    from kitshot.cli import cmd_models
    from kitshot.persistence.settings import set_overrides
    from kitshot.setup import model_catalog
    from kitshot.setup.folder_setup import write_local_path

    config = write_config(tmp_path, style=True)
    folder = tmp_path / "models"
    write_local_path(config.with_name("local.toml"), "model_cache_dir", str(folder))
    cache = models.HubCache(folder / "hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "unused-hub"))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    payloads = _synthetic_compact_pins(monkeypatch)
    path = load_settings(defaults_path=config).paths.db_path
    with closing(db.connect(path)) as conn:
        set_overrides(
            conn, {"style.model": "animagine", "style.staff_model": "zimage_turbo"}, config
        )
        conn.execute("UPDATE model_onboarding SET origin='new', decision='pending' WHERE id=1")
        style = load_settings(conn, config).style

    legacy_keys = (
        {"animagine", "zimage_turbo"}
        if state == "legacy"
        else ({"animagine"} if state == "mixed" else set())
    )
    compact_keys = set(style.active_models()) - legacy_keys
    by_key = {
        key: models.files_for(key) if key in legacy_keys else model_catalog.compact_files(key)
        for key in style.active_models()
    }
    required = tuple(dict.fromkeys(f for files in by_key.values() for f in files))
    present = set()
    if state in ("legacy", "compact_ready"):
        present.update(required)
    elif state == "mixed":
        present.update(by_key["animagine"])
        # Include only some of the pinned secondary model files.
        present.add(by_key["zimage_turbo"][0])
    for f in present:
        if f in payloads:
            target = cache.pinned_path(f)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payloads[f])
            assert cache.has(f)
        else:
            put(cache.root, f)
    missing = tuple(f for f in required if f not in present)
    total_bytes = sum(f.size for f in required)
    missing_bytes = sum(f.size for f in missing)
    assert sum(sum(f.size for f in files) for files in by_key.values()) > total_bytes

    def check(snapshot):
        assert snapshot.cache == cache.root
        assert snapshot.files == required
        assert snapshot.missing == missing
        assert snapshot.ready == (not missing)
        assert snapshot.total_bytes == total_bytes
        assert snapshot.missing_bytes == missing_bytes

    download = models.ModelDownload(["unused"])
    transfers = []

    def capture(plan: models.DownloadPlan) -> bool:
        check(plan.snapshot)
        transfers.append(plan)
        return False

    monkeypatch.setattr(download, "start_approved", capture)
    with client_for(
        config, path, models=ModelStatusProvider(lambda: folder), download=download
    ) as client:
        client.headers["Accept-Language"] = lang
        dashboard = client.get("/")
        assert dashboard.status_code == 200
        context = dashboard.context
        check(context["setup"].models)
        assert context["model_onboarding"].origin == "new"
        assert context["model_onboarding"].pending
        step = next(s for s in context["guide"].steps if s.key == "models")
        assert step.state == ("ask" if missing else "done")
        _assert_compact_disclosures(dashboard.text, lang, compact_keys)
        assert context["requires_model_terms"] == bool(missing and compact_keys)
        for level in ("basic", "advanced"):
            page = client.get(f"/settings/{level}")
            assert page.status_code == 200
            check(page.context["role_model_status"])
            assert page.context["role_model_total"] == total_bytes
            assert page.context["missing_role_model_size"] == models.gigabytes(missing_bytes)
            _assert_compact_disclosures(page.text, lang, compact_keys)

        form = {"model_choice": "animagine"}
        preview = client.post("/setup/models", data={**form, "action": "preview"}).json()
        assert preview["ready"] == (not missing)
        assert preview["missing_files"] == [asdict(f) for f in missing]
        assert preview["total_bytes"] == total_bytes
        assert preview["missing_bytes"] == missing_bytes
        assert preview["download_size"] == models.gigabytes(missing_bytes)
        for choice in preview["artifact_choices"]:
            key = choice["model"]
            assert choice["compact"] == (key in compact_keys)
            assert choice["total_bytes"] == sum(f.size for f in by_key[key])
        review = client.post("/setup/models", data={**form, "action": "review"})
        assert review.status_code == 200
        check(review.context["snapshot"])
        _assert_compact_disclosures(review.text, lang, compact_keys)

        if missing and compact_keys:
            approval = {"confirm": "download", "download_token": context["download_token"]}
            assert 'name="model_terms" value="accept" required' in dashboard.text
            assert 'name="model_terms" value="accept" required' in review.text
            review_refused = client.post(
                "/setup/models",
                data={
                    **form,
                    "action": "select",
                    "confirm": "download",
                    "download_token": preview["download_token"],
                },
            )
            assert parse_qs(urlsplit(review_refused.headers["location"]).query)["err"] == [
                Translator(lang)("model_choice.terms_required")
            ]
            assert not transfers
            refused = client.post("/setup/models", data=approval)
            assert parse_qs(urlsplit(refused.headers["location"]).query)["err"] == [
                Translator(lang)("model_choice.terms_required")
            ]
            assert not transfers
            client.post("/setup/models", data={**approval, "model_terms": "accept"})
            assert len(transfers) == 1

    def cli_transfer(controller, plan, out):
        check(plan.snapshot)
        transfers.append(plan)
        return models.DownloadStatus(finished=True)

    monkeypatch.setattr(models, "wait_and_print", cli_transfer)
    cli_out = io.StringIO()
    args = argparse.Namespace(
        model=None,
        config=config,
        child=False,
        download=True,
        yes=True,
        accept_model_terms=True,
        language=lang,
    )
    web_transfer_count = len(transfers)
    assert cmd_models(args, cli_out) == 0
    output = cli_out.getvalue()
    if missing:
        assert len(transfers) == web_transfer_count + 1
        assert models.gigabytes(missing_bytes) in output
        assert transfers[-1].snapshot.missing == missing
    else:
        assert "nothing to download" in output
        assert not transfers
    for repo in dict.fromkeys(f.repo for f in required):
        line = next(line for line in output.splitlines() if line.startswith(repo))
        assert models.gigabytes(sum(f.size for f in required if f.repo == repo)) in line
        count = sum(f.repo == repo for f in missing)
        assert ("ready" if not count else f"{count} file(s) missing") in line
