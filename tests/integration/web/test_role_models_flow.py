"""FEAT-021 through Settings, setup consent, the companion, and published portraits."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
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
from support.paths import TESTS
from support.web import autosave, client_for

from kitshot.core.job_records import JobFilter
from kitshot.core.records import Snapshot
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, jobs, publication
from kitshot.persistence.settings import load_model_cache_dir, load_settings
from kitshot.pipeline.pack_files import pack_dir
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Preview, Worker
from kitshot.runtime.companion_process import companion_client
from kitshot.runtime.companion_rpc import RemoteCompanion
from kitshot.runtime.worker_service import WorkerService
from kitshot.setup import models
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


def _transfer(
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
        from kitshot.setup import model_download, models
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
        env={**os.environ, "PYTHONPATH": str(TESTS)},
        on_done=wake,
    )


def _confirmation(page: str) -> dict[str, str]:
    form = re.search(r'<form method="post" action="/setup/models">(.*?)</form>', page, re.DOTALL)
    assert form is not None
    values = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)">', form[1]))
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

        download = _transfer(trace, cache_dir, wake)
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
                        "Same as players (Standard photo)",
                    )
                    assert _selected(page, "style.journalist_model", level=level) == (
                        journalist,
                        "Same as players (Standard photo)",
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
