"""GPU worker startup and cache inspection in a process with no inherited offline flags."""

import io
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import player, snapshot
from fakes import FakeRenderer, FakeTagger
from support.hub import put, run_with_fresh_hub

from kitshot.core.settings_values import MODEL_CHOICES
from kitshot.datasource import kits as kit_sources
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime import worker_child, worker_process, worker_service
from kitshot.runtime.composition import CannotStart, build_runtime
from kitshot.runtime.dependencies import Gpu
from kitshot.setup import models

OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")


def test_supervisor_starts_worker_with_offline_flags() -> None:
    for name in OFFLINE_FLAGS:
        assert worker_process.CHILD_ENV[name] == "1"


def test_direct_inference_overrides_inherited_online_flags(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    run_with_fresh_hub(
        tmp_path,
        """
        import os
        from kitshot.render.gpu import prepare_environment

        os.environ.update(
            HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0", HF_HUB_DISABLE_TELEMETRY="0",
            PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128",
        )
        prepare_environment()
        from huggingface_hub import constants

        assert constants.HF_HUB_OFFLINE is True
        assert constants.HF_HUB_DISABLE_TELEMETRY is True
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
        """,
    )


@pytest.mark.parametrize("state", ["empty", "paused", "fm", "held", "stale"])
def test_fresh_child_can_poll_and_stop_before_loading_kits(config_file, monkeypatch, state):
    settings = load_settings(defaults_path=config_file)
    loader = Mock(side_effect=AssertionError("cold worker loaded kits"))
    monkeypatch.setattr(worker_service, "load_kits", loader)
    real_step = worker_service.WorkerService.step
    visited = []
    tick = threading.Event()

    def observed(svc):
        result = real_step(svc)
        visited.append(svc.status().reason)
        tick.set()
        return result

    monkeypatch.setattr(worker_service.WorkerService, "step", observed)

    def commands():
        if tick.wait(5):
            yield '{"cmd":"stop"}'

    with closing(db.connect(settings.paths.db_path)) as conn:
        if state == "held":
            settings = set_overrides(conn, {"schedule.auto_groups": []}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        with db.transaction(conn):
            if state == "empty":
                conn.execute("DELETE FROM jobs")
            if state == "stale":
                conn.execute("UPDATE jobs SET status='running'")

    expected = {
        "empty": "queue_empty",
        "paused": "paused",
        "fm": "fm_running",
        "held": "held",
        "stale": "fm_running",
    }[state]
    for _ in range(2):  # Each child sees only committed changes from the previous session.
        with closing(db.connect(settings.paths.db_path)) as child_conn:

            def make(*args, **kw):
                return worker_service.WorkerService(
                    *args, **kw, conn=child_conn, start_paused=state == "paused"
                )

            monkeypatch.setattr(worker_child, "WorkerService", make)
            visited.clear()
            tick.clear()
            result = worker_child.serve_child(
                settings,
                defaults_path=config_file,
                renderer_factory=FakeRenderer,
                tagger_factory=FakeTagger,
                fm_check=lambda: state in ("fm", "stale"),
                commands=commands(),
                out=io.StringIO(),
            )
            assert tick.is_set() and expected in visited
            assert result.reason == ("paused" if state == "paused" else "stopped")
            loader.assert_not_called()
            if state == "stale":
                assert (
                    child_conn.execute("SELECT status FROM jobs WHERE unique_id=1001").fetchone()[0]
                    == "queued"
                )


def test_app_validates_user_kit_table_without_resolving_a_catalog(
    config_file, tmp_path, monkeypatch
):
    settings = load_settings(defaults_path=config_file)
    gpu = Gpu(renderer=FakeRenderer, tagger=FakeTagger)

    def unexpected(*args, **kwargs):
        pytest.fail("app startup loaded a portrait kit catalog")

    monkeypatch.setattr(kit_sources, "_read_bundle", unexpected)
    monkeypatch.setattr(kit_sources, "_read_report", unexpected)
    build_runtime(settings, gpu, config=config_file, worker=False, watch=False)
    invalid = tmp_path / "kits.toml"
    monkeypatch.setattr(kit_sources, "KITS_PATH", invalid)
    for text in ("[clubs]", "invalid ["):
        invalid.write_text(text)
        with pytest.raises(CannotStart, match="kits:"):
            build_runtime(settings, gpu, config=config_file, worker=False, watch=False)


def test_worker_checks_cache_before_model_factories_import_hub(
    config_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("huggingface_hub")
    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(settings.paths.db_path)) as conn:
        settings = set_overrides(
            conn, {"style.staff_model": "realvis", "style.journalist_model": "realvis"}, config_file
        )
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")

    cache = tmp_path / "hub"
    files = {item for key in settings.style.active_models() for item in models.files_for(key)}
    for item in files:
        put(cache, item)

    run_with_fresh_hub(
        cache,
        """
        import os
        import sys
        from pathlib import Path
        from queue import Queue

        from fakes import FakeRenderer, FakeTagger
        from kitshot.persistence.settings import load_settings, set_overrides
        from kitshot.runtime import worker_child, worker_service
        from kitshot.setup import models

        calls = []

        def ready(model):
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
                assert os.environ[name] == "1"
            assert "huggingface_hub" not in sys.modules
            assert models.ready_now(model)
            assert "huggingface_hub" not in sys.modules
            calls.append(f"ready:{model}")
            return True

        original_load = worker_service.load_kits
        def checked_load(**kwargs):
            assert all(os.environ[name] == "1" for name in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_TELEMETRY"))
            assert "huggingface_hub" not in sys.modules
            calls.append("kits")
            return original_load(**kwargs)
        worker_service.load_kits = checked_load

        def check_hub():
            from huggingface_hub import constants
            assert constants.HF_HUB_OFFLINE is True
            assert constants.HF_HUB_DISABLE_TELEMETRY is True

        def renderer(model):
            check_hub()
            calls.append("renderer")
            return FakeRenderer(model)

        def tagger():
            check_hub()
            calls.append("tagger")
            return FakeTagger()

        config = Path(sys.argv[1])
        # End the worker as soon as the job finishes and its models can be unloaded.
        worker_service.IDLE_UNLOAD_SECONDS = 0
        ended = worker_child.serve_child(
            load_settings(defaults_path=config), defaults_path=config,
            renderer_factory=renderer, tagger_factory=tagger, models_ready=ready,
            fm_check=lambda: False, commands=iter(Queue().get, None), out=sys.stdout,
        )
        assert ended.reason == "freed", ended
        assert calls == ["ready:animagine", "ready:realvis", "kits", "renderer", "tagger"], calls
        """,
        str(config_file),
    )


@pytest.mark.parametrize(
    ("tier", "free", "mode"),
    [
        (12, 8 * 2**30 + 1, "normal"),
        (12, 8 * 2**30, "normal"),
        (12, 8 * 2**30 - 1, "reduced"),
        (12, 11 * 2**29 + 1, "reduced"),
        (12, 11 * 2**29, "reduced"),
        (12, 11 * 2**29 - 1, "waiting"),
        (10, 8 * 2**30, "reduced"),
        (8, 11 * 2**29, "reduced"),
        (12, None, "waiting"),
    ],
)
def test_zimage_worker_samples_before_claim_and_rechecks_wait(config_file, tier, free, mode):
    from dataclasses import replace

    from fakes import FakeZImageRenderer

    from kitshot.runtime.worker_wire import status_from_json, status_to_json
    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        card = Hardware(
            "Synthetic GPU",
            tier * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=free,
        )
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        factory = Mock(return_value=renderer)
        sample = Mock(return_value=card)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=sample,
            fm_check=lambda: False,
        )
        delay = service.step()
        observation = service.status().zimage
        assert observation is not None
        assert observation["mode"] == mode and observation["device"] == 2
        assert observation["tier"] == tier
        assert status_from_json(status_to_json(service.status())).zimage == observation
        if mode == "waiting":
            assert delay > 0
            factory.assert_not_called()
            assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "queued"
            service.pause()
            service.step()
            sample.assert_called_once_with()
            sample.return_value = replace(card, free_bytes=8 * 2**30)
            assert service.resume()
            assert service.step() == 0
            renderer.set_execution_mode.assert_called_once_with("normal")
        else:
            assert delay == 0
            renderer.set_execution_mode.assert_called_once_with(mode)
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "done"


def test_zimage_warm_recheck_uses_selected_device_and_reclaims_resident_budget(
    config_file, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from fakes import FakeZImageRenderer

    from kitshot.setup import hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(
            conn,
            snapshot([player(1001), player(1002), player(1003)]),
            settings,
            save_file="career.fm",
        )
        card = hardware.Hardware(
            "Synthetic GPU", 12 * 2**30, capability="8.9", device=3, native_bf16=True
        )
        detect = Mock(return_value=card)
        monkeypatch.setattr(hardware, "detect", detect)
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 3,
            mem_get_info=Mock(return_value=(8 * 2**30, 12 * 2**30)),
            memory_reserved=Mock(return_value=0),
        )
        monkeypatch.setitem(
            sys.modules, "torch", SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip=None))
        )
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        factory = Mock(return_value=renderer)
        fm = Mock(return_value=True)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=detect,
            fm_check=fm,
        )
        assert service.step() > 0
        detect.assert_not_called()
        assert service.generate_now()
        assert service.step() == 0
        assert service.status().zimage["mode"] == "normal"
        # Four GiB of the card are now occupied by this worker's allocator.
        cuda.memory_reserved.return_value = 4 * 2**30
        cuda.mem_get_info.return_value = (2 * 2**30, 12 * 2**30)
        assert service.step() == 0
        assert service.status().zimage["mode"] == "reduced"
        cuda.mem_get_info.return_value = (4 * 2**30, 12 * 2**30)
        assert service.step() == 0
        assert service.status().zimage["mode"] == "normal"
        assert [call.args[0] for call in renderer.set_execution_mode.call_args_list] == [
            "normal",
            "reduced",
            "normal",
        ]
        factory.assert_called_once_with("zimage_turbo")
        assert detect.call_count == 3
        assert all(call.kwargs == {"device": 3} for call in detect.call_args_list)
        assert all(call.args == (3,) for call in cuda.mem_get_info.call_args_list)
        assert load_settings(conn, config_file).style.model == "zimage_turbo"
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0] == 3


@pytest.mark.parametrize("after_unload", [5 * 2**30, 8 * 2**30])
def test_zimage_resident_wait_unloads_once_and_resamples(config_file, after_unload):
    from dataclasses import replace

    from fakes import FakeZImageRenderer

    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
        card = Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        renderer = FakeZImageRenderer()
        factory = Mock(return_value=renderer)
        sample = Mock(return_value=card)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=sample,
            fm_check=lambda: False,
        )
        assert service.step() == 0
        assert service.status().models_loaded
        assert renderer.closed == 0

        def pressure():
            assert (
                conn.execute("SELECT count(*) FROM jobs WHERE status='running'").fetchone()[0] == 0
            )
            return replace(card, free_bytes=after_unload if renderer.closed else 5 * 2**30)

        sample.side_effect = pressure
        delay = service.step()
        assert renderer.closed == 1
        assert sample.call_count == 3
        if after_unload < 11 * 2**29:
            assert delay > 0
            assert service.status().zimage["mode"] == "waiting"
            assert not service.status().models_loaded
            assert (
                conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 1
            )
            assert service.step() > 0
            assert renderer.closed == 1 and sample.call_count == 4
            factory.assert_called_once()
        else:
            assert delay == 0
            assert service.status().zimage["mode"] == "normal"
            assert factory.call_count == 2
            assert conn.execute("SELECT count(*) FROM jobs WHERE status='done'").fetchone()[0] == 2


@pytest.mark.parametrize("repeat", [False, True])
def test_zimage_service_reports_single_reduced_retry(config_file, monkeypatch, repeat):
    from fakes import FakeZImageRenderer

    from kitshot.runtime.worker_wire import status_from_json, status_to_json
    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        card = Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        attempts = []
        prepare = renderer.prepare
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=lambda _: renderer,
            tagger_factory=FakeTagger,
            card_check=lambda: card,
            fm_check=lambda: False,
        )

        def encode(prompts):
            if repeat or len(attempts) < 2:
                attempts.append(service.status())
                if len(attempts) == 1 or repeat:
                    raise RuntimeError("CUDA out of memory")
            return prepare(prompts)

        monkeypatch.setattr(renderer, "prepare", encode)
        delay = service.step()
        assert len(attempts) == 2
        assert attempts[0].current is not None
        assert attempts[0].current == attempts[1].current
        assert attempts[0].zimage["mode"] == "normal"
        retry = status_from_json(status_to_json(attempts[1]))
        assert retry.zimage["mode"] == "reduced"
        assert retry.zimage["reason"] == "zimage_oom_retry"
        assert [call.args[0] for call in renderer.set_execution_mode.call_args_list] == [
            "normal",
            "reduced",
        ]
        status = service.status()
        assert status.zimage == retry.zimage
        if repeat:
            assert delay > 0 and status.paused and not status.gpu_fault
            assert status.reason == "job_error"
            assert "CUDA out of memory" in status.values["error"]
            assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "queued"
            assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 0
            service.step()
            assert len(attempts) == 2
        else:
            assert delay == 0 and not status.paused
            assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "done"
            assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 1


@pytest.mark.parametrize("free", [None, 4 * 2**30])
def test_cancelled_zimage_wait_finishes_generate_now(config_file, free):
    from kitshot.i18n import Translator
    from kitshot.setup.hardware import Hardware
    from kitshot.web.messages import side_line, worker_sentence

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        factory = Mock(side_effect=AssertionError("wait admitted a draw"))
        sample = Mock(
            return_value=Hardware(
                "Synthetic GPU",
                12 * 2**30,
                capability="8.9",
                device=2,
                native_bf16=True,
                free_bytes=free,
            )
        )
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=sample,
            fm_check=lambda: True,
        )
        assert service.generate_now()
        assert service.step() > 0
        waiting = service.status()
        code = "zimage_recheck_memory" if free is None else "zimage_insufficient_free_memory"
        assert waiting.reason == code
        assert waiting.current is None and waiting.generate_now
        for lang in ("en", "ko"):
            t = Translator(lang)
            assert t(f"worker.reason.{code}") in worker_sentence(waiting, t)
            assert side_line({"state": waiting.state, "reason": waiting.reason}, t) == t(
                f"worker.short.{code}"
            )
        conn.execute("UPDATE jobs SET status='cancelled'")
        assert service.step() > 0
        idle = service.status()
        assert idle.reason == "queue_empty" and not idle.generate_now
        assert idle.zimage is None
        assert worker_sentence(idle, Translator("en")) == Translator("en")(
            "worker.reason.queue_empty"
        )
        assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 0
        factory.assert_not_called()
        sample.assert_called_once()


@pytest.mark.parametrize("stage", ["load", "prepare", "render", "detail", "qc"])
def test_zimage_retry_wire_and_committed_identity(config_file, monkeypatch, stage):
    import json

    from fakes import FakeZImageRenderer

    from kitshot.core.settings_values import IMAGE_MODELS
    from kitshot.core.traits import picture_seed
    from kitshot.persistence.sheet_store import load_sheet
    from kitshot.runtime.worker_wire import status_from_json
    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        conn.execute("UPDATE jobs SET group_name='a'")
        card = Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        tagger = FakeTagger()
        factory = Mock(return_value=renderer)
        output = io.StringIO()
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=lambda: tagger,
            card_check=lambda: card,
            fm_check=lambda: False,
            link=worker_child.ChildLink(output),
        )
        worker = service._worker_for(conn)
        assert worker is not None
        job = worker.runnable(worker_service.JobFilter())[0]
        prepared = []
        original_prepare = worker._prepare_portrait

        def record(job, *args):
            portrait = original_prepare(job, *args)
            if service.status().current is not None:
                prepared.append((job, portrait.model_key, portrait.prompt))
            return portrait

        monkeypatch.setattr(worker, "_prepare_portrait", record)
        owner, attr = (
            (worker, "_renderer_factory")
            if stage == "load"
            else (type(tagger), "__call__")
            if stage == "qc"
            else (renderer, stage)
        )
        original = getattr(owner, attr)
        faults = []

        def fail_once(*args, **kwargs):
            if not faults:
                faults.append(service.status().current)
                raise RuntimeError("CUDA out of memory")
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, attr, fail_once)
        render = renderer.render
        draws = [[], []]

        def record_render(prompt, seed, *args, **kwargs):
            draws[len(prepared) - 1].append((prompt, seed))
            return render(prompt, seed, *args, **kwargs)

        monkeypatch.setattr(renderer, "render", record_render)
        retry_callback = Mock(wraps=worker._reduced_retry)
        monkeypatch.setattr(worker, "_reduced_retry", retry_callback)
        assert service.step() == 0
        assert len(prepared) == 2
        assert prepared[0] == prepared[1]
        claimed, model, prompt = prepared[0]
        assert claimed == faults[0] and claimed.id == job.id
        retry_callback.assert_called_once_with(claimed)
        assert model == claimed.admitted_model == "zimage_turbo"
        statuses = [
            status_from_json(event["status"])
            for line in output.getvalue().splitlines()
            if (event := json.loads(line))["type"] == "status"
        ]
        retry = [
            s
            for s in statuses
            if s.current and s.zimage and s.zimage["reason"] == "zimage_oom_retry"
        ]
        assert retry and all(s.current == claimed for s in retry)
        assert retry[0].zimage["mode"] == "reduced"
        rows = conn.execute("SELECT * FROM images").fetchall()
        assert len(rows) == 1
        row = rows[0]
        assert (row["unique_id"], row["version"], row["traits_version"]) == (
            claimed.unique_id,
            claimed.reserved_portrait_version,
            claimed.traits_version,
        )
        assert (row["model"], row["prompt"], row["negative_prompt"]) == (
            IMAGE_MODELS[model].repo,
            prompt.positive,
            prompt.negative,
        )
        sheet_version, sheet = load_sheet(
            conn, row["career_id"], claimed.unique_id, claimed.traits_version
        )
        assert sheet_version == claimed.traits_version
        check = json.loads(row["check_result"])
        chosen = check["chosen"]
        assert check["passed"] and row["seed"] == chosen["seed"] == picture_seed(
            sheet.base_seed, row["version"], chosen["attempt"], chosen["index"]
        )
        assert draws[1] and draws[0] == draws[1][: len(draws[0])]
        assert draws[1][0] == (prompt, picture_seed(sheet.base_seed, row["version"], 0, 0))
        assert all(p == prompt for p in renderer.prompts)
        assert conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0] == "done"
        assert service.status().done == 1


@pytest.mark.parametrize("repeat", [False, True])
def test_zimage_encoding_backoff_then_reduced_retry(config_file, tmp_path, monkeypatch, repeat):
    from fakes import FakeZImageRenderer
    from support.tagger import TaggerBackend

    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                "style.model": "zimage_turbo",
                "render.tagger_keep_on_gpu": True,
            },
            config_file,
        )
        run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
        backend = TaggerBackend(monkeypatch, tmp_path)
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=lambda _: renderer,
            tagger_factory=backend.load,
            card_check=lambda: Hardware(
                "Synthetic GPU",
                12 * 2**30,
                capability="8.9",
                device=2,
                native_bf16=True,
                free_bytes=8 * 2**30,
            ),
            fm_check=lambda: False,
        )
        assert service.step() == 0
        assert backend.device == "cuda"
        renderer.texts.clear()
        attempts = []
        prepare = renderer.prepare

        def encode(prompts):
            if not renderer.encoded(prompts[0]):
                attempts.append(
                    (
                        backend.device,
                        renderer.set_execution_mode.call_args.args[0],
                        list(prompts),
                        service.status().current,
                    )
                )
                if len(attempts) <= 2 or repeat:
                    raise RuntimeError("CUDA out of memory")
            return prepare(prompts)

        monkeypatch.setattr(renderer, "prepare", encode)
        result = service.step()
        assert [(device, mode) for device, mode, *_ in attempts] == [
            ("cuda", "normal"),
            ("cpu", "normal"),
            ("cpu", "reduced"),
        ]
        assert all(attempt[2:] == attempts[0][2:] for attempt in attempts)
        assert service.status().zimage["reason"] == "zimage_oom_retry"
        assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == (1 if repeat else 2)
        assert service.status().paused == repeat
        assert (result > 0) == repeat
        if repeat:
            assert service.status().reason == "job_error"
            service.step()
            assert len(attempts) == 3


@pytest.mark.parametrize("stage", ["sample", "unload", "draw"])
def test_zimage_fatal_fault_leaves_child_for_process_recovery(config_file, monkeypatch, stage):
    import sys
    from types import SimpleNamespace

    from fakes import FakeZImageRenderer

    from kitshot.setup import hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
        fault = RuntimeError("CUDA error: illegal memory access")
        card = hardware.Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        detect = Mock(return_value=card)
        monkeypatch.setattr(hardware, "detect", detect)
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 2,
            mem_get_info=Mock(return_value=(8 * 2**30, 12 * 2**30)),
            memory_reserved=lambda _: 0,
        )
        monkeypatch.setitem(
            sys.modules, "torch", SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip=None))
        )
        renderer = FakeZImageRenderer()
        factory = Mock(return_value=renderer)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=detect,
            fm_check=lambda: False,
            link=worker_child.ChildLink(io.StringIO()),
        )
        if stage == "unload":
            assert service.step() == 0
            cuda.mem_get_info.return_value = (4 * 2**30, 12 * 2**30)
            monkeypatch.setattr(renderer, "close", Mock(side_effect=fault))
        elif stage == "sample":
            cuda.mem_get_info.side_effect = fault
        else:
            monkeypatch.setattr(renderer, "render", Mock(side_effect=fault))
        retry = Mock(wraps=service._worker_for(conn)._reduced_retry)
        monkeypatch.setattr(service._worker, "_reduced_retry", retry)
        # A child fault must end the loop before another pass or retry.
        monkeypatch.setattr(
            service,
            "_wait",
            lambda _: pytest.fail("fault loop waited") if not service._stop.is_set() else None,
        )
        service._loop()
        assert service.exit.reason == "fault" and service.status().gpu_fault
        assert service.status().reason == "gpu_fault_child"
        assert (service.exit.job is not None) == (stage == "draw")
        retry.assert_not_called()
        assert not service.resume()
        assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == (
            1 if stage == "unload" else 0
        )
        assert factory.call_count == (0 if stage == "sample" else 1)


def test_zimage_wait_preserves_observation_after_pending_publish(config_file, monkeypatch):
    import json
    from dataclasses import replace

    from fakes import FakeZImageRenderer

    from kitshot.persistence import publication
    from kitshot.pipeline.pack_files import PublishError
    from kitshot.runtime.worker_wire import status_from_json
    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": "zimage_turbo"}, config_file)
        run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
        card = Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        sample = Mock(return_value=card)
        renderer = FakeZImageRenderer()
        output = io.StringIO()
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=Mock(return_value=renderer),
            tagger_factory=FakeTagger,
            card_check=sample,
            fm_check=lambda: False,
            link=worker_child.ChildLink(output),
        )
        worker = service._worker_for(conn)
        assert worker is not None
        publish = worker.publish
        failed_publish = Mock(side_effect=PublishError("synthetic pack temporarily busy"))
        monkeypatch.setattr(worker, "publish", failed_publish)
        assert service.step() == 0
        failed_publish.assert_called_once_with()
        warm = service.status().zimage
        assert warm["mode"] == "normal" and service.status().models_loaded
        assert publication.worker_due(conn)

        def publish_with_progress():
            assert publication.worker_due(conn)
            assert service.status().zimage == warm
            # A flush can emit an intermediate status before the wait is announced.
            service._set("running", "Publishing", reason="next_job")
            return publish()

        monkeypatch.setattr(worker, "publish", publish_with_progress)
        sample.return_value = replace(card, free_bytes=4 * 2**30)
        assert service.step() > 0
        assert not publication.worker_due(conn)
        assert renderer.closed == 1
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 1
        waiting = service.status()
        assert waiting.zimage == {
            "tier": 12,
            "device": 2,
            "mode": "waiting",
            "eligible": True,
            "reason": "zimage_insufficient_free_memory",
        }
        assert waiting.reason == waiting.zimage["reason"] and waiting.current is None
        statuses = [
            status_from_json(event["status"])
            for line in output.getvalue().splitlines()
            if (event := json.loads(line))["type"] == "status"
        ]
        assert statuses[-1].zimage == waiting.zimage
        assert all(
            s.reason == waiting.reason
            for s in statuses
            if s.zimage and s.zimage["mode"] == "waiting"
        )


@pytest.mark.parametrize("repeat", [False, True])
def test_zimage_poisoned_renderer_replaced_for_bounded_retry(
    config_file, tmp_path, monkeypatch, repeat
):
    from fakes import FakeZImageRenderer
    from support.tagger import TaggerBackend

    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(
            conn, {"style.model": "zimage_turbo", "render.tagger_keep_on_gpu": True}, config_file
        )
        backend = TaggerBackend(monkeypatch, tmp_path)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        renderers = [FakeZImageRenderer(), FakeZImageRenderer()]
        factory = Mock(side_effect=renderers)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=backend.load,
            card_check=lambda: Hardware(
                "Synthetic GPU",
                12 * 2**30,
                capability="8.9",
                device=2,
                native_bf16=True,
                free_bytes=8 * 2**30,
            ),
            fm_check=lambda: False,
        )
        worker = service._worker_for(conn)
        assert worker.tagger.gpu_resident
        retry = Mock(wraps=worker._reduced_retry)
        monkeypatch.setattr(worker, "_reduced_retry", retry)
        attempts = []
        for index, renderer in enumerate(renderers):
            renderer.set_execution_mode = Mock()

            def prepare(prompts, renderer=renderer, index=index, original=renderer.prepare):
                assert renderer.closed == 0
                assert backend.device == ("cuda" if index == 0 else "cpu")
                if not renderer.trips:
                    attempts.append((service.status().current, list(prompts)))
                if index == 0 or repeat:
                    renderer._placement_failed = True
                    renderer.close()
                    raise RuntimeError("CUDA out of memory")
                assert renderers[0].closed == 1
                return original(prompts)

            monkeypatch.setattr(renderer, "prepare", prepare)
        result = service.step()
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert attempts[0][0] is not None
        retry.assert_called_once_with(attempts[0][0])
        assert factory.call_count == 2
        renderers[0].set_execution_mode.assert_called_once_with("normal")
        renderers[1].set_execution_mode.assert_called_once_with("reduced")
        assert renderers[0].closed == 1
        assert service.status().zimage["reason"] == "zimage_oom_retry"
        assert service.status().paused == repeat
        assert (result > 0) == repeat
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == (
            "queued" if repeat else "done"
        )
        assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == (0 if repeat else 1)
        if repeat:
            assert renderers[1].closed == 1 and worker.resident_model is None
            service.step()
            assert len(attempts) == factory.call_count == 2
        else:
            assert worker.renderer is renderers[1] and renderers[1].closed == 0


@pytest.mark.parametrize("start", ["auto", "generate_now", "explicit_child"])
def test_zimage_auto_and_explicit_start_respect_admission(config_file, start):
    explicit = start != "auto"
    from fakes import FakeZImageRenderer

    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                "style.model": "zimage_turbo",
                "schedule.auto_groups": [] if explicit else ["a", "b", "c"],
            },
            config_file,
        )
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        renderer = FakeZImageRenderer()
        renderer.set_execution_mode = Mock()
        sample = Mock(
            return_value=Hardware(
                "Synthetic GPU",
                12 * 2**30,
                capability="8.9",
                device=2,
                native_bf16=True,
                free_bytes=6 * 2**30,
            )
        )
        fm = Mock(return_value=True)
        factory = Mock(return_value=renderer)
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=sample,
            fm_check=fm,
            generate_now=start == "explicit_child",
        )
        if start != "explicit_child":
            assert service.step() > 0
            assert service.status().reason == ("held" if explicit else "fm_running")
            sample.assert_not_called()
            factory.assert_not_called()
            if explicit:
                assert service.generate_now()
            else:
                fm.return_value = False
        assert service.step() == 0
        renderer.set_execution_mode.assert_called_once_with("reduced")
        sample.assert_called_once_with()
        assert service.status().generate_now == explicit
        assert service.status().zimage["mode"] == "reduced"
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "done"
        assert service.step() > 0
        assert not service.status().generate_now
        sample.assert_called_once_with()


@pytest.mark.parametrize("master_failure", [False, True])
def test_zimage_redraw_after_fm_role_change(config_file, monkeypatch, master_failure):
    import json
    from dataclasses import replace

    from factories import staff_member
    from fakes import FakeZImageRenderer

    from kitshot.pipeline import manual
    from kitshot.pipeline.draw_files import InlineDrawFiles
    from kitshot.setup.hardware import Hardware

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                "style.model": "realvis",
                "style.staff_model": "zimage_turbo",
            },
            config_file,
        )
        person = player(1001, age=45)
        run_sync(conn, snapshot([person]), settings, save_file="career.fm")
        previous = FakeRenderer("realvis")
        redraw = FakeZImageRenderer()
        redraw.set_execution_mode = Mock()
        back = FakeRenderer("realvis")
        factory = Mock(side_effect=[previous, redraw, back])
        card = Hardware(
            "Synthetic GPU",
            12 * 2**30,
            capability="8.9",
            device=2,
            native_bf16=True,
            free_bytes=8 * 2**30,
        )
        service = worker_service.WorkerService(
            settings.paths.db_path,
            conn=conn,
            defaults_path=config_file,
            renderer_factory=factory,
            tagger_factory=FakeTagger,
            card_check=lambda: card,
            fm_check=lambda: False,
        )
        assert service.step() == 0
        assert service.status().zimage is None
        original = conn.execute("SELECT * FROM images WHERE is_current=1").fetchone()
        staff = replace(
            staff_member(1001, name=person.name, age=person.age), birth_date=person.birth_date
        )
        run_sync(conn, snapshot(staff=[staff]), settings, save_file="career.fm")
        worker = service._worker_for(conn)
        assert manual.new_picture(conn, worker.career.id, 1001, settings).queued == [1001]
        job = worker.runnable(worker_service.JobFilter())[0]
        assert job.staff and job.staff_job == "coach" and job.kind == "redraw"
        assert job.portrait_model(settings.style) == "zimage_turbo"

        def sample():
            assert previous.closed == 1 and worker.resident_model is None
            return card

        check = Mock(side_effect=sample)
        monkeypatch.setattr(service, "_sample_card", check)
        retry = Mock(wraps=worker._reduced_retry)
        monkeypatch.setattr(worker, "_reduced_retry", retry)
        master = InlineDrawFiles.master
        handoffs = []

        def finish(files, record, image):
            handoffs.append(record)
            if master_failure:
                raise RuntimeError("CUDA out of memory")
            return master(files, record, image)

        monkeypatch.setattr(InlineDrawFiles, "master", finish)
        if not master_failure:
            prepare = redraw.prepare
            calls = []

            def encode(prompts):
                if not redraw.trips:
                    calls.append(service.status().current)
                    if len(calls) == 1:
                        raise RuntimeError("CUDA out of memory")
                return prepare(prompts)

            monkeypatch.setattr(redraw, "prepare", encode)
        result = service.step()
        assert previous.closed == 1
        check.assert_called_once_with()
        assert len(handoffs) == 1
        assert handoffs[0].job.id == job.id
        assert handoffs[0].job.admitted_model == "zimage_turbo"
        assert all(reference is None for reference in redraw.references)
        current = conn.execute("SELECT * FROM images WHERE is_current=1").fetchone()
        if master_failure:
            assert result > 0 and service.status().paused
            retry.assert_not_called()
            redraw.set_execution_mode.assert_called_once_with("normal")
            assert current["id"] == original["id"]
            assert (
                conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0]
                == "queued"
            )
        else:
            assert result == 0 and len(calls) == 2 and calls[0] == calls[1]
            retry.assert_called_once_with(calls[0])
            assert [call.args[0] for call in redraw.set_execution_mode.call_args_list] == [
                "normal",
                "reduced",
            ]
            assert service.status().zimage["reason"] == "zimage_oom_retry"
            assert (
                current["model"] == redraw.model and current["version"] == original["version"] + 1
            )
            assert current["traits_version"] == original["traits_version"]
            assert (
                json.loads(current["render"])["reference"]["why"]
                == "Z-Image-Turbo takes no reference picture"
            )
            assert (
                conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0]
                == "done"
            )

            # A later save returns this same person to the player role.
            run_sync(conn, snapshot([person]), settings, save_file="career.fm")
            assert manual.new_picture(conn, worker.career.id, 1001, settings).queued == [1001]
            assert service.step() == 0
            assert redraw.closed == 1 and worker.resident_model == "realvis"
            assert service.status().zimage is None
            check.assert_called_once_with()
            retry.assert_called_once_with(calls[0])
            returned = conn.execute("SELECT * FROM images WHERE is_current=1").fetchone()
            assert returned["model"] == back.model
            assert returned["version"] == current["version"] + 1
            assert returned["traits_version"] == current["traits_version"]
            assert json.loads(returned["render"])["reference"]["why"] == (
                f"the current picture was drawn by {redraw.model}"
            )
            assert len(handoffs) == 2 and not handoffs[-1].job.staff


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("failure", ["denied", "missing_drive"])
def test_cache_inspection_failure_does_not_claim(config_file, monkeypatch, model, failure):
    from kitshot.i18n import Translator
    from kitshot.setup.folder_setup import write_local_path
    from kitshot.web.messages import worker_sentence

    drive = config_file.parent / "detached-drive"
    if failure == "missing_drive":
        write_local_path(
            config_file.with_name("local.toml"), "model_cache_dir", str(drive / "hub-home")
        )
        monkeypatch.setattr(
            models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
        )

    with closing(db.connect(load_settings(defaults_path=config_file).paths.db_path)) as conn:
        settings = set_overrides(conn, {"style.model": model}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        renderer = Mock(side_effect=AssertionError("renderer must not load"))

        def denied(key):
            assert key == model
            raise PermissionError("synthetic denied")

        svc = worker_service.WorkerService(
            settings.paths.db_path,
            defaults_path=config_file,
            conn=conn,
            renderer_factory=renderer,
            tagger_factory=FakeTagger,
            fm_check=lambda: False,
            models_ready=denied
            if failure == "denied"
            else Gpu().models_check(settings.paths.model_cache_dir),
        )
        svc.step()
        status = svc.status()
        assert status.reason == "model_cache_error"
        assert (
            "synthetic denied" if failure == "denied" else "drive is unavailable"
        ) in status.detail
        assert "model cache" in worker_sentence(status, Translator("en"))
        assert "모델 캐시" in worker_sentence(status, Translator("ko"))
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "queued"
        renderer.assert_not_called()
