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
