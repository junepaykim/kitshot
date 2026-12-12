"""GPU worker startup and cache inspection in a process with no inherited offline flags."""

import io
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import player, snapshot
from fakes import FakeRenderer, FakeTagger
from support.hub import put, run_with_fresh_hub

from kitshot.core.kit_values import KitError
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime import worker_child, worker_process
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


def test_worker_prepares_environment_before_loading_kits(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare = Mock()
    monkeypatch.setattr(worker_child, "prepare_environment", prepare)

    def check_environment(**kwargs: object) -> None:
        prepare.assert_called_once_with()
        raise KitError("stop after checking startup")

    monkeypatch.setattr(worker_child, "load_kits", check_environment)
    result = worker_child.serve_child(
        load_settings(defaults_path=config_file),
        defaults_path=config_file,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        commands=(),
        out=io.StringIO(),
    )
    assert result.message == "kits: stop after checking startup"


def test_worker_starts_service_with_preloaded_kit_inputs(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(defaults_path=config_file)
    paths = settings.paths
    inputs = worker_child.kit_inputs(paths.data_dir, paths.fm_install_dir)
    load = Mock()
    service = Mock()
    service.return_value.exit = None
    monkeypatch.setattr(worker_child, "prepare_environment", Mock())
    monkeypatch.setattr(worker_child, "load_kits", load)
    monkeypatch.setattr(worker_child, "WorkerService", service)
    worker_child.serve_child(
        settings,
        defaults_path=config_file,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        commands=(),
        out=io.StringIO(),
    )
    load.assert_called_once_with(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)
    assert service.call_args.kwargs["kits"] is load.return_value
    assert service.call_args.kwargs["kit_inputs"] == inputs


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
        assert calls == ["ready:animagine", "ready:realvis", "renderer", "tagger"], calls
        """,
        str(config_file),
    )
