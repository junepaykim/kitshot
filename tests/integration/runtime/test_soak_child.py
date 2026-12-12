from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest
from support.paths import ROOT

from kitshot import cli
from kitshot.render import gpu as render_device
from kitshot.render import renderer, tagger
from kitshot.runtime.dependencies import Gpu
from kitshot.setup import hardware, models


def test_soak_child_dispatch_preserves_gpu_preflight_and_measures_each_call(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Load the actual parent command builder without starting the soak or its worker.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    parent = runpy.run_path(str(ROOT / "scripts/spikes/soak_test.py"))
    child = ROOT / "scripts/spikes/soak_child.py"
    assert parent["CHILD"] == child
    command = parent["worker_command"](
        (sys.executable, str(child), str(tmp_path), "0"), config_file
    )
    assert command == [
        sys.executable,
        str(child),
        str(tmp_path),
        "0",
        "--config",
        str(config_file),
        "worker",
    ]

    pick_device = Mock()
    animagine = Mock(model="animagine")
    realvis = Mock(model="realvis")
    make_animagine = Mock(return_value=animagine)
    make_realvis = Mock(return_value=realvis)
    make_tagger = Mock(return_value=sentinel.tagger)
    monkeypatch.setattr(render_device, "use_amd_device", pick_device)
    monkeypatch.setattr(renderer, "AnimagineRenderer", make_animagine)
    monkeypatch.setattr(renderer, "SdxlRenderer", make_realvis)
    monkeypatch.setattr(tagger, "Eva02Tagger", make_tagger)

    detect = Mock(return_value=sentinel.card)
    ready_now = Mock(side_effect=[False, True])
    monkeypatch.setattr(hardware, "detect", detect)
    monkeypatch.setattr(models, "ready_now", ready_now)
    reset_peaks = Mock()
    cuda = SimpleNamespace(
        reset_peak_memory_stats=reset_peaks,
        memory_allocated=lambda: 2**29,
        max_memory_reserved=lambda: 2**30,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    cache_dir = tmp_path / "custom model cache"

    def fake_cli(args: list[str], *, gpu: Gpu) -> int:
        assert args == ["--config", str(config_file), "worker"]
        assert gpu.card_check()() is sentinel.card
        ready = gpu.models_check(cache_dir)
        assert ready is not None
        assert not ready("animagine")
        assert ready("realvis")
        assert gpu.tagger() is sentinel.tagger

        for underlying, reference in ((animagine, sentinel.reference), (realvis, None)):
            measured = gpu.renderer(underlying.model)
            assert measured.model == underlying.model
            prompt = SimpleNamespace(positive=f"sample {underlying.model}")
            first = measured.render(prompt, 41, reference, size=(896, 1152))
            underlying.render.assert_called_once_with(prompt, 41, reference, size=(896, 1152))
            assert first is underlying.render.return_value

            detailed = measured.detail(first, prompt, 42, reference, size=(1024, 1024))
            underlying.detail.assert_called_once_with(
                first, prompt, 42, reference, size=(1024, 1024)
            )
            assert detailed is underlying.detail.return_value
        return 17

    monkeypatch.setattr(cli, "main", fake_cli)
    monkeypatch.setattr(sys, "argv", command[1:])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(child), run_name="__main__")
    assert exited.value.code == 17

    detect.assert_called_once_with()
    assert ready_now.call_args_list == [
        call("animagine", model_cache_dir=cache_dir),
        call("realvis", model_cache_dir=cache_dir),
    ]
    make_animagine.assert_called_once_with()
    make_realvis.assert_called_once_with(renderer.REALVIS)
    make_tagger.assert_called_once_with()
    assert pick_device.call_count == 3

    records = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert reset_peaks.call_count == len(records) == 4
    assert [(record["kind"], record["call"], record["reference"]) for record in records] == [
        ("render", 1, True),
        ("detail", 2, True),
        ("render", 1, False),
        ("detail", 2, False),
    ]
    for record in records:
        assert record["ok"]
        assert record["job"] == 1
        assert record["seconds"] >= 0
        assert record["allocated_gib"] == 0.5
        assert record["peak_reserved_gib"] == 1
