"""Renderer cache routing without real model files or a GPU."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kitshot.render import zimage


@pytest.mark.parametrize("compact", [False, True])
def test_text_encoder_cache_hit_bypasses_streaming_on_every_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact: bool
) -> None:
    renderer = object.__new__(zimage.ZImageRenderer)
    renderer._cache_root = tmp_path / "derived"
    component = tmp_path / "compact" if compact else None
    renderer._compact_components = {"text_encoder": component} if component else {}
    first = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    second = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    load = Mock(side_effect=[(first, 252), (second, 252)])
    monkeypatch.setattr(zimage, "_cached_component", load)

    assert renderer._load_text_encoder() is first
    assert renderer._load_text_encoder() is second
    assert renderer.int8_text_layers == 252
    assert not first.config.use_cache and not second.config.use_cache
    assert load.call_count == 2
    load.assert_called_with("text_encoder", renderer._cache_root, component, "cuda")
    assert not renderer._cache_root.exists()
