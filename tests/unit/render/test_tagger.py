from __future__ import annotations

import pytest
from PIL import Image
from support.tagger import TaggerBackend

from kitshot.render.tagger import Eva02Tagger


def test_resident_and_transient_transfers_leave_identical_qc_tags(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    tagger = Eva02Tagger()
    image = Image.new("RGB", (4, 5))
    tagger.set_keep_on_gpu(True)
    tags = tagger([image, image])
    tagger.set_keep_on_gpu(True)
    assert tagger([image]) == tags[:1]
    assert tags[0].ratings == {"general": 0.99, "sensitive": 0.01}
    assert tags[0].tags == {"solo": 0.98, "1girl": 0.99}
    assert backend.moves == ["cpu", "cuda"]
    backend.empty_cache.assert_not_called()
    tagger.set_keep_on_gpu(False)
    tagger.set_keep_on_gpu(False)
    backend.empty_cache.assert_called_once()
    assert backend.device == "cpu"
    assert tagger([image, image]) == tags
    assert backend.moves == ["cpu", "cuda", "cpu", "cuda", "cpu"]
    assert backend.empty_cache.call_count == 2


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
def test_cuda_oom_retries_entire_batch_and_stays_on_cpu(tmp_path, monkeypatch, keep, oom_at):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    tagger = Eva02Tagger(offload=not keep)
    images = [Image.new("RGB", (4, 5)) for _ in range(3)]
    first = tagger(images)
    backend.oom_at = None
    tagger.set_keep_on_gpu(True)
    assert tagger(images) == first
    assert len(first) == len(images)
    assert (backend.device, backend.dtype) == ("cpu", "fp32")
    assert backend.moves.count("cuda") == 1
    assert backend.empty_cache.called
    assert backend.batches == ([("cuda", 3)] if oom_at == "inference" else []) + [
        ("cpu", 3),
        ("cpu", 3),
    ]


@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
def test_cuda_driver_oom_triggers_cpu_retry(tmp_path, monkeypatch, oom_at):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    backend.error = lambda: RuntimeError("CUDA error: out of memory")
    tagger = Eva02Tagger()
    tagger.set_keep_on_gpu(True)
    assert tagger([Image.new("RGB", (4, 5))])[0].rating == "general"
    assert backend.device == "cpu" and backend.empty_cache.called


def test_fatal_cleanup_after_inference_oom_prevents_cpu_retry(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = "inference"
    fatal = RuntimeError("CUDA error: an illegal memory access was encountered")
    backend.empty_cache.side_effect = [fatal, None]
    tagger = Eva02Tagger()

    with pytest.raises(RuntimeError) as caught:
        tagger([Image.new("RGB", (4, 5))])

    assert caught.value is fatal
    assert tagger.device == "cuda"
    assert backend.batches == [("cuda", 1)]


@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["fatal", "oom_with_fatal_cause"])
def test_fatal_cuda_error_propagates_without_cpu_retry(tmp_path, monkeypatch, oom_at, wrapped):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    fatal = RuntimeError("CUDA error: an illegal memory access was encountered")
    error = fatal
    if wrapped:
        error = RuntimeError("CUDA out of memory")
        error.__cause__ = fatal
    backend.error = lambda: error
    tagger = Eva02Tagger()

    with pytest.raises(RuntimeError) as raised:
        tagger.set_keep_on_gpu(True)
        tagger([Image.new("RGB", (4, 5))])

    assert raised.value is error
    assert backend.moves == ["cpu", "cuda"]
    assert backend.batches == ([("cuda", 1)] if oom_at == "inference" else [])
