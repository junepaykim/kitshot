"""The optional GPU suites' shared setup works with synthetic CPU doubles."""

from contextlib import closing

import pytest
from fakes import FakeRenderer, FakeTagger, FakeZImageRenderer
from support.gpu_cases import (
    MODELS,
    UID,
    job_settings,
    loaded_model,
    man_case,
    model_pair,
    run_one,
    tagger_resource,
    worker,
)

from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.persistence import db
from kitshot.pipeline import manual


@pytest.mark.parametrize("model", MODELS)
def test_gpu_resources(model, monkeypatch):
    monkeypatch.setattr("kitshot.render.tagger.Eva02Tagger", FakeTagger)
    monkeypatch.setattr("kitshot.runtime.dependencies.default_renderer", FakeRenderer)
    monkeypatch.setattr(FakeRenderer, "memory", lambda self: {}, raising=False)
    releases = []
    monkeypatch.setattr("kitshot.platform.memory.release_free_memory", lambda: releases.append(1))
    with closing(model_pair(lambda: FakeRenderer(model))) as pair:
        first, tagger = next(pair)
        with closing(model_pair(lambda: FakeRenderer(model))) as other:
            second, other_tagger = next(other)
            assert first is not second and tagger is not other_tagger
        assert second.closed == other_tagger.closed == 1
        assert first.closed == tagger.closed == 0
        with pytest.raises(StopIteration):
            next(pair)
    assert first.closed == tagger.closed == 1
    with closing(tagger_resource()) as taggers, closing(loaded_model(model)) as models:
        independent = next(taggers)
        key, renderer = next(models)
        assert key == renderer.key == model and independent is not tagger
        with pytest.raises(StopIteration):
            next(models)
    assert renderer.closed == independent.closed == 1
    assert releases == [1]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("gender, aspect", [("man", "3:4"), ("woman", "1:1")])
def test_gpu_job_setup(model, gender, aspect, settings, tmp_path):
    with closing(db.connect(":memory:")) as conn:
        s = job_settings(conn, settings, tmp_path, model, gender, aspect)
        assert s.style.model == model and s.picture.aspect == aspect
        renderer = FakeZImageRenderer() if model == "zimage_turbo" else FakeRenderer(model)
        tagger = FakeTagger(default="boy" if gender == "man" else "pass")
        w = worker(conn, s, model, renderer, tagger)
        try:
            summary, first = run_one(w)
            assert summary.publish is not None and first["unique_id"] == UID
            assert (first["aspect"], first["gender"]) == (aspect, gender)
            assert renderer.renders > 0
            assert manual.new_picture(conn, w.career.id, UID, s).queued == [UID]
            _, again = run_one(w)
            assert again["version"] == 2 and again["traits_version"] == first["traits_version"]
            assert (
                any(reference is not None for reference in renderer.references)
                == IMAGE_MODELS[model].reference
            )
        finally:
            w.unload()
        assert renderer.closed == tagger.closed == 1


def test_gpu_man_cases():
    _, _, realvis = man_case("realvis", 22)
    _, _, zimage = man_case("zimage_turbo", 27)
    assert realvis.positive.startswith("Professional studio headshot photograph of a 22-year-old")
    assert realvis.negative
    assert zimage.positive.startswith(
        "An editorial club media-day headshot photograph of a 27-year-old"
    )
    assert zimage.negative == ""
    assert man_case("zimage_turbo", 27) == man_case("zimage_turbo", 27)
    assert man_case("zimage_turbo", 27, 2) != man_case("zimage_turbo", 27)
