"""Direct coverage of the live Z-Image worker sentence, without HTTP or GPU access."""

from dataclasses import replace
from typing import Any

import pytest

from kitshot.core.job_records import Job
from kitshot.i18n import Translator
from kitshot.runtime.contracts import WorkerStatus
from kitshot.web.messages import worker_sentence

PRIVATE = "/synthetic/private/prompt.txt"


def status(observation: Any, *, reason: str = "drawing") -> WorkerStatus:
    return WorkerStatus(
        state="waiting" if reason == "retrying" else "running",
        detail=PRIVATE,
        current=None,
        paused=False,
        gpu_fault=False,
        generate_now=False,
        models_loaded=False,
        done=0,
        failed=0,
        last_error=PRIVATE,
        log=(),
        reason=reason,
        values={
            "name": "Synthetic Player",
            "kind": "initial",
            "group": "b",
            "error": PRIVATE,
            "prompt": PRIVATE,
            "zimage": observation,
        },
    )


def observation(**changes: Any) -> dict[str, Any]:
    return {
        "device": 1,
        "tier": 12,
        "mode": "normal",
        "reason": "zimage_normal",
        "eligible": True,
        "prompt": PRIVATE,
        "path": PRIVATE,
        **changes,
    }


@pytest.mark.parametrize(
    ("lang", "drawing", "heading", "mode_labels"),
    [
        (
            "en",
            "Generating Synthetic Player · first picture · Standard",
            "Z-Image-Turbo · GPU 1 · VRAM tier 12 GB",
            ("Normal", "Reduced", "Waiting"),
        ),
        (
            "ko",
            "Synthetic Player 생성 중 · 첫 그림 · 표준",
            "Z-Image-Turbo · GPU 1 · VRAM 등급 12 GB",
            ("일반", "메모리 절약", "대기"),
        ),
    ],
)
def test_live_mode_and_reason(lang, drawing, heading, mode_labels):
    t = Translator(lang)
    for mode, code, label in (
        ("normal", "zimage_normal", mode_labels[0]),
        ("reduced", "zimage_memory_pressure", mode_labels[1]),
        ("reduced", "zimage_reduced_tier", mode_labels[1]),
        ("reduced", "zimage_oom_retry", mode_labels[1]),
        ("waiting", "zimage_recheck_memory", mode_labels[2]),
        ("waiting", "zimage_insufficient_free_memory", mode_labels[2]),
    ):
        text = worker_sentence(status(observation(mode=mode, reason=code)), t)
        assert text == f"{drawing} · {heading} · {label}. {t(f'hardware.zimage.reason.{code}')}"
        assert PRIVATE not in text
        assert code not in text


@pytest.mark.parametrize(
    ("lang", "advice"),
    [
        ("en", "Close other programs using the GPU"),
        ("ko", "GPU를 사용하는 다른 프로그램을 닫아"),
    ],
)
def test_vram_wait_replaces_generic_retry(lang, advice):
    t = Translator(lang)
    for code in ("zimage_insufficient_free_memory", "zimage_recheck_memory"):
        text = worker_sentence(
            status(observation(mode="waiting", reason=code), reason="retrying"), t
        )
        assert t("worker.reason.retrying") not in text
        assert t(f"hardware.zimage.reason.{code}") in text
        assert PRIVATE not in text
        assert "GPU 1" in text
        if code == "zimage_insufficient_free_memory":
            assert advice in text
            assert "5.5 GiB" in text


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_other_status_context_is_preserved(lang):
    t = Translator(lang)
    worker = status(observation(), reason="fm_running")
    worker = replace(worker, values={**worker.values, "count": 17})
    assert worker_sentence(worker, t).startswith(t("worker.reason.fm_running", count=17) + " · ")
    retry = status(observation(mode="waiting", reason="zimage_recheck_memory"), reason="retrying")
    assert worker_sentence(replace(retry, state="error"), t) == t("worker.reason.retrying")


@pytest.mark.parametrize("lang", ["en", "ko"])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        PRIVATE,
        [PRIVATE],
        {},
        observation(mode=PRIVATE),
        observation(mode=[PRIVATE]),
        observation(reason=PRIVATE),
        observation(reason={"prompt": PRIVATE}),
        observation(device=PRIVATE),
        observation(tier=PRIVATE),
        observation(device=True),
        observation(tier=12.5),
        observation(device=-1),
        observation(tier=-12),
    ],
)
def test_invalid_observations_keep_original_status(lang, bad):
    t = Translator(lang)
    assert worker_sentence(status(bad, reason="retrying"), t) == t("worker.reason.retrying")


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_unknown_device_and_tier_are_localized(lang):
    t = Translator(lang)
    text = worker_sentence(status(observation(device=None, tier=None)), t)
    assert text.count(t("worker.zimage.unknown")) == 2
    assert "None" not in text


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_non_zimage_claim_ignores_old_observation(lang):
    t = Translator(lang)
    job = Job(
        id=1,
        unique_id=1,
        kind="initial",
        group="b",
        target_club_id=None,
        target_band=None,
        name="Synthetic Player",
        at_my_club=False,
        goalkeeper=False,
        height_cm=None,
        strength=None,
        age=None,
        admitted_model="realvis",
    )
    worker = replace(status(observation()), current=job)
    assert worker_sentence(worker, t) == worker_sentence(status(None), t)


@pytest.mark.parametrize("lang", ["en", "ko"])
@pytest.mark.parametrize(
    "state,reason",
    [("idle", "queue_empty"), ("stopped", "stopped"), ("paused", "paused"), ("error", "job_error")],
)
@pytest.mark.parametrize(
    "mode,code", [("waiting", "zimage_insufficient_free_memory"), ("reduced", "zimage_oom_retry")]
)
def test_stale_execution_is_hidden_when_no_draw_is_active(lang, state, reason, mode, code):
    t = Translator(lang)
    worker = replace(status(observation(mode=mode, reason=code), reason=reason), state=state)
    assert worker_sentence(worker, t) == worker_sentence(
        replace(worker, values={k: v for k, v in worker.values.items() if k != "zimage"}), t
    )
