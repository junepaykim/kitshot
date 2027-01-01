"""Offline verification of the opt-in diagnostic contract."""

import asyncio
import os
from pathlib import Path

import pytest
from support.web_profile import (
    BROWSER_STAGES,
    STAGES,
    Recorder,
    instrument,
    self_test,
    summarize,
    validate_browser,
    validate_live_attribution,
    validate_report,
    workloads,
)


def test_profile_self_test(tmp_path):
    counts = self_test(tmp_path)
    assert counts == {"club_rows": 25, "jobs": 25, "images": 25, "review": 5}
    assert [(w.rows, w.review, w.wal_mib, w.writes) for w in workloads()] == [
        (25, 5, 0, False),
        (60, 5, 0, False),
        (120, 5, 0, False),
        (240, 5, 0, False),
        (120, 100, 0, False),
        (120, 5, 16, False),
        (120, 5, 0, True),
        (120, 100, 16, True),
    ]


@pytest.mark.parametrize("missing", BROWSER_STAGES)
def test_profile_missing_navigation_stage(missing):
    signal = dict.fromkeys(BROWSER_STAGES, 1.0) | {
        "path": "/",
        "native": True,
        "image_count": 0,
        "resource_count": 3,
        "transfer_bytes": 100,
    }
    assert validate_browser(signal, "/", native=True)["navigation"] == 1.0
    with pytest.raises(ValueError, match="incorrect browser"):
        validate_browser(signal, "/club", native=True)
    with pytest.raises(ValueError, match="incorrect browser"):
        validate_browser(signal, "/", native=False)
    del signal[missing]
    with pytest.raises(ValueError, match=missing):
        validate_browser(signal, "/", native=True)


def test_profile_request_attribution_redaction_and_failures():
    clock = [0.0]
    recorder = Recorder(lambda: clock[0])

    async def app(scope, receive, send):
        with recorder.span("handler"):
            clock[0] += 0.005
            with recorder.span("sql"):
                clock[0] += 0.010
        await send({"type": "http.response.start", "status": 500})

    async def send(message):
        assert message["status"] == 500

    recorder.episode = "navigation"
    asyncio.run(
        recorder.middleware(app)(
            {"type": "http", "path": "/club", "query_string": b"actions=12345&label=private"},
            None,
            send,
        )
    )
    report = recorder.report()
    assert report["active_requests"] == 0
    assert report["requests"] == [
        {
            "id": 1,
            "episode": "navigation",
            "route": "/club/actions",
            "method": "GET",
            "status": 500,
            "first_byte_ms": 15,
            "duration_ms": 15,
        }
    ]
    assert "private" not in str(report)
    assert "12345" not in str(report)
    assert [span["ms"] for span in report["spans"]] == pytest.approx([10, 5])
    with pytest.raises(ValueError, match="missing server stages"):
        validate_report(report)
    report["spans"] += [{"stage": stage} for stage in STAGES]
    with pytest.raises(ValueError, match="failed request"):
        validate_report(report)
    assert summarize([])["n"] == 0
    assert summarize(range(1, 21))["p95"] == 19


def test_diagnostic_inactive_in_normal_app(config_file):
    from kitshot.web import live
    from kitshot.web.app import AppContext, create_app
    from kitshot.web.dependencies import AppDependencies

    original = live.snapshot
    connect = AppDependencies.connect
    app = create_app(AppContext(Path("unused.db"), config_file))
    assert not hasattr(app.state, "recorder")
    assert all(m.cls.__module__ != "support.web_profile" for m in app.user_middleware)
    assert live.snapshot is original
    assert AppDependencies.connect is connect
    with instrument(Recorder()):
        assert live.snapshot is not original
        assert AppDependencies.connect is not connect
    assert live.snapshot is original
    assert AppDependencies.connect is connect


def test_live_attribution_requires_handler_instrumentation():
    # Request-specific stages must survive aggregation. A stage on a different
    # request cannot compensate for missing wrapping or route misclassification.
    report = {
        "active_requests": 0,
        "requests": [
            {"id": ident, "route": route, "status": 200}
            for ident, route in enumerate(("/events", "/status", "/club/part", "/club/actions"), 1)
        ],
        "spans": [
            {"request": ident, "stage": stage}
            for ident in range(1, 5)
            for stage in ("connect", "snapshot" if ident == 1 else "fragment_handler")
        ],
        "events": [{"kind": "tick", "request": 1}],
    }
    validate_live_attribution(report)
    spans = report["spans"]
    with pytest.raises(AssertionError, match="missing /status stage"):
        validate_live_attribution(
            report | {"spans": [span for span in spans if span["stage"] != "fragment_handler"]}
        )
    with pytest.raises(AssertionError, match="missing /club/part stage"):
        validate_live_attribution(
            report
            | {
                "spans": [
                    span | {"stage": "handler"}
                    if span["request"] == 3 and span["stage"] == "fragment_handler"
                    else span
                    for span in spans
                ]
            }
        )
    with pytest.raises(AssertionError, match="SSE measured as a fragment handler"):
        validate_live_attribution(
            report | {"spans": [*spans, {"request": 1, "stage": "fragment_handler"}]}
        )


@pytest.mark.skipif(
    not os.environ.get("KITSHOT_PLAYWRIGHT_PYTHON"),
    reason="select the prepared browser with KITSHOT_PLAYWRIGHT_PYTHON",
)
def test_profile_live_rejects_missing_handler_wrapping(monkeypatch):
    from support import web_profile
    from support.web_browser import run_case

    # The real browser must still finish its requests. The server-side gate
    # must then reject the missing stage, even though all UI checks passed.
    monkeypatch.setattr(web_profile, "wrap_handlers", lambda app, recorder: None)
    with pytest.raises(AssertionError, match="missing /status stage"):
        run_case("profile-live")
