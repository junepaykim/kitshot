"""Loopback only, including a simulated TLS endpoint at the transport boundary."""

import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from support.web import BASE, KOREAN_WINDOWS, client_for, players_world, synced

import kitshot
from kitshot.persistence.settings import load_settings
from kitshot.runtime import bug_report
from kitshot.runtime.logging import LOG_FILE

URL = "/log/bug-report"
RELAY = "https://relay.invalid/reports"


def test_explicit_send_keeps_preview_and_omits_files(config_file: Path) -> None:
    config_file.write_text(
        re.sub(
            r"(?m)^report_url = .*$",
            f'report_url = "{RELAY}"',
            config_file.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
    )
    db_path = synced(config_file, players_world())
    log = load_settings(defaults_path=config_file).paths.data_dir / LOG_FILE
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "earlier\n"
        + "log\n" * 98
        + "Authorization: Bearer hidden\n"
        + r"C:\Users\Some User\saves\career.fm · Mine Player"
        + "\n",
        encoding="utf-8",
    )
    with (
        client_for(config_file, db_path) as client,
        patch.object(bug_report.http.client, "HTTPSConnection") as https,
    ):
        page = client.get("/log", headers=KOREAN_WINDOWS).text
        assert page.count("data-bug-report ") == 2 and "버그 제보" in page
        assert client.get("/").text.count("data-bug-report ") == 1
        preview = client.get(URL + "/preview")
        assert preview.headers["cache-control"] == "no-store"
        assert preview.json()["enabled"]
        report = preview.json()["report"]
        assert "earlier" not in report and "hidden" not in report and "Some User" not in report
        assert r"%USERPROFILE%\saves\career.fm · Mine Player" in report
        assert "Recent Kitshot log" not in client.get("/log/report").text
        log.write_text("this later line must never be sent", encoding="utf-8")
        data = {
            "category": "sync",
            "description": "동기화 중 오류",
            "contact": "",
            "report": report,
        }
        for headers in ({"Origin": "https://example.org"}, {"X-CSRF-Token": "invalid"}):
            assert client.post(URL, json=data, headers=headers).status_code == 403
        for bad in (
            {"description": "    a "},
            {"category": "wrong"},
            {"report": []},
            {"contact": "x" * 201},
            {"attachment": "save.fm"},
            {"report": "file"},
        ):
            assert client.post(URL, json=data | bad).status_code == 400
        assert client.post(URL, data=data).status_code == 415
        assert client.post(URL, json=data | {"description": "가" * 24000}).status_code == 413
        https.assert_not_called()
        conn = https.return_value
        conn.getresponse.return_value.status = 201
        conn.getresponse.return_value.read.return_value = b'{"ok":true,"ref":"R-42"}'
        response = client.post(URL, headers={"Origin": BASE}, json=data)
        assert response.status_code == 201 and response.json() == {"ok": True, "ref": "R-42"}
        assert (
            https.call_args.args[0] == "relay.invalid" and https.call_args.kwargs["timeout"] == 15
        )
        method, path, body, headers = conn.request.call_args.args
        assert (method, path) == ("POST", "/reports")
        assert json.loads(body) == data | {"schema": 1, "app_version": str(kitshot.__version__)}
        assert set(headers) == {"User-Agent", "Content-Type"}
        conn.close.assert_called_once()


@pytest.mark.parametrize(
    ("status", "expected"), [(429, 429), (503, 503), (413, 413), (307, 502), (201, 502)]
)
def test_relay_failure(status: int, expected: int) -> None:
    with patch.object(bug_report.http.client, "HTTPSConnection") as https:
        conn = https.return_value
        conn.getresponse.return_value.status = status
        conn.getresponse.return_value.read.return_value = b'{"ok":true,"ref":"<html>"}'
        assert bug_report.send(RELAY, b"{}") == (expected, "")
        conn.request.assert_called_once()
        conn.request.side_effect = TimeoutError
        assert bug_report.send(RELAY, b"{}") == (502, "")


def test_no_transport_for_unconfigured_or_insecure_relay() -> None:
    with patch.object(bug_report.http.client, "HTTPSConnection") as https:
        for url in ("", "http://relay.invalid/reports", "https://user@relay.invalid/reports"):
            assert bug_report.send(url, b"{}") == (503, "")
        https.assert_not_called()
