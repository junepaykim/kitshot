"""Cutout/Gunzo status and enqueue decisions on disposable masters and mask rows."""

from __future__ import annotations

import json
import os
import re
import shutil
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from support.paths import ROOT
from support.web import BASE, response_form_token

from kitshot.i18n import Translator
from kitshot.persistence import db, masks
from kitshot.platform.procs import run_quiet
from kitshot.setup.model_download import DownloadStatus, ModelDownload
from kitshot.web.app import AppContext, create_app

# Independent of the source query and verified_mask implementation. Failed with an
# existing master counts as both an explicit retry candidate and a failed job.
EXPECTED = {
    "new": (1, 0, 0, 0, 0),
    "queued": (0, 1, 0, 0, 0),
    "running": (0, 0, 1, 0, 0),
    "valid": (0, 0, 0, 1, 0),
    "touched": (0, 0, 0, 1, 0),
    "changed": (1, 0, 0, 0, 0),
    "missing_mask": (1, 0, 0, 0, 0),
    "missing_master": (0, 0, 0, 0, 0),
    "absent": (0, 0, 0, 0, 0),
    "failed": (1, 0, 0, 0, 1),
    "rejected": (0, 0, 0, 0, 0),
    "qc_failed": (0, 0, 0, 0, 0),
    "history": (0, 0, 0, 0, 0),
    "custom": (0, 0, 0, 0, 0),
    "replaced": (1, 0, 0, 0, 0),
}


@pytest.fixture
def cohort(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/spikes"))
    import cutout_status_cost as probe

    fx = probe.fixture(tmp_path)
    probe.populate(fx, 1)
    probe.start_work(fx)
    return probe, fx


@pytest.mark.parametrize("case", EXPECTED)
def test_each_source_has_the_expected_status_and_enqueue_decision(cohort, case: str) -> None:
    probe, fx = cohort
    image_id = probe.CASES.index(case) + 1
    expected = masks.MaskBatchStatus(*EXPECTED[case])
    with closing(db.connect(fx.database)) as conn:
        conn.execute("DELETE FROM images WHERE id<>?", (image_id,))
        # The replaced case keeps the completed record for the old path.
        for bg in ("cutout", "gunzo"):
            fx.background(bg)
            with fx.client() as client:
                version = conn.execute("PRAGMA data_version").fetchone()[0]
                for path in (
                    "/settings/basic",
                    "/settings/advanced/panels/quality",
                    "/settings/cutout/status",
                ):
                    response = client.get(path)
                    assert response.status_code == 200
                    assert response.context["mask_batch"] == expected
                    assert f"Convert existing portraits ({expected.eligible})" in response.text
                    assert ("data-cutout-progress" in response.text) == bool(
                        expected.queued or expected.running
                    )
                    assert ("failed. You can retry" in response.text) == bool(expected.failed)
                assert conn.execute("PRAGMA data_version").fetchone()[0] == version
        assert masks.enqueue_batch(conn, 1, masks.MODEL, fx.data) == expected.eligible
        assert masks.enqueue_batch(conn, 1, masks.MODEL, fx.data) == 0
        if expected.eligible:
            row = conn.execute(
                """SELECT m.status FROM image_masks m JOIN images i ON m.image_id=i.id
                AND m.master_path=i.master_path WHERE i.id=? AND m.model=?""",
                (image_id, masks.MODEL),
            ).fetchone()
            assert row[0] == "queued"


def test_repeated_status_revalidates_the_current_files_before_enqueue(cohort) -> None:
    probe, fx = cohort
    fx.background("gunzo")
    with closing(db.connect(fx.database)) as conn, fx.client() as client:
        image_id = probe.CASES.index("touched") + 1
        conn.execute("DELETE FROM images WHERE id<>?", (image_id,))
        master = fx.data / "masters/0/touched.png"
        mask = fx.data / "masks/0/touched.png"
        current = master.stat()
        original = master.read_bytes()

        def counts():
            response = client.get("/settings/cutout/status")
            assert response.status_code == 200
            return response.context["mask_batch"]

        done = masks.MaskBatchStatus(0, 0, 0, 1, 0)
        eligible = masks.MaskBatchStatus(1, 0, 0, 0, 0)
        assert counts() == done
        # Keep both the size and observed mtime identical to the previous GET.
        # The recorded immutable-master metadata still disagrees, requiring a digest.
        master.write_bytes(b"!" + original[1:])
        os.utime(master, ns=(current.st_atime_ns, current.st_mtime_ns))
        assert counts() == eligible
        master.write_bytes(original)
        os.utime(master, ns=(current.st_atime_ns, current.st_mtime_ns))
        assert counts() == done
        assert masks.enqueue_batch(conn, 1, masks.MODEL, fx.data) == 0
        mask.unlink()
        assert counts() == eligible
        assert masks.enqueue_batch(conn, 1, masks.MODEL, fx.data) == 1
        assert counts() == masks.MaskBatchStatus(0, 1, 0, 0, 0)


def test_status_and_enqueue_keep_containment_checks(cohort) -> None:
    probe, fx = cohort
    fx.background("cutout")
    with closing(db.connect(fx.database)) as conn, fx.client() as client:
        image_id = probe.CASES.index("valid") + 1
        conn.execute("DELETE FROM images WHERE id<>?", (image_id,))
        outside = fx.data.parent / "external.png"
        outside.write_bytes(probe.PAYLOAD)
        conn.execute("UPDATE image_masks SET mask_path='../external.png'")
        assert client.get("/settings/cutout/status").context["mask_batch"] == masks.MaskBatchStatus(
            1, 0, 0, 0, 0
        )
        conn.execute("UPDATE images SET master_path='../external.png'")
        assert client.get("/settings/cutout/status").context["mask_batch"] == masks.MaskBatchStatus(
            0, 0, 0, 0, 0
        )
        assert masks.enqueue_batch(conn, 1, masks.MODEL, fx.data) == 0


def test_actions_are_explicit_career_scoped_and_require_a_token(cohort) -> None:
    probe, fx = cohort
    transfer = Mock(spec=ModelDownload)
    transfer.status.return_value = DownloadStatus()
    transfer.start_approved.return_value = True
    fx.ready = False
    fx.background("cutout")
    with (
        TestClient(
            create_app(AppContext(fx.database, fx.config, models=fx.models, download=transfer)),
            base_url=BASE,
            follow_redirects=False,
        ) as client,
        closing(db.connect(fx.database)) as conn,
    ):
        page = client.get("/settings/basic")
        token = response_form_token(page)
        assert "/settings/cutout/download" in page.text
        assert "/settings/cutout/download" in client.get("/settings/cutout/status").text
        transfer.start_approved.assert_not_called()
        assert (
            client.post("/settings/cutout/download", data={"confirm": "download"}).status_code
            == 403
        )
        assert client.post("/settings/cutout/batch", data={"career_id": "1"}).status_code == 403

        def action(name, **fields):
            response = client.post("/settings/cutout/" + name, data={"csrf_token": token, **fields})
            assert response.status_code == 303
            return response.headers["location"]

        assert "err=" in action("download")
        assert "err=" in action("batch", career_id="1")
        transfer.start_approved.assert_not_called()
        approval = re.search(r'name="cutout_download_token" value="([0-9a-f]{64})"', page.text)
        assert approval is not None
        assert "err=" in action("download", confirm="download")
        assert "err=" in action("download", confirm="no", cutout_download_token=approval[1])
        assert "err=" in action("download", confirm="download", cutout_download_token="0" * 64)
        transfer.start_approved.assert_not_called()
        assert "msg=" in action("download", confirm="download", cutout_download_token=approval[1])
        transfer.start_approved.assert_called_once_with(fx.models(masks.MODEL))
        fx.ready = True
        fx.background("studio")
        assert "err=" in action("batch", career_id="1")
        fx.background("gunzo")
        before = [tuple(row) for row in conn.execute("SELECT * FROM image_masks ORDER BY image_id")]
        probe.add_career(conn, 2)
        assert client.get("/settings/cutout/status").context["mask_batch"] == masks.MaskBatchStatus(
            0, 0, 0, 0, 0
        )
        assert "err=" in action("batch", career_id="1")
        assert "msg=" in action("batch", career_id="2")
        assert before == [
            tuple(row) for row in conn.execute("SELECT * FROM image_masks ORDER BY image_id")
        ]
        conn.execute("UPDATE careers SET last_save_mtime=3 WHERE id=1")
        assert "msg=" in action("batch", career_id="1")
        batch = client.get("/settings/cutout/status").context["mask_batch"]
        assert batch == masks.MaskBatchStatus(0, 6, 1, 2, 0)
        after = [tuple(row) for row in conn.execute("SELECT * FROM image_masks ORDER BY image_id")]
        assert "msg=" in action("batch", career_id="1")
        assert after == [
            tuple(row) for row in conn.execute("SELECT * FROM image_masks ORDER BY image_id")
        ]
        transfer.start_approved.assert_called_once()


def test_browser_cutout_polling(cohort, tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise browser JavaScript")
    _, fx = cohort
    fx.background("cutout")
    with fx.client() as client, closing(db.connect(fx.database)) as conn:
        progress = client.get("/settings/cutout/status").text
        conn.execute("DELETE FROM image_masks WHERE status IN ('queued', 'running')")
        idle = client.get("/settings/cutout/status").text
        panel = client.get("/settings/advanced/panels/quality").text
    fx.ready = False
    transfer = Mock(spec=ModelDownload)
    transfer.status.return_value = DownloadStatus()
    with TestClient(
        create_app(AppContext(fx.database, fx.config, models=fx.models, download=transfer)),
        base_url=BASE,
    ) as client:
        download = client.get("/settings/cutout/status").text
    assert "data-cutout-progress" in progress and "data-cutout-progress" not in idle
    fixture = tmp_path / "cutout-fragments.json"
    fixture.write_text(
        json.dumps({"progress": progress, "idle": idle, "panel": panel, "download": download}),
        encoding="utf-8",
    )
    run_quiet(
        [node, Path(__file__).with_name("cutout_status.cjs"), fixture], check=True, timeout=15
    )


def test_cutout_approval_and_progress_are_app_local(cohort, tmp_path: Path) -> None:
    probe, first = cohort
    other_root = tmp_path / "other"
    other_root.mkdir()
    second = probe.fixture(other_root)
    transfers = [Mock(spec=ModelDownload), Mock(spec=ModelDownload)]
    for fx, transfer in zip((first, second), transfers, strict=True):
        fx.ready = False
        fx.background("cutout")
        transfer.status.return_value = DownloadStatus()
        transfer.start_approved.return_value = True

    def client(fx, transfer):
        return TestClient(
            create_app(AppContext(fx.database, fx.config, models=fx.models, download=transfer)),
            base_url=BASE,
            follow_redirects=False,
        )

    with client(first, transfers[0]) as a, client(second, transfers[1]) as b:
        page_a = a.get("/settings/basic")
        page_b = b.get("/settings/advanced")
        token_a = response_form_token(page_a)
        token_b = response_form_token(page_b)
        assert token_a != token_b
        approval = re.search(r'name="cutout_download_token" value="([0-9a-f]{64})"', page_a.text)[1]
        fields = {"confirm": "download", "cutout_download_token": approval, "csrf_token": token_a}
        assert b.post("/settings/cutout/download", data=fields).status_code == 403
        response = a.post("/settings/cutout/download", data=fields)
        assert response.status_code == 303 and "msg=" in response.headers["location"]
        transfers[0].start_approved.assert_called_once_with(first.models(masks.MODEL))
        transfers[1].start_approved.assert_not_called()
        transfers[0].status.return_value = DownloadStatus(
            running=True, model=masks.MODEL, done_bytes=1, total_bytes=2
        )
        assert "data-cutout-progress" in a.get("/settings/cutout/status").text
        assert "data-cutout-progress" not in b.get("/settings/cutout/status").text
        second.ready = True
        assert b.get("/settings/cutout/status").context["mask_model"].ready
        assert not a.get("/settings/cutout/status").context["mask_model"].ready
        for path, lang in (("/settings/basic", "en"), ("/settings/advanced", "ko")):
            response = b.post(
                "/settings/cutout/download",
                data={**fields, "csrf_token": token_b, "next": path},
                headers={"Accept-Language": lang},
            )
            assert response.status_code == 303
            location = urlsplit(response.headers["location"])
            assert location.path == path
            assert parse_qs(location.query)["err"] == [Translator(lang)("settings.cutout.recheck")]
        transfers[1].start_approved.assert_not_called()


def test_missing_birefnet_guidance_is_specific_to_gunzo(cohort):
    _, fx = cohort
    fx.ready = False
    fx.background("gunzo")
    with fx.client() as client:
        for route in (
            "/settings/basic",
            "/settings/advanced/panels/quality",
            "/settings/cutout/status",
        ):
            response = client.get(route)
            assert response.status_code == 200
            assert "BiRefNet is required for Z-Image match-photo draws" in response.text
            assert "standard studio draw" in response.text
        fx.ready = True
        assert "standard studio draw" not in client.get("/settings/cutout/status").text
        fx.ready = False
        fx.background("cutout")
        assert "standard studio draw" not in client.get("/settings/cutout/status").text
