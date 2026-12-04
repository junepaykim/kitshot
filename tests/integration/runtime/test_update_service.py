"""The update check in the background (runtime/update_service.py, Phase 13)."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from support.clock import Clock

from kitshot.runtime.update_service import CHECK_EVERY, RETRY_EVERY, UpdateService, UpdateStatus
from kitshot.setup import update


def app_folder(tmp_path: Path, version: str = "0.9.0") -> Path:
    root = tmp_path / "app"
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "kitshot"\nversion = "{version}"\n', encoding="utf-8"
    )
    return root


class Releases:
    """GitHub's releases list, as the test sets it; counts the requests."""

    def __init__(self, *tags: str) -> None:
        self.tags = list(tags)
        self.asked = 0
        self.error: str | None = None

    def __call__(self, url: str) -> Any:
        self.asked += 1
        if self.error:
            raise update.UpdateError(self.error)
        return [
            {
                "tag_name": t,
                "draft": False,
                "prerelease": False,
                "html_url": f"https://github.com/x/{t}",
            }
            for t in self.tags
        ]


def service(tmp_path: Path, releases: Releases, **kw: Any) -> UpdateService:
    return UpdateService(
        tmp_path / "data",
        kw.pop("enabled", lambda: True),
        root=kw.pop("root", app_folder(tmp_path)),
        fetch=releases,
        **kw,
    )


def test_nothing_is_offered_before_a_check(tmp_path: Path) -> None:
    s = service(tmp_path, Releases("v1.0.0"))
    status = s.status()
    assert status.current == "0.9.0" and status.enabled
    assert not status.available and not status.offered and status.checked_at is None
    assert not status.checkout


def test_a_newer_release_is_offered_until_put_off(tmp_path: Path) -> None:
    releases = Releases("v1.0.0", "native-v2.0.0")
    s = service(tmp_path, releases)
    status = s.check_now()
    assert releases.asked == 1
    assert status.available and status.offered and status.latest == "1.0.0"
    assert status.page == "https://github.com/x/v1.0.0"
    s.later()
    assert s.status().available and not s.status().offered
    # A newer one again is offered.
    releases.tags.append("v1.1.0")
    assert s.check_now().offered and s.status().latest == "1.1.0"


def test_the_same_or_an_older_release_is_not_offered(tmp_path: Path) -> None:
    for tags in (("v0.9.0",), ("v0.8.0",), ()):
        s = service(tmp_path, Releases(*tags))
        assert not s.check_now().available


@pytest.mark.parametrize("manual", [False, True])
def test_later_during_a_check_keeps_that_version_dismissed(tmp_path: Path, manual: bool) -> None:
    releases = Releases("v1.0.0")
    fetching, resume = threading.Event(), threading.Event()

    def fetch(url: str) -> Any:
        if releases.asked:
            fetching.set()
            assert resume.wait(5)
        return releases(url)

    s = UpdateService(tmp_path / "data", lambda: True, root=app_folder(tmp_path), fetch=fetch)
    assert s.check_now().offered
    with ThreadPoolExecutor(max_workers=1) as pool:
        check = pool.submit(s.check_now, manual=manual)
        try:
            assert fetching.wait(5)
            s.later("1.0.0")
        finally:
            resume.set()
        assert not check.result(timeout=5).offered
    assert s.status().available and not s.status().offered


def test_a_failed_check_keeps_what_was_known(tmp_path: Path) -> None:
    releases = Releases("v1.0.0")
    clock = Clock(now=10)
    s = service(tmp_path, releases, clock=clock)
    s.check_now()
    clock.advance(5)
    releases.error = "could not reach GitHub: timed out"
    status = s.check_now()
    assert status.error == "could not reach GitHub: timed out"
    assert status.available and status.latest == "1.0.0"
    assert status.checked_at == 10 and status.failed_at == 15
    releases.error = None
    clock.advance(3)
    recovered = s.check_now()
    assert recovered.checked_at == 18 and recovered.error is None and recovered.failed_at is None
    assert s.status() == recovered


def test_an_old_failure_record_has_no_time_of_success(tmp_path: Path) -> None:
    path = update.check_path(tmp_path)
    path.parent.mkdir()
    latest = {"version": "1.0.0", "tag": "v1.0.0", "page": "p"}
    raw = {"checked_at": 10, "error": "offline", "latest": latest, "dismissed": "1.0.0"}
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert update.load_record(tmp_path) == update.CheckRecord(
        None, update.Release(**latest), "offline", "1.0.0", failed_at=10
    )
    raw["error"] = None
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert update.load_record(tmp_path) == update.CheckRecord(
        10, update.Release(**latest), None, "1.0.0"
    )


def test_only_manual_checks_and_reveal_clear_later(tmp_path: Path) -> None:
    releases = Releases("v1.0.0")
    s = service(tmp_path, releases)
    s.reveal()
    assert update.load_record(s.data_dir) is None
    s.check_now()
    s.later()
    assert s.check_now().deferred
    assert s.check_now(manual=True).offered
    s.later()
    s.reveal()
    assert s.status().offered and releases.asked == 3


def test_a_check_is_due_once_a_day_and_sooner_after_a_failure(tmp_path: Path) -> None:
    clock = Clock(now=1_000_000.0)
    releases = Releases("v1.0.0")
    s = service(tmp_path, releases, clock=clock)
    assert s.due()
    s.check_now()
    assert not s.due()
    clock.advance(CHECK_EVERY - 1)
    assert not s.due()
    clock.advance(1)
    assert s.due()
    releases.error = "offline"
    s.check_now()
    clock.advance(RETRY_EVERY - 1)
    assert not s.due()
    clock.advance(1)
    assert s.due()

    # Even if the timestamps are out of order, schedule from the later attempt.
    update.save_record(s.data_dir, update.CheckRecord(clock(), None, failed_at=clock() - 1))
    clock.advance(CHECK_EVERY - 1)
    assert not s.due()
    clock.advance(1)
    assert s.due()


def test_the_switch_is_read_each_time_and_a_failure_reads_as_off(tmp_path: Path) -> None:
    switch = {"on": True}
    s = service(tmp_path, Releases(), enabled=lambda: switch["on"])
    assert s.enabled()
    switch["on"] = False
    assert not s.enabled() and not s.status().enabled

    def broken() -> bool:
        raise RuntimeError("database is locked")

    assert not service(tmp_path, Releases(), enabled=broken).enabled()


def test_the_thread_checks_when_on_and_due_and_stops(tmp_path: Path) -> None:
    releases = Releases("v1.0.0")
    switch = {"on": False}
    s = service(tmp_path, releases, enabled=lambda: switch["on"], first_delay=0.0, look_every=0.05)
    s.start()
    try:
        time.sleep(0.3)
        assert releases.asked == 0  # switched off: nothing is asked
        switch["on"] = True
        deadline = time.monotonic() + 5
        while releases.asked == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert releases.asked == 1
        time.sleep(0.3)
        assert releases.asked == 1  # not due again for a day
    finally:
        s.stop()
    assert s._thread is not None and not s._thread.is_alive()


def test_a_git_checkout_says_so(tmp_path: Path) -> None:
    root = app_folder(tmp_path)
    (root / ".git").mkdir()
    assert service(tmp_path, Releases(), root=root).status().checkout


@pytest.mark.parametrize("first_manual", [False, True])
def test_overlapping_checks_share_the_manual_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_manual: bool
) -> None:
    fetching, joined = threading.Event(), threading.Event()
    releases = Releases("v1.0.0")

    def slow(url: str) -> Any:
        fetching.set()
        assert joined.wait(5)
        return releases(url)

    s = UpdateService(tmp_path / "data", lambda: True, root=app_folder(tmp_path), fetch=slow)
    release = update.Release("1.0.0", "v1.0.0", "p")
    update.save_record(s.data_dir, update.CheckRecord(10, release, dismissed=release.version))
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(s.check_now, manual=first_manual)
        assert fetching.wait(5)
        assert s.status().checking and s._flight is not None
        result = s._flight.result.result

        def wait_for_result() -> UpdateStatus:
            joined.set()
            return result(timeout=5)

        monkeypatch.setattr(s._flight.result, "result", wait_for_result)
        second = s.check_now(manual=True)
        assert first.result(timeout=5) == second
    assert releases.asked == 1 and not s.status().checking
    assert second.offered and not second.deferred
