"""The same state drives the sidebar, dashboard offer and About rows."""

from dataclasses import replace

import pytest

from kitshot.runtime.update_service import UpdateStatus, offer_state

NEVER = UpdateStatus(enabled=True, current="0.4.0")
LATEST = replace(NEVER, latest="0.4.0", checked_at=0)
AVAILABLE = replace(LATEST, latest="0.4.1", available=True, offered=True)
DEFERRED = replace(AVAILABLE, deferred=True, offered=False)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (NEVER, "never"),
        (LATEST, "latest"),
        (AVAILABLE, "available"),
        (DEFERRED, "deferred"),
        (replace(NEVER, error="offline", failed_at=1), "failed"),
        (replace(LATEST, error="offline", failed_at=1), "failed"),
        (replace(AVAILABLE, error="offline", failed_at=1), "available"),
        (replace(DEFERRED, error="offline", failed_at=1), "deferred"),
        (replace(AVAILABLE, checkout=True), "available"),
        (replace(NEVER, enabled=False), "never"),
        (replace(AVAILABLE, enabled=False), "available"),
    ],
)
def test_offer_state(status: UpdateStatus, expected: str) -> None:
    assert offer_state(status) == expected
    assert offer_state(replace(status, checking=True)) == "checking"
