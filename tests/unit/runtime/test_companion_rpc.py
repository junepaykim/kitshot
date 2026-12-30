"""Reply ownership and settlement independent of the transport."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from kitshot.runtime.companion_rpc import CompanionDisconnected, Requests, exception_fields


@pytest.mark.parametrize(
    "fields",
    [
        {"error_type": "ValueError"},
        {"error_type": "ValueError", "error": "bad", "notes": [1]},
        {"error_type": "ValueError", "error": "bad", "notes": "note"},
        {"error_type": [], "error": "bad"},
        {"error_type": "OperationalError", "error": "busy", "sqlite_errorcode": True},
        {},
        {"error_type": "ValueError", "error": "bad", "result": None},
    ],
)
def test_malformed_body_settles_only_its_waiter(fields):
    requests = Requests(lambda _: None, "session")
    bad = requests.request("poll")
    other = requests.request("poll")
    callbacks = []

    def completed(future):
        # A nonblocking acquisition detects accidental callback execution under the map lock.
        acquired = requests._lock.acquire(blocking=False)
        callbacks.append(acquired)
        if acquired:
            requests._lock.release()

    bad.add_done_callback(completed)
    other.add_done_callback(completed)
    requests.receive({"session": "session", "id": 1, **fields})
    assert not other.done()
    assert isinstance(bad.exception(timeout=0), ValueError)
    requests.disconnect()
    assert isinstance(bad.exception(timeout=0), ValueError)
    assert isinstance(other.exception(timeout=0), CompanionDisconnected)
    assert callbacks == [True, True]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"id": True},
        {"id": 1.0},
        {"id": []},
        {"id": None},
        {"id": 4},
        {"id": 1, "session": None},
    ],
)
def test_unknown_ownership_disconnects_every_waiter(fields):
    requests = Requests(lambda _: None, "session")
    pending = [requests.request("poll") for _ in range(3)]
    with pytest.raises(CompanionDisconnected, match="ownership|unknown request ID"):
        requests.receive({"session": "session", "result": None, **fields})
    for future in pending:
        assert isinstance(future.exception(timeout=0), CompanionDisconnected)
    with pytest.raises(CompanionDisconnected):
        requests.request("poll")


def test_foreign_duplicate_null_and_typed_error():
    requests = Requests(lambda _: None, "session")
    first = requests.request("poll")
    second = requests.request("poll")
    requests.receive({"session": "foreign", "id": 1, "result": "foreign"})
    assert not first.done()
    requests.receive({"session": "session", "id": 1, "result": None})
    requests.receive({"session": "session", "id": 1, "result": "duplicate"})
    assert first.result(timeout=0) is None
    assert not second.done()
    error = sqlite3.OperationalError("database busy")
    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
    error.add_note("retry")
    requests.receive({"session": "session", "id": 2, **exception_fields(error)})
    with pytest.raises(sqlite3.OperationalError, match="database busy") as caught:
        second.result(timeout=0)
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert caught.value.__notes__ == ["retry"]


def test_reply_and_disconnect_race_settles_once():
    with ThreadPoolExecutor(2) as pool:
        for _ in range(30):
            requests = Requests(lambda _: None, "session")
            future = requests.request("poll")
            callbacks = []
            future.add_done_callback(callbacks.append)
            barrier = Barrier(2)

            def receive(barrier, requests):
                barrier.wait(timeout=2)
                requests.receive({"session": "session", "id": 1, "result": None})

            def disconnect(barrier, requests):
                barrier.wait(timeout=2)
                requests.disconnect()

            a = pool.submit(receive, barrier, requests)
            b = pool.submit(disconnect, barrier, requests)
            a.result(timeout=3)
            b.result(timeout=3)
            error = future.exception(timeout=0)
            assert error is None or isinstance(error, CompanionDisconnected)
            assert callbacks == [future]


def test_unencodable_request_disconnects_and_logs_original_error(caplog):
    from kitshot.platform.pipes import encode

    requests = Requests(encode, "session")
    pending = requests.request("poll")
    invalid = requests.request("poll", payload=object())
    for future in (pending, invalid):
        assert isinstance(future.exception(timeout=0), CompanionDisconnected)
    assert any(
        record.exc_info and isinstance(record.exc_info[1], TypeError) for record in caplog.records
    )
