"""FEAT-013 step 5: the thumbnail cache stays within two generation buckets.

Hits write nothing; misses are admitted by byte length under the cross-process lock; full
generations rotate and retire in bounded chunks, also across crashes, files Windows holds
open and a pre-upgrade flat cache with thousands of entries."""

from __future__ import annotations

import hashlib
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from factories import player
from fastapi.testclient import TestClient
from PIL import Image
from support.portrait_io import portrait_io
from support.web import MINE, client_for, synced

from kitshot.persistence.settings import load_settings
from kitshot.web import thumb_cache
from kitshot.web.thumb_cache import STATE, ThumbCache

KIB = 1024


def name(i: int, size: int | None = 96) -> str:
    key = hashlib.sha1(str(i).encode()).hexdigest()[:20]
    return f"{key}-{size}.webp" if size is not None else f"{key}.png"


def body(i: int, n: int = KIB) -> bytes:
    return (f"{i}:".encode() * n)[:n]


def on_disk(root: Path) -> int:
    """Every byte under the cache root except its own bookkeeping."""
    return sum(
        f.stat().st_size for f in root.rglob("*") if f.is_file() and f.name not in (STATE, ".lock")
    )


def test_hit_reads_one_file_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    cache = ThumbCache(tmp_path / "thumb-cache", bucket_bytes=64 * KIB)
    assert cache.admit(name(1), body(1))
    state = (cache.root / STATE).stat().st_mtime_ns
    fresh = ThumbCache(cache.root, bucket_bytes=64 * KIB)  # another process, first use
    with portrait_io(monkeypatch, tmp_path) as calls:
        assert fresh.get(name(1), lambda: pytest.fail("a hit must not encode")) == body(1)
        assert fresh.get(name(1), lambda: pytest.fail("a hit must not encode")) == body(1)
    # The first use peeks at the counters once; every hit is a single read-only open.
    assert [c for c, _ in calls if c not in ("open",)] == []
    assert sum(1 for _, path in calls if path.name == name(1)) == 2
    assert (cache.root / STATE).stat().st_mtime_ns == state
    assert sorted(p.name for p in cache.root.iterdir()) == [".lock", "g1", STATE]


def test_rotation_retires_the_older_generation_in_chunks(tmp_path: Path) -> None:
    cache = ThumbCache(tmp_path / "c", bucket_bytes=8 * KIB, chunk=4)
    for i in range(8):  # fills g1 exactly
        assert cache.admit(name(i), body(i))
    assert cache.state()["sizes"] == {"1": 8 * KIB}
    assert cache.admit(name(8), body(8))  # g1 becomes previous, g2 current
    assert cache.state()["current"] == 2 and cache.state()["previous"] == 1
    assert cache.get(name(0), lambda: pytest.fail("previous generation still serves")) == body(0)
    for i in range(9, 16):
        assert cache.admit(name(i), body(i))
    # g3 starts: g1 retires and the admission reclaims four of its files at once.
    assert cache.admit(name(16), body(16))
    state = cache.state()
    assert (state["current"], state["previous"], state["retiring"]) == (3, 2, [1])
    assert state["sizes"]["1"] == 4 * KIB and len(list((cache.root / "g1").iterdir())) == 4
    # Until enough is reclaimed the budget holds: misses are served without admission.
    assert on_disk(cache.root) <= 2 * cache.bucket_bytes + KIB
    cache.reclaim()
    assert cache.state()["retiring"] == [] and not (cache.root / "g1").exists()
    assert cache.lookup(name(0)) is None and cache.lookup(name(15)) == body(15)


def test_concurrent_readers_and_writers_stay_within_both_buckets(tmp_path: Path) -> None:
    root = tmp_path / "c"
    caches = [ThumbCache(root, bucket_bytes=16 * KIB, chunk=8) for _ in range(3)]
    stop = threading.Event()
    wrong: list[int] = []

    def read(cache: ThumbCache) -> None:
        while not stop.is_set():
            for i in range(0, 200, 7):
                got = cache.lookup(name(i))
                if got is not None and got != body(i, 900):
                    wrong.append(i)

    def write(cache: ThumbCache, offset: int) -> None:
        for i in range(offset, 200, 3):
            assert cache.get(name(i), lambda i=i: body(i, 900)) == body(i, 900)

    with ThreadPoolExecutor(max_workers=6) as pool:
        readers = [pool.submit(read, c) for c in caches]
        writers = [pool.submit(write, c, k) for k, c in enumerate(caches)]
        for w in writers:
            w.result(timeout=60)
        stop.set()
        for r in readers:
            r.result(timeout=10)
    assert wrong == []
    state = caches[0].state()
    assert state["current"] > 3  # it rotated many times
    for _ in range(10):
        caches[0].reclaim()
    assert on_disk(root) <= 2 * 16 * KIB
    # Counters never under-count what is on disk.
    assert sum(caches[0].state()["sizes"].values()) >= on_disk(root)


def test_oversized_card_bypasses_and_failed_write_releases_its_reservation(
    tmp_path: Path, monkeypatch
) -> None:
    cache = ThumbCache(tmp_path / "c", bucket_bytes=64 * KIB, oversize=16 * KIB)
    card = body(1, 20 * KIB)
    assert cache.get(name(1, None), lambda: card) == card
    assert cache.lookup(name(1, None)) is None and cache.state()["sizes"] == {"1": 0}

    def disk_full(self: Path, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", disk_full)
    assert cache.get(name(2), lambda: body(2)) == body(2)  # still served
    assert cache.state()["sizes"] == {"1": 0}
    assert [p.name for p in (cache.root / "g1").iterdir()] == []


def test_crash_after_reservation_and_lost_state_recover_lazily(tmp_path: Path) -> None:
    root = tmp_path / "c"
    cache = ThumbCache(root, bucket_bytes=8 * KIB, chunk=64)
    for i in range(10):
        cache.admit(name(i), body(i))
    # A crash between the reservation and the rename leaves an over-count and a temp.
    (root / "g2" / f".{name(99)}.dead.part").write_bytes(b"x" * 100)
    # Losing the counters entirely: every folder it cannot vouch for retires unsized.
    (root / STATE).unlink()
    recovered = ThumbCache(root, bucket_bytes=8 * KIB, chunk=64)
    assert recovered.lookup(name(9)) is None  # nothing is trusted before recovery
    assert recovered.admit(name(50), body(50))
    state = recovered.state()
    assert state["current"] == 3 and state["unsized"] == []
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["g3"]
    assert recovered.lookup(name(50)) == body(50)


def test_miss_is_served_directly_while_retirement_lags(tmp_path: Path) -> None:
    cache = ThumbCache(tmp_path / "c", bucket_bytes=4 * KIB, chunk=1)
    for i in range(8):  # g1 and g2 full
        assert cache.admit(name(i), body(i))
    big = body(99, 3 * KIB)
    # Rotation retires g1, but one reclaimed file leaves no room for 3 KiB more.
    assert not cache.admit(name(99), big)
    assert cache.get(name(99), lambda: big) == big
    assert cache.lookup(name(99)) is None
    assert on_disk(cache.root) <= 2 * cache.bucket_bytes
    for _ in range(4):
        cache.reclaim()
    assert cache.admit(name(99), big) and cache.lookup(name(99)) == big


def test_file_held_open_keeps_its_bytes_counted_until_released(tmp_path: Path, monkeypatch) -> None:
    cache = ThumbCache(tmp_path / "c", bucket_bytes=4 * KIB, chunk=64)
    held = cache.root / "g1" / name(0)
    real_unlink = os.unlink

    def sharing_violation(path, *args, **kwargs):
        if Path(path) == held:
            raise PermissionError(13, "The process cannot access the file")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(thumb_cache.os, "unlink", sharing_violation)
    for i in range(12):  # g1 retires when g3 starts
        cache.admit(name(i), body(i))
    state = cache.state()
    assert state["retiring"] == [1] and state["sizes"]["1"] == KIB and held.is_file()
    # Rotation and admission go on; the held file still counts against the budget.
    for i in range(12, 20):
        cache.get(name(i), lambda i=i: body(i))
    assert 1 in cache.state()["retiring"]
    assert sum(cache.state()["sizes"].values()) >= on_disk(cache.root)
    monkeypatch.setattr(thumb_cache.os, "unlink", real_unlink)
    cache.reclaim()
    assert 1 not in cache.state()["retiring"] and not held.exists()


def test_cold_start_retires_thousands_of_legacy_thumbnails_without_a_walk(
    tmp_path: Path, monkeypatch
) -> None:
    legacy = tmp_path / "thumbs"
    legacy.mkdir()
    for i in range(3000):
        (legacy / name(i)).write_bytes(b"legacy")
    cache = ThumbCache(tmp_path / "thumb-cache", legacy=legacy, bucket_bytes=64 * KIB, chunk=64)
    removed: list[str] = []
    real_unlink = os.unlink

    def count(path, *args, **kwargs):
        removed.append(str(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(thumb_cache.os, "unlink", count)
    admissions = 0
    while legacy.exists():
        before = len(removed)
        cache.get(name(10_000 + admissions), lambda n=admissions: body(n, 200))
        assert len(removed) - before <= 64  # each miss does a bounded share
        admissions += 1
        assert admissions < 100
    assert admissions == 3000 // 64 + 1
    assert cache.state()["unsized"] == []
    # From then on the bound holds and an idle hit does nothing else.
    removed.clear()
    for i in range(2000):
        cache.get(name(20_000 + i), lambda i=i: body(i, 300))
    assert on_disk(cache.root) <= 2 * 64 * KIB


def test_pictures_route_serves_thumbnails_and_cards_from_the_bounded_cache(
    config_file: Path,
) -> None:
    db_path = synced(config_file, [player(MINE)])
    data = load_settings(defaults_path=config_file).paths.data_dir
    master = data / "masters" / "portrait.png"
    master.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (150, 200), "blue").save(master)
    legacy = data / "thumbs"
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / f"{'0' * 20}-96.webp").write_bytes(b"old")
    client: TestClient
    with client_for(config_file, db_path) as client:
        first = client.get("/files", params={"path": "masters/portrait.png", "size": 96})
        assert first.status_code == 200 and first.headers["content-type"] == "image/webp"
        with Image.open(io.BytesIO(first.content)) as thumb:
            assert thumb.size == (72, 96)
        again = client.get("/files", params={"path": "masters/portrait.png", "size": 96})
        assert again.content == first.content
    assert not legacy.exists()
    [entry] = (data / "thumb-cache").glob("g*/*.webp")
    assert entry.read_bytes() == first.content


def test_failed_write_whose_temp_survives_keeps_its_reservation(
    tmp_path: Path, monkeypatch
) -> None:
    cache = ThumbCache(tmp_path / "c", bucket_bytes=64 * KIB)
    real_write, real_unlink = Path.write_bytes, Path.unlink

    def half_written(self: Path, data: bytes) -> int:
        real_write(self, data[: len(data) // 2])
        raise OSError(28, "No space left on device")

    def locked(self: Path, *args, **kwargs) -> None:
        if self.name.endswith(".part"):
            raise PermissionError(13, "The process cannot access the file")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_bytes", half_written)
    monkeypatch.setattr(Path, "unlink", locked)
    assert cache.get(name(1), lambda: body(1)) == body(1)
    [temp] = (cache.root / "g1").iterdir()
    # The stray temp stays counted: errors may only over-count.
    assert temp.name.endswith(".part") and cache.state()["sizes"] == {"1": KIB}


def test_held_request_reselects_once_and_only_admits_post_race_bytes(config_file, monkeypatch):
    import re
    from html import unescape

    from support.web import fake_worker

    from kitshot.web.routes import assets

    db_path = synced(config_file, [player(MINE, name="Synthetic")])
    fake_worker(config_file, db_path).step()
    folder = load_settings(defaults_path=config_file).paths.data_dir
    render = assets.render_thumb
    calls = []

    def replace_once(path, *args, **kwargs):
        if not calls:
            new = path.with_name("changed.png")
            Image.new("RGB", (64, 72), "red").save(new)
            new.replace(path)
        calls.append(path)
        return render(path, *args, **kwargs)

    def page_url(client):
        return unescape(
            re.search(r"/pictures/\d+\?size=192&amp;v=t1-[\w.-]+", client.get("/gallery").text)[0]
        )

    with client_for(config_file, db_path) as client:
        held = page_url(client)
        monkeypatch.setattr(assets, "render_thumb", replace_once)
        delivered = client.get(held)
        assert (
            delivered.status_code == 200
            and delivered.headers["cache-control"] == "private, no-cache"
        )
        assert len(calls) == 2
        [entry] = (folder / "thumb-cache").glob("g*/*.webp")
        assert entry.read_bytes() == delivered.content == render(calls[0], 192)
        current = page_url(client)
        assert current != held
        assert client.get(current).content == delivered.content
        assert (
            client.get(held, headers={"If-None-Match": delivered.headers["etag"]}).status_code
            == 304
        )
        assert len(calls) == 2


def test_card_cache_names_include_classic_crop_and_white_studio(tmp_path: Path) -> None:
    from dataclasses import replace

    from kitshot.core.card import NEUTRAL, CardSpec, CardStyle
    from kitshot.web.routes.assets import thumb_name

    source = tmp_path / "synthetic.png"
    Image.new("RGB", (120, 160), "blue").save(source)
    legacy = CardSpec("Synthetic", *NEUTRAL)
    classic = replace(legacy, style=CardStyle.CLASSIC)
    crop = replace(classic, crop_box=(10, 6, 110, 106))
    white = replace(crop, white_studio=True)
    for size in (None, 192, 384):
        names = [
            thumb_name(source, size, card=(spec, "1:1")) for spec in (legacy, classic, crop, white)
        ]
        assert len(set(names)) == 4
        recoloured = replace(classic, body=(100, 20, 40))
        assert thumb_name(source, size, card=(recoloured, "1:1")) == names[1]


def test_card_spec_receives_only_the_matching_selected_crop(tmp_path: Path, monkeypatch) -> None:
    import json
    import sqlite3
    from contextlib import closing

    from kitshot.core.card import NEUTRAL, CardSpec, CardStyle
    from kitshot.web import thumbnail_identity as identity

    master = tmp_path / "v001-pick-a0c1.png"
    Image.new("RGB", (120, 160), "blue").save(master)
    selected = {"attempt": 0, "index": 1, "seed": 7}
    crop = (10, 15, 100, 105)
    check = {
        "passed": True,
        "chosen": selected,
        "candidates": [{**selected, "passed": True, "crop_box": crop}],
    }
    render = {
        "card_style": "classic",
        "crop_box": [0, 0, 80, 80],
        "selected_appearance": {
            "master_path": "masters/v001.png",
            "seed": 5,
            "selection_revision": 1,
        },
    }
    expected = CardSpec("Synthetic", *NEUTRAL, style=CardStyle.CLASSIC, crop_box=crop)
    calls = []

    def resolve(name, club_id, kits, *, published_background, render, mask, master):
        calls.append(json.loads(render))
        assert name == "Synthetic" and published_background == "studio"
        assert mask is None and master.is_file()
        return expected

    monkeypatch.setattr(identity, "card_spec", resolve)
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT 'Synthetic' AS name, NULL AS club_id, 'studio' AS published_background,"
            " ? AS master_path, 1 AS version, 7 AS seed, 2 AS apply_seq,"
            " ? AS render, ? AS check_result",
            (f"masters/{master.name}", json.dumps(render), json.dumps(check)),
        ).fetchone()
        for _ in range(2):
            assert (
                identity.picture_card(row, None, master, None, identity._stamp(master), None)
                == expected
            )
        assert len(calls) == 1 and calls[0]["crop_box"] == list(crop)
        assert "selected_appearance" not in calls[0]
        # A failed or mismatched pick must discard the automatic winner's framing.
        check["candidates"][0]["passed"] = False
        failed = conn.execute(
            "SELECT 'Synthetic' AS name, NULL AS club_id, 'studio' AS published_background,"
            " ? AS master_path, 1 AS version, 7 AS seed, 2 AS apply_seq,"
            " ? AS render, ? AS check_result",
            (f"masters/{master.name}", json.dumps(render), json.dumps(check)),
        ).fetchone()
        assert json.loads(identity.selected_render(failed))["crop_box"] is None
