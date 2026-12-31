from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from PIL import Image

from kitshot.core.kit_values import GameShirt
from kitshot.datasource import kit_packs


def _config(folder: Path, *records: tuple[str, str], mtime: int = 10) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    xml = folder / "config.xml"
    rows = "".join(f'<record from="{source}" to="{target}"/>' for source, target in records)
    xml.write_text(f'<record><list id="maps">{rows}</list></record>', encoding="utf-8")
    os.utime(xml, times=(mtime, mtime))  # Seconds keep distinct stamps on Windows.
    return xml


def _home(club: int) -> str:
    return f"graphics/pictures/team/{club}/kits/home"


def _png(path: Path, colour: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (12, 12), colour).save(path)
    return path


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def test_discovery_precedence_traversal_and_read_only(tmp_path: Path) -> None:
    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    older = graphics / "old"
    newer = graphics / "nested" / "new"
    _config(older, ("older", _home(1)))
    _png(older / "older.png")
    _config(
        newer,
        ("kits/new", _home(1)),
        ("../evil", _home(2)),
        ("C:evil", _home(3)),
        ("linked", _home(4)),
        ("linked-dir/shirt", _home(5)),
        ("kits/new", "graphics/pictures/team/6/kits/away"),
        ("kits/new", "graphics/pictures/team/7/kits/home/extra"),
        ("kits/new.png", _home(8)),
        mtime=20,
    )
    wanted = _png(newer / "kits" / "new.png")
    _png(newer.parent / "evil.png")
    outside = _png(tmp_path / "external" / "shirt.png")
    try:
        (newer / "linked.png").symlink_to(outside)
        (newer / "linked-dir").symlink_to(outside.parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    _config(graphics / "kitshot", ("ours", _home(9)))
    _png(graphics / "kitshot" / "ours.png")
    before = _snapshot(graphics)
    assert kit_packs.scan_kit_packs(graphics, data) == {1: wanted, 8: wanted}
    assert kit_packs.scan_kit_packs(graphics, data) == {1: wanted, 8: wanted}
    assert _snapshot(graphics) == before
    assert (data / "kit-packs" / "index.json").is_file()


def test_incremental_index_and_per_club_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    folder = graphics / "pack"
    _config(folder, ("shirt", _home(1)), ("other", _home(2)))
    shirt = _png(folder / "shirt.png")
    _png(folder / "other.png", "blue")
    calls = []
    hint = GameShirt(1, ((1, 2, 3), (4, 5, 6), (7, 8, 9)))

    def extract(path: Path, db_hint: GameShirt | None) -> dict:
        calls.append((path, db_hint))
        with Image.open(path) as image:
            return {"rgb": list(image.getpixel((0, 0))[:3])}

    def load(version: int = 1, hints: dict | None = None) -> dict:
        return kit_packs.load_pack_shirts(
            graphics,
            data,
            extract=extract,
            encode=dict,
            decode=dict,
            extractor_version=version,
            hints=hints,
        )

    red, blue = {"rgb": [255, 0, 0]}, {"rgb": [0, 0, 255]}
    assert load() == {1: red, 2: blue}
    assert len(calls) == 2
    index = data / "kit-packs" / "index.json"
    original = index.stat().st_mtime_ns

    def no_parse(*args: object) -> dict:
        pytest.fail("unchanged config was reparsed")

    with monkeypatch.context() as patch:
        patch.setattr(kit_packs, "_parse_config", no_parse)
        assert load() == {1: red, 2: blue}
        assert index.stat().st_mtime_ns == original
        assert len(calls) == 2
        info = shirt.stat()
        os.utime(shirt, ns=(info.st_atime_ns, info.st_mtime_ns + 100_000))
        assert load() == {1: red, 2: blue}
        assert calls[-1] == (shirt, None)
        assert len(calls) == 3
        with shirt.open("ab") as stream:
            stream.write(b"extra")
        os.utime(shirt, ns=(info.st_atime_ns, info.st_mtime_ns + 100_000))
        assert load() == {1: red, 2: blue}
        assert len(calls) == 4
        assert load(hints={1: hint}) == {1: red, 2: blue}
        assert calls[-1] == (shirt, hint)
        assert len(calls) == 5
        assert load(2, {1: hint}) == {1: red, 2: blue}
        assert len(calls) == 7
        assert load(2, {1: hint}) == {1: red, 2: blue}
        assert len(calls) == 7
    replacement = _png(folder / "replacement.png", "green")
    _config(folder, ("replacement", _home(1)), ("other", _home(2)), mtime=30)
    assert load(2, {1: hint}) == {1: {"rgb": [0, 128, 0]}, 2: blue}
    assert calls[-1] == (replacement, hint)
    assert len(calls) == 8
    assert not list((data / "kit-packs").glob(".pack-*"))


def test_bad_config_and_png_fall_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    folder = graphics / "good"
    _config(folder, ("shirt", _home(1)), ("oversized", _home(2)))
    _png(folder / "shirt.png")
    (folder / "oversized.png").write_bytes(b"x" * 1024)
    bad = graphics / "bad"
    bad.mkdir()
    (bad / "config.xml").write_text("<broken", encoding="utf-8")
    monkeypatch.setattr(kit_packs, "MAX_PNG_BYTES", 512)
    calls = []

    def reject(path: Path, hint: GameShirt | None) -> None:
        calls.append(path)

    for _ in range(2):
        assert (
            kit_packs.load_pack_shirts(
                graphics, data, extract=reject, encode=dict, decode=dict, extractor_version=1
            )
            == {}
        )
    assert calls == [folder / "shirt.png"]
    assert json.loads((data / "kit-packs" / "1.json").read_text())["shirt"] is None


def test_no_cache_write_under_graphics(tmp_path: Path) -> None:
    graphics = tmp_path / "fm" / "graphics"
    _config(graphics, ("shirt", _home(1)))
    shirt = _png(graphics / "shirt.png")
    before = _snapshot(graphics)
    assert kit_packs.scan_kit_packs(graphics, graphics) == {1: shirt}
    assert _snapshot(graphics) == before
    assert not (graphics / "kit-packs").exists()
    assert kit_packs.scan_kit_packs(graphics, graphics.parent / "data") == {1: shirt}
    assert not (graphics.parent / "data").exists()


def test_config_index_reuses_folders_and_discovers_new_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.datasource import photos

    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    folder = graphics / "pack"
    _config(folder, ("shirt", _home(1)))
    original = _png(folder / "shirt.png")
    assert kit_packs.scan_kit_packs(graphics, data) == {1: original}
    listed = []
    list_folder = photos._list

    def track(path: Path) -> tuple[list[str], str | None]:
        listed.append(path)
        return list_folder(path)

    monkeypatch.setattr(photos, "_list", track)
    assert kit_packs.scan_kit_packs(graphics, data) == {1: original}
    assert listed == []
    other = graphics / "new"
    _config(other, ("shirt", _home(1)), mtime=20)
    newest = _png(other / "shirt.png")
    assert kit_packs.scan_kit_packs(graphics, data) == {1: newest}
    assert listed == [graphics, other]


def test_atomic_index_replacement_failure_preserves_last_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    _config(graphics, ("shirt", _home(1)))
    shirt = _png(graphics / "shirt.png")
    assert kit_packs.scan_kit_packs(graphics, data) == {1: shirt}
    index = data / "kit-packs" / "index.json"
    previous = index.read_bytes()
    _config(graphics, ("shirt", _home(2)), mtime=20)

    def fail_replace(*args: object) -> None:
        raise OSError("synthetic interrupted cache replacement")

    with monkeypatch.context() as patch:
        patch.setattr(kit_packs.os, "replace", fail_replace)
        assert kit_packs.scan_kit_packs(graphics, data) == {2: shirt}
        assert index.read_bytes() == previous
        assert not list(index.parent.glob(".pack-*"))
    assert kit_packs.scan_kit_packs(graphics, data) == {2: shirt}
    assert index.read_bytes() != previous


def test_linked_and_oversized_configs_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graphics = tmp_path / "fm" / "graphics"
    data = tmp_path / "data"
    outside = _config(tmp_path / "outside", ("shirt", _home(1)))
    linked = graphics / "linked"
    linked.mkdir(parents=True)
    _png(linked / "shirt.png")
    try:
        (linked / "config.xml").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    big = graphics / "big"
    config = _config(big, ("shirt", _home(2)))
    _png(big / "shirt.png")
    with config.open("ab") as stream:
        stream.write(b" " * 1024)
    monkeypatch.setattr(kit_packs, "MAX_CONFIG_BYTES", 512)
    assert kit_packs.scan_kit_packs(graphics, data) == {}
