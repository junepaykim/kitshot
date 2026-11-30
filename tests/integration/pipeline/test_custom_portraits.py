from __future__ import annotations

import io
import random
import sqlite3
import sys
from pathlib import Path
from subprocess import CompletedProcess
from xml.etree import ElementTree

import pytest
from PIL import Image

from kitshot.persistence import publication
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import custom_portraits, publish
from kitshot.pipeline.custom_portraits import (
    CustomPortraitError,
    PublicationPendingError,
    clear_portrait,
    normalize_picture,
    set_portrait,
)
from kitshot.platform.procs import run_quiet


def picture_bytes(im: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kwargs)
    return buf.getvalue()


def add_career(conn: sqlite3.Connection, i: int) -> None:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (?, ?, 'Club', '[]', '', '')",
        (i, f"c{i}"),
    )


def mapped_paths(root: Path, uid: int) -> list[Path]:
    paths = []
    for config in root.rglob("config.xml"):
        for record in ElementTree.parse(config).findall(".//record"):
            if record.attrib.get("to") in (
                f"graphics/pictures/person/{uid}/portrait",
                f"graphics/pictures/person/r-{uid}/portrait",
            ):
                paths.append(config.parent / f"{record.attrib['from']}.png")
    return paths


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP", "PNG"])
def test_normalized_picture_centers_and_orients_the_crop(fmt: str) -> None:
    source = Image.new("RGB", (60, 30), "black")
    source.paste((255, 0, 0), (15, 0, 30, 30))
    source.paste((0, 0, 255), (30, 0, 45, 30))
    exif = Image.Exif()
    exif[274] = 6
    data = normalize_picture(picture_bytes(source, fmt, exif=exif))
    with Image.open(io.BytesIO(data)) as result:
        assert result.size == (512, 512) and result.format == "PNG"
        assert not result.getexif()
        assert result.getpixel((256, 90))[0] > 240
        assert result.getpixel((256, 422))[2] > 240


def test_background_removal_preserves_source_transparency(monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = Image.new("L", (512, 512), 128)
    alpha.paste(0, (0, 0, 256, 512))
    png = picture_bytes(Image.new("RGBA", (4, 4), (10, 20, 30, 128)))
    monkeypatch.setattr(
        custom_portraits,
        "run_quiet",
        lambda *a, **kw: CompletedProcess([], 0, picture_bytes(alpha), b""),
    )
    with Image.open(io.BytesIO(normalize_picture(png, remove_background=True))) as got:
        assert got.getpixel((10, 30))[3] == 0
        assert got.getpixel((400, 100))[3] == 64


def test_cutout_child_round_trips_binary_image_over_windows_and_posix_pipes() -> None:
    # PNG data larger than a pipe buffer includes CR/LF and DOS text EOF bytes.
    original = Image.frombytes("L", (512, 512), random.Random(23).randbytes(512 * 512))
    result = run_quiet(
        [
            sys.executable,
            "-c",
            (
                "from kitshot.render import cutout\n"
                "cutout.create_masker = lambda *a, **k: lambda im: im.convert('L')\n"
                "raise SystemExit(cutout._custom_mask())"
            ),
        ],
        timeout=30,
        capture_output=True,
        input=picture_bytes(original.convert("RGB")),
    )
    assert result.returncode == 0, result.stderr
    with Image.open(io.BytesIO(result.stdout)) as mask:
        assert mask.tobytes() == original.tobytes()


def test_missing_cutout_weights_and_bad_input_are_rejected(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    png = picture_bytes(Image.new("RGB", (3, 2)))
    with pytest.raises(CustomPortraitError, match="model_unavailable"):
        normalize_picture(png, remove_background=True)
    with pytest.raises(CustomPortraitError, match="invalid_image"):
        normalize_picture(b"not a picture")
    monkeypatch.setattr(custom_portraits, "MAX_PIXELS", 5)
    with pytest.raises(CustomPortraitError, match="too_large"):
        normalize_picture(png)


def test_register_replace_clear_preserves_ai_history_and_external_pack(
    conn: sqlite3.Connection, config_file: Path, tmp_path: Path
) -> None:
    s = load_settings(defaults_path=config_file)
    root = tmp_path / "fm/graphics/kitshot"
    add_career(conn, 1)
    master = tmp_path / "master.png"
    Image.new("RGB", (30, 40), "blue").save(master)
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, model, prompt,"
        " negative_prompt, seed, master_path, is_current, created_at, check_result)"
        " VALUES (1,42,1,'initial','c','m','p','n',1,?,1,'','{\"passed\":true}')",
        (str(master),),
    )
    publish.publish_active(conn, s)
    old_path, alias = mapped_paths(root, 42)
    assert alias == old_path
    old = old_path.read_bytes()
    external = root.parent / "other/config.xml"
    external.parent.mkdir()
    external.write_text(publish.config_xml([42]))
    previous = None
    for color in ("red", "green"):
        png = normalize_picture(picture_bytes(Image.new("RGB", (4, 3), color)))
        set_portrait(conn, s, 1, 42, png)
        custom_path, alias = mapped_paths(root, 42)
        assert alias == custom_path and custom_path.parent.name == publish.CUSTOM_PACK
        assert custom_path.read_bytes() == png
        if previous:
            assert not previous.exists()
        previous = custom_path
        assert not publish.publish_active(conn, s).changed
        custom_path.unlink()
        assert publish.publish_active(conn, s).written == 1 and custom_path.read_bytes() == png
    clear_portrait(conn, s, 1, 42)
    assert mapped_paths(root, 42) == [old_path, old_path]
    assert old_path.read_bytes() == old
    assert not previous.exists()
    assert conn.execute("SELECT is_current FROM images").fetchone()[0] == 1
    assert external.read_text() == publish.config_xml([42])


def test_unknown_uid_is_durable_and_career_scoped_after_publish_failure(
    conn: sqlite3.Connection,
    config_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = load_settings(defaults_path=config_file)
    root = tmp_path / "fm/graphics/kitshot"
    add_career(conn, 1)
    png = normalize_picture(picture_bytes(Image.new("RGB", (2, 2))))
    with monkeypatch.context() as m:

        def no_disk(path, data):
            assert path.suffix == ".png" and not conn.in_transaction
            raise OSError("disk full")

        m.setattr(publish, "_write_atomic", no_disk)
        with pytest.raises(PublicationPendingError, match="disk full"):
            set_portrait(conn, s, 1, 42, png)
    assert publication.pending(conn)
    publish.publish_active(conn, s)
    assert len(mapped_paths(root, 42)) == 2 and not publication.pending(conn)
    add_career(conn, 2)
    publish.publish_active(conn, s)
    assert not mapped_paths(root, 42)
    with pytest.raises(CustomPortraitError, match="career_changed"):
        clear_portrait(conn, s, 1, 42)
    conn.execute("UPDATE careers SET last_save_mtime=20 WHERE id=1")
    publish.publish_active(conn, s)
    assert len(mapped_paths(root, 42)) == 2
    clear_portrait(conn, s, 1, 42)
    clear_portrait(conn, s, 1, 42)
    assert not mapped_paths(root, 42)
