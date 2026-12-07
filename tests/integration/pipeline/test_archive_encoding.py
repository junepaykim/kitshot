"""Check archive-grade receipts, actual WebP bytes and fail-closed staging."""

from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path

import pytest
from fakes import figure
from PIL import Image

from kitshot.persistence import image_store
from kitshot.pipeline import archive_encoding


def _row(path: Path, proof: dict | None, *, manual: bool = False) -> dict:
    source = "masters/test/17/v001-candidates/" + path.name
    chosen = {"attempt": 0, "index": 1, "seed": 99}
    candidate = {**chosen, "path": source, "passed": True}
    if proof:
        candidate["encoding"] = proof
    check = {"passed": True, "chosen": chosen, "candidates": [candidate]}
    main = "masters/test/17/v001.png"
    if manual:
        check["auto"] = {"attempt": 0, "index": 0, "seed": 12, "master": main}
        main = "masters/test/17/v001-pick-a0c1.png"
    return {"version": 1, "master_path": main, "seed": 99, "check_result": json.dumps(check)}


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("quality", [92, 95])
def test_verified_selected_candidate_copied_without_encoding(
    tmp_path, monkeypatch, manual, quality
):
    path = tmp_path / "masters/test/17/v001-candidates/a0c1-99.webp"
    source = figure()
    with monkeypatch.context() as patch:
        patch.setattr(image_store, "CANDIDATE_WEBP_QUALITY", quality)
        proof = image_store.save_webp(path, source)
    row = _row(path, proof, manual=manual)
    if manual:
        check = json.loads(row["check_result"])
        check["selected"] = check.pop("chosen")
        del check["auto"]
        row["check_result"] = json.dumps(check)
        with Image.open(path) as candidate:
            source = candidate.copy()
    temp = tmp_path / "claim.part"
    monkeypatch.setattr(Image.Image, "save", lambda *a, **kw: pytest.fail("unexpected re-encode"))
    result = archive_encoding.write_archive(temp, source, row, tmp_path, background="studio")
    original = path.read_bytes()
    path.unlink()
    assert temp.read_bytes() == original
    assert result == {
        "quality": quality,
        "reused": True,
        "width": source.width,
        "height": source.height,
        "bytes": len(original),
        "sha256": hashlib.sha256(original).hexdigest(),
    }


@pytest.mark.parametrize(
    "evidence",
    [
        "legacy",
        "quality90",
        "unknown",
        "wrong_size",
        "same_seed_detail",
        "profile",
        "wrong_digest",
        "unselected",
        "conflicting_selections",
        "cutout",
        "gunzo:key",
        "changed_pick",
    ],
)
def test_unproven_candidates_encode_once(tmp_path, monkeypatch, evidence):
    path = tmp_path / "masters/test/17/v001-candidates/a0c1-99.webp"
    source = figure()
    if evidence != "legacy":
        monkeypatch.setattr(image_store, "CANDIDATE_WEBP_QUALITY", 93)
    proof = image_store.save_webp(path, source)
    background = "studio"
    if evidence == "legacy":
        assert proof is None
    elif evidence == "quality90":
        proof["quality"] = 90
    elif evidence == "unknown":
        del proof["encoder"]
    elif evidence == "wrong_size":
        source = source.resize((72, 96))
    elif evidence in {"same_seed_detail", "changed_pick"}:
        source = Image.new("RGB", source.size, "green")
    elif evidence == "wrong_digest":
        path.write_bytes(path.read_bytes() + b"changed")
    elif evidence == "profile":
        source.info["icc_profile"] = b"test ICC profile"
    elif evidence in {"cutout", "gunzo:key"}:
        background = evidence
    row = _row(path, proof, manual=evidence == "changed_pick")
    if evidence in {"unselected", "conflicting_selections"}:
        check = json.loads(row["check_result"])
        if evidence == "conflicting_selections":
            check["selected"] = dict(check["chosen"])
        check["chosen"]["index"] = 0
        row["check_result"] = json.dumps(check)
    writes = []
    pillow_save = Image.Image.save

    def save(image, dest, **options):
        writes.append(options)
        pillow_save(image, dest, **options)

    monkeypatch.setattr(Image.Image, "save", save)
    temp = tmp_path / "claim.part"
    result = archive_encoding.write_archive(temp, source, row, tmp_path, background=background)
    assert writes == [
        {
            "format": "WEBP",
            "quality": 94,
            "method": 4,
            "lossless": False,
            "alpha_quality": 100,
            "exact": True,
            "icc_profile": source.info.get("icc_profile"),
        }
    ]
    assert not result["reused"] and result["quality"] == 94
    with Image.open(temp) as archive:
        archive.load()
        assert archive.size == source.size
        assert archive.info.get("icc_profile") == source.info.get("icc_profile")


def test_alpha_plane_and_colour_profile_survive_at_native_landscape_size(tmp_path):
    source = Image.new("RGBA", (256, 31), (141, 88, 62))
    alpha = bytes(range(256)) * source.height
    source.putalpha(Image.frombytes("L", source.size, alpha))
    source.info["icc_profile"] = b"synthetic profile"
    temp = tmp_path / "claim.part"
    metadata = archive_encoding.write_archive(temp, source, {}, tmp_path, background="cutout")
    with Image.open(temp) as archive:
        archive.load()
        assert archive.format == "WEBP" and archive.n_frames == 1 and archive.size == (256, 31)
        assert archive.getchannel("A").tobytes() == alpha
        assert archive.info["icc_profile"] == source.info["icc_profile"]
    data = temp.read_bytes()
    assert metadata["bytes"] == len(data) and metadata["sha256"] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("failure", ["corrupt", "disk_full", "wrong_alpha", "animated"])
def test_failed_archive_removes_incomplete_temp_and_keeps_source(tmp_path, monkeypatch, failure):
    source = figure().convert("RGBA")
    source.putalpha(128)
    master, temp = tmp_path / "v001.png", tmp_path / "claim.part"
    source.save(master)
    original = master.read_bytes()
    save = Image.Image.save

    def inject(image, dest, **options):
        if failure == "corrupt":
            dest.write(b"RIFF truncated")
        elif failure == "disk_full":
            dest.write(b"partial")
            raise OSError(errno.ENOSPC, "No space left on device")
        elif failure == "wrong_alpha":
            save(image.convert("RGB"), dest, **options)
        else:
            save(
                image, dest, save_all=True, append_images=[Image.new("RGBA", image.size)], **options
            )

    monkeypatch.setattr(Image.Image, "save", inject)
    with pytest.raises((ValueError, OSError)) as caught:
        archive_encoding.write_archive(temp, source, {}, tmp_path, background="cutout")
    if failure == "disk_full":
        assert caught.value.errno == errno.ENOSPC
    assert not temp.exists() and master.read_bytes() == original
