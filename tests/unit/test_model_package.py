import json
import re
import shutil
import struct
from pathlib import Path

import pytest
from support.paths import ROOT

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.check_model_package import (
        ANIMAGINE_CHANGE,
        PACKAGES,
        check_package,
        file_metadata,
    )

TEMPLATES = ROOT / "scripts" / "model_cards"


def write_weights(path: Path, metadata: dict[str, str]) -> None:
    # One byte of synthetic tensor payload; no model libraries or real weights.
    header = json.dumps(
        {
            "__metadata__": {"kitshot": json.dumps(metadata)},
            "weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00")


def make_stage(tmp_path: Path, model: str) -> tuple[Path, Path]:
    stage = tmp_path / "stage"
    upstream = tmp_path / "upstream"
    stage.mkdir()
    upstream.mkdir()
    package = PACKAGES[model]
    # Synthetic legal text tests the envelope only; real pinned documents need review.
    license_text = f"{package.license_marker}\nSynthetic legal fixture\nAttachment A\n"
    (upstream / "LICENSE").write_text(license_text, encoding="utf-8")
    shutil.copyfile(upstream / "LICENSE", stage / "LICENSE")
    card = (TEMPLATES / model / "README.md").read_text(encoding="utf-8")
    card = re.sub(r"\{\{.*?\}\}", "synthetic example", card)
    (stage / "README.md").write_text(card, encoding="utf-8")

    if package.restricted:
        shutil.copyfile(TEMPLATES / model / "TERMS.md", stage / "TERMS.md")
    for filename, _ in package.changes:
        directory = (stage / filename).parent
        directory.mkdir()
        for part in ("manifest.json", "config.json"):
            (directory / part).write_text('{"synthetic": true}', encoding="utf-8")
        write_weights(stage / filename, file_metadata(model, filename))
    return stage, upstream


@pytest.mark.parametrize("model", PACKAGES)
def test_complete_package(model, tmp_path):
    stage, upstream = make_stage(tmp_path, model)
    assert check_package(model, stage, upstream) == []


@pytest.mark.parametrize("model", PACKAGES)
@pytest.mark.parametrize("extra", ["secret.txt", "weights.bin", ".git", "other.safetensors"])
def test_unexpected_files(model, extra, tmp_path):
    stage, upstream = make_stage(tmp_path, model)
    (stage / extra).touch()
    assert check_package(model, stage, upstream) == [f"unexpected file: {extra}"]


@pytest.mark.parametrize("model", PACKAGES)
def test_missing_card_disclosure(model, tmp_path):
    stage, upstream = make_stage(tmp_path, model)
    card = stage / "README.md"
    change = PACKAGES[model].changes[0][1]
    card.write_text(card.read_text(encoding="utf-8").replace(change, ""), encoding="utf-8")
    assert f"README.md missing: {change}" in check_package(model, stage, upstream)


@pytest.mark.parametrize("model", PACKAGES)
@pytest.mark.parametrize("key", ["source_revision", "changes", "license", "format_version"])
def test_missing_metadata(model, key, tmp_path):
    stage, upstream = make_stage(tmp_path, model)
    filename = PACKAGES[model].changes[0][0]
    metadata = file_metadata(model, filename)
    del metadata[key]
    write_weights(stage / filename, metadata)
    assert f"{filename}: missing or incorrect metadata {key}" in check_package(
        model, stage, upstream
    )


def test_animagine_disclosure_is_explicit():
    assert ANIMAGINE_CHANGE == (
        "junpyungk converted 700 UNet transformer-block Linear weights from FP16 to "
        "per-output-channel INT8 for storage, kept the other UNet weights in FP16 "
        "and did no retraining."
    )


def test_missing_attachment_and_terms(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    for directory in (stage, upstream):
        (directory / "LICENSE").write_text("CreativeML Open RAIL++-M", encoding="utf-8")
    (stage / "TERMS.md").write_text("Terms", encoding="utf-8")
    errors = check_package("animagine", stage, upstream)
    assert "missing Attachment A in LICENSE" in errors
    assert "TERMS.md missing downstream use restrictions" in errors


def test_notice_required_and_verbatim(tmp_path):
    stage, upstream = make_stage(tmp_path, "zimage_turbo")
    (upstream / "NOTICE").write_text("Synthetic copyright notice", encoding="utf-8")
    assert check_package("zimage_turbo", stage, upstream) == ["missing file: NOTICE"]
    (stage / "NOTICE").write_text("Changed notice", encoding="utf-8")
    assert "NOTICE must match the reviewed upstream text verbatim" in check_package(
        "zimage_turbo", stage, upstream
    )
    shutil.copyfile(upstream / "NOTICE", stage / "NOTICE")
    assert check_package("zimage_turbo", stage, upstream) == []


def test_unresolved_template(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    shutil.copyfile(TEMPLATES / "animagine" / "README.md", stage / "README.md")
    assert "README.md contains unresolved template fields" in check_package(
        "animagine", stage, upstream
    )


def test_symlink_rejected(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    (stage / "LICENSE").unlink()
    (stage / "LICENSE").symlink_to(upstream / "LICENSE")
    assert check_package("animagine", stage, upstream) == ["not a regular file: LICENSE"]


def test_truncated_header(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    (stage / "unet/weights.safetensors").write_bytes(struct.pack("<Q", 100) + b"{}")
    assert check_package("animagine", stage, upstream) == [
        "unet/weights.safetensors: truncated safetensors header"
    ]


def test_license_template_cannot_pass_as_reviewed_text(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    for directory in (stage, upstream):
        shutil.copyfile(TEMPLATES / "animagine" / "LICENSE.template", directory / "LICENSE")
    assert "LICENSE contains an unresolved license template" in check_package(
        "animagine", stage, upstream
    )


def test_missing_card_use_restrictions(tmp_path):
    stage, upstream = make_stage(tmp_path, "animagine")
    card = stage / "README.md"
    card.write_text(
        card.read_text(encoding="utf-8").replace("By using or distributing", "When distributing"),
        encoding="utf-8",
    )
    assert "README.md missing downstream use restrictions" in check_package(
        "animagine", stage, upstream
    )


@pytest.mark.parametrize("model", PACKAGES)
def test_reject_empty_loader_or_compatibility(tmp_path, model):
    stage, upstream = make_stage(tmp_path, model)
    path = stage / "README.md"
    card = path.read_text(encoding="utf-8").partition("## Loading example")[0]
    card = re.sub(r"Compatibility:.*", "Compatibility:", card)
    path.write_text(card + "## Loading example\n\n## Next\nOther text", encoding="utf-8")
    errors = check_package(model, stage, upstream)
    assert "README.md missing compatibility statement" in errors
    assert "README.md missing loading example content" in errors
