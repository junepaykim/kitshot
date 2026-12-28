"""Offline staging gate for the two compact model repositories.

Compare legal files with a separately reviewed local copy of the pinned upstream
legal documents. This gate checks the publication envelope, not tensor parity.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path

ANIMAGINE_CHANGE = (
    "junpyungk converted 700 UNet transformer-block Linear weights from FP16 to "
    "per-output-channel INT8 for storage, kept the other UNet weights in FP16 "
    "and did no retraining."
)
ZIMAGE_TRANSFORMER_CHANGE = (
    "junpyungk converted 238 transformer Linear weights to NF4 in groups of 64 "
    "after casting to BF16, retaining the other weights in BF16."
)
ZIMAGE_ENCODER_CHANGE = (
    "junpyungk converted 252 Qwen3 decoder Linear weights to per-output-channel "
    "INT8 for storage, retaining the other weights in BF16."
)


@dataclass(frozen=True)
class ModelPackage:
    source_repo: str
    source_revision: str
    author: str
    license_name: str
    license_marker: str
    changes: tuple[tuple[str, str], ...]
    restricted: bool = False


PACKAGES = {
    "zimage_turbo": ModelPackage(
        "Tongyi-MAI/Z-Image-Turbo",
        "f332072aa78be7aecdf3ee76d5c247082da564a6",
        "Tongyi-MAI",
        "apache-2.0",
        "Apache License",
        (
            ("transformer/weights.safetensors", ZIMAGE_TRANSFORMER_CHANGE),
            ("text_encoder/weights.safetensors", ZIMAGE_ENCODER_CHANGE),
        ),
    ),
    "animagine": ModelPackage(
        "cagliostrolab/animagine-xl-4.0",
        "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
        "cagliostrolab",
        "openrail++",
        "CreativeML Open RAIL++-M",
        (("unet/weights.safetensors", ANIMAGINE_CHANGE),),
        restricted=True,
    ),
}

FORMAT_VERSION = "1"
RESTRICTIONS = (
    "Use of this model is subject to the CreativeML Open RAIL++-M license, "
    "including the use restrictions in Attachment A. By using or distributing "
    "the model you agree to these terms. You must notify downstream users of "
    "these restrictions and include them as enforceable provisions in any "
    "agreement governing distribution or use of the model or its derivatives."
)


def file_metadata(model: str, filename: str) -> dict[str, str]:
    """Required safetensors string metadata for the exporter."""
    package = PACKAGES[model]
    return {
        "source_repo": package.source_repo,
        "source_revision": package.source_revision,
        "author": package.author,
        "license": package.license_name,
        "format_version": FORMAT_VERSION,
        "modified_by": "junpyungk",
        "changes": dict(package.changes)[filename],
    }


def _read_metadata(path: Path) -> dict[str, str]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("missing safetensors header")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 100_000_000:
            raise ValueError("invalid safetensors header size")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("truncated safetensors header")
        header = json.loads(raw)
    if not isinstance(header, dict):
        raise TypeError("invalid safetensors header")
    metadata = header.get("__metadata__")
    if not isinstance(metadata, dict):
        raise TypeError("missing safetensors metadata")
    if set(metadata) != {"kitshot"}:
        raise ValueError("expected versioned Kitshot metadata")
    fields = json.loads(metadata["kitshot"])
    if not isinstance(fields, dict):
        raise TypeError("invalid Kitshot metadata")
    return fields


def check_package(model: str, stage: Path, upstream_legal: Path) -> list[str]:
    """Return publication problems. Both directories must contain regular files.

    upstream_legal is a separately reviewed directory containing the verbatim
    upstream LICENSE and, if applicable, NOTICE, including any required attribution.
    """
    package = PACKAGES[model]
    errors: list[str] = []
    required = {"README.md", "LICENSE"}
    components = {Path(name).parent.as_posix() for name, _ in package.changes}
    for component in components:
        required.update(
            f"{component}/{name}"
            for name in ("weights.safetensors", "manifest.json", "config.json")
        )
    if package.restricted:
        required.add("TERMS.md")
    if (upstream_legal / "NOTICE").exists():
        required.add("NOTICE")

    if not stage.is_dir() or stage.is_symlink():
        return ["staging directory must be a real directory"]
    if not upstream_legal.is_dir() or upstream_legal.resolve() == stage.resolve():
        return ["a separate reviewed upstream legal directory is required"]
    actual = set()
    for entry in stage.iterdir():
        if entry.name in components and not entry.is_symlink() and entry.is_dir():
            actual.update(f"{entry.name}/{file.name}" for file in entry.iterdir())
        else:
            actual.add(entry.name)
    errors.extend(f"missing file: {name}" for name in sorted(required - actual))
    errors.extend(f"unexpected file: {name}" for name in sorted(actual - required))
    for name in sorted(actual & required):
        path = stage / name
        if path.is_symlink() or not path.is_file():
            errors.append(f"not a regular file: {name}")
    if errors:
        return errors

    for name in sorted(required & {"LICENSE", "NOTICE"}):
        original = upstream_legal / name
        if original.is_symlink() or not original.is_file():
            errors.append(f"missing reviewed upstream {name}")
        elif not original.stat().st_size or (stage / name).read_bytes() != original.read_bytes():
            errors.append(f"{name} must match the reviewed upstream text verbatim")

    try:
        license_text = (stage / "LICENSE").read_text(encoding="utf-8")
        if "Replace this template" in license_text:
            errors.append("LICENSE contains an unresolved license template")
        if package.license_marker not in license_text:
            errors.append("missing applicable license text")
        if package.restricted and "Attachment A" not in license_text:
            errors.append("missing Attachment A in LICENSE")

        card = (stage / "README.md").read_text(encoding="utf-8")
        disclosures = (
            package.source_repo,
            package.source_revision,
            package.author,
            f"license: {package.license_name}",
            f"Format version: {FORMAT_VERSION}",
            "## Conversion",
            "## Loading example",
            *(change for _, change in package.changes),
        )
        for disclosure in disclosures:
            if disclosure not in card:
                errors.append(f"README.md missing: {disclosure}")
        if not any(
            line.startswith("Compatibility:") and line.partition(":")[2].strip(" .")
            for line in card.splitlines()
        ):
            errors.append("README.md missing compatibility statement")
        example = card.partition("## Loading example")[2].partition("\n## ")[0]
        if not example.strip():
            errors.append("README.md missing loading example content")
        if "{{" in card or "}}" in card:
            errors.append("README.md contains unresolved template fields")
        if package.restricted:
            if RESTRICTIONS not in card:
                errors.append("README.md missing downstream use restrictions")
            if RESTRICTIONS not in (stage / "TERMS.md").read_text(encoding="utf-8"):
                errors.append("TERMS.md missing downstream use restrictions")
        for component in components:
            for filename in ("manifest.json", "config.json"):
                obj = json.loads((stage / component / filename).read_text(encoding="utf-8"))
                if not isinstance(obj, dict) or not obj:
                    errors.append(f"{component}/{filename} must contain a nonempty object")
    except (OSError, ValueError) as exc:
        errors.append(f"invalid supporting files: {exc}")

    for name, _ in package.changes:
        try:
            metadata = _read_metadata(stage / name)
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
            continue
        for key, value in file_metadata(model, name).items():
            if metadata.get(key) != value:
                errors.append(f"{name}: missing or incorrect metadata {key}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PACKAGES)
    parser.add_argument("stage", type=Path)
    parser.add_argument("upstream_legal", type=Path)
    args = parser.parse_args()
    errors = check_package(args.model, args.stage, args.upstream_legal)
    for error in errors:
        print(error)
    if not errors:
        print("Publication envelope checks passed.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
