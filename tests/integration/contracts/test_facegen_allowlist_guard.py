# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Keep the database filename, seed namespace and PNG metadata key compatible."""

from __future__ import annotations

from support.paths import ROOT

STRICT_FACEGEN_ALLOWLIST = True

# Match complete lines within their owning files. The PNG key must survive on both sides.
REQUIRED_ANCHORS = {
    ("src/kitshot/core/settings_values.py", 'return self.data_dir / "facegen.db"'),
    ("src/kitshot/core/traits.py", r'text = "\x1f".join(str(p) for p in ("facegen", *parts))'),
    ("src/kitshot/persistence/image_store.py", 'info.add_text("facegen", json.dumps(meta))'),
    ("src/kitshot/persistence/image_checks.py", 'meta = json_record(picture.info.get("facegen"))'),
}

# These comments may disappear. AppId and UsePreviousAppDir contain no legacy name.
ALLOWED_COMMENTS = {
    # W5 doc closeout (08-closeout.md) will remove these two lines.
    (
        "src/kitshot/AGENTS.md",
        "- `src/facegen/` (beside this package) holds only `facegen.cli` and `python -m",
    ),
    (
        "src/kitshot/AGENTS.md",
        "facegen.desktop`, which forward here: copies updated in place keep a 0.1.x uninstaller",
    ),
    (
        "installer/kitshot.iss",
        (
            "; writable (not Program Files). A copy installed before Phase 17o stays in "
            r"%LOCALAPPDATA%\facegen"
        ),
    ),
    ("installer/kitshot.iss", r"; Phase 17o was {localappdata}\facegen."),
}


def test_facegen_references_are_limited_to_the_compatibility_anchors() -> None:
    remaining = REQUIRED_ANCHORS | ALLOWED_COMMENTS
    unexpected = []
    files = [*(ROOT / "src").rglob("*"), *(ROOT / "installer").rglob("*"), ROOT / "pyproject.toml"]
    for path in sorted(files):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if "facegen" in relative.lower():
            unexpected.append(relative)
        for number, raw in enumerate(path.read_bytes().splitlines(), start=1):
            if b"facegen" not in raw.lower():
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            entry = (relative, line)
            if entry in remaining:
                remaining.remove(entry)
            else:
                unexpected.append(f"{relative}:{number}: {line}")

    missing = sorted(remaining & REQUIRED_ANCHORS)
    assert not missing, f"Missing facegen compatibility anchors: {missing}"
    if STRICT_FACEGEN_ALLOWLIST:
        assert not unexpected, "Unexpected facegen references:\n" + "\n".join(unexpected)


def test_installer_preserves_the_installation_identity_and_directory() -> None:
    script = (ROOT / "installer/kitshot.iss").read_text(encoding="utf-8-sig")
    setup = script.split("[Setup]", 1)[1].split("\n[", 1)[0].splitlines()
    assert "AppId={{328123DD-8BAD-4773-B1A0-9BC0E40350F2}" in setup
    assert "UsePreviousAppDir=yes" in setup
