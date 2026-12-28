# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Refactoring guards (Wave 0): sheets, seeds and prompts are the same in any process, the
core loads nothing but the standard library and itself, and only the save adapter imports
fmsave, which stays pinned exactly.

The golden digest covers a fixed matrix: 3 models x 2 genders x 6 roles x versions 1
(face framing) and 8 (varied framing) x with and without FM's hair, skin, nation and
personality. A change to it means every existing career would draw different people.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from support.paths import ROOT

from kitshot.platform import procs

SOURCE = ROOT / "src"
CORE = SOURCE / "kitshot" / "core"

GOLDEN_SHA256 = "754691a3d9fc0d70409144fc9db32286779af9e6fa60de85ca1b12aba419fcbf"
"""The canonical JSON of the matrix, measured at 13e0b96 before any refactoring; updated with
the user's approval on 2026-12-01 for the photo women's sentence prompt (woman_photo.py),
which changed the 48 photo-women cases only, on 2026-12-07 for Animagine tag hygiene
phase 1, which changed the 48 Animagine positives and the open-collar outfit's tag summary
(sheets, seeds, poses, negatives and photo prompts identical), and again on 2026-12-07 for
FEAT-016 portrait tuning: "soccer" wording, no "cropped" in the negatives, anime freckles and
hair projection, the hair cut weights and texture set, and the journalist prop weights; and
for FEAT-017 (ticket of 2026-12-07): "athlete" and garment wording, seed-derived face
structure, Animagine's thick eyebrows, no ball for an illustrated keeper and a rarer V sign
on Z-Image-Turbo; and with the user's approval on 2026-12-08 for FEAT-020 media portraits
(upper-body standing shot, notebook with pen, journalist props with a separate press pass,
active-voice held props), which changed the 12 journalist cases only (positive and wear).
BUG-041 (2026-12-12): of 144 cases, only HOME "white collar" became "white trim" in
12 Animagine positives (8 player, 4 manager) and 12 model-independent manager wear
summaries (4 per model). Photo prompts, negatives, sheets, seeds, poses and backdrops
were identical.
BUG-042 (2026-12-13): the per-case audit confirmed separated stripe and colour tags in 4
Animagine player positives, earlier clothing in all 96 photo positives (8 also use "sports
shirt"), and the added terms in all 48 RealVisXL negatives. The audit preserved the other
prompt text, sheets, seeds, wear summaries, poses, and backdrops across all 144 cases.
Z-Image-Turbo negatives stayed empty.
BUG-045 (2026-12-14): the 144-case audit against c9ee543 found changes only in the
negative field of all 48 Animagine and 48 RealVisXL cases. Positive prompts, both
sheets and their traits, seeds, wear, poses and backdrops match byte for byte.
All 48 Z-Image-Turbo cases match in full, including the empty negatives."""
GOLDEN_CASES = 144

ONLY_CORE = """
import importlib.abc
import sys

class OnlyCore(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split('.')[0]
        if top in sys.stdlib_module_names or top == '__future__':
            return None
        if fullname in ('kitshot', 'kitshot.core') or fullname.startswith('kitshot.core.'):
            return None
        raise AssertionError('core loaded ' + fullname)

sys.meta_path.insert(0, OnlyCore())
"""

GOLDEN = (
    ONLY_CORE
    + """
import dataclasses
import json
from datetime import date

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.records import Personality, is_first_team_manager
from kitshot.core.settings_values import IMAGE_MODELS, MAN, WOMAN
from kitshot.core.shoot import DEFAULT_BACKDROP, HAIR_FAMILIES, clothes_families, pick_backdrop, shoot_for
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import pick_pose, picture_seed, sample_sheet
from kitshot.core.wardrobe import media_pose, outfit_for

HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
KEEPER = Kit(("green",), shorts="green", gloves="black", goalkeeper=True)
GAME_DATE = date(2027, 1, 15)
PERSONALITY = Personality(14, 18, 6, 12, 19, 9, 4, 15)
# role: (unique ID, age, wording, staff job, media role)
ROLES = {
    "player": (2002064401, 17, "W02", None, None),
    "goalkeeper": (2002064402, 24, "W06", None, None),
    "manager": (2002064403, 52, "W10", "Manager", None),
    "coach": (2002064404, 44, "W09", "First Team Coach", None),
    "journalist": (2002064405, 35, "W08", None, "journalist"),
    "press officer": (2002064406, 40, "W08", None, "press officer"),
}

cases = []
# Keep the digest's original row order independent of the Settings selector.
canonical_models = ("realvis", "zimage_turbo", "animagine")
assert set(IMAGE_MODELS) == set(canonical_models)
for model in canonical_models:
    for gender in (WOMAN, MAN):
        for role, (uid, age, wording, job, media) in ROLES.items():
            for version, framing in ((1, "face"), (8, "varied")):
                for fm in (False, True):
                    hair, skin = (11, 12) if fm else (None, None)
                    personality = PERSONALITY if fm else None
                    sheet = sample_sheet(
                        "golden-career", uid, version, height_cm=183, strength=13,
                        personality=personality, manager=is_first_team_manager(job),
                        fm_hair_colour=hair, fm_skin_tone=skin,
                    )
                    man = None
                    if gender == MAN:
                        man = sample_man_sheet(
                            "golden-career", uid, version, nation=5 if fm else None,
                            personality=personality, fm_hair_colour=hair, fm_skin_tone=skin,
                        )
                    if job or media:
                        wear = outfit_for(HOME, media or job, age, sheet.base_seed, version)
                        if media or is_first_team_manager(job):
                            pose = media_pose(wear, sheet.base_seed, version)
                        else:
                            pose = pick_pose(sheet.base_seed, version)
                        backdrop = DEFAULT_BACKDROP
                        if framing == "varied":
                            avoid = clothes_families(HOME) | HAIR_FAMILIES.get(sheet.hair_colour, frozenset())
                            backdrop = pick_backdrop(sheet.base_seed, version, avoid)
                    else:
                        kit = KEEPER if role == "goalkeeper" else HOME
                        shoot = shoot_for(
                            kit, shoot_hair(sheet, man, age), sheet.base_seed, version,
                            home=HOME, age=age, game_date=GAME_DATE,
                        )
                        wear, pose, backdrop = shoot.wear, shoot.pose, shoot.backdrop
                    if framing == "face":
                        pose = ""
                    prompt = portrait_prompt(
                        model, gender, sheet=sheet, man=man, wording=wording, age=age,
                        wear=wear, pose=pose, backdrop=backdrop, framing=framing,
                        image_version=version,
                    )
                    cases.append({
                        "case": [model, gender, role, version, fm],
                        "sheet": dataclasses.asdict(sheet),
                        "man": man.to_json() if man else None,
                        "wear": wear.describe(),
                        "pose": pose if isinstance(pose, str) else pose.describe(),
                        "backdrop": backdrop.describe(),
                        "seeds": [picture_seed(sheet.base_seed, version, a, c) for a, c in ((0, 0), (1, 2), (9, 9))],
                        "positive": prompt.positive,
                        "negative": prompt.negative,
                    })
print(json.dumps(cases, sort_keys=True, ensure_ascii=True))
"""
)


def _run(script: str, cwd: Path, **env: str) -> str:
    result = procs.run_quiet(
        [sys.executable, "-B", "-S", "-c", script],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(SOURCE), **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_sheets_seeds_and_prompts_match_the_golden_digest(tmp_path: Path) -> None:
    one = _run(GOLDEN, tmp_path, PYTHONHASHSEED="1", LC_ALL="C")
    two = _run(GOLDEN, tmp_path, PYTHONHASHSEED="99991", LC_ALL="C.UTF-8")
    assert one == two
    cases = json.loads(one)
    assert len(cases) == GOLDEN_CASES
    assert len({json.dumps(c["case"]) for c in cases}) == GOLDEN_CASES
    assert all(c["positive"] for c in cases)
    # The model drawing without guidance stores no negative prompt (core/style.py).
    assert {bool(c["negative"]) for c in cases if c["case"][0] == "zimage_turbo"} == {False}
    assert hashlib.sha256(one.strip().encode("ascii")).hexdigest() == GOLDEN_SHA256


def test_photo_clothing_prefixes_match_the_measured_first_sdxl_chunk(tmp_path: Path) -> None:
    """Both RealVisXL V5.0 CLIP tokenizers at ac93e0dd measured the same ends for these
    96 prompts, excluding BOS and EOS. Pin the case, text and token end together so
    CI can check the measured first-chunk coverage without a model cache.
    """
    # Each row follows the golden matrix's role, version, and FM-value order.
    token_ends_by_group = {
        ("realvis", "woman"): (58, 58, 50, 53, 48, 48, 41, 44, 54, 54, 51, 54, 58, 61, 50, 53, 58, 61, 44, 47, 55, 58, 58, 61),
        ("realvis", "man"): (55, 57, 49, 52, 47, 50, 40, 43, 50, 53, 50, 53, 57, 60, 49, 52, 59, 60, 43, 46, 54, 57, 57, 60),
        ("zimage_turbo", "woman"): (58, 58, 50, 53, 48, 48, 41, 44, 54, 54, 51, 54, 58, 61, 50, 53, 58, 61, 44, 47, 55, 58, 58, 61),
        ("zimage_turbo", "man"): (55, 57, 49, 52, 47, 50, 40, 43, 50, 53, 50, 53, 57, 60, 49, 52, 59, 60, 43, 46, 54, 57, 57, 60),
    }  # fmt: skip
    cases = json.loads(_run(GOLDEN, tmp_path))
    groups = {group: iter(ends) for group, ends in token_ends_by_group.items()}
    measured = []
    for row in cases:
        case = row["case"]
        group = tuple(case[:2])
        if group in groups:
            through_clothing, end, _ = row["positive"].partition(", fully clothed. ")
            assert end, case
            token_end = next(groups[group])
            assert 1 <= token_end <= 75, (case, token_end)
            measured.append([case, through_clothing + end.rstrip(), token_end])
    assert len(measured) == 96
    assert all(next(ends, None) is None for ends in groups.values())
    measured_text = json.dumps(measured, ensure_ascii=True).encode("ascii")
    assert hashlib.sha256(measured_text).hexdigest() == (
        "7698ee1275c0cdb359b0953329347d8a67d0701ac9329a7d85e162e52df7d32b"
    ), "Remeasure the changed photo prefixes with both RealVisXL CLIP tokenizers."


def test_every_core_module_loads_only_the_standard_library_and_core(tmp_path: Path) -> None:
    modules = sorted(p.stem for p in CORE.glob("*.py") if p.stem != "__init__")
    assert len(modules) >= 25
    script = ONLY_CORE + "".join(f"import kitshot.core.{m}\n" for m in modules)
    _run(script, tmp_path)


def test_only_the_save_adapter_imports_fmsave() -> None:
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            if any(n == "fmsave" or n.startswith("fmsave.") for n in names):
                found.append(path.relative_to(SOURCE).as_posix())
    assert found and set(found) == {"kitshot/datasource/fmsave_source.py"}


def test_fmsave_is_pinned_exactly_and_installed_at_the_pin() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins = [d for d in project["project"]["dependencies"] if re.match(r"fmsave\b", d)]
    assert len(pins) == 1
    match = re.fullmatch(r"fmsave==(\d+\.\d+\.\d+)", pins[0])
    assert match is not None, pins[0]
    assert metadata.version("fmsave") == match[1]
