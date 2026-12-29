"""Offline validation tests for the FEAT-043 Z-Image-Turbo portrait research harness."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from support.paths import ROOT

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_prompt import assemble as manager_assemble
from kitshot.core.settings_values import MAN, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, KitLook
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_sheet


def _load_study_module() -> ModuleType:
    name = "zimage_portrait_study"
    if name in sys.modules:
        return sys.modules[name]
    script_path = ROOT / "scripts" / "spikes" / "zimage_portrait_study.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_run_manifest_is_deterministic_complete_and_safe(tmp_path: Path) -> None:
    study = _load_study_module()
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    assert study.main(["--dry-run", "--out", str(out_a)]) == 0
    assert study.main(["--dry-run", "--out", str(out_b)]) == 0

    data_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    data_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert data_a["manifest_sha256"] == data_b["manifest_sha256"]
    assert data_a["items"] == data_b["items"]
    assert data_a["total_renders"] == 128
    assert data_a["manifest_sha256"] == (
        "fe2ea072f15460706e2215c575238422affa49c253c13f8611b607d930b0ef95"
    )

    # AC1 cohort thresholds.
    assert 35 <= data_a["unique_male_identities"] <= 42
    assert 6 <= data_a["female_regional_slice_count"] <= 8
    assert data_a["case_counts"]["continuity"] >= 6
    assert data_a["case_counts"]["studio"] >= 3
    assert data_a["case_counts"]["ranking"] >= 12

    arms_present = {row["arm"] for row in data_a["items"]}
    assert arms_present == {
        "control",
        "f1_narrative",
        "f1_cloth_first",
        "f2_editorial",
        "f3_body_coupled",
        "f4_female_region",
        "f5_combined",
    }
    assert {row["framing"] for row in data_a["items"]} == {"face", "varied"}
    assert {row["aspect"] for row in data_a["items"]} == {"1:1", "3:4"}
    assert {row["face_realism"] for row in data_a["items"]} == {"realistic", "standard"}

    for arm, stats in data_a["arm_summary"].items():
        assert stats["audit_failures"] == 0, f"{arm} failed audit"
        assert stats["over_512"] == 0, f"{arm} exceeded 512 Qwen3 tokens"


def test_body_coupling_fixes_clashes_and_respects_guards() -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    by_key = {f"{it.case.case_id}__{it.arm}": it for it in items}

    # Clash Fix #1: 196cm/Str18 CB rolled 'lanky' in 1.2.0 Control, fixed in F3.
    c01_ctrl = by_key["C01_clash_tall_musc_cb__control"]
    c01_f3 = by_key["C01_clash_tall_musc_cb__f3_body_coupled"]
    assert "lanky" in c01_ctrl.prompt.positive
    assert "lanky" not in c01_f3.prompt.positive
    assert "tall, broad-shouldered, powerfully built" in c01_f3.prompt.positive
    assert "196" not in c01_f3.prompt.positive

    # Clash Fix #2: 167cm/Str3 winger rolled 'stocky' in 1.2.0 Control, fixed in F3.
    c02_ctrl = by_key["C02_clash_short_slim_wing__control"]
    c02_f3 = by_key["C02_clash_short_slim_wing__f3_body_coupled"]
    assert "stocky" in c02_ctrl.prompt.positive
    assert "stocky" not in c02_f3.prompt.positive
    assert "compact, slight, narrow-shouldered" in c02_f3.prompt.positive

    # Youth (<19) build guard and banned_traits=('muscular',) guard.
    c06_f3 = by_key["C06_youth17_tall_musc__f3_body_coupled"]
    assert "stocky" not in c06_f3.prompt.positive
    assert "jaw" not in c06_f3.prompt.positive.lower()

    c07_f3 = by_key["C07_banned_muscular_club__f3_body_coupled"]
    assert "muscular" not in c07_f3.prompt.positive.lower()
    assert "broad-shouldered" not in c07_f3.prompt.positive.lower()
    assert "stocky" not in c07_f3.prompt.positive.lower()


@pytest.mark.parametrize("tier, forbidden", [("distinctive", "hollow"), ("characterful", "gaunt")])
@pytest.mark.parametrize("body_bias", ["slim", "neutral"])
def test_youth_contours_preserve_safe_draws(tier: str, forbidden: str, body_bias: str) -> None:
    study = _load_study_module()
    realism = study.FaceRealism(tier=tier)
    restricted_draws = 0
    for seed in range(100):
        adult = study.select_combinatorial_anatomy(
            seed, male=True, age=19, realism=realism, body_bias=body_bias
        )
        youth = study.select_combinatorial_anatomy(
            seed, male=True, age=18, realism=realism, body_bias=body_bias
        )
        assert youth.axes["contour"] not in ("hollow", "gaunt")
        assert all("hollow-cheeked" not in cue and "gaunt" not in cue for cue in youth.cues)
        if adult.axes["contour"] == forbidden:
            restricted_draws += 1
        else:
            assert youth.axes["contour"] == adult.axes["contour"]
    assert restricted_draws > 0


def test_seed_separation_female_region_and_studio_verbatim() -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    by_key = {f"{it.case.case_id}__{it.arm}": it for it in items}

    # Continuity series D02 keeps identical base_seed anatomy axes across v1, v2, v3 while lighting varies.
    d02a = by_key["D02a_kit_esp_v1_stripes__f5_combined"]
    d02b = by_key["D02b_kit_esp_v2_hoops__f5_combined"]
    d02c = by_key["D02c_kit_esp_v3_jacket__f5_combined"]
    assert d02a.meta["anatomy_axes"] == d02b.meta["anatomy_axes"] == d02c.meta["anatomy_axes"]
    assert len({d02a.meta["lighting_id"], d02b.meta["lighting_id"], d02c.meta["lighting_id"]}) >= 2

    # Aging series D01 evolves smoothly across 17 -> 24 -> 33.
    d01_17 = by_key["D01a_aging_eng_17__f5_combined"]
    d01_24 = by_key["D01b_aging_eng_24__f5_combined"]
    d01_33 = by_key["D01c_aging_eng_33__f5_combined"]
    assert "fresh, youthful" in d01_17.prompt.positive
    assert "beard" not in d01_17.prompt.positive.lower()
    assert "short trimmed beard" in d01_24.prompt.positive
    assert "greying naturally at the temples" in d01_33.prompt.positive

    # Female regional de-biasing adds European heritage on England and retains East Asian on Korea.
    f01_ctrl = by_key["F01_woman_eng22_fair__control"]
    f01_f4 = by_key["F01_woman_eng22_fair__f4_female_region"]
    assert "European" not in f01_ctrl.prompt.positive
    assert "Northern European" in f01_f4.prompt.positive
    assert "bare, unretouched skin with no makeup" in f01_f4.prompt.positive

    f07_f4 = by_key["F07_woman_kor21_eastasian__f4_female_region"]
    assert "East Asian" in f07_f4.prompt.positive

    # Studio custom Korean/English text stays 100% verbatim.
    s03 = by_key["S03_studio_custom_ko_en__f5_combined"]
    assert s03.case.custom_appearance is not None
    assert s03.case.custom_outfit is not None
    assert s03.case.custom_appearance in s03.prompt.positive
    assert s03.case.custom_outfit in s03.prompt.positive


def test_study_harness_does_not_mutate_production_prompts() -> None:
    sheet = sample_sheet("prod-check-43", 42, 1, palette_mode="faithful")
    man = sample_man_sheet("prod-check-43", 42, 1, nation=765, palette_mode="faithful")
    kit = KitLook(Kit(("red", "white"), "stripes", trim="black"), "short sleeves")
    before = portrait_prompt(
        "zimage_turbo",
        MAN,
        sheet=sheet,
        man=man,
        wording="W07",
        age=24,
        wear=kit,
        pose="",
        backdrop=DEFAULT_BACKDROP,
        framing="face",
        face_realism="realistic",
    )
    style = StyleSettings(model="zimage_turbo", framing="face", face_realism="realistic")
    before_studio = manager_assemble(
        style, "man", "40 years old, fair skin", "navy suit", model_key="zimage_turbo"
    )

    study = _load_study_module()
    items = study.prepare_manifest()
    rows = [
        [
            i.case.case_id,
            i.arm,
            i.prompt.positive,
            i.prompt.negative,
            i.seed,
            i.shot.context(),
            i.backdrop.describe(),
        ]
        for i in items
    ]
    assert len(rows) == 128
    assert (
        hashlib.sha256(json.dumps(rows, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
        == "3aed5694c581f8309f093a928a5d7a6ca7189c3f145d5272ec3799cd1090daf5"
    )

    after = portrait_prompt(
        "zimage_turbo",
        MAN,
        sheet=sheet,
        man=man,
        wording="W07",
        age=24,
        wear=kit,
        pose="",
        backdrop=DEFAULT_BACKDROP,
        framing="face",
        face_realism="realistic",
    )
    after_studio = manager_assemble(
        style, "man", "40 years old, fair skin", "navy suit", model_key="zimage_turbo"
    )
    assert before == after
    assert before_studio == after_studio
    assert before is not None and "An unretouched editorial" in before.positive


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        (" A weak receding chin.", "forbidden phrase"),
        (" Blotchy skin.", "forbidden phrase"),
        (" Acne scars.", "forbidden phrase"),
        (" Overweight.", "forbidden phrase"),
        (" Football.", "forbidden phrase"),
        (" Soccer player.", "forbidden phrase"),
        (" 192 cm tall.", "forbidden phrase"),
        (" Shirtless.", "forbidden phrase"),
        (" A heavy, squared jaw.", "youth (<19)"),
        (" Stocky.", "youth (<19)"),
        (" Hollow-cheeked.", "youth (<19)"),
        (" Gaunt.", "youth (<19)"),
        (" A full beard.", "minor (<18)"),
    ],
)
def test_negative_prompt_audits(suffix: str, expected: str) -> None:
    study = _load_study_module()
    item = next(
        i
        for i in study.prepare_manifest()
        if i.case.case_id.startswith("C06") and i.arm == "f3_body_coupled"
    )
    prompt = study.Prompt(item.prompt.positive + suffix, "")
    assert any(
        expected in issue
        for issue in study.audit_prompt(prompt, item.case, arm=item.arm, man=item.man)
    )


def test_control_only_build_audit_exemptions(capsys: pytest.CaptureFixture[str]) -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    for prefix, cue, expected in (
        ("C06", "Stocky", "forbidden stocky"),
        ("C07", "Muscular", "banned 'muscular'"),
    ):
        item = next(i for i in items if i.case.case_id.startswith(prefix) and i.arm == "control")
        prompt = study.Prompt(item.prompt.positive + f" {cue}.", "")
        assert not study.audit_prompt(prompt, item.case, arm="control", man=item.man)
        assert any(
            expected in issue
            for issue in study.audit_prompt(prompt, item.case, arm="f3_body_coupled", man=item.man)
        )
    with pytest.raises(SystemExit) as exc:
        study.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "control arm alone is exempt" in help_text
    assert "stocky builds under age 19" in help_text
    assert "club bans on muscular build cues" in help_text


def test_audit_anchors_beard_banned_traits_and_custom_text() -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    youth = next(i for i in items if i.case.case_id.startswith("A02") and i.arm == "control")
    assert "jaw-length bob" in youth.prompt.positive
    assert not youth.audit_issues
    for cue in ("hollow-cheeked", "gaunt"):
        prompt = study.Prompt(youth.prompt.positive + f" {cue}.", "")
        assert any(
            "youth (<19)" in issue
            for issue in study.audit_prompt(prompt, youth.case, arm="control", man=youth.man)
        )
    prompt = study.Prompt(
        youth.prompt.positive.replace("fully clothed", "").replace(
            "He is the only person in the picture.", ""
        ),
        "negative",
    )
    issues = study.audit_prompt(prompt, youth.case, arm=youth.arm, man=youth.man)
    assert any("negative prompt" in issue for issue in issues)
    assert any("fully clothed" in issue for issue in issues)
    assert any("single-subject" in issue for issue in issues)

    beard = next(i for i in items if i.case.case_id.startswith("B08") and i.arm == "f2_editorial")
    prompt = study.Prompt(beard.prompt.positive + " A square jaw.", "")
    assert any(
        "full-beard" in issue
        for issue in study.audit_prompt(prompt, beard.case, arm=beard.arm, man=beard.man)
    )
    banned = next(
        i for i in items if i.case.case_id.startswith("C07") and i.arm == "f3_body_coupled"
    )
    prompt = study.Prompt(banned.prompt.positive + " Broad-shouldered.", "")
    assert any(
        "banned 'muscular'" in issue
        for issue in study.audit_prompt(prompt, banned.case, arm=banned.arm, man=banned.man)
    )
    custom = next(i for i in items if i.case.case_id.startswith("S03") and i.arm == "f5_combined")
    assert custom.case.custom_appearance and custom.case.custom_outfit
    prompt = study.Prompt(
        custom.prompt.positive.replace(custom.case.custom_appearance, "").replace(
            custom.case.custom_outfit, ""
        ),
        "",
    )
    issues = study.audit_prompt(prompt, custom.case, arm=custom.arm, man=custom.man)
    assert any("appearance text" in issue for issue in issues)
    assert any("outfit text" in issue for issue in issues)


@pytest.mark.parametrize("mode", ["--render", "--verify-refinements"])
def test_dry_run_rejects_gpu_modes(tmp_path: Path, mode: str) -> None:
    study = _load_study_module()
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        study.main(["--dry-run", mode, "--out", str(out)])
    assert exc.value.code == 2
    assert not out.exists()


@pytest.mark.parametrize("mode", ["--render", "--verify-refinements"])
def test_cached_token_limit_blocks_gpu_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    study = _load_study_module()

    def counts(prompts):
        # In refinement mode the final prompt belongs to Round 2.
        return [220] * (len(prompts) - 1) + [512], "synthetic token counts"

    def unexpected(*args, **kwargs):
        pytest.fail("GPU dispatch after failed token audit")

    monkeypatch.setattr(study, "_try_qwen_token_counts", counts)
    monkeypatch.setattr(study, "_render_and_audit", unexpected)
    monkeypatch.setattr(study, "_run_round2_refinements", unexpected)
    assert study.main([mode, "--out", str(tmp_path)]) == 1


def test_refinement_inputs_are_audited_before_gpu_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    refinements = study._prepare_round2_refinements(items)
    assert len(refinements) == 7
    assert all(not p.negative for _, _, _, p, _ in refinements)
    original = study._replace_once

    def unsafe(*args, **kwargs):
        return original(*args, **kwargs) + " shirtless."

    monkeypatch.setattr(study, "_replace_once", unsafe)
    with pytest.raises(RuntimeError, match="audit failed"):
        study._prepare_round2_refinements(items)


@pytest.mark.parametrize(
    "change",
    [
        {"positive": "stale prompt"},
        {"negative": "stale negative"},
        {"seed": -1},
        {"size": [896, 1152]},
        {"framing": "other"},
        {"aspect": "other"},
        {"qwen_tokens": 512},
        {"rgb_sha256": "different pixels"},
        {"image": "images/other.png"},
    ],
)
def test_stale_render_record_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict
) -> None:
    from PIL import Image

    study = _load_study_module()
    item = next(i for i in study.prepare_manifest() if i.case.aspect == "1:1")
    key = f"{item.case.case_id}__{item.arm}"
    # Stub the image decoder, so no generated picture or GPU is required.
    raw = MagicMock()
    raw.__enter__.return_value = raw
    raw.size = item.case.size
    raw.convert.return_value.tobytes.return_value = b"synthetic pixels"
    monkeypatch.setattr(Image, "open", MagicMock(return_value=raw))
    record = {
        "key": key,
        "positive": item.prompt.positive,
        "seed": item.seed,
        "size": list(item.case.size),
        "framing": item.case.framing,
        "aspect": item.case.aspect,
        "qwen_tokens": 220,
        "image": f"images/{key}.png",
        "rgb_sha256": hashlib.sha256(b"synthetic pixels").hexdigest(),
    }
    # Legacy records omit the empty negative prompt.
    assert study._render_record_matches(item, record, tmp_path)
    assert not study._render_record_matches(item, record | change, tmp_path)
    raw.size = (1, 1)
    assert not study._render_record_matches(item, record, tmp_path)
    monkeypatch.setattr(Image, "open", MagicMock(side_effect=OSError("missing or corrupt")))
    assert not study._render_record_matches(item, record, tmp_path)


def test_render_token_budget_is_strict() -> None:
    study = _load_study_module()
    study._check_token_budget("test", 511)
    for count in (0, 512, 513):
        with pytest.raises(RuntimeError, match="token count"):
            study._check_token_budget("test", count)


@pytest.mark.parametrize(
    ("head_tops", "expected"), [([0.0, None, 0.12], 0.06), ([None, None, None], None)]
)
def test_all_reused_render_path_rebuilds_reports_without_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_tops: list[float | None],
    expected: float | None,
) -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    first = next(i for i in items if i.case.ranking_group and i.arm == "control")
    group = [
        i for i in items if i.case.ranking_group == first.case.ranking_group and i.arm == first.arm
    ]
    assert len(group) == len(head_tops)
    records = [
        {
            "key": f"{item.case.case_id}__{item.arm}",
            "arm": item.arm,
            "passed": True,
            "candidate_index": item.case.candidate_index,
            "tiebreak": 0.0,
            "traits": {},
            "qwen_tokens": 220,
            "p_general": 0.99,
            "score": 0.9,
            "head_top": head_top,
            "render_seconds": 1,
            "diagnostics": dict.fromkeys(study.DIAGNOSTIC_TAGS, 0.0),
        }
        for item, head_top in zip(group, head_tops, strict=True)
    ]
    timings = {"load_seconds": 12.34, "encode_seconds": 5.67, "total_seconds": 89.01}
    (tmp_path / "results.json").write_text(
        json.dumps({"device": "original device", "records": records, **timings}), encoding="utf-8"
    )
    matches = MagicMock(return_value=True)
    monkeypatch.setattr(study, "_render_record_matches", matches)
    gallery = MagicMock()
    monkeypatch.setattr(study, "build_galleries_and_sheets", gallery)
    # These modules must never be imported in the fully resumed, no-cutout path.
    for module in ("torch", "kitshot.render.zimage", "kitshot.render.tagger"):
        monkeypatch.setitem(sys.modules, module, None)
    summary = study._render_and_audit(group, tmp_path, cache_root=None, skip_cutouts=True)
    assert matches.call_count == len(group)
    for item, record in zip(group, records, strict=True):
        matches.assert_any_call(item, record, tmp_path)
    assert summary["device"] == "original device"
    assert summary["records"] == records
    assert summary["arm_stats"][first.arm]["qc_passed"] == len(group)
    assert summary["arm_stats"][first.arm]["mean_head_top"] == expected
    assert {key: summary[key] for key in timings} == timings
    assert json.loads((tmp_path / "results.json").read_text(encoding="utf-8")) == summary
    gallery.assert_called_once()
    ranking = json.loads((tmp_path / "ranking_replay.json").read_text(encoding="utf-8"))
    assert ranking["groups"][0]["arms"][first.arm]["mean_head_top"] == expected


def test_limited_render_isolates_outputs_and_prints_missing_head_top(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    study = _load_study_module()
    for name in ("manifest.json", "results.json", "ranking_replay.json"):
        (tmp_path / name).write_text("archived", encoding="utf-8")
    monkeypatch.setattr(study, "_try_qwen_token_counts", lambda prompts: (None, "unchecked"))
    render = MagicMock(
        return_value={
            "arm_stats": {
                "control": {
                    "count": 1,
                    "qc_passed": 0,
                    "qc_pass_rate": 0,
                    "min_qwen_tokens": 220,
                    "max_qwen_tokens": 220,
                    "mean_qwen_tokens": 220,
                    "mean_render_seconds": 1,
                    "mean_score": 0.0,
                    "mean_head_top": None,
                }
            }
        }
    )
    monkeypatch.setattr(study, "_render_and_audit", render)
    assert (
        study.main(
            [
                "--render",
                "--limit",
                "1",
                "--out",
                str(tmp_path),
                "--cache-root",
                str(tmp_path),
                "--skip-cutouts",
            ]
        )
        == 0
    )
    smoke = tmp_path / "smoke"
    assert render.call_args.args[1] == smoke
    assert render.call_args.kwargs["limit"] == 1
    manifest = json.loads((smoke / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_renders"] == 128
    for name in ("manifest.json", "results.json", "ranking_replay.json"):
        assert (tmp_path / name).read_text(encoding="utf-8") == "archived"
    assert "mean_ht=n/a" in capsys.readouterr().out


def test_dry_run_with_mocked_cached_tokenizer_and_gpu_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _load_study_module()
    hub = ModuleType("huggingface_hub")
    hub.try_to_load_from_cache = MagicMock(return_value=str(tmp_path / "tokenizer_config.json"))
    transformers = ModuleType("transformers")
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "templated"
    tokenizer.return_value.input_ids = list(range(511))
    transformers.AutoTokenizer = MagicMock()
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert study.main(["--dry-run", "--out", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert all(row["qwen_tokens"] == 511 for row in manifest["items"])
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        str(tmp_path), local_files_only=True
    )
    tokenizer.apply_chat_template.assert_any_call(
        [{"role": "user", "content": manifest["items"][0]["positive"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    tokenizer.assert_called_with("templated", truncation=False)


def test_blind_gallery_hides_arm_urls_and_quality_signals(tmp_path: Path) -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    cid = items[0].case.case_id
    group = [i for i in items if i.case.case_id == cid]
    (tmp_path / "images").mkdir()
    records = {}
    for item in group:
        key = f"{cid}__{item.arm}"
        (tmp_path / "images" / f"{key}.png").write_bytes(item.arm.encode("utf-8"))
        records[key] = {
            "positive": item.prompt.positive,
            "passed": True,
            "diagnostics": dict.fromkeys(study.DIAGNOSTIC_TAGS, 0.0),
            "qwen_tokens": 234,
            "p_general": 0.99,
            "score": 2.5,
            "head_top": 0.04,
            "meta": {},
        }
    study._write_blind_html(tmp_path, {cid: group}, records)
    page = (tmp_path / "blind_gallery.html").read_text(encoding="utf-8")
    mapping = json.loads((tmp_path / "blind_key.json").read_text(encoding="utf-8"))[0]["mapping"]
    assert len(mapping) == len(group) > 1
    for idx, arm in enumerate(mapping.values(), start=1):
        image = f"blind_images/001_{idx}.png"
        assert (tmp_path / image).read_bytes() == arm.encode("utf-8")
        assert page.count(f'src="{image}"') == 4
        assert f'href="{image}"' in page
    assert page.count('class="badge pass reveal-label hidden"') == len(group)
    assert page.count('class="metrics reveal-label hidden"') == len(group)
    assert 'class="desc reveal-label hidden"' in page
