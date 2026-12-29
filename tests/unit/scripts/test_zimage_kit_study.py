"""Offline validation tests for the FEAT-042 Z-Image-Turbo kit research harness."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image
from support.paths import ROOT

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.settings_values import MAN
from kitshot.core.shoot import DEFAULT_BACKDROP, KitLook
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_sheet


def _load_study_module() -> ModuleType:
    name = "zimage_kit_study"
    if name in sys.modules:
        return sys.modules[name]
    script_path = ROOT / "scripts" / "spikes" / "zimage_kit_study.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_run_manifest_is_deterministic_complete_and_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _load_study_module()
    monkeypatch.setattr(study, "_try_qwen_token_counts", lambda prompts: (None, "cache absent"))

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    assert study.main(["--dry-run", "--out", str(out_a), "--sim-players", "500"]) == 0
    assert study.main(["--dry-run", "--out", str(out_b), "--sim-players", "500"]) == 0

    data_a = json.loads((out_a / "manifest.json").read_text("utf-8"))
    data_b = json.loads((out_b / "manifest.json").read_text("utf-8"))
    # Bind all pairs (including 1.2 controls) to the audited 87-render study.
    assert data_a["manifest_sha256"] == (
        "b817eaf2c8880a5cea976804af20ade0f394abf5c7c1800cc916c8b364ab3416"
    )
    assert data_a["manifest_sha256"] == data_b["manifest_sha256"]
    assert data_a["items"] == data_b["items"]
    assert data_a["looks_simulation"] == data_b["looks_simulation"]

    # AC1 coverage thresholds.
    counts = data_a["case_counts"]
    assert counts == {
        "male_kit": 15,
        "male_wardrobe": 7,
        "female_sanity": 5,
        "k3_looks": 8,
    }
    assert data_a["total_renders"] == 87
    by_case = {}
    for row in data_a["items"]:
        by_case.setdefault(row["case_id"], []).append(row)
    for rows in by_case.values():
        assert len({row["seed"] for row in rows}) == 1
        assert len({tuple(row["size"]) for row in rows}) == 1
        assert len({row["arm"] for row in rows}) == len(rows)
        assert "control" in {row["arm"] for row in rows}

    # All 5 experimental arms, both framings, and both aspects are covered.
    arms_present = {row["arm"] for row in data_a["items"]}
    assert arms_present == {
        "control",
        "k1_jersey_rgb",
        "k2_woven_crest",
        "k3_looks_balance",
        "k4_wardrobe_props",
    }
    assert {row["framing"] for row in data_a["items"]} == {"face", "varied"}
    assert {row["aspect"] for row in data_a["items"]} == {"1:1", "3:4"}

    # Zero safety/trigger/artifact issues and strict Qwen3 < 512 token check when available.
    for arm, stats in data_a["arm_summary"].items():
        assert stats["audit_failures"] == 0, f"{arm} failed audit"
        assert stats["over_512"] == 0, f"{arm} exceeded 512 Qwen3 tokens"


def test_experimental_arms_isolate_only_clothing_and_props() -> None:
    study = _load_study_module()
    items = study.prepare_manifest()
    by_case: dict[str, dict[str, object]] = {}
    for item in items:
        by_case.setdefault(item.case.case_id, {})[item.arm] = item

    # K1 and K2 must keep every character outside the clothing clause identical to Control.
    for case_id, arm_map in by_case.items():
        if "k1_jersey_rgb" in arm_map:
            ctrl = arm_map["control"]
            k1 = arm_map["k1_jersey_rgb"]
            assert ctrl.seed == k1.seed
            assert ctrl.prompt.positive != k1.prompt.positive
            assert ctrl.prompt.positive.replace(ctrl.control_clothes, k1.arm_clothes) == (
                k1.prompt.positive
            ), f"{case_id} K1 leaked outside clothing clause"
        if "k2_woven_crest" in arm_map:
            k1 = arm_map["k1_jersey_rgb"]
            k2 = arm_map["k2_woven_crest"]
            assert k1.seed == k2.seed
            assert "shield emblem stitched on the left chest" in k2.prompt.positive
            assert "shield emblem" not in k1.prompt.positive
            assert "sponsor" not in k2.prompt.positive.lower()

    # K4 must remove RealVisXL Chunk-1 agent prop hoisting while keeping prop cues.
    for cid in (
        "W05_agent_doublebreasted_smartphone",
        "W06_agent_suede_portfolio",
        "W07_agent_pinstripe_wristwatch",
        "F05_woman_agent_portfolio",
    ):
        ctrl = by_case[cid]["control"]
        k4 = by_case[cid]["k4_wardrobe_props"]
        assert "at chest height" not in k4.prompt.positive
        assert "against his chest" not in k4.prompt.positive
        assert "against her chest" not in k4.prompt.positive
        if "smartphone" in cid:
            assert "smartphone" in k4.prompt.positive
        elif "portfolio" in cid:
            assert "portfolio" in k4.prompt.positive
        elif "wristwatch" in cid:
            assert "wristwatch" in k4.prompt.positive


def test_study_harness_does_not_mutate_production_prompts() -> None:
    sheet = sample_sheet("prod-check", 42, 1, palette_mode="faithful")
    man = sample_man_sheet("prod-check", 42, 1, nation=765, palette_mode="faithful")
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
    assert len(rows) == 87
    assert (
        hashlib.sha256(json.dumps(rows, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
        == "42faa211e343542f23ea61a1c35e9020967abcfb81efefb31d3ac51a8e4daeb3"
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
    )
    assert before == after
    assert before is not None and "athletic match jersey" in before.positive


@pytest.mark.parametrize("gpu_flag", ["--render", "--verify-refinements"])
def test_dry_run_rejects_gpu_actions(tmp_path: Path, gpu_flag: str) -> None:
    study = _load_study_module()
    out = tmp_path / "conflicting"
    with pytest.raises(SystemExit) as exc:
        study.main(["--dry-run", gpu_flag, "--out", str(out)])
    assert exc.value.code == 2
    assert not out.exists()


def test_resume_requires_matching_prompt_seed_size_and_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.render import gpu

    study = _load_study_module()
    item = study.prepare_manifest()[0]
    key = f"{item.case.case_id}__{item.arm}"
    images = tmp_path / "images"
    images.mkdir()
    # Plain synthetic pixels exercise PNG integrity without producing a portrait.
    image = Image.new("RGB", item.case.size, "blue")
    image.save(images / f"{key}.png")
    record = {
        "key": key,
        "arm": item.arm,
        "passed": False,
        "head_top": None,
        "p_general": 0.99,
        "render_seconds": 1.0,
        "diagnostics": {tag: 0.0 for tag in study.DIAGNOSTIC_TAGS},
        "arm_clothes": item.arm_clothes,
        "positive": item.prompt.positive,
        "negative": item.prompt.negative,
        "seed": item.seed,
        "size": list(item.case.size),
        "image": f"images/{key}.png",
        "qwen_tokens": 511,
        "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }
    assert study._resume_record_matches(item, record, images)

    def gpu_needed():
        raise RuntimeError("GPU action requested")

    monkeypatch.setattr(gpu, "prepare_environment", gpu_needed)
    results_path = tmp_path / "results.json"
    old_results = {"device": "synthetic", "renderer_settings": {"steps": 9}, "records": [record]}
    results_path.write_text(json.dumps(old_results))
    resumed = study._render_and_audit([item], tmp_path, cache_root=None)
    assert resumed["records"] == [record]
    assert resumed["renderer_settings"] == {"steps": 9}
    assert resumed["arm_stats"][item.arm]["mean_head_top"] is None

    for field, stale in (
        ("positive", "changed wording"),
        ("negative", "changed negative"),
        ("seed", item.seed + 1),
        ("size", [1, 1]),
        ("image", "other.png"),
        ("qwen_tokens", 512),
        ("rgb_sha256", "wrong hash"),
    ):
        stale_record = {**record, field: stale}
        assert not study._resume_record_matches(item, stale_record, images)
        results_path.write_text(json.dumps({**old_results, "records": [stale_record]}))
        with pytest.raises(RuntimeError, match="GPU action requested"):
            study._render_and_audit([item], tmp_path, cache_root=None)

    Image.new("RGB", item.case.size, "red").save(images / f"{key}.png")
    assert not study._resume_record_matches(item, record, images)
    (images / f"{key}.png").write_bytes(b"broken")
    assert not study._resume_record_matches(item, record, images)


def test_round2_rejects_512_tokens_before_encoding_or_tagging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.render import gpu, tagger, zimage

    study = _load_study_module()
    seen = []
    closed = []

    class FakeRenderer:
        def __init__(self, **kwargs):
            pass

        def prompt_tokens(self, prompt):
            seen.append(prompt)
            return 512 if len(seen) == 7 else 511

        def close(self):
            closed.append(True)

    def unexpected(*args, **kwargs):
        pytest.fail("GPU encoding or tagging must not begin before the token gate")

    monkeypatch.setattr(gpu, "prepare_environment", lambda: None)
    monkeypatch.setattr(zimage, "ZImageRenderer", FakeRenderer)
    monkeypatch.setattr(tagger, "Eva02Tagger", unexpected)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    with pytest.raises(RuntimeError, match=r"R07.*512 tokens"):
        study._run_round2_refinements(study.prepare_manifest(), tmp_path, cache_root=None)
    assert len(seen) == 7
    assert closed == [True]
    assert not (tmp_path / "refinements.json").exists()


@pytest.mark.parametrize(
    "phrase",
    ["footballer", "Soccer Players", "soccer-player", "acne scars", "overweight"],
)
def test_prompt_audit_rejects_trigger_variants(phrase: str) -> None:
    study = _load_study_module()
    item = study.prepare_manifest()[0]
    prompt = study.Prompt(f"{item.prompt.positive} {phrase}.", "")
    assert study.audit_prompt(prompt, item.case)
    assert study.audit_prompt(
        study.Prompt(item.prompt.positive.replace(", fully clothed.", ".") + " fully clothed", ""),
        item.case,
    )


def test_blind_gallery_order_is_stable_and_missing_head_top_is_safe(tmp_path: Path) -> None:
    study = _load_study_module()
    items = study.prepare_manifest()[:3]
    cid = items[0].case.case_id
    (tmp_path / "images").mkdir()
    records = {}
    for item in items:
        key = f"{cid}__{item.arm}"
        image = f"images/{key}.png"
        Image.new("RGB", (8, 8), "blue").save(tmp_path / image)
        records[key] = {
            "image": image,
            "passed": False,
            "head_top": None,
            "p_general": 0.99,
            "qwen_tokens": 200,
            "diagnostics": {tag: 0.0 for tag in study.DIAGNOSTIC_TAGS},
            "arm_clothes": item.arm_clothes,
            "positive": item.prompt.positive,
        }
    study.build_galleries_and_sheets(tmp_path, items, records)
    first = (tmp_path / "blind_key.json").read_text()
    gallery = (tmp_path / "blind_gallery.html").read_text()
    assert "ht n/a" in gallery
    assert cid not in gallery
    for css in ("metrics", "desc", "badge fail"):
        assert f'class="{css} reveal-label hidden"' in gallery
    assert all(row["image"] not in gallery for row in records.values())
    assert set(json.loads(first)[0]["mapping"].values()) == {item.arm for item in items}
    study._write_blind_html(tmp_path, {cid: list(reversed(items))}, records)
    assert (tmp_path / "blind_key.json").read_text() == first
    assert (tmp_path / "blind_gallery.html").read_text() == gallery


def test_cached_qwen_audit_uses_full_chat_template_and_strict_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    study = _load_study_module()
    hub = ModuleType("huggingface_hub")
    transformers = ModuleType("transformers")
    cache = tmp_path / "tokenizer"
    cache.mkdir()
    config = cache / "tokenizer_config.json"
    config.write_text("{}")

    def cache_lookup(repo, filename):
        assert repo == study.ZIMAGE_REPO
        assert filename == "tokenizer/tokenizer_config.json"
        return str(config)

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path, *, local_files_only):
            assert Path(path) == cache
            assert local_files_only is True
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["role"] == "user"
            assert kwargs == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": True,
            }
            return f"template {messages[0]['content']}"

        def __call__(self, text, *, truncation):
            assert text.startswith("template ")
            assert truncation is False
            return SimpleNamespace(input_ids=list(range(512)))

    hub.try_to_load_from_cache = cache_lookup
    transformers.AutoTokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    items = study.prepare_manifest()
    counts, status = study._try_qwen_token_counts([items[0].prompt])
    assert counts == [512]
    assert status == "verified via cached Qwen3 tokenizer"
    assert study.main(["--dry-run", "--out", str(tmp_path / "audit"), "--sim-players", "1"]) == 1
    manifest = json.loads((tmp_path / "audit" / "manifest.json").read_text())
    assert sum(row["over_512"] for row in manifest["arm_summary"].values()) == len(items)


def test_render_limit_isolates_smoke_outputs(tmp_path: Path) -> None:
    study = _load_study_module()
    args = ["--render", "--out", str(tmp_path)]
    assert study.parse_args(args).out == tmp_path
    assert study.parse_args([*args, "--limit", "2"]).out == tmp_path / "smoke-2"
    with pytest.raises(SystemExit):
        study.parse_args([*args, "--limit", "2", "--verify-refinements"])
