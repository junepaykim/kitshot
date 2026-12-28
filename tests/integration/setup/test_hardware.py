"""The graphics card and its preset (Phase 10d): no GPU and no torch needed."""

from __future__ import annotations

import argparse
import builtins
import io
import json
import runpy
import sqlite3
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fakes import FakeRenderer, FakeTagger
from support.paths import ROOT

from kitshot.cli import cmd_hardware
from kitshot.persistence.settings import load_defaults, load_settings, set_overrides
from kitshot.setup import hardware
from kitshot.setup.hardware import HIGH, LOW, LOW_6GB, MEDIUM, NONE, Hardware, changes, recommend

GIB = 2**30


@pytest.mark.parametrize(
    ("vram", "preset"),
    [
        (15.99, HIGH),  # an RTX 4080 "16 GB" as torch reports it
        (24.0, HIGH),
        (14.4, HIGH),
        (11.99, HIGH),  # a 12 GB card that reports a little less
        (11.6, HIGH),  # rounds to 12
        (11.4, MEDIUM),  # an 11 GB card
        (9.99, MEDIUM),  # a 10 GB card that reports a little less
        (9.0, LOW),  # "A 9 GB card falls in the low preset"
        (7.99, LOW),
        (7.0, LOW_6GB),
        (5.99, LOW_6GB),
        (5.5, LOW_6GB),
        (5.49, NONE),
        (4.0, NONE),
        (None, NONE),
    ],
)
def test_the_preset_for_each_card(vram: float | None, preset: hardware.Preset) -> None:
    assert recommend(vram) is preset


def test_the_presets_change_only_picture_settings() -> None:
    """Never the group thresholds (user, 2026-11-13): who gets a picture does not change."""
    for preset in (HIGH, MEDIUM, LOW, LOW_6GB):
        assert tuple(preset.changes) == hardware.PRESET_KEYS
    assert NONE.changes == {}
    assert LOW.changes == {
        "groups.a.candidates": 2,
        "groups.a.detail_size": "off",
        "render.vae_tiling": True,
        "render.unet_cpu_offload": False,
        "render.tagger_keep_on_gpu": False,
    }
    assert LOW_6GB.changes == LOW.changes | {"render.unet_cpu_offload": True}
    assert MEDIUM.changes["groups.a.detail_size"] == "smaller"


def test_the_high_preset_is_the_defaults() -> None:
    defaults = load_defaults()
    assert {k: defaults[k] for k in HIGH.changes} == HIGH.changes
    assert changes(HIGH, load_settings().values) == []


def test_each_preset_makes_valid_settings(conn: sqlite3.Connection) -> None:
    set_overrides(conn, {"render.sdxl_late_cfg_skip": False})
    for preset in (LOW_6GB, LOW, MEDIUM, HIGH):
        s = set_overrides(conn, preset.changes)
        assert s.groups.a.candidates == preset.changes["groups.a.candidates"]
        assert s.render.unet_cpu_offload is (preset is LOW_6GB)
        assert s.render.vae_tiling is (preset in (LOW, LOW_6GB))
        assert s.render.tagger_keep_on_gpu is (preset in (MEDIUM, HIGH))
        assert s.render.sdxl_late_cfg_skip is False


@pytest.mark.parametrize("cpu_fallback", [False, True])
@pytest.mark.parametrize("with_reference", [False, True])
def test_memory_probe_applies_each_presets_tagger_placement(
    monkeypatch: pytest.MonkeyPatch, cpu_fallback: bool, with_reference: bool
) -> None:
    cuda = Mock()
    cuda.get_device_properties.return_value.total_memory = 16 * GIB
    cuda.max_memory_allocated.return_value = cuda.max_memory_reserved.return_value = GIB
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    taggers = []

    class ProbeTagger(FakeTagger):
        def __init__(self):
            super().__init__()
            self.device = "cuda"
            self.resident = False
            taggers.append(self)

        def set_keep_on_gpu(self, keep):
            self.resident = keep

        def __call__(self, images):
            if cpu_fallback and self is taggers[0]:
                self.device = "cpu"
            return super().__call__(images)

    reference_placements = []
    candidate_placements = []

    class ProbeRenderer(FakeRenderer):
        def render(self, prompt, seed, reference=None):
            if with_reference and reference is None:
                reference_placements.append(taggers[-1].resident)
            else:
                candidate_placements.append(taggers[-1].resident)
            return super().render(prompt, seed, reference)

    monkeypatch.setattr("kitshot.render.tagger.Eva02Tagger", ProbeTagger)
    monkeypatch.setattr("kitshot.runtime.dependencies.default_renderer", ProbeRenderer)
    one_cap = runpy.run_path(str(ROOT / "scripts/spikes/preset_memory.py"))["one_cap"]

    rows = one_cap(12, ["high", "low"], with_reference=with_reference)

    assert all(row["ok"] for row in rows)
    assert reference_placements == ([False, False] if with_reference else [])
    assert (
        candidate_placements
        == [True] * HIGH.changes["groups.a.candidates"]
        + [False] * LOW.changes["groups.a.candidates"]
    )
    assert [row["tagger_device"] for row in rows] == ["cpu" if cpu_fallback else "cuda", "cuda"]
    assert len(taggers) == (2 if cpu_fallback else 1)
    assert all(tagger.closed == 1 for tagger in taggers)


def test_changes_lists_only_what_differs() -> None:
    current = {
        "groups.a.candidates": 3,
        "groups.a.detail_size": "1344x1728",
        "render.vae_tiling": False,
        "render.unet_cpu_offload": False,
        "render.tagger_keep_on_gpu": True,
    }
    assert [(c.key, c.before, c.after) for c in changes(LOW, current)] == [
        ("groups.a.candidates", 3, 2),
        ("groups.a.detail_size", "1344x1728", "off"),
        ("render.vae_tiling", False, True),
        ("render.tagger_keep_on_gpu", True, False),
    ]
    assert [c.key for c in changes(MEDIUM, current)] == ["groups.a.detail_size"]
    assert [c.key for c in changes(LOW_6GB, LOW.changes)] == ["render.unet_cpu_offload"]


def test_a_card_as_json_and_back() -> None:
    card = Hardware("NVIDIA GeForce RTX 4080", 16 * GIB - 2**20, None, "2.15.0", "13.2")
    assert Hardware.from_json(json.loads(json.dumps(card.to_json()))) == card
    assert card.has_gpu and round(card.vram_gib or 0) == 16
    assert card.describe() == "NVIDIA GeForce RTX 4080, 16.0 GiB"
    none = Hardware(reason="no driver")
    assert not none.has_gpu and none.vram_gib is None
    assert none.describe() == "no CUDA graphics card (no driver)"


def test_detect_without_torch_is_an_answer_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_torch(name: str, *args: object, **kw: object) -> object:
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_torch)
    found = hardware.detect()
    assert not found.has_gpu and "torch could not be loaded" in (found.reason or "")


def test_a_card_problem_survives_json() -> None:
    card = Hardware(reason="no vcruntime140_threads.dll", problem=hardware.VC_RUNTIME)
    assert Hardware.from_json(json.loads(json.dumps(card.to_json()))) == card
    assert Hardware.from_json({"name": None, "reason": "old answer"}).problem is None


def test_missing_vc_runtime_names_the_absent_files(tmp_path: Path) -> None:
    for name in hardware.VC_RUNTIME_DLLS:
        (tmp_path / name).write_bytes(b"")
    assert hardware.missing_vc_runtime(tmp_path) == []
    (tmp_path / "vcruntime140_threads.dll").unlink()
    assert hardware.missing_vc_runtime(tmp_path) == ["vcruntime140_threads.dll"]


class DllNotFound(OSError):
    """Windows' OSError for a DLL that could not be found (WinError 126)."""

    winerror = 126


def failing_torch(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    real_import = builtins.__import__

    def broken(name: str, *args: object, **kw: object) -> object:
        if name == "torch":
            raise exc
        return real_import(name, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", broken)


def test_detect_names_a_missing_vc_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """BUG-012: an old runtime fails torch's DLLs with WinError 126 naming shm.dll."""
    error = DllNotFound(r'Error loading "D:\Kitshot\.venv\Lib\site-packages\torch\lib\shm.dll"')
    failing_torch(monkeypatch, error)
    monkeypatch.setattr(hardware, "missing_vc_runtime", lambda: ["vcruntime140_threads.dll"])
    found = hardware.detect()
    assert not found.has_gpu and found.problem == hardware.VC_RUNTIME
    assert "no vcruntime140_threads.dll" in (found.reason or "")
    assert "shm.dll" in (found.reason or "")


def test_detect_does_not_blame_a_runtime_that_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    failing_torch(monkeypatch, DllNotFound("Error loading shm.dll"))
    monkeypatch.setattr(hardware, "missing_vc_runtime", list)
    found = hardware.detect()
    assert found.problem is None and "torch could not be loaded" in (found.reason or "")

    def never() -> list[str]:
        raise AssertionError("only WinError 126 looks for the runtime")

    failing_torch(monkeypatch, ImportError("No module named 'torch'"))
    monkeypatch.setattr(hardware, "missing_vc_runtime", never)
    assert hardware.detect().problem is None


def test_detect_with_a_torch_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    fake = types.SimpleNamespace(
        __version__="2.15.0+cpu",
        version=types.SimpleNamespace(cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    found = hardware.detect()
    assert not found.has_gpu and "without CUDA" in (found.reason or "")
    assert found.torch == "2.15.0+cpu"


@pytest.mark.parametrize(
    ("name", "capability", "gib", "arches", "problem", "preset"),
    [
        ("RTX 3080", (8, 6), 10, ["sm_86"], None, MEDIUM),
        ("RTX 4080", (8, 9), 16, ["sm_86"], None, HIGH),
        ("GTX 1660", (7, 5), 5.5, ["sm_75"], None, LOW_6GB),
        ("GTX 1650", (7, 5), 4, ["sm_75"], hardware.SMALL_CARD, NONE),
        ("GTX 1080", (6, 1), 8, ["sm_75"], hardware.UNSUPPORTED_CARD, NONE),
        ("GTX 1050", (6, 1), 4, ["sm_75"], hardware.UNSUPPORTED_CARD, NONE),
        ("GTX 1080", (6, 1), 8, [], None, LOW),
        ("GTX 1650", (7, 5), 4, RuntimeError("no arch list"), hardware.SMALL_CARD, NONE),
    ],
)
def test_detect_with_a_card(monkeypatch, name, capability, gib, arches, problem, preset) -> None:
    get_arch_list = (
        Mock(side_effect=arches) if isinstance(arches, Exception) else Mock(return_value=arches)
    )
    props = SimpleNamespace(name=name, total_memory=int(gib * GIB))
    fake = SimpleNamespace(
        __version__="2.15.0",
        version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda i: props,
            get_device_capability=lambda i: capability,
            get_arch_list=get_arch_list,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    found = hardware.detect()
    assert (found.name, found.total_bytes, found.torch, found.cuda) == (
        name,
        int(gib * GIB),
        "2.15.0",
        "13.2",
    )
    assert found.capability == f"{capability[0]}.{capability[1]}"
    assert Hardware.from_json(found.to_json()) == found
    assert found.problem == problem and found.has_gpu is (problem is None)
    if problem:
        assert name in found.describe() and found.describe() == found.reason
        expected = (
            ("sm_61", "GTX 16 / RTX 20")
            if problem == hardware.UNSUPPORTED_CARD
            else ("4 GB", "at least 6 GB")
        )
        assert all(word in found.describe() for word in expected)
        out = io.StringIO()
        assert cmd_hardware(argparse.Namespace(json=False), out, detect=lambda: found) == 1
        assert "Preset" not in out.getvalue() and found.reason in out.getvalue()
    else:
        assert recommend(found.vram_gib) is preset


@pytest.mark.parametrize("native_bf16", [True, False, RuntimeError("BF16 query failed")])
@pytest.mark.parametrize("free", [0, 8 * GIB, RuntimeError("memory query failed")])
def test_probe_facts_follow_selected_cuda_device(monkeypatch, native_bf16, free):
    props = [
        SimpleNamespace(name="Synthetic first card", total_memory=6 * GIB),
        SimpleNamespace(name="Synthetic second card", total_memory=12 * GIB),
    ]
    bf16 = Mock()
    if isinstance(native_bf16, Exception):
        bf16.side_effect = native_bf16
    else:
        bf16.return_value = native_bf16
    mem = Mock()
    if isinstance(free, Exception):
        mem.side_effect = free
    else:
        mem.return_value = (free, 12 * GIB)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=Mock(side_effect=props.__getitem__),
        get_device_capability=Mock(return_value=(8, 6)),
        get_arch_list=lambda: ["sm_86"],
        device=Mock(return_value=nullcontext()),
        is_bf16_supported=bf16,
        mem_get_info=mem,
    )
    fake = SimpleNamespace(__version__="test", version=SimpleNamespace(cuda="13.2"), cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", fake)
    found = hardware.detect(device=1)
    assert found.has_gpu and found.device == 1 and found.name == props[1].name
    assert found.total_bytes == props[1].total_memory
    assert found.native_bf16 is (None if isinstance(native_bf16, Exception) else native_bf16)
    assert found.free_bytes == (None if isinstance(free, Exception) else free)
    cuda.get_device_properties.assert_called_once_with(1)
    cuda.get_device_capability.assert_called_once_with(1)
    cuda.device.assert_called_once_with(1)
    bf16.assert_called_once_with(including_emulation=False)
    mem.assert_called_once_with(1)
    assert Hardware.from_json(json.loads(json.dumps(found.to_json()))) == found


# --- the probe: `kitshot hardware --json` in a child process -----------------------------------


def program(tmp_path: Path, body: str) -> tuple[str, ...]:
    """A stand-in for `python -m kitshot.cli`: it answers `... hardware --json`."""
    path = tmp_path / "fake_cli.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return (sys.executable, str(path))


def test_the_probe_reads_the_childs_answer(tmp_path: Path) -> None:
    prog = program(
        tmp_path,
        """
        import json, sys
        assert sys.argv[-2:] == ["hardware", "--json"], sys.argv
        print("a library's notice")
        print(json.dumps({"name": "Fake 8 GB", "total_bytes": 8 * 2**30}))
        """,
    )
    found = hardware.probe(prog)
    assert found.capability is None
    assert found.name == "Fake 8 GB" and recommend(found.vram_gib) is LOW
    assert found.native_bf16 is None and found.free_bytes is None


def test_probe_reads_new_facts_without_loading_torch(tmp_path: Path, monkeypatch) -> None:
    prog = program(
        tmp_path,
        """
        import json
        print(json.dumps({"name": "Synthetic 12 GB", "total_bytes": 12 * 2**30,
                          "capability": "8.6", "device": 0, "native_bf16": True,
                          "free_bytes": 8 * 2**30}))
        """,
    )
    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        assert name != "torch"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    card = hardware.probe(prog)
    assert card.device == 0 and card.native_bf16 is True and card.free_bytes == 8 * GIB
    result = hardware.recommend_zimage(card)
    assert result.eligible and result.mode == "normal"


def test_a_probe_that_fails_or_hangs_is_an_answer(tmp_path: Path) -> None:
    broken = program(
        tmp_path, "import sys\nprint('Traceback: boom', file=sys.stderr)\nsys.exit(1)\n"
    )
    assert hardware.probe(broken).reason == "the check failed: Traceback: boom"
    slow = program(tmp_path, "import time\ntime.sleep(30)\n")
    assert "did not answer within 1 s" in (hardware.probe(slow, timeout=1).reason or "")
    missing = (str(tmp_path / "no-such-python"),)
    assert "could not be started" in (hardware.probe(missing).reason or "")


def test_the_probe_command_passes_the_config(tmp_path: Path) -> None:
    command = hardware.command(("py", "-m", "kitshot.cli"), tmp_path / "x.toml")
    assert command == [
        "py",
        "-m",
        "kitshot.cli",
        "--config",
        str(tmp_path / "x.toml"),
        "hardware",
        "--json",
    ]


def test_kitshot_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    card = Hardware("Fake 8 GB", 8 * GIB, None, "2.15.0", "13.2")
    out = io.StringIO()
    current = dict(load_settings().values)
    code = cmd_hardware(argparse.Namespace(json=False), out, detect=lambda: card, current=current)
    text = out.getvalue()
    assert code == 0 and "Fake 8 GB, 8.0 GiB" in text and "under 10 GB" in text
    assert "would change groups.a.detail_size: x1.5 -> off" in text
    out = io.StringIO()
    assert cmd_hardware(argparse.Namespace(json=True), out, detect=lambda: card) == 0
    assert Hardware.from_json(json.loads(out.getvalue())) == card
    out = io.StringIO()
    none = Hardware(reason="no driver")
    assert cmd_hardware(argparse.Namespace(json=False), out, detect=lambda: none) == 1


def test_explicit_zimage_tuning_uses_normal_settings_history(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    from kitshot.core import presets
    from kitshot.pipeline import settings_history as history
    from kitshot.web.forms import value_text

    saved = history.save(conn, {"style.model": "zimage_turbo"}, defaults_path=config_file)
    preset = recommend(16, models=saved.settings.style.active_models())
    outcome = history.save(conn, preset.changes, label="auto-configure", defaults_path=config_file)
    assert outcome.entries[0].label == "auto-configure"
    assert outcome.settings.groups.a.detail == "smaller"
    assert (
        value_text(outcome.settings.groups.a.detail, key="groups.a.detail_size")
        == "Smaller (low VRAM)"
    )
    defaults = load_defaults(config_file)
    assert presets.current("quality", outcome.settings.values, defaults) == "medium"

    edit = history.save(conn, {"groups.a.detail_size": "x1.5"}, defaults_path=config_file)
    assert edit.settings.groups.a.detail == "x1.5"
    assert load_settings(conn, defaults_path=config_file).groups.a.detail == "x1.5"
    undone = history.undo(conn, defaults_path=config_file)
    assert undone.settings.groups.a.detail == "smaller"
    assert undone.entries[0].label == "edit"
    assert history.redo(conn, defaults_path=config_file).settings.groups.a.detail == "x1.5"
    history.undo(conn, defaults_path=config_file)
    undone = history.undo(conn, defaults_path=config_file)
    assert undone.settings.groups.a.detail == "x1.5"
    assert undone.entries[0].label == "auto-configure"
    assert history.redo(conn, defaults_path=config_file).settings.groups.a.detail == "smaller"


@pytest.mark.parametrize(
    ("gib", "staff", "journalist", "detail"),
    [
        (8, "same", "same", "off"),
        (9, "same", "same", "off"),
        (10, "same", "same", "smaller"),
        (11, "same", "same", "smaller"),
        (12, "same", "zimage_turbo", "smaller"),
        (16, "zimage_turbo", "same", "smaller"),
        (16, "realvis", "same", "x1.5"),
        (16, "same", "animagine", "x1.5"),
    ],
)
def test_zimage_role_union_auto_configure(
    conn: sqlite3.Connection, config_file: Path, gib: int, staff: str, journalist: str, detail: str
) -> None:
    from kitshot.core import presets
    from kitshot.pipeline import settings_history as history

    history.save(
        conn,
        {
            "style.model": "zimage_turbo",
            "style.staff_model": staff,
            "style.journalist_model": journalist,
        },
        defaults_path=config_file,
    )
    preset = recommend(gib)
    outcome = history.save(
        conn,
        preset.changes,
        label="auto-configure",
        preset_keys=preset.changes.keys(),
        quality_preset=preset.name,
        defaults_path=config_file,
    )
    assert outcome.settings.groups.a.detail == detail
    current = outcome.settings.values
    models = presets.effective_models(current)
    assert models == outcome.settings.style.active_models()
    assert recommend(gib, models=models).changes["groups.a.detail_size"] == detail
    if outcome.changed:
        assert outcome.entries[0].label == "auto-configure"
        assert history.undo(conn, defaults_path=config_file).settings.groups.a.detail == "x1.5"
        assert history.redo(conn, defaults_path=config_file).settings.groups.a.detail == detail
    out = io.StringIO()
    before = dict(current) | {"groups.a.detail_size": "off" if detail != "off" else "x1.5"}
    assert (
        cmd_hardware(
            argparse.Namespace(json=False),
            out,
            detect=lambda: Hardware("Fake card", gib * GIB),
            current=before,
        )
        == 0
    )
    assert f"groups.a.detail_size: {before['groups.a.detail_size']} -> {detail}" in out.getvalue()


def test_quality_preset_resolves_same_save_roles_and_preserves_manual_detail(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    from kitshot.core import presets
    from kitshot.pipeline import settings_history as history

    high = presets.QUALITY["high"]
    outcome = history.save(
        conn,
        high | {"style.model": "zimage_turbo"},
        preset_keys=high.keys(),
        quality_preset="high",
        defaults_path=config_file,
    )
    assert outcome.settings.groups.a.detail == "smaller"
    defaults = load_defaults(config_file)
    assert (
        presets.current(
            "quality",
            outcome.settings.values,
            defaults,
            models=outcome.settings.style.active_models(),
        )
        == "high"
    )
    outcome = history.save(
        conn,
        high | {"groups.a.detail_size": "off"},
        preset_keys=high.keys() - {"groups.a.detail_size"},
        quality_preset="high",
        defaults_path=config_file,
    )
    assert outcome.settings.groups.a.detail == "off"
    outcome = history.save(conn, {"style.staff_model": "realvis"}, defaults_path=config_file)
    assert outcome.settings.groups.a.detail == "off"


@pytest.mark.parametrize(("staff", "after"), [("same", "smaller"), ("realvis", "x1.5")])
def test_guide_recommends_detail_for_the_role_union(
    config_file: Path, staff: str, after: str
) -> None:
    from datetime import UTC, datetime

    from kitshot.web import guide

    current = load_defaults(config_file) | {
        "style.model": "zimage_turbo",
        "style.staff_model": staff,
        "style.journalist_model": "same",
        "groups.a.detail_size": "off",
    }
    facts = guide.Facts(
        folder_ok=False,
        folder=None,
        folder_gone=False,
        models=None,
        download=None,
        card_available=True,
        card=Hardware("Fake 16 GB", 16 * GIB),
        current_values=current,
        career=None,
        game_date=None,
        syncing=False,
        can_sync=False,
        watching=False,
        worker=None,
        pictures=0,
        first_picture_at=None,
        closed=False,
        now=datetime(2026, 12, 26, tzinfo=UTC),
    )
    result = guide.build(facts)
    assert result is not None
    gpu = next(step for step in result.steps if step.key == "gpu")
    assert gpu.state == guide.ASK and gpu.data["preset"] == "high"
    detail = next(c for c in gpu.data["changes"] if c.key == "groups.a.detail_size")
    assert detail.after == after
