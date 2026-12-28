"""Synthetic component round trips through the compact checkpoint codec."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
from support.paths import ROOT

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from kitshot.render.quantise import NF4_GROUP, Int8Linear, Nf4Linear, block_linears
from kitshot.render.quantized_weights import (
    ANIMAGINE_UNET,
    MANIFEST_FILE,
    WEIGHTS_FILE,
    ZIMAGE_TEXT_ENCODER,
    ZIMAGE_TRANSFORMER,
    export_component,
    load_component,
)


def _model(dtype, device="cpu"):
    return torch.nn.ModuleDict(
        {
            "layers": torch.nn.Sequential(
                torch.nn.Sequential(torch.nn.Linear(64, 64, device=device, dtype=dtype))
            ),
            "transformer_blocks": torch.nn.Sequential(
                torch.nn.Sequential(torch.nn.Linear(64, 64, bias=False, device=device, dtype=dtype))
            ),
            "head": torch.nn.Linear(64, 4, device=device, dtype=dtype),
        }
    )


@pytest.mark.parametrize("production", [ZIMAGE_TRANSFORMER, ZIMAGE_TEXT_ENCODER, ANIMAGINE_UNET])
def test_export_round_trip(tmp_path, monkeypatch, production):
    spec = replace(production, layer_count=2 if production.codec == "nf4" else 1)
    torch.manual_seed(7)
    source = _model(spec.source_dtype)
    state = source.state_dict()
    first, second = tmp_path / "first", tmp_path / "second"
    manifests = [
        export_component(source, state.__getitem__, set(state), spec, path)
        for path in (first, second)
    ]
    assert manifests[0] == manifests[1]
    assert (first / WEIGHTS_FILE).read_bytes() == (second / WEIGHTS_FILE).read_bytes()
    assert (first / MANIFEST_FILE).read_bytes() == (second / MANIFEST_FILE).read_bytes()

    reference = source.to(spec.dtype)
    for name, linear in spec.layers(reference).items():
        parent, _, child = name.rpartition(".")
        setattr(reference.get_submodule(parent), child, spec.layer_type(linear))

    def disabled(*args, **kwargs):
        raise AssertionError("Unexpected runtime conversion")

    monkeypatch.setattr(Int8Linear, "__init__", disabled)
    monkeypatch.setattr(Nf4Linear, "__init__", disabled)
    restored = load_component(_model(spec.dtype, "meta"), spec, first)
    assert reference.state_dict().keys() == restored.state_dict().keys()
    for name, tensor in reference.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name])
    x = torch.randn(3, 64, dtype=spec.dtype)
    for key in reference:
        assert torch.equal(reference[key](x), restored[key](x))
    for name, module in reference.named_modules():
        if isinstance(module, spec.layer_type):
            assert torch.equal(module.weight(), restored.get_submodule(name).weight())


@pytest.mark.parametrize("problem", ["missing", "extra", "shape", "dtype", "digest", "version"])
def test_reject_invalid_component(tmp_path, problem):
    spec = replace(ANIMAGINE_UNET, layer_count=1)
    model = _model(spec.dtype)
    state = model.state_dict()
    path = tmp_path / "export"
    manifest = export_component(model, state.__getitem__, set(state), spec, path)
    weights = path / WEIGHTS_FILE
    payload = load_file(weights)
    key = "transformer_blocks.0.0.weight_int8"
    if problem == "missing":
        del payload[key]
        del manifest["tensors"][key]
    elif problem == "extra":
        payload["extra"] = torch.zeros(1)
        manifest["tensors"]["extra"] = {"dtype": "torch.float32", "shape": [1], "bytes": 4}
    elif problem == "shape":
        payload[key] = payload[key][:1].clone()
        manifest["tensors"][key].update(shape=[1, 64], bytes=64)
    elif problem == "dtype":
        payload[key] = payload[key].to(torch.uint8)
        manifest["tensors"][key]["dtype"] = "torch.uint8"
    elif problem == "version":
        manifest["format_version"] += 1
    if problem in {"missing", "extra", "shape", "dtype"}:
        with safe_open(weights, framework="pt") as reader:
            metadata = reader.metadata()
        # Write a separate file because payload tensors map the original file.
        replacement = path / "replacement.safetensors"
        save_file(payload, replacement, metadata=metadata)
        del payload
        replacement.replace(weights)
        manifest["file"].update(
            bytes=weights.stat().st_size, sha256=hashlib.sha256(weights.read_bytes()).hexdigest()
        )
    elif problem == "digest":
        manifest["file"]["sha256"] = "0" * 64
    (path / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_component(_model(spec.dtype, "meta"), spec, path)


def test_reject_incomplete_source(tmp_path):
    spec = replace(ANIMAGINE_UNET, layer_count=1)
    model = _model(spec.dtype)
    state = model.state_dict()
    with pytest.raises(ValueError, match="Source tensor names"):
        export_component(
            model, state.__getitem__, set(state) - {"head.bias"}, spec, tmp_path / "bad"
        )
    with pytest.raises(ValueError, match="expected 700 layers"):
        export_component(model, state.__getitem__, set(state), ANIMAGINE_UNET, tmp_path / "bad")


@pytest.mark.parametrize("problem", ["dtype", "shape", "nonfinite"])
def test_reject_malformed_source(tmp_path, problem):
    spec = replace(ANIMAGINE_UNET, layer_count=1)
    model = _model(spec.dtype)
    state = model.state_dict()
    if problem == "dtype":
        state["head.bias"] = state["head.bias"].float()
    elif problem == "shape":
        state["head.bias"] = state["head.bias"][:1]
    else:
        state["head.bias"] = torch.full_like(state["head.bias"], float("inf"))
    destination = tmp_path / "bad"
    with pytest.raises(ValueError, match="source tensor|source dtype"):
        export_component(model, state.__getitem__, set(state), spec, destination)
    assert not destination.exists()


@pytest.mark.parametrize("model", ["animagine", "zimage_turbo"])
def test_export_matches_publication_envelope(tmp_path, monkeypatch, model):
    import re
    import shutil

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.check_model_package import PACKAGES, check_package

    stage, legal = tmp_path / "stage", tmp_path / "legal"
    stage.mkdir()
    legal.mkdir()
    package = PACKAGES[model]
    templates = ROOT / "scripts/model_cards" / model
    (legal / "LICENSE").write_text(package.license_marker + "\nAttachment A\n", encoding="utf-8")
    shutil.copyfile(legal / "LICENSE", stage / "LICENSE")
    card = (templates / "README.md").read_text(encoding="utf-8")
    (stage / "README.md").write_text(re.sub(r"\{\{.*?\}\}", "fixture", card), encoding="utf-8")
    if package.restricted:
        shutil.copyfile(templates / "TERMS.md", stage / "TERMS.md")
    for production in (
        [ANIMAGINE_UNET] if package.restricted else [ZIMAGE_TRANSFORMER, ZIMAGE_TEXT_ENCODER]
    ):
        spec = replace(production, layer_count=2 if production.codec == "nf4" else 1)
        source = _model(spec.source_dtype)
        state = source.state_dict()
        directory = stage / spec.component
        export_component(source, state.__getitem__, set(state), spec, directory)
        (directory / "config.json").write_text('{"fixture": true}', encoding="utf-8")
    assert check_package(model, stage, legal) == []
    (directory / "unexpected.bin").touch()
    assert check_package(model, stage, legal) == [
        f"unexpected file: {spec.component}/unexpected.bin"
    ]


def test_pinned_qwen_namespace(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.export_quantized_models import _source_keys

    names = {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"}
    assert _source_keys(names, qwen=True) == {
        "embed_tokens.weight": "model.embed_tokens.weight",
        "layers.0.self_attn.q_proj.weight": "model.layers.0.self_attn.q_proj.weight",
    }
    assert _source_keys(names, qwen=False) == {name: name for name in names}
    with pytest.raises(ValueError, match="namespace"):
        _source_keys(names | {"embed_tokens.weight"}, qwen=True)


@pytest.fixture
def sharded_snapshot(tmp_path, monkeypatch):
    pytest.importorskip("accelerate")
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")

    from kitshot.render import quantized_weights

    def make(model_name):
        torch.manual_seed(7)
        if model_name == "zimage":
            transformer = diffusers.ZImageTransformer2DModel(
                dim=64,
                n_layers=1,
                n_refiner_layers=1,
                n_heads=1,
                n_kv_heads=1,
                cap_feat_dim=64,
                axes_dims=[16, 24, 24],
            )
            qwen = transformers.Qwen3Model(
                transformers.Qwen3Config(
                    vocab_size=32,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=32,
                )
            )
            components = [
                ("ZIMAGE_TRANSFORMER", ZIMAGE_TRANSFORMER, transformer),
                ("ZIMAGE_TEXT_ENCODER", ZIMAGE_TEXT_ENCODER, qwen),
            ]
        else:
            unet = diffusers.UNet2DConditionModel(
                down_block_types=("CrossAttnDownBlock2D",),
                up_block_types=("CrossAttnUpBlock2D",),
                block_out_channels=(32,),
                layers_per_block=1,
                cross_attention_dim=32,
                attention_head_dim=4,
            )
            components = [("ANIMAGINE_UNET", ANIMAGINE_UNET, unet)]

        production = components[0][1]
        snapshot = (
            tmp_path
            / ("models--" + production.repo.replace("/", "--"))
            / "snapshots"
            / production.revision
        )
        specs = []
        for attr, production, model in components:
            count = (
                len(block_linears(model, NF4_GROUP))
                if production.codec == "nf4"
                else sum(
                    isinstance(module, torch.nn.Linear) and production.scope in name
                    for name, module in model.named_modules()
                )
            )
            assert count > 0
            spec = replace(production, layer_count=count)
            monkeypatch.setattr(quantized_weights, attr, spec)
            specs.append(spec)
            component = snapshot / spec.component
            component.mkdir(parents=True)
            qwen = spec.component == "text_encoder"
            if qwen:
                model.config.to_json_file(component / "config.json")
            else:
                model.save_config(component)
            stem = "model" if qwen else "diffusion_pytorch_model"
            state = model.to(spec.source_dtype).state_dict()
            entries = sorted(state)
            weight_map = {}
            for number, keys in enumerate((entries[::2], entries[1::2]), start=1):
                filename = f"{stem}-{number:05d}-of-00002.safetensors"
                payload = {
                    ("model." + key if qwen else key): state[key].contiguous() for key in keys
                }
                save_file(payload, component / filename)
                weight_map.update(dict.fromkeys(payload, filename))
            (component / f"{stem}.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )
        return snapshot, specs

    return make


@pytest.mark.parametrize("model_name", ["zimage", "animagine"])
def test_export_sharded_snapshot(tmp_path, monkeypatch, sharded_snapshot, model_name):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.export_quantized_models import export_snapshot

    snapshot, specs = sharded_snapshot(model_name)
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        export_snapshot(model_name, snapshot, output, "cpu")
    for spec in specs:
        for filename in (WEIGHTS_FILE, MANIFEST_FILE, "config.json"):
            assert (first / spec.component / filename).read_bytes() == (
                second / spec.component / filename
            ).read_bytes()
        manifest = json.loads((first / spec.component / MANIFEST_FILE).read_text())
        assert manifest["source_revision"] == spec.revision
        assert len(manifest["layers"]) == spec.layer_count


@pytest.mark.parametrize(
    "problem,match",
    [
        ("revision", "pinned upstream"),
        ("unsafe_path", "Invalid shard name"),
        ("windows_path", "Invalid shard name"),
        ("shard_inventory", "Shard inventory differs"),
        ("architecture_inventory", "Source tensor names"),
        ("duplicate", "Duplicate JSON key"),
        ("duplicate_tensor", "Duplicate JSON key"),
        ("duplicate_config", "Duplicate JSON key"),
    ],
)
def test_export_rejects_invalid_snapshot(tmp_path, monkeypatch, sharded_snapshot, problem, match):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.export_quantized_models import export_snapshot

    snapshot, specs = sharded_snapshot("animagine")
    component = snapshot / specs[0].component
    index = component / "diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    key = next(iter(weight_map))
    shard = weight_map[key]
    if problem == "revision":
        wrong = snapshot.with_name("0" * 40)
        snapshot.rename(wrong)
        snapshot = wrong
    elif problem in {"unsafe_path", "windows_path"}:
        weight_map[key] = (
            "../bad.safetensors" if problem == "unsafe_path" else r"..\bad.safetensors"
        )
        index.write_text(json.dumps({"weight_map": weight_map}))
    elif problem in {"shard_inventory", "architecture_inventory"}:
        del weight_map[key]
        index.write_text(json.dumps({"weight_map": weight_map}))
        if problem == "architecture_inventory":
            payload = load_file(component / shard)
            del payload[key]
            replacement = component / "replacement.safetensors"
            save_file(payload, replacement)
            del payload
            replacement.replace(component / shard)
    elif problem == "duplicate":
        index.write_text('{"weight_map": {}, "weight_map": ' + json.dumps(weight_map) + "}")
    elif problem == "duplicate_tensor":
        duplicate = json.dumps(key) + ": " + json.dumps(shard)
        index.write_text('{"weight_map": {' + duplicate + ", " + json.dumps(weight_map)[1:] + "}")
    elif problem == "duplicate_config":
        (component / "config.json").write_text('{"sample_size": 8, "sample_size": 16}')
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=match):
        export_snapshot("animagine", snapshot, output, "cpu")
    assert not output.exists()


def test_load_rejects_duplicate_manifest_key(tmp_path):
    spec = replace(ANIMAGINE_UNET, layer_count=1)
    model = _model(spec.dtype)
    state = model.state_dict()
    path = tmp_path / "export"
    export_component(model, state.__getitem__, set(state), spec, path)
    manifest = path / MANIFEST_FILE
    manifest.write_text('{"format_version": 1, ' + manifest.read_text()[1:])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_component(_model(spec.dtype, "meta"), spec, path)


def test_export_rejects_mixed_qwen_namespace(tmp_path, monkeypatch, sharded_snapshot):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.export_quantized_models import export_snapshot

    snapshot, _ = sharded_snapshot("zimage")
    component = snapshot / "text_encoder"
    index = component / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    key = next(iter(weight_map))
    shard = weight_map.pop(key)
    bare_key = key.removeprefix("model.")
    weight_map[bare_key] = shard
    index.write_text(json.dumps({"weight_map": weight_map}))
    payload = load_file(component / shard)
    payload[bare_key] = payload.pop(key)
    replacement = component / "replacement.safetensors"
    save_file(payload, replacement)
    del payload
    replacement.replace(component / shard)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Qwen3 model namespace"):
        export_snapshot("zimage", snapshot, output, "cpu")
    assert not output.exists()
