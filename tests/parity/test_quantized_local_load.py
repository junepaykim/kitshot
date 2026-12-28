"""Offline component round trips using synthetic upstream shards."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from kitshot.render import gpu

gpu.prepare_environment()
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from kitshot.render import quantized_weights as codec
from kitshot.render.quantise import quantise_blocks_nf4, quantise_linears


def model():
    return torch.nn.Sequential(
        torch.nn.ModuleDict({"layers": torch.nn.Sequential(torch.nn.Linear(64, 64))}),
    )


@pytest.mark.parametrize("component", ["transformer", "text_encoder"])
def test_local_cache_round_trip(tmp_path: Path, component: str, monkeypatch, caplog):
    spec = replace(
        codec.ZIMAGE_TRANSFORMER if component == "transformer" else codec.ZIMAGE_TEXT_ENCODER,
        layer_count=1,
    )
    torch.manual_seed(21)
    source = model().to(spec.source_dtype)
    original = source.to(spec.dtype)
    source = model().to(spec.source_dtype)
    source.load_state_dict(original.state_dict())
    prefix = "model." if component == "text_encoder" else ""
    state = {prefix + key: value for key, value in source.state_dict().items()}
    stem = "model" if prefix else "diffusion_pytorch_model"
    save_file(state, tmp_path / "source.safetensors")
    (tmp_path / f"{stem}.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "source.safetensors")})
    )
    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 10**12)
    cache = tmp_path / "cache"
    fetch = lambda name: str(tmp_path / name)
    first = codec.load_local_component(model(), spec, cache, fetch, device="cpu")
    assert first is not None
    if prefix:
        quantise_linears(original, "layers.", "cpu")
    else:
        quantise_blocks_nf4(original, "cpu")

    def unexpected(*args, **kwargs):
        pytest.fail("cold cache load must not read or convert upstream weights")

    export = codec.export_component
    monkeypatch.setattr(codec, "export_component", unexpected)
    abandoned = cache / ".conversion-abcd1234" / "component"
    abandoned.mkdir(parents=True)
    (abandoned / codec.WEIGHTS_FILE).write_bytes(b"partial")
    second = codec.load_local_component(model(), spec, cache, unexpected, device="cpu")
    assert not abandoned.parent.exists()
    assert second is not None
    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, first.state_dict()[key])
        assert torch.equal(tensor, second.state_dict()[key])
    x = torch.randn(3, 64, dtype=spec.dtype)
    layer = lambda m: m.get_submodule("0.layers.0")
    assert torch.equal(layer(original).weight(), layer(second).weight())
    assert torch.equal(layer(original)(x), layer(second)(x))
    directory = next(cache.iterdir())
    del first, second  # Release the memory maps before simulating damage on Windows.
    monkeypatch.setattr(codec, "export_component", export)
    for damage in ("version", "malformed", "truncated", "header", "corrupt", "missing"):
        manifest_path = directory / codec.MANIFEST_FILE
        weights = directory / codec.WEIGHTS_FILE
        if damage == "version":
            manifest = json.loads(manifest_path.read_text())
            manifest["format_version"] = -1
            manifest_path.write_text(json.dumps(manifest))
        elif damage == "malformed":
            manifest_path.write_bytes(b"{")
        elif damage == "truncated":
            weights.write_bytes(b"truncated")
        elif damage == "header":
            weights.write_bytes(b"bad")
            manifest = json.loads(manifest_path.read_text())
            manifest["file"] = codec._file_info(weights)
            manifest_path.write_text(json.dumps(manifest))
        elif damage == "corrupt":
            data = weights.read_bytes()
            weights.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        else:
            weights.unlink()
        caplog.clear()
        assert codec.load_local_component(model(), spec, cache, unexpected, device="cpu") is None
        assert len(caplog.records) == 1
        assert "invalid" in caplog.text
        assert list(cache.iterdir()) == []
        rebuilt = codec.load_local_component(model(), spec, cache, fetch, device="cpu")
        assert rebuilt is not None
        hit = codec.load_local_component(model(), spec, cache, unexpected, device="cpu")
        assert hit is not None
        assert torch.equal(layer(original)(x), layer(hit)(x))
        assert len(caplog.records) == 1
        del rebuilt, hit


def test_low_space_leaves_no_cache(tmp_path, monkeypatch, caplog):
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 0)
    cache = tmp_path / "cache"

    def unexpected(name):
        pytest.fail("low space must skip upstream cache conversion")

    assert codec.load_local_component(model(), spec, cache, unexpected, device="cpu") is None
    assert not cache.exists()
    assert len(caplog.records) == 1


def test_compact_hook_uses_validated_component_without_local_conversion(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    from kitshot.render.zimage import _cached_component

    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    original = transformers.Qwen3Model(config).to(torch.bfloat16)
    spec = replace(codec.ZIMAGE_TEXT_ENCODER, layer_count=7)
    monkeypatch.setattr(codec, "ZIMAGE_TEXT_ENCODER", spec)
    compact = tmp_path / "compact"
    state = original.state_dict()
    codec.export_component(original, state.__getitem__, set(state), spec, compact)
    config.to_json_file(compact / "config.json")
    cache = tmp_path / "derived"

    def unexpected(*args, **kwargs):
        pytest.fail("compact component must bypass local conversion")

    monkeypatch.setattr(codec, "load_local_component", unexpected)
    loaded, count = _cached_component("text_encoder", cache, compact, "cpu")
    assert count == 7
    quantise_linears(original, "layers.", "cpu")
    for key, value in original.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])
    assert not cache.exists()
    (compact / codec.MANIFEST_FILE).write_text("{}")
    with pytest.raises(ValueError, match="manifest identity"):
        _cached_component("text_encoder", cache, compact, "cpu")
    assert not cache.exists()


def test_interrupted_export_removes_staging(tmp_path, monkeypatch, caplog):
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    source = model().to(torch.float32).state_dict()
    save_file(source, tmp_path / "source.safetensors")
    (tmp_path / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(source, "source.safetensors")})
    )
    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 10**12)

    def interrupted(model, read, names, spec, directory, *, device):
        directory.mkdir()
        (directory / codec.WEIGHTS_FILE).write_bytes(b"partial")
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(codec, "export_component", interrupted)
    cache = tmp_path / "derived"
    assert (
        codec.load_local_component(
            model(), spec, cache, lambda name: str(tmp_path / name), device="cpu"
        )
        is None
    )
    assert list(cache.iterdir()) == []
    assert len(caplog.records) == 1


def test_upstream_revision_mismatch_bypasses_local_cache(tmp_path, monkeypatch, caplog):
    pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    hub = pytest.importorskip("huggingface_hub")
    from kitshot.render.zimage import _cached_component

    monkeypatch.setattr(
        hub,
        "hf_hub_download",
        lambda *args, **kwargs: str(
            tmp_path / "snapshots" / "new-revision" / "text_encoder" / "config.json"
        ),
    )

    def unexpected(*args, **kwargs):
        pytest.fail("a different upstream revision must bypass local materialization")

    monkeypatch.setattr(codec, "load_local_component", unexpected)
    assert _cached_component("text_encoder", tmp_path / "derived", None, "cpu") is None
    assert len(caplog.records) == 1


def test_reclaims_crashed_owner_before_free_space(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    staging = cache / ".conversion-crash123" / "component"
    script = """
import sys
from pathlib import Path
from kitshot.setup.cleanup import quantized_cache_lock
cache = Path(sys.argv[1])
with quantized_cache_lock(cache):
    staging = cache / ".conversion-crash123" / "component"
    staging.mkdir(parents=True)
    (staging / "weights.safetensors").write_bytes(b"partial")
    print("ready", flush=True)
    sys.stdin.read()
"""
    owner = subprocess.Popen(
        [sys.executable, "-c", script, str(cache)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)

    def unexpected(*args):
        pytest.fail("busy cache must skip conversion and disk space checks")

    try:
        assert owner.stdout.readline().strip() == "ready"
        monkeypatch.setattr("kitshot.setup.models.free_space", unexpected)
        assert codec.load_local_component(model(), spec, cache, unexpected, device="cpu") is None
        assert (staging / codec.WEIGHTS_FILE).read_bytes() == b"partial"
    finally:
        owner.kill()
        owner.communicate(timeout=10)

    def space(path):
        assert not staging.parent.exists()
        return 0

    monkeypatch.setattr("kitshot.setup.models.free_space", space)
    assert codec.load_local_component(model(), spec, cache, unexpected, device="cpu") is None
    assert not staging.parent.exists()


def test_staging_recovery_preserves_unrelated_directories_and_links(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    unrelated = cache / ".conversion-unrelated" / "component"
    unrelated.mkdir(parents=True)
    (unrelated / codec.WEIGHTS_FILE).write_bytes(b"unrelated")
    wrong_layout = cache / ".conversion-12345678" / "component"
    wrong_layout.mkdir(parents=True)
    (wrong_layout / "notes.txt").write_bytes(b"unrelated")
    empty = cache / ".conversion-87654321"
    empty.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / codec.WEIGHTS_FILE
    target.write_bytes(b"outside")
    linked_file = cache / ".conversion-linkfile" / "component"
    linked_file.mkdir(parents=True)
    try:
        (cache / ".conversion-linkroot").symlink_to(outside, target_is_directory=True)
        (cache / ".conversion-linkcomp").mkdir()
        (cache / ".conversion-linkcomp" / "component").symlink_to(outside, target_is_directory=True)
        (linked_file / codec.WEIGHTS_FILE).symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 0)
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    assert codec.load_local_component(model(), spec, cache, str, device="cpu") is None
    assert not empty.exists()
    assert (unrelated / codec.WEIGHTS_FILE).read_bytes() == b"unrelated"
    assert (wrong_layout / "notes.txt").read_bytes() == b"unrelated"
    assert (cache / ".conversion-linkroot").is_symlink()
    assert (cache / ".conversion-linkcomp" / "component").is_symlink()
    assert (linked_file / codec.WEIGHTS_FILE).is_symlink()
    assert target.read_bytes() == b"outside"


@pytest.mark.parametrize("redirect", ["staging", "component"])
def test_staging_recovery_skips_junctions(tmp_path, monkeypatch, redirect):
    cache = tmp_path / "cache"
    staging = cache / ".conversion-12345678"
    component = staging / "component"
    component.mkdir(parents=True)
    weights = component / codec.WEIGHTS_FILE
    weights.write_bytes(b"partial")
    junction = staging if redirect == "staging" else component
    original = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda path: path == junction or original(path))
    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 0)
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    assert codec.load_local_component(model(), spec, cache, str, device="cpu") is None
    assert weights.read_bytes() == b"partial"


def _upstream_shards(snapshot, spec, source):
    directory = snapshot / spec.component
    directory.mkdir(parents=True)
    if spec.codec == "nf4":
        source.save_config(directory)
    else:
        source.config.to_json_file(directory / "config.json")
    prefix = "" if spec.codec == "nf4" else "model."
    stem = "diffusion_pytorch_model" if spec.codec == "nf4" else "model"
    state = list(source.state_dict().items())
    weight_map = {}
    for i in range(2):
        shard = f"{stem}-{i + 1:05d}-of-00002.safetensors"
        tensors = {prefix + key: value for key, value in state[i::2]}
        save_file(tensors, directory / shard)
        weight_map.update(dict.fromkeys(tensors, shard))
    (directory / f"{stem}.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )


@pytest.mark.parametrize("component", ["transformer", "text_encoder"])
def test_renderer_loads_pinned_shards_then_only_cached_weights(tmp_path, monkeypatch, component):
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    from kitshot.render import quantise, zimage

    torch.manual_seed(38)
    cache = tmp_path / "derived"
    renderer = object.__new__(zimage.ZImageRenderer)
    renderer._cache_root = cache
    if component == "transformer":
        source = diffusers.ZImageTransformer2DModel(
            dim=64,
            n_heads=4,
            n_kv_heads=4,
            n_layers=1,
            n_refiner_layers=1,
            cap_feat_dim=32,
            axes_dims=[4, 6, 6],
            axes_lens=[64, 64, 64],
            in_channels=4,
        )
        # Diffusers leaves some pad parameters uninitialized until checkpoint load.
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.normal_(std=0.02)
        spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=18)
        monkeypatch.setattr(codec, "ZIMAGE_TRANSFORMER", spec)
        x = torch.randn(4, 1, 8, 8, dtype=spec.dtype)
        caption = torch.randn(8, 32, dtype=spec.dtype)

        def forward(model):
            return model([x], torch.tensor([0.5]), [caption]).sample[0]

        def load():
            return zimage.load_transformer_nf4("cpu", cache_root=cache)
    else:
        config = transformers.Qwen3Config(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        source = transformers.Qwen3Model(config).bfloat16()
        spec = replace(codec.ZIMAGE_TEXT_ENCODER, layer_count=7)
        monkeypatch.setattr(codec, "ZIMAGE_TEXT_ENCODER", spec)

        def forward(model):
            return model(torch.tensor([[2, 8, 4, 9]]), use_cache=False).last_hidden_state

        def load():
            encoder = renderer._load_text_encoder(device="cpu")
            assert encoder.config.use_cache is False
            return encoder, renderer.int8_text_layers

    snapshot = tmp_path / "snapshots" / spec.revision
    _upstream_shards(snapshot, spec, source)
    if spec.codec == "nf4":
        count = quantise_blocks_nf4(source.to(spec.dtype).eval(), "cpu")
    else:
        # Loading with dtype preserves Qwen's nonpersistent rotary frequencies in FP32.
        # Casting the whole model to BF16 would round them and change the reference.
        source = transformers.Qwen3Model.from_pretrained(
            snapshot / component, dtype=spec.dtype, local_files_only=True
        )
        count = quantise_linears(source, "layers.", "cpu")
    assert count == spec.layer_count
    with torch.no_grad():
        expected = forward(source)
    assert torch.isfinite(expected).all()

    def unexpected(*args, **kwargs):
        pytest.fail("renderer must not stream or reconvert the weights")

    reads = []

    def fetch(repo, filename, *, local_files_only, revision=None):
        assert repo == zimage.ZIMAGE_REPO and local_files_only
        if filename != f"{component}/config.json":
            assert revision == spec.revision
            reads.append(filename)
        return str(snapshot / filename)

    monkeypatch.setattr(hub, "hf_hub_download", fetch)
    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 10**12)
    monkeypatch.setattr(diffusers.ZImagePipeline, "from_pretrained", unexpected)
    monkeypatch.setattr(diffusers.ZImageTransformer2DModel, "load_config", unexpected)
    monkeypatch.setattr(quantise, "quantise_linears", unexpected)
    first, first_count = load()
    assert first_count == count
    assert len(reads) == 3  # The pinned index and both shards.
    directory = cache / f"{component}-{spec.revision}-v{codec.FORMAT_VERSION}"
    assert list(cache.iterdir()) == [directory]
    assert {p.name for p in directory.iterdir()} == {codec.MANIFEST_FILE, codec.WEIGHTS_FILE}

    def config_only(repo, filename, **kwargs):
        if filename != f"{component}/config.json":
            pytest.fail("cold load requested upstream shards or index")
        return fetch(repo, filename, **kwargs)

    monkeypatch.setattr(hub, "hf_hub_download", config_only)
    monkeypatch.setattr(codec, "export_component", unexpected)
    monkeypatch.setattr(quantise, "quantise_blocks_nf4", unexpected)
    monkeypatch.setattr(spec.layer_type, "__init__", unexpected)
    second, second_count = load()
    assert second is not first and second_count == count
    for loaded in (first, second):
        actual = loaded.state_dict()
        assert actual.keys() == source.state_dict().keys()
        for name, tensor in source.state_dict().items():
            assert tensor.dtype == actual[name].dtype and torch.equal(tensor, actual[name]), name
        for name, buffer in source.named_buffers():
            assert torch.equal(buffer, loaded.get_buffer(name)), name
        for name, layer in source.named_modules():
            if isinstance(layer, spec.layer_type):
                assert torch.equal(layer.weight(), loaded.get_submodule(name).weight()), name
        with torch.no_grad():
            assert torch.equal(expected, forward(loaded))


def test_reclaims_only_superseded_component_before_space_check(tmp_path, monkeypatch):
    cache = tmp_path / "derived"
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    old_revision = replace(spec, revision="a" * 40)
    previous = cache / f"transformer-{old_revision.revision}-v{codec.FORMAT_VERSION}"
    old_format = cache / f"transformer-{spec.revision}-v0"
    other = cache / f"text_encoder-{spec.revision}-v{codec.FORMAT_VERSION}"
    source = model()
    state = source.state_dict()
    codec.export_component(source, state.__getitem__, set(state), old_revision, previous)
    with monkeypatch.context() as old:
        old.setattr(codec, "FORMAT_VERSION", 0)
        codec.export_component(source, state.__getitem__, set(state), spec, old_format)
    other.mkdir()
    (other / codec.WEIGHTS_FILE).write_bytes(b"keep")

    def space(path):
        assert not previous.exists() and not old_format.exists()
        assert (other / codec.WEIGHTS_FILE).read_bytes() == b"keep"
        return 0

    monkeypatch.setattr("kitshot.setup.models.free_space", space)
    assert codec.load_local_component(model(), spec, cache, str, device="cpu") is None
    assert list(cache.iterdir()) == [other]


@pytest.mark.parametrize("failure", ["oom", "permission", "busy", "architecture"])
def test_transient_failures_preserve_published_component(tmp_path, monkeypatch, caplog, failure):
    from contextlib import nullcontext

    from kitshot.setup.cleanup import quantized_cache_lock

    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    cache = tmp_path / "derived"
    directory = cache / f"transformer-{spec.revision}-v{codec.FORMAT_VERSION}"
    source = model()
    state = source.state_dict()
    codec.export_component(source, state.__getitem__, set(state), spec, directory)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}

    def fail(*args, **kwargs):
        if failure == "oom":
            raise torch.OutOfMemoryError("CUDA out of memory")
        raise PermissionError("simulated read failure")

    with monkeypatch.context() as patch:
        if failure == "permission":
            patch.setattr(codec, "_file_info", fail)
        if failure == "oom":
            patch.setattr(torch.nn.Module, "to", fail)
        skeleton = torch.nn.Identity() if failure == "architecture" else model()
        with quantized_cache_lock(cache) if failure == "busy" else nullcontext():
            assert codec.load_local_component(skeleton, spec, cache, str, device="cpu") is None
    assert len(caplog.records) == 1
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    assert codec.load_local_component(model(), spec, cache, str, device="cpu") is not None


@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize(
    "unsafe", ["extra", "subdirectory", "junction", "link", "file_link", "hardlink"]
)
def test_recovery_never_removes_unowned_component(tmp_path, monkeypatch, current, unsafe):
    spec = replace(codec.ZIMAGE_TRANSFORMER, layer_count=1)
    cache = tmp_path / "derived"
    cache.mkdir()
    revision = spec.revision if current else "a" * 40
    directory = cache / f"transformer-{revision}-v{codec.FORMAT_VERSION}"
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / codec.WEIGHTS_FILE
    target.write_bytes(b"outside")

    def symlink(path, target):
        try:
            path.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

    if unsafe == "link":
        (outside / codec.MANIFEST_FILE).write_bytes(b"{}")
        symlink(directory, outside)
    else:
        directory.mkdir()
        (directory / codec.MANIFEST_FILE).write_bytes(b"{}")
        weights = directory / codec.WEIGHTS_FILE
        if unsafe == "file_link":
            symlink(weights, target)
        elif unsafe == "hardlink":
            weights.hardlink_to(target)
        elif unsafe == "subdirectory":
            weights.mkdir()
        else:
            weights.write_bytes(b"damaged")
            if unsafe == "extra":
                (directory / "notes.txt").write_bytes(b"keep")
            else:
                original = Path.is_junction
                monkeypatch.setattr(Path, "is_junction", lambda p: p == directory or original(p))

    monkeypatch.setattr("kitshot.setup.models.free_space", lambda _: 0)
    before = set(directory.iterdir())
    assert codec.load_local_component(model(), spec, cache, str, device="cpu") is None
    assert set(directory.iterdir()) == before
    assert (directory / codec.MANIFEST_FILE).read_bytes() == b"{}"
    assert target.read_bytes() == b"outside"
