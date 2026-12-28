"""Production compact loaders on synthetic architectures, with no upstream shards."""

from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from support.paths import ROOT

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from kitshot.render import quantise, quantized_weights, renderer, zimage


@pytest.fixture
def runtime_int8():
    return quantise.quantise_linears, quantise.Int8Linear.__init__


@pytest.fixture
def compact(tmp_path, monkeypatch, runtime_int8):
    torch.manual_seed(7)
    models = {
        "ZIMAGE_TRANSFORMER": diffusers.ZImageTransformer2DModel(
            dim=64,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=1,
            n_kv_heads=1,
            cap_feat_dim=64,
            axes_dims=[16, 24, 24],
        ),
        "ZIMAGE_TEXT_ENCODER": transformers.Qwen3Model(
            transformers.Qwen3Config(
                vocab_size=32,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=32,
            )
        ),
        "ANIMAGINE_UNET": diffusers.UNet2DConditionModel(
            down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",),
            block_out_channels=(32,),
            layers_per_block=1,
            cross_attention_dim=32,
            attention_head_dim=4,
            use_linear_projection=True,
        ),
    }
    references = {}
    for name, model in models.items():
        production = getattr(quantized_weights, name)
        count = (
            len(quantise.block_linears(model, quantise.NF4_GROUP))
            if production.codec == "nf4"
            else sum(
                isinstance(module, torch.nn.Linear) and production.scope in key
                for key, module in model.named_modules()
            )
        )
        spec = replace(production, layer_count=count)
        monkeypatch.setattr(quantized_weights, name, spec)
        model.to(spec.source_dtype)
        state = model.state_dict()
        path = tmp_path / spec.component
        quantized_weights.export_component(model, state.__getitem__, set(state), spec, path)
        if name == "ZIMAGE_TEXT_ENCODER":
            model.config.to_json_file(path / "config.json")
            # The legacy from_pretrained initializes nonpersistent rotary buffers
            # in FP32; dtype conversion of the entire module would round them.
            with TemporaryDirectory() as legacy:
                model.save_pretrained(legacy)
                model = transformers.Qwen3Model.from_pretrained(
                    legacy, dtype=spec.dtype, local_files_only=True
                )
            model.config.use_cache = False
        else:
            model.save_config(path)
        if name != "ZIMAGE_TEXT_ENCODER":
            model.to(spec.dtype)
        for key, module in spec.layers(model).items():
            parent, _, child = key.rpartition(".")
            setattr(model.get_submodule(parent), child, spec.layer_type(module))
        references[spec.component] = model.eval()

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected upstream load or runtime quantization")

    monkeypatch.setattr(quantise.Int8Linear, "__init__", forbidden)
    monkeypatch.setattr(quantise.Nf4Linear, "__init__", forbidden)
    monkeypatch.setattr(quantise, "quantise_linears", forbidden)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)
    monkeypatch.setattr(quantized_weights, "load_local_component", forbidden)
    return tmp_path, references


def assert_same(reference, actual):
    state = actual.state_dict()
    assert state.keys() == reference.state_dict().keys()
    for name, tensor in reference.state_dict().items():
        assert torch.equal(tensor, state[name]), name
    with torch.no_grad():
        for name, layer in reference.named_modules():
            if isinstance(layer, (quantise.Int8Linear, quantise.Nf4Linear)):
                loaded = actual.get_submodule(name)
                assert torch.equal(layer.weight(), loaded.weight()), name
                x = torch.randn(2, layer.in_features, dtype=layer.weight().dtype)
                assert torch.equal(layer(x), loaded(x)), name


def test_examples_and_repeated_qwen_load(compact, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.model_cards.examples import load_animagine, load_zimage

    path, references = compact
    transformer, encoder = load_zimage.load(path)
    unet = load_animagine.load(path)
    for name, actual in (
        ("transformer", transformer),
        ("text_encoder", encoder),
        ("unet", unet),
    ):
        assert_same(references[name], actual)

    with torch.no_grad():
        sample = torch.randn(1, 4, 8, 8, dtype=torch.float16)
        conditioning = torch.randn(1, 3, 32, dtype=torch.float16)
        assert torch.equal(
            references["unet"](sample, 1, conditioning).sample,
            unet(sample, 1, conditioning).sample,
        )
        latent = [torch.randn(16, 1, 4, 4, dtype=torch.bfloat16)]
        timestep = torch.tensor([0.5], dtype=torch.bfloat16)
        caption = [torch.randn(3, 64, dtype=torch.bfloat16)]
        expected = references["transformer"](latent, timestep, caption).sample
        actual = transformer(latent, timestep, caption).sample
        for a, b in zip(expected, actual, strict=True):
            assert torch.equal(a, b)

    # Exercise the real renderer's reload and release path using CPU placement.
    r = object.__new__(zimage.ZImageRenderer)
    r._compact_text_encoder = path / "text_encoder"
    r.encoder = SimpleNamespace(text_encoder=None)
    r._release_text_memory = lambda: None
    original = zimage.load_text_encoder_int8
    monkeypatch.setattr(
        zimage, "load_text_encoder_int8", lambda directory, device: original(directory, "cpu")
    )
    original_to = torch.nn.Module.to

    def to_cpu(module, device, *args, **kwargs):
        return original_to(module, "cpu" if device == "cuda" else device, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", to_cpu)
    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = references["text_encoder"](tokens).last_hidden_state
        for _ in range(2):
            with r._text_encoder_loaded():
                assert r.encoder.text_encoder.config.use_cache is False
                assert torch.equal(r.encoder.text_encoder(tokens).last_hidden_state, expected)
            assert r.encoder.text_encoder is None


@pytest.mark.parametrize("automatic", [False, True])
def test_compact_constructor_routes(compact, monkeypatch, automatic):
    path, references = compact
    # Only auxiliary pipeline loading is faked. Use actual component loader and
    # actual quantized model; the upstream pipeline must receive that model.
    original = renderer.load_animagine_unet_int8
    monkeypatch.setattr(
        renderer, "load_animagine_unet_int8", lambda directory: original(directory, "cpu")
    )
    original_to = torch.nn.Module.to

    def to_cpu(module, device, *args, **kwargs):
        return original_to(module, "cpu" if device == "cuda" else device, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", to_cpu)
    from unittest.mock import Mock

    vae = Mock(dtype=torch.float16)
    pipe = Mock(vae=vae)
    pipe.components = {}

    def from_pretrained(repo, **kwargs):
        assert repo == renderer.ANIMAGINE.repo
        assert kwargs["local_files_only"] is True
        assert kwargs["text_encoder"] is kwargs["text_encoder_2"] is None
        pipe.unet = kwargs["unet"]
        return pipe

    monkeypatch.setattr(diffusers.StableDiffusionXLPipeline, "from_pretrained", from_pretrained)
    monkeypatch.setattr(diffusers, "StableDiffusionXLImg2ImgPipeline", Mock())
    monkeypatch.setattr(renderer, "_scheduler", Mock())
    components = {"unet": path / "unet"}
    if automatic:
        from kitshot.setup import models

        def selected(model):
            assert model == "animagine"
            return components

        monkeypatch.setattr(models, "compact_components", selected, raising=False)
    r = renderer.AnimagineRenderer(compact_components=None if automatic else components)
    assert_same(references["unet"], r.pipe.unet)
    assert {name: p.requires_grad for name, p in r.pipe.unet.named_parameters()} == {
        name: p.requires_grad for name, p in references["unet"].named_parameters()
    }
    assert not any(module.training for module in r.pipe.unet.modules())
    assert not any(buffer.requires_grad for buffer in r.pipe.unet.buffers())
    assert r.int8_layers == quantized_weights.ANIMAGINE_UNET.layer_count


@pytest.mark.parametrize("automatic", [False, True])
def test_zimage_compact_constructor(compact, monkeypatch, automatic):
    from unittest.mock import Mock

    path, references = compact
    original = zimage.load_transformer_nf4
    monkeypatch.setattr(
        zimage, "load_transformer_nf4", lambda device, *, compact: original("cpu", compact=compact)
    )
    codec = Mock(dtype=torch.bfloat16)
    codec.to.return_value = codec
    encoder = Mock(text_encoder=None)

    def from_pretrained(repo, **kwargs):
        assert repo == zimage.ZIMAGE_REPO
        assert kwargs["local_files_only"] is True
        assert kwargs["transformer"] is kwargs["vae"] is kwargs["text_encoder"] is None
        return encoder

    pipeline = Mock()
    pipeline.from_pretrained.side_effect = from_pretrained
    monkeypatch.setattr(diffusers, "ZImagePipeline", pipeline)
    monkeypatch.setattr(diffusers, "ZImageImg2ImgPipeline", Mock())
    monkeypatch.setattr(diffusers.AutoencoderKL, "from_pretrained", Mock(return_value=codec))
    monkeypatch.setattr(diffusers, "FlowMatchEulerDiscreteScheduler", Mock())
    components = {name: path / name for name in ("transformer", "text_encoder")}
    if automatic:
        from kitshot.setup import models

        def selected(model):
            assert model == "zimage_turbo"
            return components

        monkeypatch.setattr(models, "compact_components", selected, raising=False)
    r = zimage.ZImageRenderer(compact_components=None if automatic else components)
    assert r._compact_text_encoder == components["text_encoder"]
    assert r.encoder.text_encoder is None
    assert r.nf4_layers == quantized_weights.ZIMAGE_TRANSFORMER.layer_count
    loaded = pipeline.call_args.kwargs["transformer"]
    assert_same(references["transformer"], loaded)
    with pytest.raises(ValueError, match="Incomplete"):
        zimage.ZImageRenderer(compact_components={"transformer": components["transformer"]})

    # Explicit empty selection must reach the legacy/local conversion route without discovery.
    from kitshot.setup import models

    discovery = Mock(side_effect=AssertionError("Unexpected compact discovery"))
    monkeypatch.setattr(models, "compact_components", discovery)
    cache_root = path / "local-cache"
    legacy_load = Mock(return_value=(loaded, r.nf4_layers))
    monkeypatch.setattr(zimage, "load_transformer_nf4", legacy_load)
    legacy = zimage.ZImageRenderer(compact_components={}, cache_root=cache_root)
    discovery.assert_not_called()
    legacy_load.assert_called_once_with("cuda", cache_root=cache_root)
    assert legacy._compact_text_encoder is None
    assert legacy.encoder.text_encoder is None


@pytest.mark.parametrize("component", ["transformer", "text_encoder"])
def test_duplicate_compact_config_keys_are_rejected(compact, component):
    path, _ = compact
    directory = path / component
    config = directory / "config.json"
    config.write_text('{"duplicate": 1, "duplicate": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        if component == "transformer":
            zimage.load_transformer_nf4("cpu", compact=directory)
        else:
            zimage.load_text_encoder_int8(directory, "cpu")


def test_missing_compact_files_do_not_fall_back(compact):
    path, _ = compact
    (path / "transformer" / "weights.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        zimage.load_transformer_nf4("cpu", compact=path / "transformer")
    (path / "unet" / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        renderer.load_animagine_unet_int8(path / "unet", "cpu")


def test_renderer_switches_and_legacy_int8(compact, runtime_int8, monkeypatch):
    from kitshot.setup import models

    path, references = compact
    original_to = torch.nn.Module.to

    def to_cpu(module, device, *args, **kwargs):
        return original_to(module, "cpu" if device == "cuda" else device, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", to_cpu)
    load_transformer = zimage.load_transformer_nf4
    load_encoder = zimage.load_text_encoder_int8
    load_unet = renderer.load_animagine_unet_int8
    monkeypatch.setattr(
        zimage,
        "load_transformer_nf4",
        lambda device, *, compact: load_transformer("cpu", compact=compact),
    )
    monkeypatch.setattr(
        zimage, "load_text_encoder_int8", lambda folder, device: load_encoder(folder, "cpu")
    )
    monkeypatch.setattr(
        renderer, "load_animagine_unet_int8", lambda folder: load_unet(folder, "cpu")
    )

    def pipeline(**parts):
        return SimpleNamespace(**parts, set_progress_bar_config=Mock())

    def zimage_from_pretrained(repo, **kwargs):
        assert repo == zimage.ZIMAGE_REPO
        assert kwargs["local_files_only"] is True
        assert kwargs["transformer"] is kwargs["vae"] is kwargs["text_encoder"] is None
        return pipeline(text_encoder=None, scheduler=Mock())

    zimage_pipeline = Mock(side_effect=pipeline)
    zimage_pipeline.from_pretrained.side_effect = zimage_from_pretrained
    monkeypatch.setattr(diffusers, "ZImagePipeline", zimage_pipeline)
    monkeypatch.setattr(diffusers, "ZImageImg2ImgPipeline", pipeline)
    vae = Mock(dtype=torch.bfloat16)
    vae.to.return_value = vae
    monkeypatch.setattr(diffusers.AutoencoderKL, "from_pretrained", Mock(return_value=vae))
    monkeypatch.setattr(diffusers, "FlowMatchEulerDiscreteScheduler", Mock())

    zimage_components = {name: path / name for name in ("transformer", "text_encoder")}
    selections = {"zimage_turbo": zimage_components, "animagine": {}}
    selected = Mock(side_effect=selections.__getitem__)
    monkeypatch.setattr(models, "compact_components", selected)

    def sdxl_from_pretrained(repo, **kwargs):
        assert kwargs["local_files_only"] is True
        assert repo in (renderer.ANIMAGINE.repo, renderer.REALVIS.repo)
        if "tokenizer" in kwargs:
            assert kwargs["unet"] is kwargs["vae"] is None
            encoders = [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
            return pipeline(text_encoder=encoders[0], text_encoder_2=encoders[1])
        assert kwargs["text_encoder"] is kwargs["text_encoder_2"] is None
        if repo == renderer.ANIMAGINE.repo and selections["animagine"]:
            unet = kwargs["unet"]
        else:
            assert "unet" not in kwargs
            unet = diffusers.UNet2DConditionModel.from_config(references["unet"].config)
            unet.to(torch.float16)
        return pipeline(
            unet=unet,
            vae=Mock(dtype=torch.float16),
            scheduler=Mock(),
            tokenizer=Mock(),
            tokenizer_2=Mock(),
            text_encoder=None,
            text_encoder_2=None,
            components={"unet": unet, "text_encoder": None, "text_encoder_2": None},
        )

    monkeypatch.setattr(
        diffusers.StableDiffusionXLPipeline, "from_pretrained", sdxl_from_pretrained
    )
    monkeypatch.setattr(diffusers, "StableDiffusionXLImg2ImgPipeline", pipeline)
    monkeypatch.setattr(renderer, "_scheduler", Mock())

    def close(r):
        assert len(r._texts) == 0
        assert not r._embeds
        r._texts.put("synthetic", torch.ones(1))
        r._embeds["synthetic"] = torch.ones(1)
        r.close()
        assert r.pipe is r.img2img is r._denoiser_offload is None
        assert len(r._texts) == 0
        assert not r._embeds

    def check_zimage():
        r = zimage.ZImageRenderer()
        assert r.encoder.text_encoder is None
        assert r.int8_text_layers == 0
        assert r.nf4_layers == quantized_weights.ZIMAGE_TRANSFORMER.layer_count
        assert_same(references["transformer"], r.pipe.transformer)
        assert r.img2img.transformer is r.pipe.transformer
        for _ in range(2):
            with r._text_encoder_loaded():
                assert_same(references["text_encoder"], r.encoder.text_encoder)
                assert r.int8_text_layers == quantized_weights.ZIMAGE_TEXT_ENCODER.layer_count
                assert r.encoder.text_encoder.config.use_cache is False
            assert r.encoder.text_encoder is None
        close(r)
        assert r.encoder is None

    def check_sdxl_encoders(r):
        assert r.pipe.text_encoder is r.pipe.text_encoder_2 is None
        with r._encoders_on_gpu():
            assert r.pipe.text_encoder is not None
            assert r.pipe.text_encoder_2 is not None
        assert r.pipe.text_encoder is r.pipe.text_encoder_2 is None
        assert r.img2img.text_encoder is r.img2img.text_encoder_2 is None

    def check_legacy(spec):
        convert, init = runtime_int8
        with monkeypatch.context() as legacy:
            legacy.setattr(quantise.Int8Linear, "__init__", init)
            spy = Mock(side_effect=lambda unet, scope, device: convert(unet, scope, "cpu"))
            legacy.setattr(quantise, "quantise_linears", spy)
            r = renderer.SdxlRenderer(spec)
            spy.assert_called_once_with(r.pipe.unet, "transformer_blocks", "cuda")
            assert r.int8_layers == quantized_weights.ANIMAGINE_UNET.layer_count
            assert (
                sum(isinstance(m, quantise.Int8Linear) for m in r.pipe.unet.modules())
                == r.int8_layers
            )
            check_sdxl_encoders(r)
            close(r)

    check_legacy(renderer.ANIMAGINE)
    selections["animagine"] = {"unet": path / "unet"}
    check_zimage()
    r = renderer.AnimagineRenderer()
    assert_same(references["unet"], r.pipe.unet)
    assert r.img2img.unet is r.pipe.unet
    assert r.int8_layers == quantized_weights.ANIMAGINE_UNET.layer_count
    check_sdxl_encoders(r)
    close(r)
    check_zimage()
    check_legacy(renderer.REALVIS)
    check_zimage()
    assert selected.call_args_list == [
        call("animagine"),
        call("zimage_turbo"),
        call("animagine"),
        call("zimage_turbo"),
        call("zimage_turbo"),
    ]
