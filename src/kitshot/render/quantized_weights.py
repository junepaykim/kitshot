"""Versioned, local-only component tensor format for Kitshot's compact checkpoints.

Import after preparing the GPU environment. A component uses weights.safetensors and
manifest.json; architecture configuration and auxiliary files are supplied separately.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from kitshot.render.quantise import NF4_CODE, NF4_GROUP, Int8Linear, Nf4Linear, block_linears

FORMAT_VERSION = 1
WEIGHTS_FILE = "weights.safetensors"
MANIFEST_FILE = "manifest.json"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


@dataclass(frozen=True)
class ComponentSpec:
    repo: str
    revision: str
    component: str
    dtype: torch.dtype
    codec: str
    scope: str
    layer_count: int
    source_dtype: torch.dtype

    @property
    def layer_type(self) -> type[Int8Linear | Nf4Linear]:
        return Nf4Linear if self.codec == "nf4" else Int8Linear

    def layers(self, model: torch.nn.Module) -> dict[str, torch.nn.Linear]:
        names = (
            block_linears(model, NF4_GROUP)
            if self.codec == "nf4"
            else [
                name
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear) and self.scope in name
            ]
        )
        if len(names) != self.layer_count:
            raise ValueError(
                f"{self.component}: expected {self.layer_count} layers, got {len(names)}"
            )
        return {name: model.get_submodule(name) for name in sorted(names)}

    def identity(self) -> dict[str, Any]:
        parameters = (
            {"group_size": NF4_GROUP, "codebook": list(NF4_CODE), "packing": "low-nibble-first"}
            if self.codec == "nf4"
            else {"axis": 0, "maximum": 127, "minimum_scale": 1e-8}
        )
        return {
            "format_version": FORMAT_VERSION,
            "source_repo": self.repo,
            "source_revision": self.revision,
            "component": self.component,
            "dtype": str(self.dtype),
            "source_dtype": str(self.source_dtype),
            "codec": self.codec,
            "parameters": parameters,
            "layer_count": self.layer_count,
        }


ZIMAGE_TRANSFORMER = ComponentSpec(
    "Tongyi-MAI/Z-Image-Turbo",
    "f332072aa78be7aecdf3ee76d5c247082da564a6",
    "transformer",
    torch.bfloat16,
    "nf4",
    "",
    238,
    torch.float32,
)
ZIMAGE_TEXT_ENCODER = ComponentSpec(
    ZIMAGE_TRANSFORMER.repo,
    ZIMAGE_TRANSFORMER.revision,
    "text_encoder",
    torch.bfloat16,
    "int8",
    "layers.",
    252,
    torch.bfloat16,
)
ANIMAGINE_UNET = ComponentSpec(
    "cagliostrolab/animagine-xl-4.0",
    "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
    "unet",
    torch.float16,
    "int8",
    "transformer_blocks",
    700,
    torch.float16,
)


def _inventory(tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    return {
        name: {"dtype": str(t.dtype), "shape": list(t.shape), "bytes": t.numel() * t.element_size()}
        for name, t in sorted(tensors.items())
    }


def _layer_inventory(layers: dict[str, torch.nn.Linear]) -> dict[str, Any]:
    return {
        name: {
            "in_features": layer.in_features,
            "out_features": layer.out_features,
            "bias": layer.bias is not None,
        }
        for name, layer in layers.items()
    }


def _file_info(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}


def _manifest(
    spec: ComponentSpec,
    layers: dict[str, torch.nn.Linear],
    tensors: dict[str, torch.Tensor],
    file_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        **spec.identity(),
        "layers": _layer_inventory(layers),
        "tensors": _inventory(tensors),
        "file": file_info,
    }


def _metadata(spec: ComponentSpec) -> dict[str, str]:
    # One metadata key keeps the serialized header deterministic.
    notices = {
        "unet": "junpyungk converted 700 UNet transformer-block Linear weights from FP16 to "
        "per-output-channel INT8 for storage, kept the other UNet weights in FP16 "
        "and did no retraining.",
        "transformer": "junpyungk converted 238 transformer Linear weights to NF4 in groups of 64 "
        "after casting to BF16, retaining the other weights in BF16.",
        "text_encoder": "junpyungk converted 252 Qwen3 decoder Linear weights to per-output-channel "
        "INT8 for storage, retaining the other weights in BF16.",
    }
    fields = {
        **spec.identity(),
        "format_version": str(FORMAT_VERSION),
        "changes": notices[spec.component],
        "modified_by": "junpyungk",
        "author": spec.repo.split("/")[0],
        "license": "openrail++" if spec.component == "unet" else "apache-2.0",
    }
    return {"kitshot": json.dumps(fields, sort_keys=True)}


def _runtime_dtype(tensor: torch.Tensor, spec: ComponentSpec) -> torch.dtype:
    return spec.dtype if tensor.is_floating_point() else tensor.dtype


def export_component(
    model: torch.nn.Module,
    read_tensor: Callable[[str], torch.Tensor],
    source_names: set[str],
    spec: ComponentSpec,
    directory: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export using the current quantizers and an independently constructed architecture.

    The reader can memory-map source shards; only one original Linear is converted at a time.
    The destination must not exist.
    """
    state = model.state_dict()
    if state.keys() != source_names:
        raise ValueError("Source tensor names do not match architecture")
    layers = spec.layers(model)

    def read(name: str) -> torch.Tensor:
        tensor = read_tensor(name)
        reference = state[name]
        expected_dtype = spec.source_dtype if reference.is_floating_point() else reference.dtype
        if tensor.shape != reference.shape or tensor.dtype != expected_dtype:
            raise ValueError(f"Invalid source dtype or shape: {name}")
        tensor = tensor.to(_runtime_dtype(reference, spec))
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite source tensor after runtime cast: {name}")
        return tensor

    payload = {}
    consumed = set()
    for name, linear in layers.items():
        source = torch.nn.Linear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device="meta",
            dtype=spec.dtype,
        )
        for attr in ("weight", "bias") if linear.bias is not None else ("weight",):
            key = f"{name}.{attr}"
            setattr(source, attr, torch.nn.Parameter(read(key), requires_grad=False))
            consumed.add(key)
        quantized = spec.layer_type(source, device)
        for attr, tensor in quantized.state_dict().items():
            if attr != "pairs":  # Derived deterministically when loading NF4.
                payload[f"{name}.{attr}"] = tensor.cpu().contiguous().clone()

    for name in sorted(state.keys() - consumed):
        payload[name] = read(name).cpu().contiguous().clone()

    directory.mkdir(parents=True, exist_ok=False)
    path = directory / WEIGHTS_FILE
    save_file(dict(sorted(payload.items())), path, metadata=_metadata(spec))
    manifest = _manifest(spec, layers, payload, _file_info(path))
    (directory / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


class _InvalidComponent(ValueError):
    """A failed codec check, distinct from an I/O, architecture or device failure."""


def load_component(
    model: torch.nn.Module,
    spec: ComponentSpec,
    directory: Path,
    *,
    device: str = "cpu",
) -> torch.nn.Module:
    """Load into an architecture skeleton without original shards or quantization."""
    try:
        manifest = read_json(directory / MANIFEST_FILE)
    except ValueError as exc:
        raise _InvalidComponent(f"Unreadable component manifest: {exc}") from exc
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value for key, value in spec.identity().items()
    ):
        raise _InvalidComponent("Unsupported component manifest identity")
    layers = spec.layers(model)
    path = directory / WEIGHTS_FILE
    file_info = _file_info(path)
    if manifest.get("file") != file_info:
        raise _InvalidComponent("Component file size or digest mismatch")
    try:
        with safe_open(path, framework="pt") as reader:
            if reader.metadata() != _metadata(spec):
                raise _InvalidComponent("Component safetensors metadata mismatch")
    except SafetensorError as exc:
        # The same exception type also covers I/O and memory-mapping failures.
        if not str(exc).startswith("Error while deserializing header:"):
            raise
        raise _InvalidComponent("Invalid component safetensors header") from exc
    payload = load_file(path, device="cpu")
    if manifest != _manifest(spec, layers, payload, file_info):
        raise _InvalidComponent("Component manifest mismatch")

    replacements = {}
    state = model.state_dict()
    for name, linear in layers.items():
        attrs = ("packed", "absmax") if spec.codec == "nf4" else ("weight_int8", "weight_scale")
        if linear.bias is not None:
            attrs += ("bias",)
        keys = {f"{name}.{attr}" for attr in attrs}
        if not keys <= payload.keys():
            raise _InvalidComponent(f"Missing packed tensors for {name}")
        buffers = {attr: payload.pop(f"{name}.{attr}") for attr in attrs}
        try:
            replacements[name] = spec.layer_type.from_buffers(linear, buffers, spec.dtype)
        except ValueError as exc:
            raise _InvalidComponent(str(exc)) from exc
        del state[f"{name}.weight"]
        if linear.bias is not None:
            del state[f"{name}.bias"]

    if payload.keys() != state.keys():
        raise _InvalidComponent("Retained tensor names do not match architecture")
    for key, tensor in payload.items():
        reference = state[key]
        if tensor.shape != reference.shape or tensor.dtype != _runtime_dtype(reference, spec):
            raise _InvalidComponent(f"Invalid retained dtype or shape: {key}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise _InvalidComponent(f"Nonfinite retained tensor: {key}")

    for name, layer in replacements.items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, layer)
        for attr, tensor in layer.state_dict().items():
            payload[f"{name}.{attr}"] = tensor
    model.load_state_dict(payload, strict=True, assign=True)
    return model.requires_grad_(False).to(device).eval()


def load_local_component(
    model: torch.nn.Module,
    spec: ComponentSpec,
    cache_root: Path,
    fetch: Callable[[str], str],
    *,
    device: str,
) -> torch.nn.Module | None:
    """Publish a pinned upstream derivative only after strict verification."""
    from kitshot.render.gpu import is_fatal
    from kitshot.setup.cleanup import (
        quantized_cache_lock,
        quantized_entry_files,
        reclaim_quantized_cache,
        remove_quantized_entry,
    )
    from kitshot.setup.models import SPACE_MARGIN, free_space

    directory = cache_root / f"{spec.component}-{spec.revision}-v{FORMAT_VERSION}"
    try:
        with quantized_cache_lock(cache_root):
            reclaim_quantized_cache(cache_root, current=directory)
            if directory.exists() or directory.is_symlink() or directory.is_junction():
                files = quantized_entry_files(directory)
                if files is None:
                    raise OSError("Unrecognized local component layout")
                try:
                    if len(files) != 2:
                        raise _InvalidComponent("Incomplete local component")
                    return load_component(model, spec, directory, device=device)
                except _InvalidComponent:
                    # Leave the except block first: its traceback can hold a Windows
                    # memory mapping open. Stream this time and rebuild on the next load.
                    pass
                remove_quantized_entry(directory)
                logging.getLogger("kitshot").warning(
                    "Z-Image %s local quantized cache invalid; using streaming conversion",
                    spec.component,
                )
                return None
            state = model.state_dict()
            size = sum(
                t.numel() * torch.empty((), dtype=_runtime_dtype(t, spec)).element_size()
                for t in state.values()
            )
            for name, linear in spec.layers(model).items():
                count = state[f"{name}.weight"].numel()
                item_size = torch.empty((), dtype=spec.dtype).element_size()
                packed_size = (
                    count // 2 + count // NF4_GROUP * item_size
                    if spec.codec == "nf4"
                    else count + linear.out_features * item_size
                )
                size += packed_size - count * item_size
            free = free_space(cache_root)
            if free is None or free < size + SPACE_MARGIN:
                logging.getLogger("kitshot").warning(
                    "Z-Image %s local quantized cache skipped (insufficient free space); "
                    "using streaming conversion",
                    spec.component,
                )
                return None

            stem = "model" if spec.component == "text_encoder" else "diffusion_pytorch_model"
            index = json.loads(Path(fetch(f"{stem}.safetensors.index.json")).read_text("utf-8"))
            weights = index["weight_map"]
            with ExitStack() as stack:
                readers = {}
                for shard in sorted(set(weights.values())):
                    if Path(shard).name != shard or not shard.endswith(".safetensors"):
                        raise ValueError("Invalid upstream shard name")
                    reader = stack.enter_context(safe_open(fetch(shard), framework="pt"))
                    if set(reader.keys()) != {
                        key for key, value in weights.items() if value == shard
                    }:
                        raise ValueError("Upstream shard inventory differs")
                    readers[shard] = reader

                qwen = spec.component == "text_encoder"
                if qwen and not all(key.startswith("model.") for key in weights):
                    raise ValueError("Expected upstream Qwen3 model namespace")
                names = {key.removeprefix("model.") if qwen else key: key for key in weights}

                def read(key: str) -> torch.Tensor:
                    source = names[key]
                    return readers[weights[source]].get_tensor(source)

                cache_root.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix=".conversion-", dir=cache_root))
                try:
                    staged = temporary / "component"
                    export_component(model, read, set(names), spec, staged, device=device)
                    loaded = load_component(model, spec, staged, device=device)
                    staged.rename(directory)
                    return loaded
                finally:
                    remove_quantized_entry(temporary)
    except Exception as exc:
        if is_fatal(exc):
            raise
        logging.getLogger("kitshot").warning(
            "Z-Image %s local quantized cache unavailable (%s); using streaming conversion",
            spec.component,
            type(exc).__name__,
        )
        return None
