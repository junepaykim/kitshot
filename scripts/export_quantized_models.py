"""Convert an already-cached pinned upstream snapshot into Kitshot components.

Example: python scripts/export_quantized_models.py zimage SNAPSHOT OUTPUT --device cuda
SNAPSHOT must be the Hub cache's models--ORG--REPO/snapshots/<full commit> directory.
No network requests are made. OUTPUT must be a new directory.
"""

from __future__ import annotations

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path, PureWindowsPath

from kitshot.render.gpu import prepare_environment


def _source_keys(names: set[str], *, qwen: bool) -> dict[str, str]:
    """The pinned Qwen3 checkpoint wraps the bare encoder in a model namespace."""
    if qwen and not all(name.startswith("model.") for name in names):
        raise ValueError("Expected Qwen3 model namespace")
    return {name.removeprefix("model.") if qwen else name: name for name in names}


def export_snapshot(model_name: str, snapshot: Path, output: Path, device: str) -> None:
    prepare_environment()
    from accelerate import init_empty_weights
    from diffusers import UNet2DConditionModel, ZImageTransformer2DModel
    from safetensors import safe_open
    from transformers import Qwen3Config, Qwen3Model

    from kitshot.render.quantized_weights import (
        ANIMAGINE_UNET,
        ZIMAGE_TEXT_ENCODER,
        ZIMAGE_TRANSFORMER,
        export_component,
        read_json,
    )

    specs = {
        "zimage": (ZIMAGE_TRANSFORMER, ZIMAGE_TEXT_ENCODER),
        "animagine": (ANIMAGINE_UNET,),
    }[model_name]
    spec = specs[0]
    if (
        snapshot.name != spec.revision
        or snapshot.parent.name != "snapshots"
        or snapshot.parent.parent.name != "models--" + spec.repo.replace("/", "--")
        or not snapshot.is_dir()
    ):
        raise ValueError("Expected the pinned upstream Hub snapshot directory")
    output.mkdir(parents=True, exist_ok=False)
    try:
        for spec in specs:
            component = snapshot / spec.component
            config = component / "config.json"
            config_data = read_json(config)
            with init_empty_weights():
                if spec == ZIMAGE_TEXT_ENCODER:
                    model = Qwen3Model(Qwen3Config.from_dict(config_data))
                else:
                    cls = (
                        ZImageTransformer2DModel
                        if spec == ZIMAGE_TRANSFORMER
                        else UNet2DConditionModel
                    )
                    model = cls.from_config(config_data)
            stem = "model" if spec == ZIMAGE_TEXT_ENCODER else "diffusion_pytorch_model"
            index = component / f"{stem}.safetensors.index.json"
            with ExitStack() as stack:
                if index.exists():
                    index_data = read_json(index)
                    weight_map = (
                        index_data.get("weight_map") if isinstance(index_data, dict) else None
                    )
                    if not isinstance(weight_map, dict) or not weight_map:
                        raise ValueError("Invalid shard weight map")
                else:
                    filename = f"{stem}.safetensors"
                    source = stack.enter_context(safe_open(component / filename, framework="pt"))
                    weight_map = dict.fromkeys(source.keys(), filename)

                readers = {}
                for shard in weight_map.values():
                    if (
                        not isinstance(shard, str)
                        or Path(shard).name != shard
                        or PureWindowsPath(shard).name != shard
                        or ":" in shard
                        or not shard.endswith(".safetensors")
                    ):
                        raise ValueError(f"Invalid shard name: {shard}")
                for shard in sorted(set(weight_map.values())):
                    source = stack.enter_context(safe_open(component / shard, framework="pt"))
                    expected = {key for key, filename in weight_map.items() if filename == shard}
                    if set(source.keys()) != expected:
                        raise ValueError(f"Shard inventory differs: {shard}")
                    readers[shard] = source

                keys = _source_keys(set(weight_map), qwen=spec == ZIMAGE_TEXT_ENCODER)
                destination = output / spec.component
                export_component(
                    model,
                    lambda key, readers=readers, weight_map=weight_map, keys=keys: readers[
                        weight_map[keys[key]]
                    ].get_tensor(keys[key]),
                    set(keys),
                    spec,
                    destination,
                    device=device,
                )
                shutil.copyfile(config, destination / "config.json")
    except BaseException:
        shutil.rmtree(output)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("zimage", "animagine"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--device", default="cpu", help="Conversion device; use cuda for GPU parity"
    )
    args = parser.parse_args()
    export_snapshot(args.model, args.snapshot, args.output, args.device)


if __name__ == "__main__":
    main()
