"""Load a compact local Animagine UNet without its upstream weights."""

from pathlib import Path

from kitshot.render.renderer import load_animagine_unet_int8


def load(snapshot: Path, device: str = "cpu"):
    unet, _ = load_animagine_unet_int8(snapshot / "unet", device)
    return unet


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    load(args.snapshot, args.device)
