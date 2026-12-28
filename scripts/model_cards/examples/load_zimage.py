"""Load the two compact components from a local export, without upstream weights."""

from pathlib import Path

from kitshot.render.zimage import load_text_encoder_int8, load_transformer_nf4


def load(snapshot: Path, device: str = "cpu"):
    transformer, _ = load_transformer_nf4(device, compact=snapshot / "transformer")
    encoder, _ = load_text_encoder_int8(snapshot / "text_encoder", device)
    return transformer, encoder


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    load(args.snapshot, args.device)
