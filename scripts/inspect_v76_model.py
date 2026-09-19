#!/usr/bin/env python3
"""Print the frozen ArchiGuard V76 checkpoint metadata and model size."""

from pathlib import Path
import argparse
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.inference import load_v76_checkpoint, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    loaded = load_v76_checkpoint(args.checkpoint, device=args.device, strict=True)
    ckpt = loaded["checkpoint"]
    spec = loaded["graph_spec"]
    model = loaded["model"]

    param_n = sum(p.numel() for p in model.parameters())

    print("checkpoint :", args.checkpoint)
    print("sha256     :", sha256_file(args.checkpoint))
    print("variant    :", ckpt.get("variant_name"))
    print("run_version:", ckpt.get("run_version"))
    print("seed       :", ckpt.get("seed"))
    print("hidden_dim :", ckpt.get("hidden_dim"))
    print("hgt_layers :", ckpt.get("hgt_layers"))
    print("epoch      :", ckpt.get("epoch"))
    print("threshold  :", ckpt.get("threshold"))
    print("val_score  :", ckpt.get("val_score"))
    print("node_types :", len(spec.node_types))
    print("edge_types :", len(spec.edge_types))
    print("parameters :", param_n)
    print("missing    :", loaded["missing_keys"])
    print("unexpected :", loaded["unexpected_keys"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
