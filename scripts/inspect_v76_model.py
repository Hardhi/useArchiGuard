#!/usr/bin/env python3

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.inference import load_v76_checkpoint, sha256_file

CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"


def main():
    loaded = load_v76_checkpoint(CHECKPOINT, device="cpu", strict=True)
    checkpoint = loaded["checkpoint"]
    spec = loaded["graph_spec"]
    model = loaded["model"]
    parameter_count = sum(p.numel() for p in model.parameters())

    print("=" * 100)
    print("ARCHIGUARD V76 MODEL INSPECTION")
    print("=" * 100)
    print("checkpoint      :", CHECKPOINT)
    print("sha256          :", sha256_file(CHECKPOINT))
    print("variant         :", checkpoint.get("variant_name"))
    print("run_version     :", checkpoint.get("run_version"))
    print("seed            :", checkpoint.get("seed"))
    print("hidden_dim      :", checkpoint.get("hidden_dim"))
    print("hgt_layers      :", checkpoint.get("hgt_layers"))
    print("epoch           :", checkpoint.get("epoch"))
    print("threshold       :", checkpoint.get("threshold"))
    print("val_score       :", checkpoint.get("val_score"))
    print("parameter_count :", parameter_count)
    print("node_types      :", len(spec.node_types))
    print("edge_types      :", len(spec.edge_types))
    print("missing_keys    :", loaded["missing_keys"])
    print("unexpected_keys :", loaded["unexpected_keys"])
    print("\nNODE DIMS")
    for node_type in spec.node_types:
        print(f"  {node_type:28s} {spec.node_dims[node_type]}")
    print("\nV76 MODEL INSPECTION: PASS")


if __name__ == "__main__":
    main()
