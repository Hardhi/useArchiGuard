#!/usr/bin/env python3

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC = REPO_ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.inference import load_v76_checkpoint

CHECKPOINT = (
    REPO_ROOT
    / "checkpoints"
    / "wrsg_hgt_v76_seed42.pt"
)

loaded = load_v76_checkpoint(
    CHECKPOINT,
    device="cpu",
    strict=True,
)

model = loaded["model"]
spec = loaded["graph_spec"]

param_n = sum(
    p.numel()
    for p in model.parameters()
)

print("seed       :", loaded["checkpoint"].get("seed"))
print("hidden_dim :", loaded["checkpoint"].get("hidden_dim"))
print("hgt_layers :", loaded["checkpoint"].get("hgt_layers"))
print("epoch      :", loaded["checkpoint"].get("epoch"))
print("threshold  :", loaded["checkpoint"].get("threshold"))
print("node_types :", len(spec.node_types))
print("edge_types :", len(spec.edge_types))
print("parameters :", param_n)
print("missing    :", loaded["missing_keys"])
print("unexpected :", loaded["unexpected_keys"])

assert len(spec.node_types) == 18
assert len(spec.edge_types) == 114
assert param_n == 5074323
assert loaded["missing_keys"] == []
assert loaded["unexpected_keys"] == []

print()
print("V76 CHECKPOINT VERIFICATION: PASS")
