#!/usr/bin/env python3
"""
Full frozen-checkpoint V76 validation replay.

This script is intended to run on the experiment server because the canonical
train/validation WRSG .pt files are large and are not stored in Git.

The local Git repository contains code, the frozen checkpoint, and certified
Stage-1/Stage-2 audit artifacts. On the server, pass the large graph paths via
--train-graphs and --val-graphs.

No training, backward pass, optimizer step, or test-split access is performed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.dataset import V76GraphDataset
from archiguard.hgt.inference import load_v76_checkpoint
from archiguard.hgt.training_core import (
    metrics_from_rows as public_metrics_from_rows,
    predict_labels_from_probs as public_predict_labels_from_probs,
    tune_threshold as public_tune_threshold,
)

EXPECTED_TRAIN_SHA256 = "4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f"
EXPECTED_VAL_SHA256 = "7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd"
EXPECTED_TRAIN_COUNT = 15688
EXPECTED_VAL_COUNT = 1812
EXPECTED_THRESHOLD = 0.57
EXPECTED_VAL_SCORE = 0.8537332684758019
EXPECTED_MACRO_F1 = 0.853724915230332
EXPECTED_ACC = 0.8537527593818984
EXPECTED_FALSE_HIGH = 120
EXPECTED_FALSE_LOW = 145
EXPECTED_RECALL_LOW = 0.8675496688741722
EXPECTED_RECALL_HIGH = 0.8399558498896247
EXPECTED_CODECONTESTS_F1 = 0.7521322253675462
EXPECTED_VAL_LOSS = 1.5623770160116437

CUDA_TOLERANCE = {
    "binary": 1e-5,
    "robustness": 1.8310546875e-4,
    "embedding": 3.0517578125e-5,
    "probability": 2e-6,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_historical_module(path: Path):
    spec = importlib.util.spec_from_file_location("archiguard_v76_historical", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import historical trainer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore_historical_spec(hist, raw: Dict[str, Any]):
    spec = hist.GraphSpec.__new__(hist.GraphSpec)
    spec.node_types = [str(x) for x in raw["node_types"]]
    spec.node_dims = {str(k): int(v) for k, v in raw["node_dims"].items()}

    edge_types = []
    for item in raw["edge_types"]:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            edge_types.append(tuple(str(x) for x in item))
        else:
            parsed = hist.parse_edge_key(item)
            if not isinstance(parsed, tuple) or len(parsed) != 3:
                raise RuntimeError(f"Unable to restore historical edge type: {item!r}")
            edge_types.append(tuple(str(x) for x in parsed))

    spec.edge_types = edge_types
    spec.edge_to_name = {str(k): str(v) for k, v in raw["edge_to_name"].items()}
    spec.dropped_suspicious_node_keys = [str(x) for x in raw["dropped_suspicious_node_keys"]]
    spec.num_edge_types = int(raw.get("num_edge_types", len(edge_types)))
    return spec


def collate_public(batch):
    return batch


def tensor_dict_equal(a: Dict[Any, torch.Tensor], b: Dict[Any, torch.Tensor]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    return all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return float((a.detach().cpu() - b.detach().cpu()).abs().max().item())


def numeric_close(a: float, b: float, atol: float = 1e-12, rtol: float = 1e-10) -> bool:
    return math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol)


def run_validation(args) -> Dict[str, Any]:
    device = torch.device(args.device)

    for path in [args.checkpoint, args.historical_trainer, args.train_graphs, args.val_graphs]:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    train_sha = sha256_file(args.train_graphs)
    val_sha = sha256_file(args.val_graphs)
    if not args.skip_data_hash_check:
        if train_sha != EXPECTED_TRAIN_SHA256:
            raise RuntimeError(f"Train SHA mismatch: {train_sha}")
        if val_sha != EXPECTED_VAL_SHA256:
            raise RuntimeError(f"Validation SHA mismatch: {val_sha}")

    train_graphs = torch_load(args.train_graphs)
    val_graphs = torch_load(args.val_graphs)
    if len(train_graphs) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_TRAIN_COUNT} train graphs, got {len(train_graphs)}")
    if len(val_graphs) != EXPECTED_VAL_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_VAL_COUNT} validation graphs, got {len(val_graphs)}")

    public_loaded = load_v76_checkpoint(args.checkpoint, device=device, strict=True)
    public_model = public_loaded["model"]
    public_spec = public_loaded["graph_spec"]
    checkpoint = public_loaded["checkpoint"]

    hist = load_historical_module(args.historical_trainer)
    hist.DEVICE = device
    hist.BATCH_SIZE = int(args.batch_size)
    hist.HIDDEN_DIM = int(checkpoint["hidden_dim"])
    hist.HGT_LAYERS = int(checkpoint["hgt_layers"])
    if hasattr(hist, "MLP_LAYERS"):
        hist.MLP_LAYERS = 2
    if hasattr(hist, "DROPOUT"):
        hist.DROPOUT = 0.20

    historical_spec = restore_historical_spec(hist, checkpoint["graph_spec"])
    historical_model = hist.HGTClassifier(historical_spec).to(device)
    incompatible = historical_model.load_state_dict(checkpoint["model_state"], strict=True)
    if list(incompatible.missing_keys) or list(incompatible.unexpected_keys):
        raise RuntimeError("Historical model state_dict did not load strictly.")
    historical_model.eval()
    public_model.eval()

    hist_val_ds = hist.HGTGraphDataset(val_graphs, historical_spec, "full", "profile")
    pub_val_ds = V76GraphDataset(val_graphs, public_spec, "full", "profile")
    hist_loader = DataLoader(
        hist_val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=hist.collate_graphs,
        num_workers=0,
    )
    pub_loader = DataLoader(
        pub_val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_public,
        num_workers=0,
    )

    bw = hist.class_weights_binary(train_graphs).to(device)
    rw = hist.class_weights_robustness(train_graphs).to(device)
    reference_rows, reference_val_loss = hist.predict_rows(historical_model, hist_loader, bw, rw)

    preprocess_mismatch_n = 0
    full_correctness_decision_mismatch_n = 0
    full_robustness_decision_mismatch_n = 0
    historical_reference_probability_mismatch_n = 0
    historical_reference_robustness_mismatch_n = 0

    max_binary = 0.0
    max_robustness = 0.0
    max_embedding = 0.0
    max_probability = 0.0
    max_reference_probability = 0.0

    public_rows = copy.deepcopy(reference_rows)
    historical_probs: List[float] = []
    public_probs: List[float] = []
    historical_robustness: List[int] = []
    public_robustness: List[int] = []

    row_offset = 0
    # New loaders because predict_rows consumed hist_loader.
    hist_loader2 = DataLoader(hist_val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=hist.collate_graphs, num_workers=0)
    pub_loader2 = DataLoader(pub_val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_public, num_workers=0)

    with torch.inference_mode():
        for hist_batch, pub_batch in zip(hist_loader2, pub_loader2):
            if len(hist_batch) != len(pub_batch):
                raise RuntimeError("Historical/public batch-size mismatch.")

            for h_item, p_item in zip(hist_batch, pub_batch):
                same = (
                    tensor_dict_equal(h_item["node_features"], p_item["node_features"])
                    and tensor_dict_equal(h_item["edge_index"], p_item["edge_index"])
                    and torch.equal(h_item["numeric_features"].cpu(), p_item["numeric_features"].cpu())
                )
                if not same:
                    preprocess_mismatch_n += 1

            h_out = historical_model(hist_batch)
            p_out = public_model(pub_batch)

            h_bin = h_out["binary_logits"]
            p_bin = p_out["binary_logits"]
            h_rob = h_out["robustness_logits"]
            p_rob = p_out["robustness_logits"]
            h_emb = h_out["embedding"]
            p_emb = p_out["embedding"]

            max_binary = max(max_binary, max_abs(h_bin, p_bin))
            max_robustness = max(max_robustness, max_abs(h_rob, p_rob))
            max_embedding = max(max_embedding, max_abs(h_emb, p_emb))

            h_prob = torch.softmax(h_bin, dim=-1)[:, 1].detach().cpu()
            p_prob = torch.softmax(p_bin, dim=-1)[:, 1].detach().cpu()
            h_rob_pred = h_rob.argmax(-1).detach().cpu()
            p_rob_pred = p_rob.argmax(-1).detach().cpu()

            max_probability = max(max_probability, max_abs(h_prob, p_prob))

            for i in range(len(hist_batch)):
                global_i = row_offset + i
                hp = float(h_prob[i])
                pp = float(p_prob[i])
                hr = int(h_rob_pred[i])
                pr = int(p_rob_pred[i])

                historical_probs.append(hp)
                public_probs.append(pp)
                historical_robustness.append(hr)
                public_robustness.append(pr)

                ref_p = float(reference_rows[global_i]["p_correctness_high"])
                ref_r = int(reference_rows[global_i]["y_pred_robustness"])
                ref_diff = abs(ref_p - hp)
                max_reference_probability = max(max_reference_probability, ref_diff)
                if ref_diff > CUDA_TOLERANCE["probability"]:
                    historical_reference_probability_mismatch_n += 1
                if ref_r != hr:
                    historical_reference_robustness_mismatch_n += 1

                public_rows[global_i]["p_correctness_high"] = pp
                public_rows[global_i]["p_correctness_low"] = 1.0 - pp
                public_rows[global_i]["y_pred_robustness"] = pr

                if hr != pr:
                    full_robustness_decision_mismatch_n += 1

            row_offset += len(hist_batch)

    if row_offset != EXPECTED_VAL_COUNT:
        raise RuntimeError(f"Processed {row_offset} validation rows, expected {EXPECTED_VAL_COUNT}.")

    historical_threshold, historical_metrics = hist.tune_threshold(copy.deepcopy(reference_rows), "performance")
    public_threshold, public_metrics = public_tune_threshold(copy.deepcopy(public_rows), "performance")

    h_labels = hist.predict_labels_from_probs(historical_probs, historical_threshold)
    p_labels = public_predict_labels_from_probs(public_probs, public_threshold)
    full_correctness_decision_mismatch_n = sum(int(a != b) for a, b in zip(h_labels, p_labels))

    historical_val_score = float(hist.selection_score(historical_metrics, "performance"))
    public_val_score = float(public_metrics["selection_score"])
    historical_cc_f1 = float(historical_metrics["subset_code_contests"]["macro_f1"])
    public_cc_f1 = float(public_metrics["subset_code_contests"]["macro_f1"])

    checks = {
        "preprocessing_exact": preprocess_mismatch_n == 0,
        "binary_within_cuda_tolerance": max_binary <= CUDA_TOLERANCE["binary"],
        "robustness_within_cuda_tolerance": max_robustness <= CUDA_TOLERANCE["robustness"],
        "embedding_within_cuda_tolerance": max_embedding <= CUDA_TOLERANCE["embedding"],
        "probability_within_cuda_tolerance": max_probability <= CUDA_TOLERANCE["probability"],
        "historical_reference_probability_match": historical_reference_probability_mismatch_n == 0,
        "historical_reference_robustness_match": historical_reference_robustness_mismatch_n == 0,
        "correctness_decisions_equal": full_correctness_decision_mismatch_n == 0,
        "robustness_decisions_equal": full_robustness_decision_mismatch_n == 0,
        "historical_threshold": numeric_close(historical_threshold, EXPECTED_THRESHOLD, atol=1e-12, rtol=0.0),
        "public_threshold": numeric_close(public_threshold, EXPECTED_THRESHOLD, atol=1e-12, rtol=0.0),
        "historical_val_score": numeric_close(historical_val_score, EXPECTED_VAL_SCORE),
        "public_val_score": numeric_close(public_val_score, EXPECTED_VAL_SCORE),
        "macro_f1": numeric_close(public_metrics["macro_f1"], EXPECTED_MACRO_F1),
        "accuracy": numeric_close(public_metrics["acc"], EXPECTED_ACC),
        "false_high": int(public_metrics["false_high"]) == EXPECTED_FALSE_HIGH,
        "false_low": int(public_metrics["false_low"]) == EXPECTED_FALSE_LOW,
        "recall_low": numeric_close(public_metrics["recall_low"], EXPECTED_RECALL_LOW),
        "recall_high": numeric_close(public_metrics["recall_high"], EXPECTED_RECALL_HIGH),
        "codecontests_f1": numeric_close(public_cc_f1, EXPECTED_CODECONTESTS_F1),
        "validation_loss": numeric_close(reference_val_loss, EXPECTED_VAL_LOSS, atol=1e-6, rtol=1e-8),
    }

    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "device": str(device),
        "training_performed": False,
        "backward_performed": False,
        "optimizer_step_performed": False,
        "test_split_accessed": False,
        "train_sha256": train_sha,
        "validation_sha256": val_sha,
        "train_count": len(train_graphs),
        "validation_count": len(val_graphs),
        "binary_weights": [float(x) for x in bw.detach().cpu()],
        "robustness_weights": [float(x) for x in rw.detach().cpu()],
        "preprocessing_mismatch_n": preprocess_mismatch_n,
        "max_abs_diff": {
            "binary_logits": max_binary,
            "robustness_logits": max_robustness,
            "embedding": max_embedding,
            "probability": max_probability,
            "historical_reference_probability": max_reference_probability,
        },
        "historical_reference_probability_mismatch_n": historical_reference_probability_mismatch_n,
        "historical_reference_robustness_mismatch_n": historical_reference_robustness_mismatch_n,
        "correctness_decision_mismatch_n": full_correctness_decision_mismatch_n,
        "robustness_decision_mismatch_n": full_robustness_decision_mismatch_n,
        "historical_threshold": historical_threshold,
        "public_threshold": public_threshold,
        "historical_val_score": historical_val_score,
        "public_val_score": public_val_score,
        "historical_codecontests_f1": historical_cc_f1,
        "public_codecontests_f1": public_cc_f1,
        "historical_validation_loss": float(reference_val_loss),
        "public_metrics": public_metrics,
        "checks": checks,
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    print("=" * 100)
    print("ARCHIGUARD V76 FROZEN VALIDATION REPLAY")
    print("=" * 100)
    print("device                         :", device)
    print("train items                    :", len(train_graphs))
    print("validation items               :", len(val_graphs))
    print("preprocessing mismatches       :", preprocess_mismatch_n)
    print("max binary logit diff          :", max_binary)
    print("max robustness logit diff      :", max_robustness)
    print("max embedding diff             :", max_embedding)
    print("max probability diff           :", max_probability)
    print("correctness decision mismatch  :", full_correctness_decision_mismatch_n)
    print("robustness decision mismatch   :", full_robustness_decision_mismatch_n)
    print("historical threshold           :", historical_threshold)
    print("public threshold               :", public_threshold)
    print("historical val_score           :", historical_val_score)
    print("public val_score               :", public_val_score)
    print("CodeContests F1                :", public_cc_f1)
    print("historical validation loss     :", reference_val_loss)
    print("test split accessed            : False")
    print("training performed             : False")
    print("STATUS                         :", result["status"])
    print("=" * 100)

    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f"Frozen validation replay failed: {failed}")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay the certified V76 frozen validation run.")
    parser.add_argument("--train-graphs", type=Path, required=True)
    parser.add_argument("--val-graphs", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt",
    )
    parser.add_argument(
        "--historical-trainer",
        type=Path,
        default=REPO_ROOT / "artifacts" / "v76" / "stage1" / "original" / "step5s_c_clean_masked_runtime_hgt_trainer.py",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--skip-data-hash-check",
        action="store_true",
        help="For debugging only. Certified replay should keep the hash checks enabled.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_validation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
