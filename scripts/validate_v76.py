#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.features import prepare_v76_graph
from archiguard.hgt.inference import load_v76_checkpoint, sha256_file
from archiguard.hgt.training_core import (
    get_correctness_label,
    get_labels,
    get_meta,
    get_robustness_label,
    predict_labels_from_probs,
    tune_threshold,
    y_binary_from_label,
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
VAL_LOSS_ATOL = 1e-6
PROBABILITY_ATOL = 2e-6
ROBUSTNESS_LOSS_WEIGHT = 0.2

DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"
DEFAULT_REFERENCE_CSV = (
    REPO_ROOT
    / "artifacts"
    / "v76"
    / "stage2"
    / "predictions"
    / "validation_prediction_equivalence.csv"
)


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        if torch.is_tensor(value):
            if value.numel() == 1:
                return float(value.detach().cpu().item())
            return default
        return float(str(value))
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        if torch.is_tensor(value):
            if value.numel() == 1:
                return int(value.detach().cpu().item())
            return default
        return int(float(str(value)))
    except Exception:
        return default


def get_sample_id(graph: Dict[str, Any]) -> str:
    return str(graph.get("sample_id", get_meta(graph).get("sample_id", "")))


def get_reference_sample_id(graph: Dict[str, Any]) -> str:
    return str(
        graph.get(
            "reference_sample_id",
            get_meta(graph).get("reference_sample_id", ""),
        )
    )


def sample_key(graph: Dict[str, Any]) -> str:
    sample_id = get_sample_id(graph)
    reference_id = get_reference_sample_id(graph)
    return f"{sample_id}|||{reference_id}" if reference_id else sample_id


def class_weights_binary(graphs: List[Dict[str, Any]]) -> torch.Tensor:
    values = [y_binary_from_label(get_correctness_label(graph)) for graph in graphs]
    counts = Counter(values)
    n = len(values)
    return torch.tensor(
        [
            n / max(1, 2 * counts.get(0, 0)),
            n / max(1, 2 * counts.get(1, 0)),
        ],
        dtype=torch.float32,
    )


def class_weights_robustness(graphs: List[Dict[str, Any]]) -> torch.Tensor:
    values = [get_robustness_label(graph) for graph in graphs]
    counts = Counter(values)
    n = len(values)
    return torch.tensor(
        [
            n / max(1, 3 * counts.get(label, 0)) if counts.get(label, 0) else 0.0
            for label in [0, 1, 2]
        ],
        dtype=torch.float32,
    )


def exact_meta(graph: Dict[str, Any], runtime_mode: str, profile_mode: str) -> Dict[str, Any]:
    metadata = get_meta(graph)
    labels = get_labels(graph)
    runtime_patch = metadata.get("step5d_runtime_patch", {})
    if not isinstance(runtime_patch, dict):
        runtime_patch = {}
    return {
        "sample_id": get_sample_id(graph),
        "reference_sample_id": get_reference_sample_id(graph),
        "sample_key": sample_key(graph),
        "split": graph.get("split", metadata.get("split", "")),
        "candidate_dataset": metadata.get("candidate_dataset", ""),
        "candidate_role": metadata.get("candidate_role", ""),
        "pair_source": graph.get("pair_source", metadata.get("pair_source", "")),
        "failure_type": labels.get("failure_type", ""),
        "runtime_patch_present": safe_int(runtime_patch.get("present", 0)),
        "runtime_evidence_class": runtime_patch.get("evidence_class", "no_patch"),
        "runtime_probe_signal": runtime_patch.get("probe_signal", "no_patch"),
        "runtime_evidence_weight": safe_float(runtime_patch.get("evidence_weight", 0)),
        "runtime_candidate_language": runtime_patch.get("candidate_detected_language", ""),
        "runtime_mode": runtime_mode,
        "profile_mode": profile_mode,
    }


def prepare_item(graph: Dict[str, Any], spec, runtime_mode: str, profile_mode: str):
    prepared = prepare_v76_graph(
        graph,
        spec,
        runtime_mode=runtime_mode,
        profile_mode=profile_mode,
    )
    correctness = get_correctness_label(graph)
    robustness = get_robustness_label(graph)
    prepared.update(
        {
            "y_binary": y_binary_from_label(correctness),
            "y_correctness": correctness,
            "y_robustness": robustness,
            "meta": exact_meta(graph, runtime_mode, profile_mode),
        }
    )
    return prepared


def load_reference_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float, atol: float = 1e-12) -> bool:
    return math.isclose(actual, expected, abs_tol=atol, rel_tol=1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay the frozen ArchiGuard V76 validation set without accessing test data."
    )
    parser.add_argument("--train-graphs", type=Path, required=True)
    parser.add_argument("--val-graphs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_CSV)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    for path in [args.train_graphs, args.val_graphs, args.checkpoint, args.reference_csv]:
        if not path.exists():
            raise FileNotFoundError(path)

    print("=" * 120)
    print("ARCHIGUARD V76 FROZEN VALIDATION REPLAY")
    print("=" * 120)
    print("device      :", args.device)
    print("train graphs:", args.train_graphs)
    print("val graphs  :", args.val_graphs)
    print("checkpoint  :", args.checkpoint)
    print("test split  : NOT ACCESSED")

    train_sha = sha256_file(args.train_graphs)
    val_sha = sha256_file(args.val_graphs)
    if train_sha != EXPECTED_TRAIN_SHA256:
        raise RuntimeError(f"Train split SHA mismatch: {train_sha}")
    if val_sha != EXPECTED_VAL_SHA256:
        raise RuntimeError(f"Validation split SHA mismatch: {val_sha}")

    train_graphs = torch_load(args.train_graphs)
    val_graphs = torch_load(args.val_graphs)
    if len(train_graphs) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError(f"Train count mismatch: {len(train_graphs)}")
    if len(val_graphs) != EXPECTED_VAL_COUNT:
        raise RuntimeError(f"Validation count mismatch: {len(val_graphs)}")

    loaded = load_v76_checkpoint(args.checkpoint, device=args.device, strict=True)
    model = loaded["model"]
    spec = loaded["graph_spec"]
    model.eval()

    binary_weights = class_weights_binary(train_graphs).to(args.device)
    robustness_weights = class_weights_robustness(train_graphs).to(args.device)
    print("binary weights    :", binary_weights)
    print("robustness weights:", robustness_weights)

    rows: List[Dict[str, Any]] = []
    losses: List[float] = []

    with torch.inference_mode():
        for start in range(0, len(val_graphs), args.batch_size):
            raw_batch = val_graphs[start : start + args.batch_size]
            batch = [prepare_item(graph, spec, "full", "profile") for graph in raw_batch]
            output = model(batch)

            y_binary = torch.tensor(
                [item["y_binary"] for item in batch],
                dtype=torch.long,
                device=args.device,
            )
            y_robustness = torch.tensor(
                [item["y_robustness"] for item in batch],
                dtype=torch.long,
                device=args.device,
            )

            binary_loss = F.cross_entropy(
                output["binary_logits"],
                y_binary,
                weight=binary_weights,
            )
            robustness_loss = F.cross_entropy(
                output["robustness_logits"],
                y_robustness,
                weight=robustness_weights,
            )
            loss = binary_loss + ROBUSTNESS_LOSS_WEIGHT * robustness_loss
            losses.append(float(loss.detach().cpu().item()))

            probabilities = torch.softmax(output["binary_logits"], dim=-1).detach().cpu()
            robustness_pred = output["robustness_logits"].argmax(-1).detach().cpu().tolist()

            for index, item in enumerate(batch):
                rows.append(
                    {
                        **item["meta"],
                        "y_true_correctness": item["y_correctness"],
                        "p_correctness_low": float(probabilities[index, 0]),
                        "p_correctness_high": float(probabilities[index, 1]),
                        "y_true_robustness": item["y_robustness"],
                        "y_pred_robustness": int(robustness_pred[index]),
                    }
                )

            end = min(start + args.batch_size, len(val_graphs))
            if end % 320 == 0 or end == len(val_graphs):
                print(f"processed {end}/{len(val_graphs)}")

    val_loss = sum(losses) / max(1, len(losses))
    threshold, metrics = tune_threshold(copy.deepcopy(rows), "performance")
    val_score = float(metrics["selection_score"])
    codecontests_f1 = float(metrics["subset_code_contests"]["macro_f1"])

    reference_rows = load_reference_rows(args.reference_csv)
    if len(reference_rows) != len(rows):
        raise RuntimeError(
            f"Frozen reference row count mismatch: reference={len(reference_rows)}, current={len(rows)}"
        )

    current_correctness = predict_labels_from_probs(
        [float(row["p_correctness_high"]) for row in rows],
        threshold,
    )

    correctness_mismatch = 0
    robustness_mismatch = 0
    sample_key_mismatch = 0
    max_probability_diff = 0.0

    for index, (current, reference) in enumerate(zip(rows, reference_rows)):
        if str(current["sample_key"]) != str(reference["sample_key"]):
            sample_key_mismatch += 1
        if int(current_correctness[index]) != int(reference["public_correctness_pred"]):
            correctness_mismatch += 1
        if int(current["y_pred_robustness"]) != int(reference["public_robustness_pred"]):
            robustness_mismatch += 1
        probability_diff = abs(
            float(current["p_correctness_high"])
            - float(reference["public_p_correctness_high"])
        )
        max_probability_diff = max(max_probability_diff, probability_diff)

    checks = {
        "validation_count": len(rows) == EXPECTED_VAL_COUNT,
        "threshold": close(float(threshold), EXPECTED_THRESHOLD, 1e-12),
        "val_score": close(val_score, EXPECTED_VAL_SCORE, 1e-12),
        "macro_f1": close(float(metrics["macro_f1"]), EXPECTED_MACRO_F1, 1e-12),
        "accuracy": close(float(metrics["acc"]), EXPECTED_ACC, 1e-12),
        "false_high": int(metrics["false_high"]) == EXPECTED_FALSE_HIGH,
        "false_low": int(metrics["false_low"]) == EXPECTED_FALSE_LOW,
        "recall_low": close(float(metrics["recall_low"]), EXPECTED_RECALL_LOW, 1e-12),
        "recall_high": close(float(metrics["recall_high"]), EXPECTED_RECALL_HIGH, 1e-12),
        "codecontests_f1": close(codecontests_f1, EXPECTED_CODECONTESTS_F1, 1e-12),
        "val_loss": close(val_loss, EXPECTED_VAL_LOSS, VAL_LOSS_ATOL),
        "sample_key_mismatch_zero": sample_key_mismatch == 0,
        "correctness_decision_mismatch_zero": correctness_mismatch == 0,
        "robustness_decision_mismatch_zero": robustness_mismatch == 0,
        "probability_within_cuda_tolerance": max_probability_diff <= PROBABILITY_ATOL,
        "test_split_accessed": False,
    }

    print("\n" + "=" * 120)
    print("VALIDATION RESULTS")
    print("=" * 120)
    print("validation items               :", len(rows))
    print("threshold                      :", threshold)
    print("val_score                      :", val_score)
    print("macro_f1                       :", metrics["macro_f1"])
    print("accuracy                       :", metrics["acc"])
    print("false_high                     :", metrics["false_high"])
    print("false_low                      :", metrics["false_low"])
    print("recall_low                     :", metrics["recall_low"])
    print("recall_high                    :", metrics["recall_high"])
    print("CodeContests macro_f1          :", codecontests_f1)
    print("validation loss                :", val_loss)
    print("sample-key mismatches          :", sample_key_mismatch)
    print("correctness decision mismatches:", correctness_mismatch)
    print("robustness decision mismatches :", robustness_mismatch)
    print("max probability difference     :", max_probability_diff)
    print("test split accessed            : False")

    for name, passed in checks.items():
        print(f"{name:42s}: {passed}")

    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Frozen validation replay failed: {failed}")

    report = {
        "status": "PASS",
        "device": args.device,
        "train_graphs": str(args.train_graphs),
        "val_graphs": str(args.val_graphs),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "validation_count": len(rows),
        "threshold": float(threshold),
        "val_score": val_score,
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["acc"]),
        "false_high": int(metrics["false_high"]),
        "false_low": int(metrics["false_low"]),
        "recall_low": float(metrics["recall_low"]),
        "recall_high": float(metrics["recall_high"]),
        "codecontests_macro_f1": codecontests_f1,
        "validation_loss": val_loss,
        "sample_key_mismatch_n": sample_key_mismatch,
        "correctness_decision_mismatch_n": correctness_mismatch,
        "robustness_decision_mismatch_n": robustness_mismatch,
        "max_probability_abs_diff": max_probability_diff,
        "probability_tolerance": PROBABILITY_ATOL,
        "test_split_accessed": False,
        "checks": checks,
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print("report                         :", args.output)

    print("\nARCHIGUARD V76 FROZEN VALIDATION REPLAY: PASS")


if __name__ == "__main__":
    main()
