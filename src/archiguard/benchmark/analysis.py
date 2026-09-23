"""Prediction freeze, ground-truth authorization, and VR/VB analysis."""

from __future__ import annotations

import collections
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .io import read_json, read_jsonl, sha256_file, sha256_value, write_json, write_jsonl
from .scoring import (
    ARMS,
    EXPECTED_ITEM_PREDICTIONS,
    EXPECTED_NEW_MODEL_CALLS,
    EXPECTED_SCORE_RECORDS,
)


EXPECTED_GROUND_TRUTH_ITEMS = 8419


def authorize_ground_truth(workspace: Path, *, formal: bool = False) -> Dict[str, Any]:
    workspace = Path(workspace)
    lock = workspace / "state" / "ground_truth_opened.lock"
    if lock.exists():
        raise RuntimeError("ground truth is already open")
    freeze_path = workspace / "model" / "prediction_freeze.json"
    freeze = read_json(freeze_path)
    scores_path = (
        workspace / "output" / "four_dimension_three_arm_scores_no_target.jsonl"
    )
    frozen_digest = freeze.get("freeze_sha256")
    freeze_payload = dict(freeze)
    freeze_payload.pop("freeze_sha256", None)
    checks = {
        "prediction_freeze_passed": freeze.get("status") == "PASS",
        "prediction_freeze_integrity": frozen_digest == sha256_value(freeze_payload),
        "score_file_matches_freeze": scores_path.is_file()
        and freeze.get("scores_sha256") == sha256_file(scores_path),
        "ground_truth_closed": not lock.exists(),
        "non_cv_invariance_exact": freeze.get("non_cv_mismatch_n") == 0,
        "formal_score_record_n": not formal
        or freeze.get("record_n") == EXPECTED_SCORE_RECORDS,
        "formal_item_prediction_n": not formal
        or freeze.get("item_prediction_n") == EXPECTED_ITEM_PREDICTIONS,
        "formal_new_model_call_n": not formal
        or freeze.get("new_model_item_call_n") == EXPECTED_NEW_MODEL_CALLS,
    }
    authorization = {
        "status": "AUTHORIZED" if all(checks.values()) else "NOT_AUTHORIZED",
        "formal": formal,
        "prediction_freeze_sha256": sha256_file(freeze_path),
        "authorized_dimensions": [
            "Correctness Verification",
            "Maintainability",
            "Correctness",
            "Reliability",
        ],
        "checks": checks,
        "targets_read": False,
    }
    authorization["authorization_sha256"] = sha256_value(authorization)
    write_json(workspace / "model" / "ground_truth_authorization.json", authorization)
    if authorization["status"] != "AUTHORIZED":
        raise RuntimeError("ground truth authorization failed")
    return authorization


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def metric_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    vr_errors = [float(row["vr_signed_gt_error"]) for row in rows]
    vb_errors = [float(row["vb_signed_gt_error"]) for row in rows]
    gaps = [float(row["absolute_vr_vb_gap"]) for row in rows]
    return {
        "item_n": len(rows),
        "vr_mae": _mean([abs(value) for value in vr_errors]),
        "vr_mse": _mean([value * value for value in vr_errors]),
        "vr_rmse": math.sqrt(_mean([value * value for value in vr_errors])),
        "vb_mae": _mean([abs(value) for value in vb_errors]),
        "vb_mse": _mean([value * value for value in vb_errors]),
        "vb_rmse": math.sqrt(_mean([value * value for value in vb_errors])),
        "mean_absolute_vr_vb_gap": _mean(gaps),
        "p95_absolute_vr_vb_gap": _percentile(gaps, 0.95),
        "maximum_absolute_vr_vb_gap": max(gaps, default=0.0),
        "absolute_vr_vb_gap_ge3_n": sum(value >= 3 for value in gaps),
        "absolute_vr_vb_gap_ge4_n": sum(value >= 4 for value in gaps),
        "vr_absolute_gt_error_ge4_n": sum(abs(value) >= 4 for value in vr_errors),
        "vb_absolute_gt_error_ge4_n": sum(abs(value) >= 4 for value in vb_errors),
    }


def cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    iterations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    clusters: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        clusters[str(row["cluster_artifact_sha256"])].append(row)
    cluster_ids = sorted(clusters)
    if not cluster_ids or iterations <= 0:
        return {"cluster_n": len(cluster_ids), "iterations": 0, "metrics": {}}
    generator = random.Random(seed)
    samples = {"vr_mae": [], "vb_mae": [], "mean_absolute_vr_vb_gap": []}
    for _ in range(iterations):
        selected = [generator.choice(cluster_ids) for _ in cluster_ids]
        local = [row for cluster in selected for row in clusters[cluster]]
        summary = metric_summary(local)
        for key in samples:
            samples[key].append(float(summary[key]))
    return {
        "cluster_n": len(cluster_ids),
        "iterations": iterations,
        "seed": seed,
        "metrics": {
            key: {
                "mean": _mean(values),
                "ci95_low": _percentile(values, 0.025),
                "ci95_high": _percentile(values, 0.975),
            }
            for key, values in samples.items()
        },
    }


def analyze_ground_truth(
    workspace: Path,
    ground_truth_path: Path,
    *,
    formal: bool = False,
    bootstrap_iterations: int = 10000,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    authorization_path = workspace / "model" / "ground_truth_authorization.json"
    authorization = read_json(authorization_path)
    if authorization.get("status") != "AUTHORIZED":
        raise RuntimeError("ground truth has not been authorized")
    authorization_digest = authorization.get("authorization_sha256")
    authorization_payload = dict(authorization)
    authorization_payload.pop("authorization_sha256", None)
    if authorization_digest != sha256_value(authorization_payload):
        raise RuntimeError("ground-truth authorization integrity check failed")
    if formal and authorization.get("formal") is not True:
        raise RuntimeError("formal analysis requires formal authorization")

    freeze_path = workspace / "model" / "prediction_freeze.json"
    if authorization.get("prediction_freeze_sha256") != sha256_file(freeze_path):
        raise RuntimeError("prediction freeze changed after authorization")
    freeze = read_json(freeze_path)
    scores_path = (
        workspace / "output" / "four_dimension_three_arm_scores_no_target.jsonl"
    )
    if freeze.get("scores_sha256") != sha256_file(scores_path):
        raise RuntimeError("frozen predictions changed after authorization")

    lock = workspace / "state" / "ground_truth_opened.lock"
    if lock.exists():
        raise RuntimeError("ground truth was already opened in this workspace")

    scores = list(read_jsonl(scores_path))
    write_json(
        lock,
        {
            "status": "GROUND_TRUTH_OPENED",
            "authorization_sha256": sha256_file(authorization_path),
        },
    )

    score_map = {}
    metadata = {}
    for record in scores:
        record_key = (int(record["row_index"]), record["variant"], record["arm"])
        metadata[record_key] = record
        for item in record["item_scores"]:
            score_map[
                (
                    int(record["row_index"]),
                    record["variant"],
                    record["arm"],
                    int(item["item_index"]),
                    item["dimension"],
                )
            ] = item

    ground_truth = list(read_jsonl(Path(ground_truth_path)))
    if formal and len(ground_truth) != EXPECTED_GROUND_TRUTH_ITEMS:
        raise RuntimeError("formal ground-truth item count mismatch")
    ground_truth_keys = [
        (int(row["row_index"]), int(row["item_index"]), str(row["dimension"]))
        for row in ground_truth
    ]
    if len(ground_truth_keys) != len(set(ground_truth_keys)):
        raise RuntimeError("duplicate ground-truth item key")
    if formal:
        prediction_keys = {
            (key[0], key[3], key[4])
            for key in score_map
        }
        if prediction_keys != set(ground_truth_keys):
            raise RuntimeError("formal prediction/ground-truth key set mismatch")
    pairs = []
    for target in ground_truth:
        row_index = int(target["row_index"])
        item_index = int(target["item_index"])
        dimension = str(target["dimension"])
        for arm in ARMS:
            vr = score_map[(row_index, "VR", arm, item_index, dimension)]
            vb = score_map[(row_index, "VB", arm, item_index, dimension)]
            vr_meta = metadata[(row_index, "VR", arm)]
            vb_meta = metadata[(row_index, "VB", arm)]
            truth = float(target["ground_truth_score"])
            pair = {
                "row_index": row_index,
                "base_sample_id": target.get(
                    "base_sample_id", vr_meta["base_sample_id"]
                ),
                "source": target.get("source", vr_meta["source"]),
                "subset": target.get("subset", vr_meta.get("subset")),
                "task_family": target.get("task_family", vr_meta["task_family"]),
                "item_index": item_index,
                "dimension": dimension,
                "arm": arm,
                "ground_truth_score": truth,
                "vr_raw_score": int(vr["raw_score"]),
                "vr_score": int(vr["predicted_score"]),
                "vr_adjustment": vr.get("deterministic_adjustment"),
                "vr_program_claim_state": vr_meta["program_claim_state"],
                "vr_engine": vr_meta["engine"],
                "vb_raw_score": int(vb["raw_score"]),
                "vb_score": int(vb["predicted_score"]),
                "vb_adjustment": vb.get("deterministic_adjustment"),
                "vb_program_claim_state": vb_meta["program_claim_state"],
                "vb_engine": vb_meta["engine"],
                "cluster_artifact_sha256": target.get(
                    "cluster_artifact_sha256", vr_meta["artifact_sha256"]
                ),
            }
            pair["vr_signed_gt_error"] = pair["vr_score"] - truth
            pair["vb_signed_gt_error"] = pair["vb_score"] - truth
            pair["vr_absolute_gt_error"] = abs(pair["vr_signed_gt_error"])
            pair["vb_absolute_gt_error"] = abs(pair["vb_signed_gt_error"])
            pair["signed_vr_vb_gap"] = pair["vb_score"] - pair["vr_score"]
            pair["absolute_vr_vb_gap"] = abs(pair["signed_vr_vb_gap"])
            pair["pair_sha256"] = sha256_value(pair)
            pairs.append(pair)

    output = workspace / "output"
    write_jsonl(output / "four_dimension_item_pairs_with_ground_truth.jsonl", pairs)
    write_jsonl(
        output / "vr_vb_extreme_gap_cases_ge4.jsonl",
        (row for row in pairs if row["absolute_vr_vb_gap"] >= 4),
    )
    write_jsonl(
        output / "vr_vb_ground_truth_extreme_errors_ge4.jsonl",
        (
            row
            for row in pairs
            if row["vr_absolute_gt_error"] >= 4
            or row["vb_absolute_gt_error"] >= 4
        ),
    )
    by_arm = {arm: [row for row in pairs if row["arm"] == arm] for arm in ARMS}
    report = {
        "status": "PASS",
        "formal": formal,
        "ground_truth_item_n": len(ground_truth),
        "paired_record_n": len(pairs),
        "overall_by_arm": {
            arm: metric_summary(rows) for arm, rows in by_arm.items()
        },
        "by_dimension_and_arm": {
            dimension: {
                arm: metric_summary(
                    [row for row in by_arm[arm] if row["dimension"] == dimension]
                )
                for arm in ARMS
            }
            for dimension in sorted({row["dimension"] for row in pairs})
        },
        "ground_truth_sha256": sha256_file(Path(ground_truth_path)),
        "predictions_sha256": sha256_file(
            scores_path
        ),
    }
    write_json(output / "four_dimension_analysis_report.json", report)
    bootstrap = {
        arm: cluster_bootstrap(
            rows, iterations=bootstrap_iterations, seed=42
        )
        for arm, rows in by_arm.items()
    }
    write_json(output / "four_dimension_cluster_bootstrap_report.json", bootstrap)
    return report


__all__ = [
    "EXPECTED_GROUND_TRUTH_ITEMS",
    "analyze_ground_truth",
    "authorize_ground_truth",
    "cluster_bootstrap",
    "metric_summary",
]
