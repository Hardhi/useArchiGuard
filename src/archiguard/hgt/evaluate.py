"""Exact public V76 validation/evaluation helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from .losses import compute_v76_loss
from .training_core import (
    basic_metrics,
    metrics_from_rows,
    predict_labels_from_probs,
    selection_score,
    subset_metrics,
    threshold_candidates,
    tune_threshold,
)


def robustness_macro_f1(y_true: List[int], y_pred: List[int]) -> float:
    present = sorted(set(y_true) | set(y_pred))
    values = []

    for cls in [0, 1, 2]:
        if cls not in present:
            continue

        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        values.append(
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )

    return sum(values) / max(1, len(values))


@torch.no_grad()
def predict_rows(
    model,
    loader,
    binary_weights: torch.Tensor,
    robustness_weights: torch.Tensor,
) -> Tuple[List[Dict[str, Any]], float]:
    model.eval()

    rows: List[Dict[str, Any]] = []
    losses: List[float] = []

    for batch in loader:
        outputs = model(batch)
        _, loss_parts = compute_v76_loss(
            outputs,
            batch,
            binary_weights,
            robustness_weights,
        )
        losses.append(loss_parts["loss"])

        probabilities = torch.softmax(
            outputs["binary_logits"],
            dim=-1,
        ).detach().cpu()

        robustness_predictions = (
            outputs["robustness_logits"]
            .argmax(-1)
            .detach()
            .cpu()
            .tolist()
        )

        for index, item in enumerate(batch):
            rows.append(
                {
                    **item["meta"],
                    "y_true_correctness": item["y_correctness"],
                    "p_correctness_low": float(probabilities[index, 0]),
                    "p_correctness_high": float(probabilities[index, 1]),
                    "y_true_robustness": item["y_robustness"],
                    "y_pred_robustness": robustness_predictions[index],
                }
            )

    return rows, sum(losses) / max(1, len(losses))


__all__ = [
    "threshold_candidates",
    "predict_labels_from_probs",
    "basic_metrics",
    "subset_metrics",
    "metrics_from_rows",
    "selection_score",
    "tune_threshold",
    "robustness_macro_f1",
    "predict_rows",
]
