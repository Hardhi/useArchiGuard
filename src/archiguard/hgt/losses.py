"""Exact public V76 loss and class-weight helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from .training_core import (
    get_correctness_label,
    get_robustness_label,
    y_binary_from_label,
)

ROBUSTNESS_LOSS_WEIGHT = 0.2
CONTRASTIVE_LOSS_WEIGHT = 0.0


def class_weights_binary(graphs: List[Dict[str, Any]]) -> torch.Tensor:
    values = [y_binary_from_label(get_correctness_label(g)) for g in graphs]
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
    values = [get_robustness_label(g) for g in graphs]
    counts = Counter(values)
    n = len(values)
    return torch.tensor(
        [
            n / max(1, 3 * counts.get(c, 0)) if counts.get(c, 0) else 0.0
            for c in [0, 1, 2]
        ],
        dtype=torch.float32,
    )


def batch_labels(
    batch: List[Dict[str, Any]],
    key: str,
    device: torch.device,
    dtype=torch.long,
) -> torch.Tensor:
    return torch.tensor(
        [item[key] for item in batch],
        dtype=dtype,
        device=device,
    )


def supervised_contrastive_loss(
    embedding: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    if embedding.shape[0] < 4:
        return embedding.sum() * 0.0

    z = F.normalize(embedding, p=2, dim=-1)
    similarity = z @ z.t()
    labels = labels.view(-1, 1)

    same = (labels == labels.t()).float()
    different = 1.0 - same
    eye = torch.eye(embedding.shape[0], device=embedding.device)
    same = same * (1.0 - eye)
    different = different * (1.0 - eye)

    positive = (1.0 - similarity) * same
    negative = F.relu(similarity - 0.1) * different
    denominator = same.sum() + different.sum()

    if denominator.item() <= 0:
        return embedding.sum() * 0.0

    return (positive.sum() + negative.sum()) / denominator.clamp_min(1.0)


def compute_v76_loss(
    outputs: Dict[str, torch.Tensor],
    batch: List[Dict[str, Any]],
    binary_weights: torch.Tensor,
    robustness_weights: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = outputs["binary_logits"].device

    y_binary = batch_labels(batch, "y_binary", device=device)
    y_robustness = batch_labels(batch, "y_robustness", device=device)

    binary_weights = binary_weights.to(device)
    robustness_weights = robustness_weights.to(device)

    binary_loss = F.cross_entropy(
        outputs["binary_logits"],
        y_binary,
        weight=binary_weights,
    )

    if ROBUSTNESS_LOSS_WEIGHT > 0:
        robustness_loss = F.cross_entropy(
            outputs["robustness_logits"],
            y_robustness,
            weight=robustness_weights,
        )
    else:
        robustness_loss = outputs["robustness_logits"].sum() * 0.0

    if CONTRASTIVE_LOSS_WEIGHT > 0:
        contrastive_loss = supervised_contrastive_loss(
            outputs["embedding"],
            y_binary,
        )
    else:
        contrastive_loss = outputs["embedding"].sum() * 0.0

    total_loss = (
        binary_loss
        + ROBUSTNESS_LOSS_WEIGHT * robustness_loss
        + CONTRASTIVE_LOSS_WEIGHT * contrastive_loss
    )

    return total_loss, {
        "loss": float(total_loss.detach().cpu()),
        "loss_binary": float(binary_loss.detach().cpu()),
        "loss_robustness": float(robustness_loss.detach().cpu()),
        "loss_contrastive": float(contrastive_loss.detach().cpu()),
    }


__all__ = [
    "ROBUSTNESS_LOSS_WEIGHT",
    "CONTRASTIVE_LOSS_WEIGHT",
    "class_weights_binary",
    "class_weights_robustness",
    "batch_labels",
    "supervised_contrastive_loss",
    "compute_v76_loss",
]
