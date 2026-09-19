"""
V76 public loss implementation.

Recovered V76 weights:

    robustness_loss_weight = 0.2
    contrastive_loss_weight = 0.0

The historical V76 run used a zero contrastive coefficient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


ROBUSTNESS_LOSS_WEIGHT = 0.2
CONTRASTIVE_LOSS_WEIGHT = 0.0


def compute_v76_loss(
    outputs,
    y_binary,
    y_robustness,
    contrastive_loss=None,
):
    binary_loss = F.cross_entropy(
        outputs["binary_logits"],
        y_binary,
    )

    robustness_loss = F.cross_entropy(
        outputs["robustness_logits"],
        y_robustness,
    )

    if contrastive_loss is None:
        contrastive_loss = torch.zeros(
            (),
            dtype=binary_loss.dtype,
            device=binary_loss.device,
        )

    total_loss = (
        binary_loss
        + ROBUSTNESS_LOSS_WEIGHT
        * robustness_loss
        + CONTRASTIVE_LOSS_WEIGHT
        * contrastive_loss
    )

    return {
        "loss": total_loss,
        "binary_loss": binary_loss,
        "robustness_loss": robustness_loss,
        "contrastive_loss": contrastive_loss,
    }


__all__ = [
    "ROBUSTNESS_LOSS_WEIGHT",
    "CONTRASTIVE_LOSS_WEIGHT",
    "compute_v76_loss",
]
