"""Verified V76 public training primitives.

Exact historical replay is intentionally not exposed here because the original
V50 warm-start checkpoint is currently unavailable.
"""

from __future__ import annotations

import torch

from .losses import compute_v76_loss

LEARNING_RATE = 0.0007
WEIGHT_DECAY = 0.0001


def build_v76_optimizer(model):
    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def build_v76_scheduler(optimizer):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )


def one_training_step(
    model,
    optimizer,
    prepared_batch,
    binary_weights,
    robustness_weights,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    outputs = model(prepared_batch)
    loss, loss_parts = compute_v76_loss(
        outputs,
        prepared_batch,
        binary_weights,
        robustness_weights,
    )

    loss.backward()
    optimizer.step()

    return {
        "outputs": outputs,
        "loss": loss,
        "loss_parts": loss_parts,
    }


__all__ = [
    "LEARNING_RATE",
    "WEIGHT_DECAY",
    "build_v76_optimizer",
    "build_v76_scheduler",
    "one_training_step",
]
