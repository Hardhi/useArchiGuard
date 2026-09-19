"""
Verified V76 public training primitives.

This is not yet the final full historical replay command because the original
V50 warm-start artifact is currently unavailable.
"""

from __future__ import annotations

import torch

from .losses import compute_v76_loss


LEARNING_RATE = 0.0007
WEIGHT_DECAY = 0.0001


def build_v76_optimizer(
    model,
):
    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def build_v76_scheduler(
    optimizer,
):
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
    y_binary,
    y_robustness,
):
    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    outputs = model(
        prepared_batch
    )

    losses = compute_v76_loss(
        outputs,
        y_binary,
        y_robustness,
    )

    losses["loss"].backward()

    optimizer.step()

    return {
        "outputs": outputs,
        "losses": losses,
    }


__all__ = [
    "LEARNING_RATE",
    "WEIGHT_DECAY",
    "build_v76_optimizer",
    "build_v76_scheduler",
    "one_training_step",
]
