#!/usr/bin/env python3
"""
V76 public entry point.

Modes
-----
validate-frozen
    Re-run the certified frozen-checkpoint validation. This performs no training.

historical-replay
    Reserved for exact historical optimization replay. It is intentionally
    blocked until the original V50 warm-start checkpoint is recovered and its
    lineage is certified. Random initialization must never be presented as an
    exact historical replay.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["validate-frozen", "historical-replay"], required=True)
    p.add_argument("--train-graphs", type=Path)
    p.add_argument("--val-graphs", type=Path)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--v50-checkpoint", type=Path, default=None)
    return p


def main() -> int:
    args = build_parser().parse_args()

    if args.mode == "historical-replay":
        if args.v50_checkpoint is None or not args.v50_checkpoint.exists():
            print(
                "ERROR: exact historical V76 training replay is disabled because the original "
                "V50 warm-start checkpoint is unavailable.",
                file=sys.stderr,
            )
            print(
                "Random initialization is NOT permitted as a substitute for exact historical replay.",
                file=sys.stderr,
            )
            return 2

        print(
            "ERROR: a V50 checkpoint path was supplied, but exact historical replay remains guarded "
            "until the V50 artifact identity and lineage are separately certified.",
            file=sys.stderr,
        )
        return 3

    if args.train_graphs is None or args.val_graphs is None:
        print("ERROR: --train-graphs and --val-graphs are required for validate-frozen.", file=sys.stderr)
        return 2

    from validate_v76 import build_parser as build_validation_parser, run_validation

    argv = [
        "--train-graphs", str(args.train_graphs),
        "--val-graphs", str(args.val_graphs),
        "--checkpoint", str(args.checkpoint),
        "--batch-size", str(args.batch_size),
    ]
    if args.device:
        argv += ["--device", args.device]
    if args.output:
        argv += ["--output", str(args.output)]

    validation_args = build_validation_parser().parse_args(argv)
    run_validation(validation_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
