#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="ArchiGuard V76 training/replay entry point.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["validate-frozen", "historical-replay"],
    )
    parser.add_argument("--train-graphs", type=Path, default=None)
    parser.add_argument("--val-graphs", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--v50-warm-start", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "validate-frozen":
        if args.train_graphs is None or args.val_graphs is None:
            parser.error("--mode validate-frozen requires --train-graphs and --val-graphs")
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "validate_v76.py"),
            "--train-graphs",
            str(args.train_graphs),
            "--val-graphs",
            str(args.val_graphs),
            "--checkpoint",
            str(args.checkpoint),
        ]
        if args.device:
            command.extend(["--device", args.device])
        if args.output:
            command.extend(["--output", str(args.output)])
        raise SystemExit(subprocess.call(command, cwd=REPO_ROOT))

    if args.v50_warm_start is None:
        raise RuntimeError(
            "Exact historical V76 training replay is disabled because "
            "the original V50 warm-start checkpoint is unavailable.\n"
            "If the verified V50 checkpoint is recovered, provide it with "
            "--v50-warm-start PATH.\n"
            "Random initialization must NOT be used or described as "
            "exact historical replay."
        )

    if not args.v50_warm_start.exists():
        raise RuntimeError(
            "The supplied V50 warm-start checkpoint does not exist:\n"
            f"{args.v50_warm_start}\n"
            "Random initialization must NOT be used or described as "
            "exact historical replay."
        )

    raise RuntimeError(
        "The V50 warm-start dependency exists, but exact historical training replay has not "
        "yet been certified in the public CLI. Run a separate lineage-certification stage "
        "before enabling this mode."
    )


if __name__ == "__main__":
    main()
