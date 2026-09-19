#!/usr/bin/env python3
"""
Verify the identity of the canonical ArchiGuard V76 WRSG train/validation splits.

This script does NOT train a model.

It verifies:
1. file existence;
2. SHA256 identity;
3. optionally, graph counts.

The canonical V76 frozen replay uses the V75 WRSG graph files:

    v75_step5s_b_runtime_profile_real_nodefeatures/
    augmented_graphs/

These files live on the experiment server and are intentionally not stored
inside the Git repository.

The test split is never required by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


EXPECTED = {
    "train": {
        "sha256": "4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f",
        "count": 15688,
    },
    "validation": {
        "sha256": "7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd",
        "count": 1812,
    },
}


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file."""

    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def torch_load_cpu(path: Path) -> Any:
    """Load a torch artifact on CPU while supporting older PyTorch versions."""

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def verify_file(
    role: str,
    path: Path,
    *,
    check_count: bool,
) -> dict[str, Any]:

    expected = EXPECTED[role]

    result: dict[str, Any] = {
        "role": role,
        "path": str(path),
        "exists": path.exists(),
        "expected_sha256": expected["sha256"],
        "expected_count": expected["count"],
    }

    if not path.exists():
        result["passed"] = False
        result["error"] = "file_not_found"
        return result

    actual_sha = sha256_file(path)

    result["actual_sha256"] = actual_sha
    result["sha256_match"] = (
        actual_sha
        ==
        expected["sha256"]
    )

    if check_count:
        data = torch_load_cpu(path)

        try:
            count = len(data)

        except TypeError as exc:
            raise RuntimeError(
                f"{role} artifact does not provide len(): {path}"
            ) from exc

        result["actual_count"] = int(count)
        result["count_match"] = (
            int(count)
            ==
            int(expected["count"])
        )

    else:
        result["actual_count"] = None
        result["count_match"] = None

    result["passed"] = (
        result["sha256_match"]
        and
        (
            True
            if not check_count
            else result["count_match"]
        )
    )

    return result


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Verify that train/validation .pt files are the "
            "canonical frozen ArchiGuard V76 WRSG splits."
        )
    )

    parser.add_argument(
        "--train-graphs",
        type=Path,
        required=True,
        help="Path to canonical V76 training graph file.",
    )

    parser.add_argument(
        "--val-graphs",
        type=Path,
        required=True,
        help="Path to canonical V76 validation graph file.",
    )

    parser.add_argument(
        "--hash-only",
        action="store_true",
        help=(
            "Only verify SHA256. "
            "Skip torch.load/count checks."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path.",
    )

    return parser


def main() -> int:

    args = build_parser().parse_args()

    print("=" * 100)
    print("ARCHIGUARD V76 DATA IDENTITY VERIFICATION")
    print("=" * 100)

    train_result = verify_file(
        "train",
        args.train_graphs,
        check_count=not args.hash_only,
    )

    val_result = verify_file(
        "validation",
        args.val_graphs,
        check_count=not args.hash_only,
    )

    result = {
        "status": (
            "PASS"
            if (
                train_result["passed"]
                and
                val_result["passed"]
            )
            else "FAIL"
        ),
        "test_split_accessed": False,
        "training_performed": False,
        "train": train_result,
        "validation": val_result,
    }

    print()
    print("TRAIN")
    print("-" * 100)
    print("path          :", train_result["path"])
    print("actual sha256 :", train_result.get("actual_sha256"))
    print("expected      :", train_result["expected_sha256"])
    print("sha match     :", train_result.get("sha256_match"))

    if not args.hash_only:
        print("actual count  :", train_result.get("actual_count"))
        print("expected count:", train_result["expected_count"])
        print("count match   :", train_result.get("count_match"))

    print()
    print("VALIDATION")
    print("-" * 100)
    print("path          :", val_result["path"])
    print("actual sha256 :", val_result.get("actual_sha256"))
    print("expected      :", val_result["expected_sha256"])
    print("sha match     :", val_result.get("sha256_match"))

    if not args.hash_only:
        print("actual count  :", val_result.get("actual_count"))
        print("expected count:", val_result["expected_count"])
        print("count match   :", val_result.get("count_match"))

    print()
    print("test split accessed :", False)
    print("training performed  :", False)
    print("STATUS              :", result["status"])
    print("=" * 100)

    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        print("JSON output:", args.output)

    if result["status"] != "PASS":
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())