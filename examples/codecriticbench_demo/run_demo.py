#!/usr/bin/env python3
"""Run the complete small, synthetic reproduction workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for entry in (ROOT, SRC):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from archiguard.benchmark import (
    analyze_ground_truth,
    authorize_ground_truth,
    merge_score_shards,
    merge_system_shards,
    prepare_variants,
    run_score_shard,
    run_system_shard,
)
from archiguard.benchmark.io import read_jsonl, write_jsonl
from examples.codecriticbench_demo.backends import (
    create_pipeline,
    create_scoring_backend,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    demo_root = Path(__file__).resolve().parent

    prepare_variants(demo_root / "dataset.jsonl", args.workspace)
    variants = list(
        read_jsonl(
            args.workspace / "preparation" / "paired_variant_rows_no_target.jsonl"
        )
    )
    routes = []
    coverage = []
    for row in variants:
        first_line = str(row["code"]).splitlines()[0]
        routes.append(
            {
                "sample_id": row["sample_id"],
                "artifact_sha256": row["artifact_sha256"],
                "mode": "FULL_AGENT",
                "mock": True,
                "routes": [
                    {
                        "route_id": "demo-route",
                        "option_ref": "demo-option",
                        "path_ref": "artifact:first-line",
                        "path_quote": first_line,
                        "absolute_lines": [1],
                    }
                ],
            }
        )
        for item in row["target_items"]:
            if item["dimension"] == "Correctness Verification":
                coverage.append(
                    {
                        "row_index": row["row_index"],
                        "variant": row["variant"],
                        "item_index": item["item_index"],
                        "requested_n": 1,
                        "coverage_status": "NONE",
                        "coverage_ratio": 0.0,
                    }
                )
    routes_path = args.workspace / "preparation" / "routes_no_target.jsonl"
    coverage_path = args.workspace / "preparation" / "coverage_no_target.jsonl"
    write_jsonl(routes_path, routes)
    write_jsonl(coverage_path, coverage)

    run_system_shard(args.workspace, routes_path, create_pipeline())
    merge_system_shards(args.workspace)
    run_score_shard(
        args.workspace,
        create_scoring_backend(),
        coverage_path=coverage_path,
    )
    merge_score_shards(args.workspace)
    authorize_ground_truth(args.workspace)
    report = analyze_ground_truth(
        args.workspace,
        demo_root / "ground_truth.jsonl",
        bootstrap_iterations=100,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
