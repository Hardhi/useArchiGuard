#!/usr/bin/env python3
"""CLI for the staged V148W CodeCriticBench reproduction workflow."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for entry in (ROOT, SRC):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from archiguard.agents import LocalLlamaAgentBackend
from archiguard.benchmark import (
    analyze_ground_truth,
    authorize_ground_truth,
    merge_score_shards,
    merge_system_shards,
    prepare_variants,
    run_score_shard,
    run_system_shard,
)
from archiguard.controller import DeterministicController
from archiguard.llama import LocalLlamaRuntime
from archiguard.pipeline import ArchiGuardPipeline
from archiguard.scoring import LocalLlamaScoringBackend


def load_factory(reference: str):
    try:
        module_name, attribute = reference.split(":", 1)
    except ValueError as error:
        raise ValueError("factory must use module.path:attribute syntax") from error
    return getattr(importlib.import_module(module_name), attribute)


def build_pipeline(args):
    if args.pipeline_factory:
        if args.formal:
            raise RuntimeError("custom pipeline factories are prohibited in formal mode")
        return load_factory(args.pipeline_factory)()
    if not args.executor_factory:
        raise ValueError("--executor-factory is required for local-Llama system runs")
    runtime = LocalLlamaRuntime(model_path=args.model_path)
    agent_backend = LocalLlamaAgentBackend(runtime)
    executor = load_factory(args.executor_factory)()
    return ArchiGuardPipeline(
        agent_backend,
        DeterministicController(executor),
        review_budget=args.review_budget,
    )


def build_scoring_backend(args):
    if args.scoring_backend_factory:
        if args.formal:
            raise RuntimeError("custom scoring backends are prohibited in formal mode")
        return load_factory(args.scoring_backend_factory)()
    return LocalLlamaScoringBackend(LocalLlamaRuntime(model_path=args.model_path))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    commands = root.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--workspace", type=Path, required=True)
    prepare.add_argument("--formal", action="store_true")

    system = commands.add_parser("system-shard")
    system.add_argument("--workspace", type=Path, required=True)
    system.add_argument("--routes", type=Path, required=True)
    system.add_argument("--pipeline-factory")
    system.add_argument("--executor-factory")
    system.add_argument("--model-path")
    system.add_argument("--review-budget", type=int, default=5)
    system.add_argument("--shard-index", type=int, default=0)
    system.add_argument("--shard-count", type=int, default=1)
    system.add_argument("--no-resume", action="store_true")
    system.add_argument("--formal", action="store_true")

    merge_system = commands.add_parser("merge-system")
    merge_system.add_argument("--workspace", type=Path, required=True)
    merge_system.add_argument("--shard-count", type=int, default=1)
    merge_system.add_argument("--formal", action="store_true")

    score = commands.add_parser("score-shard")
    score.add_argument("--workspace", type=Path, required=True)
    score.add_argument("--coverage", type=Path)
    score.add_argument("--scoring-backend-factory")
    score.add_argument("--model-path")
    score.add_argument("--shard-index", type=int, default=0)
    score.add_argument("--shard-count", type=int, default=1)
    score.add_argument("--no-resume", action="store_true")
    score.add_argument("--formal", action="store_true")

    merge_scores = commands.add_parser("merge-scores")
    merge_scores.add_argument("--workspace", type=Path, required=True)
    merge_scores.add_argument("--shard-count", type=int, default=1)
    merge_scores.add_argument("--formal", action="store_true")

    authorize = commands.add_parser("authorize-ground-truth")
    authorize.add_argument("--workspace", type=Path, required=True)
    authorize.add_argument("--formal", action="store_true")

    analyze = commands.add_parser("analyze")
    analyze.add_argument("--workspace", type=Path, required=True)
    analyze.add_argument("--ground-truth", type=Path, required=True)
    analyze.add_argument("--bootstrap-iterations", type=int, default=10000)
    analyze.add_argument("--formal", action="store_true")
    return root


def main() -> None:
    args = parser().parse_args()
    if args.command == "prepare":
        result = prepare_variants(args.dataset, args.workspace, formal=args.formal)
    elif args.command == "system-shard":
        result = run_system_shard(
            args.workspace,
            args.routes,
            build_pipeline(args),
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            resume=not args.no_resume,
            formal=args.formal,
        )
    elif args.command == "merge-system":
        result = merge_system_shards(
            args.workspace, shard_count=args.shard_count, formal=args.formal
        )
    elif args.command == "score-shard":
        result = run_score_shard(
            args.workspace,
            build_scoring_backend(args),
            coverage_path=args.coverage,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            resume=not args.no_resume,
            formal=args.formal,
        )
    elif args.command == "merge-scores":
        result = merge_score_shards(
            args.workspace, shard_count=args.shard_count, formal=args.formal
        )
    elif args.command == "authorize-ground-truth":
        result = authorize_ground_truth(args.workspace, formal=args.formal)
    else:
        result = analyze_ground_truth(
            args.workspace,
            args.ground_truth,
            formal=args.formal,
            bootstrap_iterations=args.bootstrap_iterations,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
