#!/usr/bin/env python3
"""Certify the public CodeCriticBench reproduction workflow offline."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for entry in (ROOT, SRC):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

REPORT_PATH = ROOT / "audit" / "codecriticbench_reproduction_report.json"
PROVENANCE_PATH = ROOT / "audit" / "codecriticbench_reproduction_provenance.json"
PROTOCOL_PATH = ROOT / "configs" / "protocols" / "codecriticbench_reproduction.json"
PUBLIC_FILES = (
    "src/archiguard/benchmark/__init__.py",
    "src/archiguard/benchmark/io.py",
    "src/archiguard/benchmark/contracts.py",
    "src/archiguard/benchmark/variants.py",
    "src/archiguard/benchmark/system.py",
    "src/archiguard/benchmark/scoring.py",
    "src/archiguard/benchmark/analysis.py",
    "scripts/reproduce_codecriticbench.py",
    "scripts/certify_codecriticbench_reproduction.py",
    "configs/protocols/codecriticbench_reproduction.json",
    "examples/codecriticbench_demo/README.md",
    "examples/codecriticbench_demo/backends.py",
    "examples/codecriticbench_demo/dataset.jsonl",
    "examples/codecriticbench_demo/ground_truth.jsonl",
    "examples/codecriticbench_demo/run_demo.py",
    "tests/test_codecriticbench_reproduction.py",
    "pyproject.toml",
    "README.md",
)
FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"/home/[^/\s]+/"),
    re.compile(r"[A-Za-z]:[\\/](?:Users|Downloads)[\\/]"),
)
FORBIDDEN_TRACKED_SUFFIXES = (".safetensors", ".bin", ".zip")
FORBIDDEN_TRACKED_PARTS = (
    "/output/",
    "/score_shards/",
    "/shards/",
    "/state/",
    "/model_weights/",
    "/private_data/",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run_unit_tests():
    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_codecriticbench_reproduction.py"
    )
    return unittest.TextTestRunner(verbosity=2).run(suite)


def tracked_paths():
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(line.strip().replace("\\", "/") for line in result.stdout.splitlines())


def main() -> None:
    from archiguard.benchmark.analysis import EXPECTED_GROUND_TRUTH_ITEMS
    from archiguard.benchmark.scoring import (
        ARMS,
        EXPECTED_ITEM_PREDICTIONS,
        EXPECTED_NEW_MODEL_CALLS,
        EXPECTED_SCORE_RECORDS,
    )
    from archiguard.benchmark.system import (
        EXPECTED_DETERMINISTIC,
        EXPECTED_FULL_AGENT,
    )
    from archiguard.benchmark.variants import (
        EXPECTED_BASE_ROWS,
        EXPECTED_ITEM_COUNTS,
        EXPECTED_SCORING_ROWS,
        EXPECTED_VARIANTS,
    )
    from archiguard.llama import MODEL_ENV, MODEL_ID

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    counts = protocol["frozen_counts"]
    scanned_text_files = tuple(
        relative
        for relative in PUBLIC_FILES
        if (
            relative.startswith("src/archiguard/benchmark/")
            or relative == "scripts/reproduce_codecriticbench.py"
            or relative == "configs/protocols/codecriticbench_reproduction.json"
            or relative.endswith("/backends.py")
            or relative.endswith("/run_demo.py")
        )
    )
    public_text = "\n".join(
        (ROOT / relative).read_text(encoding="utf-8")
        for relative in scanned_text_files
        if Path(relative).suffix in {".py", ".json", ".md", ".toml"}
    )
    tracked = tracked_paths()
    tests = run_unit_tests()
    expected_counts = {
        "base_rows": EXPECTED_BASE_ROWS,
        "variant_artifacts": EXPECTED_VARIANTS,
        "full_agent_records": EXPECTED_FULL_AGENT,
        "deterministic_records": EXPECTED_DETERMINISTIC,
        "scoring_variant_rows": EXPECTED_SCORING_ROWS,
        "variant_items": sum(EXPECTED_ITEM_COUNTS.values()),
        "score_records": EXPECTED_SCORE_RECORDS,
        "item_predictions": EXPECTED_ITEM_PREDICTIONS,
        "new_model_item_calls": EXPECTED_NEW_MODEL_CALLS,
        "ground_truth_items": EXPECTED_GROUND_TRUTH_ITEMS,
    }
    checks = {
        "unit_tests_pass": tests.wasSuccessful(),
        "offline_workflow_tested": tests.testsRun >= 2,
        "public_files_complete": all((ROOT / path).is_file() for path in PUBLIC_FILES),
        "frozen_counts_exact": counts == expected_counts,
        "dimension_counts_exact": protocol["variant_item_counts"]
        == EXPECTED_ITEM_COUNTS,
        "three_arms_exact": tuple(protocol["scoring_arms"]) == ARMS,
        "formal_mock_prohibition_frozen": protocol["formal_mode"][
            "mock_components_prohibited"
        ]
        is True,
        "ground_truth_freeze_boundary_frozen": protocol["formal_mode"][
            "prediction_hash_bound_before_ground_truth_open"
        ]
        is True,
        "llama_identity_exact": MODEL_ID == "Meta-Llama-3-8B-Instruct",
        "model_path_environment_exact": MODEL_ENV
        == "ARCHIGUARD_LLAMA_MODEL_PATH",
        "no_private_absolute_paths": not any(
            pattern.search(public_text) for pattern in FORBIDDEN_PATH_PATTERNS
        ),
        "no_forbidden_binary_assets_tracked": not any(
            path.lower().endswith(FORBIDDEN_TRACKED_SUFFIXES) for path in tracked
        ),
        "no_generated_run_assets_tracked": not any(
            any(part in "/" + path.lower() for part in FORBIDDEN_TRACKED_PARTS)
            for path in tracked
        ),
        "protected_archive_not_tracked": "usearchiguard.zip"
        not in {path.lower() for path in tracked},
    }
    report = {
        "version": "archiguard_codecriticbench_reproduction_certification_v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "unit_tests": {
            "framework": "unittest",
            "tests_run": tests.testsRun,
            "failures": len(tests.failures),
            "errors": len(tests.errors),
        },
        "frozen_counts": expected_counts,
        "model_weights_required_for_certification": False,
        "benchmark_data_required_for_certification": False,
        "ground_truth_opened_during_certification": "synthetic_demo_only",
        "formal_ground_truth_read": False,
    }
    write_json(REPORT_PATH, report)
    if report["status"] != "PASS":
        raise RuntimeError(
            "CodeCriticBench certification failed: "
            + ", ".join(key for key, value in checks.items() if not value)
        )

    files = []
    for relative in PUBLIC_FILES:
        path = ROOT / relative
        files.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    provenance = {
        "version": "archiguard_codecriticbench_reproduction_provenance_v1",
        "status": "PASS",
        "source_basis": "V148W-R2 frozen public reproduction contract",
        "files": files,
        "report": {
            "path": REPORT_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(REPORT_PATH),
            "size": REPORT_PATH.stat().st_size,
        },
    }
    write_json(PROVENANCE_PATH, provenance)
    print("CODECRITICBENCH REPRODUCTION CERTIFICATION: PASS")


if __name__ == "__main__":
    main()
