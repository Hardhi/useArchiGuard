
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from archiguard.wrsg.preprocessing import align_node_tensor
from archiguard.wrsg.runtime import (
    apply_runtime_patch,
    build_runtime_patch,
    runtime_feature_vector,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "audit/runtime_compatibility_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def run_pytest() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_runtime_augmentation.py",
    ]

    result = subprocess.run(
        command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "passed": result.returncode == 0,
    }


def check_dimensions() -> dict:
    patch = {
        "present": 1,
        "evidence_weight": 0.25,
        "evidence_class": "trusted_weak_public_pass",
        "compile_ok": 1,
        "compile_error": 0,
        "runtime_error": 0,
        "timeout": 0,
        "output_mismatch": 0,
        "candidate_pass_rate": 1.0,
        "num_tests_run": 1,
        "num_tests_available": 1,
        "backend": "python",
        "compile_status": "ok",
        "differential_fail": 0,
    }

    runtime = runtime_feature_vector(patch)
    aligned = align_node_tensor(runtime, 25)

    return {
        "runtime_shape": list(runtime.shape),
        "aligned_v76_shape": list(aligned.shape),
        "passed": (
            tuple(runtime.shape) == (1, 20)
            and tuple(aligned.shape) == (1, 25)
        ),
    }


def check_edges() -> dict:
    graph = {
        "node_features": {
            "candidate_code": torch.zeros((1, 64)),
            "test": torch.zeros((2, 24)),
        },
        "edge_index": {},
        "metadata": {},
    }

    patch = {
        "present": 1,
        "source": "certification",
        "version": 4.4,
        "backend": "python",
        "evidence_class": "trusted_weak_public_pass",
        "evidence_weight": 0.25,
        "compile_status": "ok",
        "compile_ok": 1,
        "compile_error": 0,
        "runtime_error": 0,
        "timeout": 0,
        "output_mismatch": 0,
        "candidate_pass_rate": 1.0,
        "num_tests_run": 1,
        "num_tests_available": 1,
        "num_tests_pass": 1,
        "num_tests_fail": 0,
        "first_failed_test_type": "",
        "first_failed_test_idx": -1,
        "public_pass_is_weak_only": True,
        "reference_code_available": 0,
        "differential_fail": 0,
        "case_result_hash": "certification",
    }

    result = apply_runtime_patch(graph, patch)

    required = {
        ("runtime_patch", "observes", "candidate_code"),
        ("candidate_code", "has_runtime", "runtime_patch"),
        ("runtime_patch", "runs_on", "test"),
        ("test", "has_runtime_result", "runtime_patch"),
    }

    actual = set(result["edge_index"])
    missing = sorted(required - actual)

    return {
        "required_count": len(required),
        "actual_count": len(actual),
        "missing": [list(item) for item in missing],
        "passed": not missing,
    }


def check_determinism() -> dict:
    kwargs = {
        "candidate_code": "print(input())",
        "language": "python",
        "tests": [
            {
                "input": "hello\n",
                "output": "hello\n",
            }
        ],
    }

    first = build_runtime_patch(**kwargs)
    second = build_runtime_patch(**kwargs)

    return {
        "first_hash": first.get("case_result_hash"),
        "second_hash": second.get("case_result_hash"),
        "passed": first == second,
    }


def check_no_leakage() -> dict:
    patch = build_runtime_patch(
        candidate_code="print(input())",
        language="python",
        tests=[
            {
                "input": "hello\n",
                "output": "hello\n",
            }
        ],
    )

    forbidden = {
        "label",
        "labels",
        "candidate_role",
        "reference_role",
        "failure_type",
        "CodeCriticBench",
    }

    present = sorted(forbidden.intersection(patch.keys()))

    return {
        "forbidden_keys_present": present,
        "passed": not present,
    }


def main() -> None:
    historical = ROOT / (
        "historical_reference/"
        "step5c_v4d_safe_multilang_runtime_expansion.py"
    )

    runtime = ROOT / "src/archiguard/wrsg/runtime.py"

    pytest_result = run_pytest()
    dimension_result = check_dimensions()
    edge_result = check_edges()
    deterministic_result = check_determinism()
    leakage_result = check_no_leakage()

    checks = {
        "pytest_runtime_suite": pytest_result,
        "feature_dimensions": dimension_result,
        "edge_schema": edge_result,
        "determinism": deterministic_result,
        "no_leakage": leakage_result,
    }

    all_passed = all(
        result.get("passed", False)
        for result in checks.values()
    )

    report = {
        "version": "archiguard_public_runtime_compatibility_v1",
        "historical_source": historical.relative_to(ROOT).as_posix(),
        "historical_source_sha256": sha256(historical),
        "public_runtime": runtime.relative_to(ROOT).as_posix(),
        "public_runtime_sha256": sha256(runtime),
        "runtime_feature_dim": 20,
        "v76_runtime_feature_dim": 25,
        "checks": checks,
        "status": "PASS" if all_passed else "FAIL",
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        json.dump(
            report,
            stream,
            indent=2,
            ensure_ascii=False,
        )
        stream.write("\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print()
    print("STATUS:", report["status"])

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
