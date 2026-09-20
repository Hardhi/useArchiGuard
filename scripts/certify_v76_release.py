#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.inference import (  # noqa: E402
    EXPECTED_V76_CHECKPOINT_SHA256,
    load_v76_checkpoint,
    sha256_file,
)

EXPECTED_TRAINER_SHA256 = (
    "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
)
EXPECTED_VARIANT = (
    "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
)
EXPECTED_PARAMETER_COUNT = 5_074_323
EXPECTED_NODE_TYPES = 18
EXPECTED_EDGE_TYPES = 114
EXPECTED_SEED = 42
EXPECTED_HIDDEN_DIM = 128
EXPECTED_HGT_LAYERS = 2
EXPECTED_EPOCH = 18
EXPECTED_THRESHOLD = 0.57
EXPECTED_VAL_SCORE = 0.8537332684758019
EXPECTED_SPLITS = {
    "train": {
        "count": 15688,
        "sha256": "4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f",
    },
    "val": {
        "count": 1812,
        "sha256": "7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd",
    },
    "test": {
        "count": 1790,
        "sha256": "e0a9b69ce94691dc56b9c7ab2d68b6981ca9eeae9d4125fc0eda2053d850cc51",
    },
}

CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"
TRAINER = (
    REPO_ROOT
    / "artifacts"
    / "v76"
    / "stage1"
    / "original"
    / "step5s_c_clean_masked_runtime_hgt_trainer.py"
)
STAGE1_SUMMARY = (
    REPO_ROOT / "artifacts" / "v76" / "stage1" / "audit" / "stage1_summary.json"
)
STAGE2_SUMMARY = (
    REPO_ROOT / "artifacts" / "v76" / "stage2" / "audit" / "stage2_summary.json"
)
DATA_MANIFEST = REPO_ROOT / "data" / "manifests" / "v76_data_inventory.json"
PUBLIC_CONFIG = REPO_ROOT / "configs" / "hgt_v76.yaml"

OUTPUT_MANIFEST = REPO_ROOT / "RELEASE_MANIFEST.json"
OUTPUT_AUDIT = REPO_ROOT / "RELEASE_AUDIT.json"
OUTPUT_SHA256SUMS = REPO_ROOT / "SHA256SUMS.txt"

GENERATED_ROOT_FILES = {
    "RELEASE_MANIFEST.json",
    "RELEASE_AUDIT.json",
    "SHA256SUMS.txt",
}
EXCLUDED_DIR_NAMES = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
}


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object: {path}")
    return value


def ensure(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def iter_release_files() -> Iterable[Path]:
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in EXCLUDED_DIR_NAMES for part in rel.parts):
            continue
        if len(rel.parts) == 1 and rel.name in GENERATED_ROOT_FILES:
            continue
        if rel.suffix in {".pyc", ".pyo"}:
            continue
        yield path


def run_command(command: list[str], label: str) -> Dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    print(f"\n[{label}]")
    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.stderr:
        print(completed.stderr.rstrip())
    ensure(
        completed.returncode == 0,
        f"{label} failed with exit code {completed.returncode}",
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    print("=" * 120)
    print("ARCHIGUARD V76 RELEASE CERTIFICATION")
    print("=" * 120)
    print("Repository:", REPO_ROOT)

    required_paths = [
        CHECKPOINT,
        TRAINER,
        STAGE1_SUMMARY,
        STAGE2_SUMMARY,
        DATA_MANIFEST,
        PUBLIC_CONFIG,
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".gitattributes",
        REPO_ROOT / "scripts" / "verify_v76_checkpoint.py",
        REPO_ROOT / "tests" / "conftest.py",
        REPO_ROOT / "tests" / "test_checkpoint.py",
        REPO_ROOT / "tests" / "test_graph_spec.py",
        REPO_ROOT / "tests" / "test_evaluation.py",
        REPO_ROOT / "tests" / "test_replay_guard.py",
    ]

    checks: Dict[str, bool] = {}

    for path in required_paths:
        key = "exists::" + path.relative_to(REPO_ROOT).as_posix()
        checks[key] = path.exists()
        ensure(path.exists(), f"Missing required path: {path}")

    for test_file in (REPO_ROOT / "tests").glob("test_*.py"):
        ensure(
            test_file.stat().st_size > 0,
            f"Test file is empty: {test_file}",
        )

    config_text = PUBLIC_CONFIG.read_text(encoding="utf-8")
    checks["public_config_has_single_experiment_key"] = config_text.count("experiment:") == 1
    checks["public_config_has_no_server_absolute_path"] = "/home/user50101/" not in config_text
    checks["public_config_has_no_windows_absolute_path"] = ":\\" not in config_text
    ensure(checks["public_config_has_single_experiment_key"], "configs/hgt_v76.yaml contains duplicated top-level experiment blocks.")
    ensure(checks["public_config_has_no_server_absolute_path"], "Public config contains a server-only absolute path.")
    ensure(checks["public_config_has_no_windows_absolute_path"], "Public config contains a Windows-only absolute path.")

    checkpoint_sha = sha256_file(CHECKPOINT)
    trainer_sha = sha256_file(TRAINER)
    checks["checkpoint_sha256_exact"] = checkpoint_sha == EXPECTED_V76_CHECKPOINT_SHA256
    checks["trainer_sha256_exact"] = trainer_sha == EXPECTED_TRAINER_SHA256
    ensure(checks["checkpoint_sha256_exact"], f"Checkpoint SHA mismatch: {checkpoint_sha}")
    ensure(checks["trainer_sha256_exact"], f"Trainer SHA mismatch: {trainer_sha}")

    loaded = load_v76_checkpoint(CHECKPOINT, device="cpu", strict=True)
    checkpoint = loaded["checkpoint"]
    model = loaded["model"]
    spec = loaded["graph_spec"]
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    checkpoint_checks = {
        "seed": checkpoint.get("seed") == EXPECTED_SEED,
        "hidden_dim": checkpoint.get("hidden_dim") == EXPECTED_HIDDEN_DIM,
        "hgt_layers": checkpoint.get("hgt_layers") == EXPECTED_HGT_LAYERS,
        "epoch": checkpoint.get("epoch") == EXPECTED_EPOCH,
        "threshold": abs(float(checkpoint.get("threshold")) - EXPECTED_THRESHOLD) < 1e-15,
        "val_score": abs(float(checkpoint.get("val_score")) - EXPECTED_VAL_SCORE) < 1e-15,
        "variant": checkpoint.get("variant_name") == EXPECTED_VARIANT,
        "parameter_count": parameter_count == EXPECTED_PARAMETER_COUNT,
        "node_types": len(spec.node_types) == EXPECTED_NODE_TYPES,
        "edge_types": len(spec.edge_types) == EXPECTED_EDGE_TYPES,
        "missing_keys": loaded["missing_keys"] == [],
        "unexpected_keys": loaded["unexpected_keys"] == [],
    }
    checks.update({f"checkpoint::{key}": value for key, value in checkpoint_checks.items()})
    ensure(all(checkpoint_checks.values()), f"Checkpoint metadata/model check failed: {checkpoint_checks}")

    stage1 = load_json(STAGE1_SUMMARY)
    stage2 = load_json(STAGE2_SUMMARY)
    checks["stage1_status_pass"] = stage1.get("status") == "PASS"
    checks["stage1_preprocessing_pass"] = stage1.get("preprocessing_equivalence") == "PASS"
    checks["stage1_one_step_training_pass"] = stage1.get("one_step_training_equivalence") == "PASS"
    ensure(checks["stage1_status_pass"], "Stage 1 summary is not PASS.")
    ensure(checks["stage1_preprocessing_pass"], "Stage 1 preprocessing equivalence is not PASS.")
    ensure(checks["stage1_one_step_training_pass"], "Stage 1 one-step training equivalence is not PASS.")

    stage2_checks = stage2.get("checks", {})
    checks["stage2_status_pass"] = stage2.get("status") == "PASS"
    checks["stage2_all_passed"] = stage2.get("all_passed") is True
    checks["stage2_validation_count"] = stage2.get("validation", {}).get("count") == 1812
    checks["stage2_preprocessing_exact"] = stage2_checks.get("preprocessing_equivalence_exact") is True
    checks["stage2_cuda_numerical_equivalence"] = stage2_checks.get("cuda_forward_numerical_equivalence") is True
    checks["stage2_correctness_decisions"] = stage2_checks.get("full_correctness_decision_equivalence") is True
    checks["stage2_robustness_decisions"] = stage2_checks.get("full_robustness_decision_equivalence") is True
    checks["stage2_threshold"] = stage2_checks.get("historical_threshold_matches_checkpoint") is True and stage2_checks.get("public_threshold_matches_checkpoint") is True
    checks["stage2_val_score"] = stage2_checks.get("historical_val_score_matches_checkpoint") is True and stage2_checks.get("public_val_score_matches_checkpoint") is True
    ensure(all(value for key, value in checks.items() if key.startswith("stage2_")), "One or more Stage 2 certification checks failed.")

    data_manifest = load_json(DATA_MANIFEST)
    for split, expected in EXPECTED_SPLITS.items():
        item = data_manifest.get(split, {})
        count_ok = item.get("graphs_n") == expected["count"]
        sha_ok = item.get("sha256") == expected["sha256"]
        checks[f"data_manifest::{split}::count"] = count_ok
        checks[f"data_manifest::{split}::sha256"] = sha_ok
        ensure(count_ok, f"Data manifest count mismatch for {split}: {item.get('graphs_n')}")
        ensure(sha_ok, f"Data manifest SHA mismatch for {split}: {item.get('sha256')}")

    verify_result = run_command(
        [sys.executable, "scripts/verify_v76_checkpoint.py"],
        "checkpoint verification",
    )
    pytest_result = run_command(
        [sys.executable, "-m", "pytest", "-q"],
        "pytest",
    )
    checks["verify_script_pass"] = "V76 CHECKPOINT VERIFICATION: PASS" in verify_result["stdout"]
    checks["pytest_pass"] = "passed" in pytest_result["stdout"]
    ensure(checks["verify_script_pass"], "Checkpoint verification script did not report PASS.")
    ensure(checks["pytest_pass"], "pytest did not report passing tests.")

    file_records = []
    for path in sorted(iter_release_files(), key=lambda p: p.relative_to(REPO_ROOT).as_posix()):
        rel = path.relative_to(REPO_ROOT).as_posix()
        file_records.append(
            {
                "path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    manifest = {
        "artifact": "ArchiGuard V76 certified repository release",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": CHECKPOINT.relative_to(REPO_ROOT).as_posix(),
            "sha256": checkpoint_sha,
            "parameter_count": parameter_count,
            "node_type_count": len(spec.node_types),
            "edge_type_count": len(spec.edge_types),
            "seed": checkpoint.get("seed"),
            "epoch": checkpoint.get("epoch"),
            "threshold": checkpoint.get("threshold"),
            "val_score": checkpoint.get("val_score"),
            "variant_name": checkpoint.get("variant_name"),
        },
        "historical_trainer": {
            "path": TRAINER.relative_to(REPO_ROOT).as_posix(),
            "sha256": trainer_sha,
        },
        "stage1": {
            "status": stage1.get("status"),
            "preprocessing_equivalence": stage1.get("preprocessing_equivalence"),
            "one_step_training_equivalence": stage1.get("one_step_training_equivalence"),
        },
        "stage2": {
            "status": stage2.get("status"),
            "all_passed": stage2.get("all_passed"),
            "validation_count": stage2.get("validation", {}).get("count"),
        },
        "historical_training_replay": {
            "exact_replay_available": False,
            "reason": "The original V50 warm-start checkpoint is unavailable.",
            "random_initialization_may_be_called_exact_replay": False,
        },
        "files": file_records,
    }

    audit = {
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(REPO_ROOT),
        "checks": checks,
        "file_count": len(file_records),
        "checkpoint_sha256": checkpoint_sha,
        "trainer_sha256": trainer_sha,
        "pytest_stdout": pytest_result["stdout"],
        "verification_stdout": verify_result["stdout"],
    }

    write_json(OUTPUT_MANIFEST, manifest)
    write_json(OUTPUT_AUDIT, audit)

    sha_lines = [
        f"{record['sha256']}  {record['path']}"
        for record in file_records
    ]
    OUTPUT_SHA256SUMS.write_text(
        "\n".join(sha_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    ensure(load_json(OUTPUT_AUDIT).get("status") == "PASS", "Generated release audit is not PASS.")
    ensure(load_json(OUTPUT_MANIFEST).get("checkpoint", {}).get("sha256") == EXPECTED_V76_CHECKPOINT_SHA256, "Generated release manifest has the wrong checkpoint SHA.")

    print("\n" + "=" * 120)
    print("ARCHIGUARD V76 RELEASE CERTIFICATION: PASS")
    print("=" * 120)
    print("Files certified :", len(file_records))
    print("Checkpoint SHA  :", checkpoint_sha)
    print("Trainer SHA     :", trainer_sha)
    print("Manifest        :", OUTPUT_MANIFEST)
    print("Audit           :", OUTPUT_AUDIT)
    print("SHA256SUMS      :", OUTPUT_SHA256SUMS)
    print("Historical exact training replay remains guarded because V50 is unavailable.")


if __name__ == "__main__":
    main()
