#!/usr/bin/env python3
"""Certify the public Lead/Review, Controller, and Scorer contracts offline."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPORT_PATH = ROOT / "audit" / "agent_controller_scorer_report.json"
PROVENANCE_PATH = ROOT / "audit" / "agent_controller_scorer_provenance.json"
PROTOCOL_NAMES = (
    "v148w_public_protocol.json",
    "scoring_protocol.json",
    "codecriticbench_dimensions.json",
    "llama3_model_manifest.json",
)
PUBLIC_FILES = (
    "src/archiguard/llama.py",
    "src/archiguard/pipeline.py",
    "src/archiguard/agents/__init__.py",
    "src/archiguard/agents/backends.py",
    "src/archiguard/agents/contracts.py",
    "src/archiguard/controller/__init__.py",
    "src/archiguard/controller/core.py",
    "src/archiguard/scoring/__init__.py",
    "src/archiguard/scoring/backends.py",
    "src/archiguard/scoring/core.py",
    "configs/protocols/v148w_public_protocol.json",
    "configs/protocols/scoring_protocol.json",
    "configs/protocols/codecriticbench_dimensions.json",
    "configs/protocols/llama3_model_manifest.json",
    "tests/test_agent_controller_scorer.py",
    "scripts/certify_agent_controller_scorer.py",
    "scripts/verify_local_llama.py",
    "README.md",
)
RUNTIME_FILES = tuple(
    path
    for path in PUBLIC_FILES
    if path.startswith("src/") or path.startswith("configs/")
)
FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"/home/[^/\s]+/"),
    re.compile(r"[A-Za-z]:[\\/](?:Users|Downloads)[\\/]"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run_unit_tests():
    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_agent_controller_scorer.py"
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result


def main() -> None:
    from archiguard.controller import ClaimState
    from archiguard.llama import MODEL_ENV, MODEL_ID
    from archiguard.pipeline import REVIEW_FLOW
    from archiguard.scoring import LABEL_TO_SCORE, TASK_DIMENSIONS

    protocols = {
        name: json.loads(
            (ROOT / "configs" / "protocols" / name).read_text(encoding="utf-8")
        )
        for name in PROTOCOL_NAMES
    }
    combined_text = "\n".join(
        (ROOT / relative).read_text(encoding="utf-8") for relative in RUNTIME_FILES
    )
    unit_result = run_unit_tests()
    checks = {
        "unit_tests_pass": unit_result.wasSuccessful(),
        "unit_test_count_nonzero": unit_result.testsRun >= 8,
        "claim_states_exact": [item.value for item in ClaimState]
        == ["REFUTED", "UNRESOLVED"],
        "selective_review_flow_exact": list(REVIEW_FLOW)
        == ["AGENT_A", "AGENT_B", "AGENT_C", "AGENT_D", "AGENT_E"],
        "agent_c_not_verifier": protocols["v148w_public_protocol.json"][
            "agent_c_is_verifier"
        ]
        is False,
        "controller_only_admission": protocols["v148w_public_protocol.json"][
            "controller_is_only_evidence_admission_authority"
        ]
        is True,
        "llama_identity_exact": MODEL_ID == "Meta-Llama-3-8B-Instruct",
        "model_path_is_environment_configured": MODEL_ENV
        == "ARCHIGUARD_LLAMA_MODEL_PATH",
        "label_mapping_exact": LABEL_TO_SCORE
        == dict(zip("ABCDEFGHIJ", range(1, 11))),
        "four_dimensions_exact": TASK_DIMENSIONS
        == {
            "CODE_GENERATION": (
                "Correctness Verification",
                "Maintainability",
            ),
            "CODE_QA": ("Correctness", "Reliability"),
        },
        "protocol_json_count": len(protocols) == 4,
        "model_manifest_excludes_weights": protocols[
            "llama3_model_manifest.json"
        ]["weights_committed"]
        is False,
        "no_private_absolute_paths": not any(
            pattern.search(combined_text) for pattern in FORBIDDEN_PATH_PATTERNS
        ),
        "no_model_weights_in_public_files": not any(
            path.suffix in {".safetensors", ".bin"}
            for path in ROOT.rglob("*")
            if path.is_file() and ".git" not in path.parts
        ),
    }
    report = {
        "version": "archiguard_agent_controller_scorer_certification_v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "unit_tests": {
            "framework": "unittest",
            "tests_run": unit_result.testsRun,
            "failures": len(unit_result.failures),
            "errors": len(unit_result.errors),
        },
        "model_weights_required_for_certification": False,
        "benchmark_data_required_for_certification": False,
        "targets_read": False,
        "scores_read": False,
        "private_tests_read": False,
    }
    write_json(REPORT_PATH, report)
    if report["status"] != "PASS":
        raise RuntimeError(
            "agent/controller/scorer certification failed: "
            + ", ".join(key for key, value in checks.items() if not value)
        )

    records = []
    for relative in PUBLIC_FILES:
        path = ROOT / relative
        records.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    provenance = {
        "version": "archiguard_agent_controller_scorer_provenance_v1",
        "status": "PASS",
        "source_basis": (
            "V148W public role, evidence, local-model, and four-dimension contracts"
        ),
        "files": records,
        "report": {
            "path": REPORT_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(REPORT_PATH),
            "size": REPORT_PATH.stat().st_size,
        },
    }
    write_json(PROVENANCE_PATH, provenance)
    print("AGENT/CONTROLLER/SCORER CERTIFICATION: PASS")


if __name__ == "__main__":
    main()
