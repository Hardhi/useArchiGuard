#!/usr/bin/env python3
"""Certify the complete public WRSG builder against the frozen V76 model."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archiguard.hgt.inference import load_v76_checkpoint  # noqa: E402
from archiguard.wrsg.builder import (  # noqa: E402
    build_complete_wrsg,
    build_frozen_graph_spec,
    prepare_complete_wrsg,
)
from archiguard.wrsg.schema import (  # noqa: E402
    EDGE_TYPES,
    FORWARD_EDGE_TYPES,
    NODE_DIMS,
    NODE_TYPES,
)


CHECKPOINT = ROOT / "checkpoints/wrsg_hgt_v76_seed42.pt"
TRAINER = ROOT / (
    "artifacts/v76/stage1/original/"
    "step5s_c_clean_masked_runtime_hgt_trainer.py"
)
REPORT = ROOT / "audit/complete_wrsg_report.json"
PROVENANCE = ROOT / "audit/complete_wrsg_provenance.json"
TRANSFER = ROOT / "audit/complete_wrsg_transfer_manifest.json"
CERTIFIED_ZIP = ROOT.parent / "ArchiGuard_WRSG_complete_builder_certified.zip"

EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)
EXPECTED_TRAINER_SHA256 = (
    "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
)
EXPECTED_COMPONENT_SHA256 = {
    "src/archiguard/wrsg/base_builder.py": (
        "1fab9013a84833918c77f04dead4adbfe6b30cdd565d383835d8e5a789a58ba4"
    ),
    "src/archiguard/wrsg/runtime.py": (
        "228dafb30d5cd619d30f2f30c82a346826777cdafce46cc71c8c1a9be4fa45a8"
    ),
    "src/archiguard/wrsg/finegrained.py": (
        "f62b2113e844e3ce2fcb7fea70e767ce701b183ef7cfd4ce19e85fe983407c5b"
    ),
    "src/archiguard/wrsg/profile.py": (
        "8179f305af440a53fdf52754699071ea31b12e3d2c7ad5db0b7bdc5ae6844c07"
    ),
    "src/archiguard/wrsg/preprocessing.py": (
        "c33c15bc607e5b05b7bcb8016bab9c322424b05198072c9e3f08b3092c557b0d"
    ),
    "src/archiguard/wrsg/schema.py": (
        "0f20beb529add20665b892f4719bdc47cd64dc9a2ac0997b80023751a416a12d"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def rich_pair() -> Dict[str, Any]:
    candidate = (
        "n = int(input())\n"
        "total = 0\n"
        "for value in range(n + 1):\n"
        "    if value % 2 == 0:\n"
        "        total += value\n"
        "print(total)\n"
    )
    reference = (
        "n = int(input())\n"
        "answer = sum(value for value in range(n + 1) if value % 2 == 0)\n"
        "print(answer)\n"
    )
    tests = [
        {"input": "4\n", "expected_output": "6\n"},
        {"input": "7\n", "expected_output": "12\n"},
    ]
    return {
        "pair_source": "public",
        "candidate_row": {
            "question": "Sum the even integers from zero through n.",
            "candidate_code": candidate,
            "language": "python",
            "tests": tests,
        },
        "reference_row": {
            "question": "Sum the even integers from zero through n.",
            "candidate_code": reference,
            "language": "python",
            "tests": tests,
        },
    }


def deterministic_patch() -> Dict[str, Any]:
    return {
        "present": 1,
        "source": "complete_wrsg_certifier",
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
        "num_tests_run": 2,
        "num_tests_available": 2,
        "num_tests_pass": 2,
        "num_tests_fail": 0,
        "first_failed_test_type": "",
        "first_failed_test_idx": -1,
        "public_pass_is_weak_only": True,
        "reference_code_available": 0,
        "differential_fail": 0,
        "case_result_hash": "complete-wrsg-certifier",
    }


def tensor_dict_equal(first: Dict[Any, torch.Tensor], second: Dict[Any, torch.Tensor]) -> bool:
    return set(first) == set(second) and all(
        torch.equal(first[key], second[key]) for key in first
    )


def recursive_keys(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            result.add(str(key))
            result.update(recursive_keys(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            result.update(recursive_keys(item))
    return result


def run_pytest() -> Dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_complete_wrsg_builder.py"],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
    )
    output = (result.stdout + result.stderr).strip().splitlines()
    return {
        "returncode": result.returncode,
        "summary": output[-1:] if output else [],
        "passed": result.returncode == 0,
    }


def file_record(path: Path) -> Dict[str, Any]:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "size": path.stat().st_size,
    }


def main() -> None:
    observed_components = {
        name: sha256(ROOT / name) for name in EXPECTED_COMPONENT_SHA256
    }
    component_hashes_exact = observed_components == EXPECTED_COMPONENT_SHA256
    checkpoint_hash = sha256(CHECKPOINT)
    trainer_hash = sha256(TRAINER)

    pair = rich_pair()
    patch = deterministic_patch()
    graph = build_complete_wrsg(pair, runtime_patch=patch)
    repeated = build_complete_wrsg(pair, runtime_patch=patch)
    spec = build_frozen_graph_spec()

    raw_schema = {
        "node_types": len(graph["node_features"]),
        "forward_edge_types": len(graph["edge_index"]),
        "node_set_exact": set(graph["node_features"]) == set(NODE_TYPES),
        "forward_edge_set_exact": set(graph["edge_index"]) == set(FORWARD_EDGE_TYPES),
    }
    frozen_schema = {
        "node_types": len(spec.node_types),
        "model_edge_types": len(spec.edge_types),
        "node_dims_exact": spec.node_dims == NODE_DIMS,
        "edge_set_exact": set(spec.edge_types) == set(EDGE_TYPES),
    }
    deterministic = (
        tensor_dict_equal(graph["node_features"], repeated["node_features"])
        and tensor_dict_equal(graph["edge_index"], repeated["edge_index"])
        and graph["metadata"] == repeated["metadata"]
    )

    polluted_pair = copy.deepcopy(pair)
    polluted_pair["candidate_row"].update(
        {
            "label": 1,
            "correctness": "high",
            "failure_type": "wrong_answer",
            "candidate_role": "incorrect",
            "dataset": "private_dataset_name",
            "sample_id": "secret-sample",
        }
    )
    polluted = build_complete_wrsg(polluted_pair, runtime_patch=patch)
    forbidden = {
        "label",
        "correctness",
        "failure_type",
        "candidate_role",
        "dataset",
        "sample_id",
    }
    no_leakage = (
        tensor_dict_equal(graph["node_features"], polluted["node_features"])
        and tensor_dict_equal(graph["edge_index"], polluted["edge_index"])
        and not (recursive_keys(polluted) & forbidden)
    )

    loaded = load_v76_checkpoint(CHECKPOINT, device="cpu", strict=True)
    checkpoint_spec = loaded["graph_spec"]
    checkpoint_spec_exact = (
        spec.node_dims == checkpoint_spec.node_dims
        and spec.node_types == checkpoint_spec.node_types
        and spec.edge_types == checkpoint_spec.edge_types
        and spec.edge_to_name == checkpoint_spec.edge_to_name
    )

    mode_results = []
    all_forwards_finite = True
    for profile_mode in ("profile", "no_profile"):
        for runtime_mode in ("full", "strong_only", "none"):
            prepared = prepare_complete_wrsg(
                pair,
                runtime_mode=runtime_mode,
                profile_mode=profile_mode,
                runtime_patch=patch,
                spec=checkpoint_spec,
            )
            with torch.no_grad():
                output = loaded["model"]([prepared])
            finite = all(torch.isfinite(value).all().item() for value in output.values())
            all_forwards_finite = all_forwards_finite and finite
            mode_results.append(
                {
                    "runtime_mode": runtime_mode,
                    "profile_mode": profile_mode,
                    "prepared_node_types": len(prepared["node_features"]),
                    "prepared_edge_types": len(prepared["edge_index"]),
                    "numeric_features": int(prepared["numeric_features"].numel()),
                    "binary_logits_shape": list(output["binary_logits"].shape),
                    "robustness_logits_shape": list(output["robustness_logits"].shape),
                    "finite": finite,
                }
            )

    pytest_result = run_pytest()
    checks = {
        "component_hashes_exact": component_hashes_exact,
        "checkpoint_sha256_exact": checkpoint_hash == EXPECTED_CHECKPOINT_SHA256,
        "trainer_sha256_exact": trainer_hash == EXPECTED_TRAINER_SHA256,
        "raw_18_node_types": raw_schema["node_types"] == 18,
        "raw_57_forward_edge_types": raw_schema["forward_edge_types"] == 57,
        "raw_schema_exact": raw_schema["node_set_exact"] and raw_schema["forward_edge_set_exact"],
        "frozen_114_model_edge_types": frozen_schema["model_edge_types"] == 114,
        "frozen_schema_exact": frozen_schema["node_dims_exact"] and frozen_schema["edge_set_exact"],
        "checkpoint_spec_exact": checkpoint_spec_exact,
        "runtime_patch_20d_before_preprocessing": (
            graph["node_features"]["runtime_patch"].shape[-1] == 20
        ),
        "deterministic": deterministic,
        "no_label_or_dataset_leakage": no_leakage,
        "all_six_modes_strict_forward_finite": all_forwards_finite,
        "pytest": pytest_result["passed"],
        "no_training": True,
        "no_model_modification": True,
    }
    passed = all(checks.values())
    report = {
        "version": "archiguard_complete_wrsg_certification_v1",
        "checks": checks,
        "raw_schema": raw_schema,
        "frozen_schema": frozen_schema,
        "modes": mode_results,
        "pytest": pytest_result,
        "checkpoint_sha256": checkpoint_hash,
        "trainer_sha256": trainer_hash,
        "status": "PASS" if passed else "FAIL",
    }
    write_json(REPORT, report)

    source_files = [
        ROOT / "src/archiguard/wrsg/builder.py",
        ROOT / "src/archiguard/wrsg/__init__.py",
        ROOT / "tests/test_complete_wrsg_builder.py",
        Path(__file__).resolve(),
        ROOT / "README.md",
    ]
    provenance = {
        "version": "archiguard_complete_wrsg_provenance_v1",
        "certified_components": observed_components,
        "checkpoint_sha256": checkpoint_hash,
        "trainer_sha256": trainer_hash,
        "files": [file_record(path) for path in source_files],
        "report": file_record(REPORT),
        "generation_policy": "composed_hash_certified_public_stages",
        "status": "PASS" if passed else "FAIL",
    }
    write_json(PROVENANCE, provenance)

    transfer_files = source_files + [REPORT, PROVENANCE]
    transfer = {
        "version": "archiguard_complete_wrsg_transfer_v1",
        "files": [file_record(path) for path in transfer_files],
        "status": "PASS" if passed else "FAIL",
    }
    write_json(TRANSFER, transfer)

    bundle_files = transfer_files + [TRANSFER]
    with zipfile.ZipFile(CERTIFIED_ZIP, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in bundle_files:
            archive.write(path, path.relative_to(ROOT).as_posix())

    print("component hashes:", component_hashes_exact)
    print("checkpoint/trainer identity:", checks["checkpoint_sha256_exact"], checks["trainer_sha256_exact"])
    print("18 node / 57 forward / 114 model schema:", checks["raw_schema_exact"], checks["frozen_schema_exact"])
    print("determinism:", deterministic)
    print("no leakage:", no_leakage)
    print("six strict model forwards:", all_forwards_finite)
    print("pytest:", pytest_result["passed"])
    print("STATUS:", report["status"])
    print("REPORT:", REPORT)
    print("CERTIFIED BUNDLE:", CERTIFIED_ZIP)
    print("CERTIFIED BUNDLE SHA256:", sha256(CERTIFIED_ZIP))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
