
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import torch

from archiguard.wrsg import finegrained as public
from archiguard.wrsg.schema import (
    FINEGRAINED_NODE_TYPES,
    FORWARD_EDGE_TYPES,
    NODE_DIMS,
)


ROOT = Path(__file__).resolve().parents[1]

HISTORICAL_PATH = ROOT / (
    "historical_reference/"
    "step5h_finegrained_full_optimization.py"
)

PUBLIC_PATH = ROOT / (
    "src/archiguard/wrsg/finegrained.py"
)

REPORT_PATH = ROOT / (
    "audit/finegrained_equivalence_report.json"
)

EXPECTED_HISTORICAL_SHA256 = (
    "89ea2b0f1e981ab89359c1c5cef9d0a2"
    "dfa4b13c37b46d9da3bc4552a413fd05"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def import_historical():
    spec = importlib.util.spec_from_file_location(
        "archiguard_historical_step5h",
        HISTORICAL_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "无法创建历史 Step5H import spec"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.TARGET_MODE = "manifest_all"
    module.PRESERVE_ORIGINAL_GRAPH = True

    return module


def make_graph(
    sample_id: str,
    runtime_present: int,
) -> Dict[str, Any]:
    return {
        "sample_id": sample_id,
        "node_features": {
            "candidate_code":
                torch.zeros((1, 64)),
            "reference_code":
                torch.zeros((1, 64)),
            "semantic_delta":
                torch.zeros((1, 48)),
            "runtime_patch":
                torch.zeros((1, 25)),
        },
        "edge_index": {
            (
                "candidate_code",
                "contrasts_with",
                "reference_code",
            ): torch.tensor(
                [[0], [0]],
                dtype=torch.long,
            ),
        },
        "labels": {
            "correctness_label":
                torch.tensor(1),
            "failure_type":
                "must_not_affect_features",
        },
        "metadata": {
            "sample_id": sample_id,
            "candidate_role":
                "must_not_affect_features",
            "candidate_dataset":
                "must_not_affect_features",
            "step5d_runtime_patch": {
                "present": runtime_present,
            },
        },
    }


def finegrained_edges(
    graph: Dict[str, Any],
) -> Dict[Any, torch.Tensor]:
    return {
        edge_type: edge_index
        for edge_type, edge_index
        in graph["edge_index"].items()
        if any(
            "fg_" in str(part)
            for part in edge_type
        )
    }


def tensors_equal(
    first: Dict[Any, torch.Tensor],
    second: Dict[Any, torch.Tensor],
) -> bool:
    if set(first) != set(second):
        return False

    return all(
        torch.equal(
            first[key],
            second[key],
        )
        for key in first
    )


def compare_case(
    historical,
    case: Dict[str, Any],
) -> Dict[str, Any]:
    graph = make_graph(
        case["sample_id"],
        case["runtime_present"],
    )

    record = {
        "candidate_code":
            case["candidate_code"],
        "reference_code":
            case["reference_code"],
        "language":
            case["language"],
    }

    historical_graph, historical_audit = (
        historical.augment_one_graph(
            copy.deepcopy(graph),
            copy.deepcopy(record),
            case["split"],
            case["index"],
        )
    )

    public_graph, public_audit = (
        public.augment_finegrained_graph(
            copy.deepcopy(graph),
            case["candidate_code"],
            case["reference_code"],
            case["language"],
            split=case["split"],
            index=case["index"],
        )
    )

    historical_nodes = {
        node_type:
            historical_graph[
                "node_features"
            ][node_type]
        for node_type in FINEGRAINED_NODE_TYPES
    }

    public_nodes = {
        node_type:
            public_graph[
                "node_features"
            ][node_type]
        for node_type in FINEGRAINED_NODE_TYPES
    }

    historical_edges = finegrained_edges(
        historical_graph
    )

    public_edges = finegrained_edges(
        public_graph
    )

    node_equal = tensors_equal(
        historical_nodes,
        public_nodes,
    )

    edge_equal = tensors_equal(
        historical_edges,
        public_edges,
    )

    audit_equal = (
        historical_audit
        == public_audit
    )

    metadata_equal = (
        historical_graph["metadata"].get(
            "step5h_finegrained"
        )
        == public_graph["metadata"].get(
            "step5h_finegrained"
        )
    )

    dimensions_valid = all(
        public_nodes[node_type].dim() == 2
        and public_nodes[node_type].shape[1]
            == NODE_DIMS[node_type]
        for node_type in FINEGRAINED_NODE_TYPES
    )

    schema_edges = set(FORWARD_EDGE_TYPES)

    edge_schema_valid = all(
        edge_type in schema_edges
        for edge_type in public_edges
    )

    passed = all([
        node_equal,
        edge_equal,
        audit_equal,
        metadata_equal,
        dimensions_valid,
        edge_schema_valid,
    ])

    return {
        "name": case["name"],
        "language": case["language"],
        "runtime_present":
            case["runtime_present"],
        "node_types":
            len(public_nodes),
        "edge_types":
            len(public_edges),
        "node_tensors_equal":
            node_equal,
        "edge_tensors_equal":
            edge_equal,
        "audit_equal":
            audit_equal,
        "metadata_equal":
            metadata_equal,
        "dimensions_valid":
            dimensions_valid,
        "edge_schema_valid":
            edge_schema_valid,
        "passed":
            passed,
    }


def check_no_pollution() -> Dict[str, Any]:
    first = make_graph(
        "public::pollution-check",
        1,
    )

    second = copy.deepcopy(first)

    first["labels"] = {
        "correctness_label": torch.tensor(0),
        "failure_type": "first",
    }

    second["labels"] = {
        "correctness_label": torch.tensor(2),
        "failure_type": "second",
    }

    first["metadata"]["candidate_role"] = "buggy"
    second["metadata"]["candidate_role"] = "fixed"

    first["metadata"]["candidate_dataset"] = "first"
    second["metadata"]["candidate_dataset"] = "second"

    arguments = {
        "candidate_code":
            "x = int(input())\nprint(x + 1)\n",
        "reference_code":
            "x = int(input())\nprint(x + 2)\n",
        "language":
            "python",
    }

    first_result, _ = (
        public.augment_finegrained_graph(
            first,
            **arguments,
        )
    )

    second_result, _ = (
        public.augment_finegrained_graph(
            second,
            **arguments,
        )
    )

    first_nodes = {
        node_type:
            first_result["node_features"][node_type]
        for node_type in FINEGRAINED_NODE_TYPES
    }

    second_nodes = {
        node_type:
            second_result["node_features"][node_type]
        for node_type in FINEGRAINED_NODE_TYPES
    }

    first_edges = finegrained_edges(first_result)
    second_edges = finegrained_edges(second_result)

    passed = (
        tensors_equal(
            first_nodes,
            second_nodes,
        )
        and tensors_equal(
            first_edges,
            second_edges,
        )
    )

    return {
        "labels_changed": True,
        "failure_type_changed": True,
        "candidate_role_changed": True,
        "dataset_changed": True,
        "finegrained_output_unchanged":
            passed,
        "passed":
            passed,
    }


def check_determinism() -> Dict[str, Any]:
    graph = make_graph(
        "public::determinism-check",
        1,
    )

    arguments = {
        "candidate_code":
            "x = int(input())\nprint(x + 1)\n",
        "reference_code":
            "x = int(input())\nprint(x + 2)\n",
        "language":
            "python",
    }

    first, first_audit = (
        public.augment_finegrained_graph(
            copy.deepcopy(graph),
            **arguments,
        )
    )

    second, second_audit = (
        public.augment_finegrained_graph(
            copy.deepcopy(graph),
            **arguments,
        )
    )

    nodes_equal = tensors_equal(
        {
            node_type:
                first["node_features"][node_type]
            for node_type
            in FINEGRAINED_NODE_TYPES
        },
        {
            node_type:
                second["node_features"][node_type]
            for node_type
            in FINEGRAINED_NODE_TYPES
        },
    )

    edges_equal = tensors_equal(
        finegrained_edges(first),
        finegrained_edges(second),
    )

    passed = (
        nodes_equal
        and edges_equal
        and first_audit == second_audit
    )

    return {
        "nodes_equal": nodes_equal,
        "edges_equal": edges_equal,
        "audit_equal":
            first_audit == second_audit,
        "passed": passed,
    }


def run_tests() -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_finegrained_augmentation.py",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )

    return {
        "returncode": result.returncode,
        "passed": result.returncode == 0,
    }


def main() -> None:
    historical_sha256 = sha256(
        HISTORICAL_PATH
    )

    if (
        historical_sha256
        != EXPECTED_HISTORICAL_SHA256
    ):
        raise SystemExit(
            "历史 Step5H SHA256 不匹配"
        )

    historical = import_historical()

    cases = [
        {
            "name": "python_runtime_present",
            "sample_id": "public::python",
            "split": "train",
            "index": 0,
            "runtime_present": 1,
            "language": "python",
            "candidate_code": (
                "n = int(input())\n"
                "if n > 0:\n"
                "    print(n + 1)\n"
            ),
            "reference_code": (
                "n = int(input())\n"
                "if n > 0:\n"
                "    print(n + 2)\n"
            ),
        },
        {
            "name": "cpp_no_runtime",
            "sample_id": "public::cpp",
            "split": "val",
            "index": 1,
            "runtime_present": 0,
            "language": "cpp",
            "candidate_code": (
                "int main(){ int x; "
                "cin >> x; "
                "if (x > 0) cout << x + 1; }"
            ),
            "reference_code": (
                "int main(){ int x; "
                "cin >> x; "
                "if (x > 0) cout << x + 2; }"
            ),
        },
        {
            "name": "java_runtime_present",
            "sample_id": "public::java",
            "split": "test",
            "index": 2,
            "runtime_present": 1,
            "language": "java",
            "candidate_code": (
                "class Main { "
                "public static void main(String[] a) { "
                "int x = 1; System.out.println(x + 1); "
                "} }"
            ),
            "reference_code": (
                "class Main { "
                "public static void main(String[] a) { "
                "int x = 1; System.out.println(x + 2); "
                "} }"
            ),
        },
        {
            "name": "empty_code",
            "sample_id": "public::empty",
            "split": "test",
            "index": 3,
            "runtime_present": 0,
            "language": "python",
            "candidate_code": "",
            "reference_code": "",
        },
    ]

    case_results = [
        compare_case(
            historical,
            case,
        )
        for case in cases
    ]

    no_pollution = check_no_pollution()
    determinism = check_determinism()
    tests = run_tests()

    rich_case_edge_count = (
        case_results[0]["edge_types"]
    )

    profile_edges_deferred = (
        rich_case_edge_count == 16
    )

    all_passed = (
        all(
            result["passed"]
            for result in case_results
        )
        and no_pollution["passed"]
        and determinism["passed"]
        and tests["passed"]
        and profile_edges_deferred
    )

    report = {
        "version":
            "archiguard_public_finegrained_equivalence_v1",
        "historical_source":
            HISTORICAL_PATH.relative_to(
                ROOT
            ).as_posix(),
        "historical_source_sha256":
            historical_sha256,
        "public_module":
            PUBLIC_PATH.relative_to(
                ROOT
            ).as_posix(),
        "public_module_sha256":
            sha256(PUBLIC_PATH),
        "finegrained_node_type_count":
            len(FINEGRAINED_NODE_TYPES),
        "historical_finegrained_edge_count":
            16,
        "profile_edges_deferred":
            profile_edges_deferred,
        "cases":
            case_results,
        "no_pollution":
            no_pollution,
        "determinism":
            determinism,
        "pytest":
            tests,
        "status":
            "PASS"
            if all_passed
            else "FAIL",
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    for result in case_results:
        print(
            result["name"],
            "nodes:",
            result["node_tensors_equal"],
            "edges:",
            result["edge_tensors_equal"],
            "PASS:",
            result["passed"],
        )

    print("no pollution:", no_pollution["passed"])
    print("determinism:", determinism["passed"])
    print("pytest:", tests["passed"])
    print("STATUS:", report["status"])
    print("REPORT:", REPORT_PATH)

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
