from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from archiguard.wrsg import profile as public
from archiguard.wrsg.preprocessing import STEP5SC_PROFILE_FEATURE_NAMES
from archiguard.wrsg.schema import FORWARD_EDGE_TYPES, NODE_DIMS, NODE_TYPES


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PATH = ROOT / (
    "historical_reference/"
    "v95i_d_clean_label_free_graph_builder_certification.py"
)
PUBLIC_PATH = ROOT / "src/archiguard/wrsg/profile.py"
INIT_PATH = ROOT / "src/archiguard/wrsg/__init__.py"
TEST_PATH = ROOT / "tests/test_profile_augmentation.py"
REPORT_PATH = ROOT / "audit/profile_equivalence_report.json"
PROVENANCE_PATH = ROOT / "audit/profile_provenance.json"
TRANSFER_PATH = ROOT / "audit/profile_transfer_manifest.json"
PROFILE_NODE = "step5s_runtime_profile"
EXPECTED_HISTORICAL_SHA256 = (
    "8afa90b3e9b068cf5916bc12d61914d8"
    "4d3b348e86b7cf4d3c331c3bb41cae80"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def import_historical():
    spec = importlib.util.spec_from_file_location(
        "archiguard_historical_v95i_profile",
        HISTORICAL_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot create historical v95i import spec")

    source = HISTORICAL_PATH.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source, filename=str(HISTORICAL_PATH))
    syntax_tree.body = [
        node
        for node in syntax_tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "main"
        )
    ]
    ast.fix_missing_locations(syntax_tree)
    module = importlib.util.module_from_spec(spec)
    exec(
        compile(syntax_tree, str(HISTORICAL_PATH), "exec"),
        module.__dict__,
    )
    return module


def parse_edge_type(value: Any) -> Tuple[str, str, str]:
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return str(value[0]), str(value[1]), str(value[2])
    parts = str(value).split("|")
    if len(parts) != 3:
        raise ValueError(f"invalid edge type: {value!r}")
    return parts[0], parts[1], parts[2]


def profile_edges(graph: Dict[str, Any]) -> Dict[Tuple[str, str, str], torch.Tensor]:
    result = {}
    for key, value in graph.get("edge_index", {}).items():
        edge_type = parse_edge_type(key)
        if PROFILE_NODE in (edge_type[0], edge_type[2]):
            result[edge_type] = value
    return result


def strip_profile(graph: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(graph)
    result["node_features"].pop(PROFILE_NODE, None)
    result["edge_index"] = {
        key: value
        for key, value in result.get("edge_index", {}).items()
        if PROFILE_NODE not in (parse_edge_type(key)[0], parse_edge_type(key)[2])
    }
    return result


def tensor_dict_equal(first: Dict[Any, torch.Tensor], second: Dict[Any, torch.Tensor]) -> bool:
    return set(first) == set(second) and all(
        torch.equal(first[key], second[key]) for key in first
    )


def compare_case(historical, case: Dict[str, Any]) -> Dict[str, Any]:
    model_input = {
        "problem_text": case["problem_text"],
        "candidate_code": case["candidate_code"],
        "reference_code": case["reference_code"],
        "language": case["language"],
        "public_tests": case["public_tests"],
        "time_limit": None,
        "memory_limit": None,
    }
    historical_graph = historical.build_graph_from_model_input(
        copy.deepcopy(model_input),
        STEP5SC_PROFILE_FEATURE_NAMES,
    )
    public_graph, audit = public.augment_runtime_profile(
        strip_profile(historical_graph),
        case["candidate_code"],
        case["reference_code"],
        case["language"],
        case["public_tests"],
    )

    historical_profile = historical_graph["node_features"][PROFILE_NODE]
    public_profile = public_graph["node_features"][PROFILE_NODE]
    historical_profile_edges = profile_edges(historical_graph)
    public_profile_edges = profile_edges(public_graph)
    nodes_equal = torch.equal(historical_profile, public_profile)
    edges_equal = tensor_dict_equal(historical_profile_edges, public_profile_edges)
    dimensions_valid = tuple(public_profile.shape) == (1, NODE_DIMS[PROFILE_NODE])
    edge_schema_valid = set(public_profile_edges).issubset(set(FORWARD_EDGE_TYPES))
    complete_schema = (
        set(public_graph["node_features"]) == set(NODE_TYPES)
        and {parse_edge_type(key) for key in public_graph["edge_index"]}
        == set(FORWARD_EDGE_TYPES)
    )
    passed = all((nodes_equal, edges_equal, dimensions_valid, edge_schema_valid))
    return {
        "name": case["name"],
        "language": case["language"],
        "profile_tensor_equal": nodes_equal,
        "profile_edges_equal": edges_equal,
        "profile_shape": list(public_profile.shape),
        "profile_edge_types": len(public_profile_edges),
        "dimensions_valid": dimensions_valid,
        "edge_schema_valid": edge_schema_valid,
        "complete_18_node_57_forward_edge_schema": complete_schema,
        "audit": audit,
        "passed": passed,
    }


def check_no_pollution() -> Dict[str, Any]:
    graph = {
        "node_features": {
            node_type: torch.zeros((1, dimension), dtype=torch.float32)
            for node_type, dimension in NODE_DIMS.items()
            if node_type != PROFILE_NODE
        },
        "edge_index": {},
    }
    first = copy.deepcopy(graph)
    second = copy.deepcopy(graph)
    first["labels"] = {"correctness_label": 0, "failure_type": "first"}
    second["labels"] = {"correctness_label": 2, "failure_type": "second"}
    first["metadata"] = {"candidate_role": "buggy", "dataset": "first"}
    second["metadata"] = {"candidate_role": "fixed", "dataset": "second"}
    arguments = {
        "candidate_code": "x = int(input())\nprint(x + 1)\n",
        "reference_code": "x = int(input())\nprint(x + 2)\n",
        "language": "python",
        "public_tests": [{"input": "1\n", "output": "2\n"}],
    }
    first_result, _ = public.augment_runtime_profile(first, **arguments)
    second_result, _ = public.augment_runtime_profile(second, **arguments)
    passed = (
        torch.equal(
            first_result["node_features"][PROFILE_NODE],
            second_result["node_features"][PROFILE_NODE],
        )
        and tensor_dict_equal(profile_edges(first_result), profile_edges(second_result))
    )
    return {
        "labels_changed": True,
        "failure_type_changed": True,
        "candidate_role_changed": True,
        "dataset_changed": True,
        "profile_output_unchanged": passed,
        "passed": passed,
    }


def check_determinism() -> Dict[str, Any]:
    graph = {
        "node_features": {
            node_type: torch.zeros((1, dimension), dtype=torch.float32)
            for node_type, dimension in NODE_DIMS.items()
            if node_type != PROFILE_NODE
        },
        "edge_index": {},
    }
    arguments = {
        "candidate_code": "x = int(input())\nprint(x + 1)\n",
        "reference_code": "x = int(input())\nprint(x + 2)\n",
        "language": "python",
        "public_tests": [{"input": "1\n", "output": "2\n"}],
    }
    first, first_audit = public.augment_runtime_profile(copy.deepcopy(graph), **arguments)
    second, second_audit = public.augment_runtime_profile(copy.deepcopy(graph), **arguments)
    nodes_equal = torch.equal(
        first["node_features"][PROFILE_NODE],
        second["node_features"][PROFILE_NODE],
    )
    edges_equal = tensor_dict_equal(profile_edges(first), profile_edges(second))
    audit_equal = first_audit == second_audit
    passed = nodes_equal and edges_equal and audit_equal
    return {
        "nodes_equal": nodes_equal,
        "edges_equal": edges_equal,
        "audit_equal": audit_equal,
        "passed": passed,
    }


def run_tests() -> Dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_profile_augmentation.py"],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
    )
    return {
        "returncode": result.returncode,
        "passed": result.returncode == 0,
        "summary": (result.stdout + result.stderr).strip().splitlines()[-1:],
    }


def file_record(path: Path) -> Dict[str, Any]:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "size": path.stat().st_size,
    }


def main() -> None:
    if not HISTORICAL_PATH.is_file():
        raise SystemExit(f"missing historical source: {HISTORICAL_PATH}")

    historical_sha256 = sha256(HISTORICAL_PATH)
    if historical_sha256 != EXPECTED_HISTORICAL_SHA256:
        raise SystemExit(
            "historical v95i source SHA256 does not match the certified source"
        )

    historical = import_historical()
    cases = [
        {
            "name": "python_public_tests",
            "problem_text": "increment a positive integer",
            "candidate_code": "n = int(input())\nif n > 0:\n    print(n + 1)\n",
            "reference_code": "n = int(input())\nif n > 0:\n    print(n + 2)\n",
            "language": "python3",
            "public_tests": [{"input": "1\n", "output": "2\n"}],
        },
        {
            "name": "cpp_alias_and_legacy_test_keys",
            "problem_text": "print a value",
            "candidate_code": "#include <iostream>\nint main(){int x; std::cin>>x; std::cout<<x+1;}",
            "reference_code": "#include <iostream>\nint main(){int x; std::cin>>x; std::cout<<x+2;}",
            "language": "gnu++17",
            "public_tests": [{"stdin": "1\n", "expected_output": "2\n"}],
        },
        {
            "name": "unknown_java_no_tests",
            "problem_text": "",
            "candidate_code": "class Main { public static void main(String[] a) {} }",
            "reference_code": "class Main { public static void main(String[] a) {} }",
            "language": "java",
            "public_tests": [],
        },
        {
            "name": "anchor_normalization_and_python_syntax_error",
            "problem_text": "",
            "candidate_code": "__archiguard_clean_pair_anchor__abcdef12\ndef broken(:\n",
            "reference_code": "__archiguard_clean_pair_anchor__12345678\npass\n",
            "language": "py",
            "public_tests": [{"input": "", "stdout": ""}],
        },
    ]
    case_results = [compare_case(historical, case) for case in cases]
    no_pollution = check_no_pollution()
    determinism = check_determinism()
    tests = run_tests()
    complete_schema_validation = any(
        result["complete_18_node_57_forward_edge_schema"]
        for result in case_results
    )
    all_passed = (
        all(result["passed"] for result in case_results)
        and no_pollution["passed"]
        and determinism["passed"]
        and tests["passed"]
        and complete_schema_validation
    )
    report = {
        "version": "archiguard_public_profile_equivalence_v1",
        "historical_source": HISTORICAL_PATH.relative_to(ROOT).as_posix(),
        "historical_source_sha256": historical_sha256,
        "public_module": PUBLIC_PATH.relative_to(ROOT).as_posix(),
        "public_module_sha256": sha256(PUBLIC_PATH),
        "profile_dimension": 48,
        "historical_profile_forward_edge_count": 17,
        "feature_name_count": len(STEP5SC_PROFILE_FEATURE_NAMES),
        "cases": case_results,
        "complete_18_node_57_forward_edge_schema": complete_schema_validation,
        "no_pollution": no_pollution,
        "determinism": determinism,
        "pytest": tests,
        "status": "PASS" if all_passed else "FAIL",
    }
    write_json(REPORT_PATH, report)

    provenance = {
        "version": "archiguard_public_profile_provenance_v1",
        "historical_source": HISTORICAL_PATH.relative_to(ROOT).as_posix(),
        "historical_source_sha256": historical_sha256,
        "public_module": PUBLIC_PATH.relative_to(ROOT).as_posix(),
        "public_module_sha256": sha256(PUBLIC_PATH),
        "test_suite": TEST_PATH.relative_to(ROOT).as_posix(),
        "test_suite_sha256": sha256(TEST_PATH),
        "certifier": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "certifier_sha256": sha256(Path(__file__).resolve()),
        "equivalence_report": REPORT_PATH.relative_to(ROOT).as_posix(),
        "equivalence_report_sha256": sha256(REPORT_PATH),
        "profile_dimension": 48,
        "historical_profile_forward_edge_count": 17,
        "generation_policy": "sha256_certified_historical_core_extraction",
        "newline": "LF",
        "status": "PASS" if all_passed else "FAIL",
    }
    write_json(PROVENANCE_PATH, provenance)

    transfer_files = [
        PUBLIC_PATH,
        INIT_PATH,
        TEST_PATH,
        Path(__file__).resolve(),
        REPORT_PATH,
        PROVENANCE_PATH,
    ]
    transfer = {
        "version": "archiguard_public_profile_transfer_v1",
        "files": [file_record(path) for path in transfer_files],
        "status": "PASS" if all_passed else "FAIL",
    }
    write_json(TRANSFER_PATH, transfer)

    for result in case_results:
        print(
            result["name"],
            "node:", result["profile_tensor_equal"],
            "edges:", result["profile_edges_equal"],
            "schema:", result["complete_18_node_57_forward_edge_schema"],
            "PASS:", result["passed"],
        )
    print("no pollution:", no_pollution["passed"])
    print("determinism:", determinism["passed"])
    print("18 node / 57 forward edge schema:", complete_schema_validation)
    print("pytest:", tests["passed"])
    print("STATUS:", report["status"])
    print("REPORT:", REPORT_PATH)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
