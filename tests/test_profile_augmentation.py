from __future__ import annotations

import copy
import math

import torch

from archiguard.wrsg.preprocessing import STEP5SC_PROFILE_FEATURE_NAMES
from archiguard.wrsg.profile import (
    PROFILE_FORWARD_EDGE_TYPES,
    augment_runtime_profile,
    clean_public_tests,
    normalize_anchor,
)
from archiguard.wrsg.schema import NODE_DIMS


def make_graph(*, tests: int = 2, controls: int = 2):
    counts = {
        "spec": 1,
        "candidate_code": 1,
        "reference_code": 1,
        "diff_hunk": 1,
        "semantic_delta": 1,
        "test": tests,
        "evidence": 1,
        "dimension": 2,
        "runtime_patch": 1,
        "fg_candidate_stmt": 2,
        "fg_reference_stmt": 2,
        "fg_candidate_token": 3,
        "fg_reference_token": 3,
        "fg_candidate_var": 1,
        "fg_reference_var": 1,
        "fg_diff_token": 1,
        "fg_control": controls,
    }
    return {
        "node_features": {
            node_type: torch.zeros((count, NODE_DIMS[node_type]))
            for node_type, count in counts.items()
        },
        "edge_index": {},
        "labels": {"correctness_label": 1, "failure_type": "ignored"},
        "metadata": {"candidate_role": "ignored", "dataset": "ignored"},
    }


def augment(graph=None):
    return augment_runtime_profile(
        graph or make_graph(),
        "x = int(input())\nprint(x + 1)\n",
        "x = int(input())\nprint(x + 2)\n",
        "python3",
        [
            {"input": "1\n", "output": "2\n"},
            {"stdin": "2\n", "expected_output": "3\n"},
        ],
    )


def test_profile_shape_dtype_and_feature_order():
    graph, audit = augment()
    profile = graph["node_features"]["step5s_runtime_profile"]
    index = {name: i for i, name in enumerate(STEP5SC_PROFILE_FEATURE_NAMES)}

    assert tuple(profile.shape) == (1, 48)
    assert profile.dtype == torch.float32
    assert audit["profile_present"] == 1
    assert float(profile[0, index["backend_python"]]) == 1.0
    assert float(profile[0, index["unknown_language"]]) == 0.0
    assert math.isclose(
        float(profile[0, index["num_tests_log"]]),
        math.log1p(2),
        rel_tol=1e-6,
    )
    assert float(profile[0, index["has_runtime_patch_node"]]) == 1.0
    assert float(profile[0, index["has_fg_nodes"]]) == 1.0
    assert float(profile[0, index["has_tests"]]) == 1.0
    assert float(profile[0, index["bias_one"]]) == 0.0


def test_source_and_runtime_columns_are_neutral():
    graph, _ = augment()
    profile = graph["node_features"]["step5s_runtime_profile"][0]

    assert torch.equal(profile[:9], torch.zeros(9))
    assert torch.equal(profile[13:16], torch.zeros(3))
    assert float(profile[19]) == 0.0
    assert float(profile[20]) == 0.0
    assert float(profile[21]) == 0.0


def test_all_17_historical_forward_edge_types_are_created():
    graph, audit = augment()
    profile_edges = {
        edge_type
        for edge_type in graph["edge_index"]
        if "step5s_runtime_profile" in (edge_type[0], edge_type[2])
    }

    assert profile_edges == set(PROFILE_FORWARD_EDGE_TYPES)
    assert audit["profile_edge_types"] == 17


def test_profile_edges_are_in_bounds():
    graph, _ = augment()
    for edge_type, edge_index in graph["edge_index"].items():
        source_type, _, target_type = edge_type
        assert edge_index.dtype == torch.long
        assert tuple(edge_index.shape[:1]) == (2,)
        if edge_index.numel() == 0:
            continue
        assert int(edge_index[0].max()) < graph["node_features"][source_type].shape[0]
        assert int(edge_index[1].max()) < graph["node_features"][target_type].shape[0]


def test_zero_test_and_control_nodes_do_not_get_invalid_edges():
    graph, audit = augment(make_graph(tests=0, controls=0))
    edges = graph["edge_index"]

    assert audit["profile_edge_types"] == 13
    assert ("step5s_runtime_profile", "profile_to_test", "test") not in edges
    assert ("test", "test_to_profile", "step5s_runtime_profile") not in edges
    assert ("step5s_runtime_profile", "profile_to_fg_control", "fg_control") not in edges
    assert ("fg_control", "fg_control_to_profile", "step5s_runtime_profile") not in edges


def test_public_test_cleaning_matches_historical_policy():
    raw = [
        {"stdin": str(index), "stdout": str(index + 1)}
        for index in range(20)
    ]
    raw.insert(2, "invalid")
    cleaned = clean_public_tests(raw)

    assert len(cleaned) == 15
    assert cleaned[0] == {"input": "0", "output": "1"}
    assert cleaned[-1] == {"input": "14", "output": "15"}


def test_labels_and_reporting_metadata_do_not_affect_profile():
    first = make_graph()
    second = copy.deepcopy(first)
    second["labels"] = {"correctness_label": 0, "failure_type": "changed"}
    second["metadata"] = {"candidate_role": "fixed", "dataset": "changed"}

    first_result, _ = augment(first)
    second_result, _ = augment(second)

    assert torch.equal(
        first_result["node_features"]["step5s_runtime_profile"],
        second_result["node_features"]["step5s_runtime_profile"],
    )


def test_source_graph_is_not_mutated_and_output_is_deterministic():
    source = make_graph()
    original = copy.deepcopy(source)
    first, first_audit = augment(source)
    second, second_audit = augment(source)

    assert "step5s_runtime_profile" not in source["node_features"]
    assert source["edge_index"] == original["edge_index"]
    assert torch.equal(
        first["node_features"]["step5s_runtime_profile"],
        second["node_features"]["step5s_runtime_profile"],
    )
    assert first_audit == second_audit


def test_language_detection_and_syntax_status_are_historical():
    cpp_graph, _ = augment_runtime_profile(
        make_graph(),
        "int main() { return 0;",
        "int main() { return 0; }",
        "",
        [],
    )
    java_graph, _ = augment_runtime_profile(
        make_graph(),
        "class Main {}",
        "class Main {}",
        "java",
        [],
    )
    index = {name: i for i, name in enumerate(STEP5SC_PROFILE_FEATURE_NAMES)}
    cpp = cpp_graph["node_features"]["step5s_runtime_profile"][0]
    java = java_graph["node_features"]["step5s_runtime_profile"][0]

    assert float(cpp[index["backend_cpp"]]) == 1.0
    assert float(cpp[index["syntax_error"]]) == 1.0
    assert float(java[index["unknown_language"]]) == 1.0


def test_historical_anchor_regex_is_preserved_exactly():
    unmatched = "__archiguard_clean_pair_anchor__abcdef12"
    matched = "__archiguard_clean_pair_anchorabcdef12"

    assert normalize_anchor(unmatched) == unmatched
    assert normalize_anchor(matched) == "__archiguard_clean_pair_anchor__"
