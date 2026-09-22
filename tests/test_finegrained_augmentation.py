
from __future__ import annotations

import torch

from archiguard.wrsg.finegrained import (
    augment_finegrained_graph,
)


FG_NODE_DIMS = {
    "fg_candidate_stmt": 48,
    "fg_reference_stmt": 48,
    "fg_candidate_token": 32,
    "fg_reference_token": 32,
    "fg_candidate_var": 24,
    "fg_reference_var": 24,
    "fg_diff_token": 32,
    "fg_control": 24,
}


EXPECTED_EDGE_TYPES = {
    (
        "candidate_code",
        "fg_has_stmt",
        "fg_candidate_stmt",
    ),
    (
        "reference_code",
        "fg_has_stmt",
        "fg_reference_stmt",
    ),
    (
        "candidate_code",
        "fg_has_control",
        "fg_control",
    ),
    (
        "reference_code",
        "fg_has_control",
        "fg_control",
    ),
    (
        "fg_candidate_stmt",
        "fg_next_stmt",
        "fg_candidate_stmt",
    ),
    (
        "fg_reference_stmt",
        "fg_next_stmt",
        "fg_reference_stmt",
    ),
    (
        "fg_candidate_stmt",
        "fg_uses_token",
        "fg_candidate_token",
    ),
    (
        "fg_reference_stmt",
        "fg_uses_token",
        "fg_reference_token",
    ),
    (
        "fg_candidate_stmt",
        "fg_uses_var",
        "fg_candidate_var",
    ),
    (
        "fg_reference_stmt",
        "fg_uses_var",
        "fg_reference_var",
    ),
    (
        "fg_candidate_token",
        "fg_matches_diff",
        "fg_diff_token",
    ),
    (
        "fg_reference_token",
        "fg_matches_diff",
        "fg_diff_token",
    ),
    (
        "fg_diff_token",
        "fg_refines_delta",
        "semantic_delta",
    ),
    (
        "fg_control",
        "fg_controls_candidate_stmt",
        "fg_candidate_stmt",
    ),
    (
        "fg_control",
        "fg_controls_reference_stmt",
        "fg_reference_stmt",
    ),
    (
        "runtime_patch",
        "fg_contextualizes_stmt",
        "fg_candidate_stmt",
    ),
}


CANDIDATE = """
n = int(input())
if n > 0:
    print(n + 1)
"""


REFERENCE = """
n = int(input())
if n > 0:
    print(n + 2)
"""


def make_graph(
    runtime_present: int = 1,
):
    return {
        "sample_id": "public::finegrained-test",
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
        "edge_index": {},
        "metadata": {
            "sample_id":
                "public::finegrained-test",
            "step5d_runtime_patch": {
                "present": runtime_present,
            },
        },
    }


def augment(
    runtime_present: int = 1,
):
    return augment_finegrained_graph(
        make_graph(runtime_present),
        CANDIDATE,
        REFERENCE,
        "python",
    )


def test_node_dimensions_and_edge_schema():
    graph, audit = augment()

    assert audit["fg_present"] == 1

    for node_type, expected_dim in (
        FG_NODE_DIMS.items()
    ):
        tensor = graph[
            "node_features"
        ][node_type]

        assert tensor.dim() == 2
        assert tensor.shape[1] == expected_dim
        assert tensor.dtype == torch.float32

    assert set(graph["edge_index"]) == (
        EXPECTED_EDGE_TYPES
    )


def test_runtime_edge_requires_present_patch():
    graph, _ = augment(runtime_present=0)

    runtime_edge = (
        "runtime_patch",
        "fg_contextualizes_stmt",
        "fg_candidate_stmt",
    )

    assert runtime_edge not in graph["edge_index"]

    expected = EXPECTED_EDGE_TYPES - {
        runtime_edge,
    }

    assert set(graph["edge_index"]) == expected


def test_empty_code_is_well_formed():
    graph, audit = augment_finegrained_graph(
        make_graph(),
        "",
        "",
        "python",
    )

    assert audit["fg_present"] == 1

    for node_type, expected_dim in (
        FG_NODE_DIMS.items()
    ):
        tensor = graph[
            "node_features"
        ][node_type]

        assert tuple(tensor.shape) == (
            0,
            expected_dim,
        )

    assert graph["edge_index"] == {}


def test_profile_edges_are_not_created():
    graph, _ = augment()

    profile_edges = [
        edge
        for edge in graph["edge_index"]
        if (
            edge[0] == "step5s_runtime_profile"
            or edge[2] == "step5s_runtime_profile"
        )
    ]

    assert profile_edges == []


def test_repeated_output_is_deterministic():
    first_graph, first_audit = augment()
    second_graph, second_audit = augment()

    assert first_audit == second_audit

    first_nodes = first_graph["node_features"]
    second_nodes = second_graph["node_features"]

    assert set(first_nodes) == set(second_nodes)

    for node_type in first_nodes:
        assert torch.equal(
            first_nodes[node_type],
            second_nodes[node_type],
        )

    first_edges = first_graph["edge_index"]
    second_edges = second_graph["edge_index"]

    assert set(first_edges) == set(second_edges)

    for edge_type in first_edges:
        assert torch.equal(
            first_edges[edge_type],
            second_edges[edge_type],
        )

    assert (
        first_graph["metadata"]
        == second_graph["metadata"]
    )


def test_source_graph_is_not_mutated():
    source = make_graph()

    result, _ = augment_finegrained_graph(
        source,
        CANDIDATE,
        REFERENCE,
        "python",
    )

    assert result is not source

    assert not any(
        key.startswith("fg_")
        for key in source["node_features"]
    )

    assert source["edge_index"] == {}

    assert (
        "step5h_finegrained"
        not in source["metadata"]
    )


def test_edge_indices_are_in_bounds():
    graph, _ = augment()

    node_counts = {
        node_type: int(tensor.shape[0])
        for node_type, tensor
        in graph["node_features"].items()
    }

    for edge_type, edge_index in (
        graph["edge_index"].items()
    ):
        source_type, _, target_type = edge_type

        assert edge_index.dtype == torch.long
        assert edge_index.dim() == 2
        assert edge_index.shape[0] == 2

        if edge_index.numel() == 0:
            continue

        assert int(edge_index.min()) >= 0

        assert (
            int(edge_index[0].max())
            < node_counts[source_type]
        )

        assert (
            int(edge_index[1].max())
            < node_counts[target_type]
        )


def test_historical_limits_are_enforced():
    code = "\n".join(
        f"value_{index} = {index}"
        for index in range(120)
    )

    graph, audit = augment_finegrained_graph(
        make_graph(),
        code,
        code,
        "python",
    )

    assert audit["candidate_stmts"] <= 48
    assert audit["reference_stmts"] <= 48
    assert audit["candidate_tokens"] <= 96
    assert audit["reference_tokens"] <= 96
    assert audit["candidate_vars"] <= 48
    assert audit["reference_vars"] <= 48

    for node_type, expected_dim in (
        FG_NODE_DIMS.items()
    ):
        assert (
            graph["node_features"][
                node_type
            ].shape[1]
            == expected_dim
        )
