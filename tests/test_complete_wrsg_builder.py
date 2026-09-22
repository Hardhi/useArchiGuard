import copy

import pytest
import torch

from archiguard.wrsg.builder import (
    build_complete_wrsg,
    build_frozen_graph_spec,
    prepare_complete_wrsg,
)
from archiguard.wrsg.schema import EDGE_TYPES, FORWARD_EDGE_TYPES, NODE_DIMS, NODE_TYPES


def rich_pair():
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


def deterministic_patch():
    return {
        "present": 1,
        "source": "complete_builder_test",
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
        "case_result_hash": "complete-builder-test",
    }


def assert_tensor_mappings_equal(left, right):
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(left[key], right[key])


def recursive_keys(value):
    keys = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key))
            keys.update(recursive_keys(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            keys.update(recursive_keys(item))
    return keys


def test_complete_builder_emits_full_forward_schema():
    graph = build_complete_wrsg(rich_pair(), runtime_patch=deterministic_patch())

    assert set(graph["node_features"]) == set(NODE_TYPES)
    assert set(graph["edge_index"]) == set(FORWARD_EDGE_TYPES)
    assert len(graph["node_features"]) == 18
    assert len(graph["edge_index"]) == 57
    for node_type, dimension in NODE_DIMS.items():
        assert graph["node_features"][node_type].shape[-1] in {
            dimension,
            20 if node_type == "runtime_patch" else dimension,
        }


def test_frozen_spec_has_v76_contract():
    spec = build_frozen_graph_spec()

    assert spec.node_dims == NODE_DIMS
    assert set(spec.node_types) == set(NODE_TYPES)
    assert set(spec.edge_types) == set(EDGE_TYPES)
    assert len(spec.edge_types) == 114


@pytest.mark.parametrize("runtime_mode", ["full", "strong_only", "none"])
@pytest.mark.parametrize("profile_mode", ["profile", "no_profile"])
def test_all_preprocessing_modes(runtime_mode, profile_mode):
    prepared = prepare_complete_wrsg(
        rich_pair(),
        runtime_mode=runtime_mode,
        profile_mode=profile_mode,
        runtime_patch=deterministic_patch(),
    )

    assert set(prepared["node_features"]) == set(NODE_TYPES)
    assert prepared["node_features"]["runtime_patch"].shape[-1] == 25
    assert tuple(prepared["numeric_features"].shape) == (7,)
    if runtime_mode == "none":
        assert prepared["node_features"]["runtime_patch"].shape[0] == 0
        assert torch.count_nonzero(prepared["numeric_features"][3:]) == 0
    if profile_mode == "no_profile":
        assert torch.count_nonzero(
            prepared["node_features"]["step5s_runtime_profile"]
        ) == 0
        assert all(
            "step5s_runtime_profile" not in (edge[0], edge[2])
            for edge in prepared["edge_index"]
        )
    else:
        assert len(prepared["edge_index"]) == 114


def test_injected_patch_makes_complete_output_deterministic():
    first = build_complete_wrsg(rich_pair(), runtime_patch=deterministic_patch())
    second = build_complete_wrsg(rich_pair(), runtime_patch=deterministic_patch())

    assert_tensor_mappings_equal(first["node_features"], second["node_features"])
    assert_tensor_mappings_equal(first["edge_index"], second["edge_index"])
    assert first["metadata"] == second["metadata"]


def test_labels_and_reporting_fields_do_not_enter_output():
    pair = rich_pair()
    polluted = copy.deepcopy(pair)
    polluted["candidate_row"].update(
        {
            "label": 1,
            "correctness": "high",
            "failure_type": "wrong_answer",
            "candidate_role": "incorrect",
            "dataset": "private_dataset_name",
            "sample_id": "secret-sample",
        }
    )

    clean_graph = build_complete_wrsg(pair, runtime_patch=deterministic_patch())
    polluted_graph = build_complete_wrsg(
        polluted,
        runtime_patch=deterministic_patch(),
    )

    assert_tensor_mappings_equal(
        clean_graph["node_features"], polluted_graph["node_features"]
    )
    assert_tensor_mappings_equal(clean_graph["edge_index"], polluted_graph["edge_index"])
    assert not (
        recursive_keys(polluted_graph)
        & {"label", "correctness", "failure_type", "candidate_role", "dataset", "sample_id"}
    )


def test_default_runtime_execution_uses_expected_output_tests():
    graph = build_complete_wrsg(rich_pair())
    patch = graph["metadata"]["step5d_runtime_patch"]

    assert patch["present"] == 1
    assert patch["num_tests_available"] == 2
    assert patch["num_tests_run"] == 2
    assert patch["candidate_pass_rate"] == 1.0


def test_invalid_injected_patch_fails_closed():
    with pytest.raises(ValueError, match="missing required fields"):
        build_complete_wrsg(rich_pair(), runtime_patch={"present": 1})
