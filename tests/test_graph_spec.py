from pathlib import Path

from archiguard.hgt.inference import load_v76_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"

EXPECTED_NODE_DIMS = {
    "candidate_code": 64,
    "diff_hunk": 48,
    "dimension": 16,
    "evidence": 24,
    "fg_candidate_stmt": 48,
    "fg_candidate_token": 32,
    "fg_candidate_var": 24,
    "fg_control": 24,
    "fg_diff_token": 32,
    "fg_reference_stmt": 48,
    "fg_reference_token": 32,
    "fg_reference_var": 24,
    "reference_code": 64,
    "runtime_patch": 25,
    "semantic_delta": 48,
    "spec": 32,
    "step5s_runtime_profile": 48,
    "test": 24,
}


def test_frozen_graph_spec():
    loaded = load_v76_checkpoint(CHECKPOINT, device="cpu", strict=True)
    spec = loaded["graph_spec"]

    assert len(spec.node_types) == 18
    assert len(spec.edge_types) == 114
    assert spec.num_edge_types == 114
    assert spec.node_dims == EXPECTED_NODE_DIMS
    assert set(spec.node_types) == set(EXPECTED_NODE_DIMS)
