from __future__ import annotations

"""
Frozen WRSG schema used by the public ArchiGuard V76-compatible pipeline.

This module contains only model-bearing schema information. It does not
contain training labels, dataset identities, failure annotations, or
evaluation targets.

The constants were generated from the hash-certified historical V76
GraphSpec.
"""


# ======================================================================================
# Node schema
# ======================================================================================

NODE_TYPES = ['candidate_code',
 'diff_hunk',
 'dimension',
 'evidence',
 'fg_candidate_stmt',
 'fg_candidate_token',
 'fg_candidate_var',
 'fg_control',
 'fg_diff_token',
 'fg_reference_stmt',
 'fg_reference_token',
 'fg_reference_var',
 'reference_code',
 'runtime_patch',
 'semantic_delta',
 'spec',
 'step5s_runtime_profile',
 'test']

NODE_DIMS = {'candidate_code': 64,
 'diff_hunk': 48,
 'dimension': 16,
 'evidence': 24,
 'fg_candidate_stmt': 48,
 'fg_candidate_token': 32,
 'fg_candidate_var': 24,
 'fg_control': 24,
 'fg_diff_token': 32,
 'fg_reference_stmt': 48,
 'fg_reference_token': 32,
 'fg_reference_var': 24,
 'reference_code': 64,
 'runtime_patch': 25,
 'semantic_delta': 48,
 'spec': 32,
 'step5s_runtime_profile': 48,
 'test': 24}

NODE_TYPE_N = 18


BASE_NODE_TYPES = ['spec',
 'candidate_code',
 'reference_code',
 'diff_hunk',
 'semantic_delta',
 'test',
 'evidence',
 'dimension']

RUNTIME_NODE_TYPES = ['runtime_patch']

FINEGRAINED_NODE_TYPES = ['fg_candidate_stmt',
 'fg_reference_stmt',
 'fg_candidate_token',
 'fg_reference_token',
 'fg_candidate_var',
 'fg_reference_var',
 'fg_diff_token',
 'fg_control']

PROFILE_NODE_TYPES = ['step5s_runtime_profile']


# ======================================================================================
# Relation schema
# ======================================================================================

EDGE_TYPES = [('candidate_code', 'candidate_code_to_profile', 'step5s_runtime_profile'),
 ('candidate_code', 'contrasts_with', 'reference_code'),
 ('candidate_code', 'fg_has_control', 'fg_control'),
 ('candidate_code', 'fg_has_stmt', 'fg_candidate_stmt'),
 ('candidate_code', 'has_diff', 'diff_hunk'),
 ('candidate_code', 'has_evidence', 'evidence'),
 ('candidate_code', 'has_runtime', 'runtime_patch'),
 ('candidate_code', 'implements', 'spec'),
 ('candidate_code', 'rev_constrains', 'dimension'),
 ('candidate_code', 'rev_contrasts_with', 'reference_code'),
 ('candidate_code', 'rev_observes', 'runtime_patch'),
 ('candidate_code', 'rev_profile_to_candidate_code', 'step5s_runtime_profile'),
 ('candidate_code', 'rev_specifies', 'spec'),
 ('candidate_code', 'rev_tests_candidate', 'test'),
 ('candidate_code', 'tested_by', 'test'),
 ('diff_hunk', 'diff_hunk_to_profile', 'step5s_runtime_profile'),
 ('diff_hunk', 'has_evidence', 'evidence'),
 ('diff_hunk', 'induces', 'semantic_delta'),
 ('diff_hunk', 'rev_has_diff', 'candidate_code'),
 ('diff_hunk', 'rev_has_diff', 'reference_code'),
 ('diff_hunk', 'rev_profile_to_diff_hunk', 'step5s_runtime_profile'),
 ('diff_hunk', 'rev_summarizes', 'semantic_delta'),
 ('dimension', 'constrains', 'candidate_code'),
 ('dimension', 'dimension_to_profile', 'step5s_runtime_profile'),
 ('dimension', 'rev_evidence_for', 'evidence'),
 ('dimension', 'rev_evidence_for', 'semantic_delta'),
 ('dimension', 'rev_profile_to_dimension', 'step5s_runtime_profile'),
 ('evidence', 'evidence_for', 'dimension'),
 ('evidence', 'rev_has_evidence', 'candidate_code'),
 ('evidence', 'rev_has_evidence', 'diff_hunk'),
 ('evidence', 'rev_has_evidence', 'reference_code'),
 ('fg_candidate_stmt', 'fg_next_stmt', 'fg_candidate_stmt'),
 ('fg_candidate_stmt', 'fg_uses_token', 'fg_candidate_token'),
 ('fg_candidate_stmt', 'fg_uses_var', 'fg_candidate_var'),
 ('fg_candidate_stmt', 'rev_fg_contextualizes_stmt', 'runtime_patch'),
 ('fg_candidate_stmt', 'rev_fg_controls_candidate_stmt', 'fg_control'),
 ('fg_candidate_stmt', 'rev_fg_has_stmt', 'candidate_code'),
 ('fg_candidate_stmt', 'rev_fg_next_stmt', 'fg_candidate_stmt'),
 ('fg_candidate_token', 'fg_matches_diff', 'fg_diff_token'),
 ('fg_candidate_token', 'rev_fg_uses_token', 'fg_candidate_stmt'),
 ('fg_candidate_var', 'rev_fg_uses_var', 'fg_candidate_stmt'),
 ('fg_control', 'fg_control_to_profile', 'step5s_runtime_profile'),
 ('fg_control', 'fg_controls_candidate_stmt', 'fg_candidate_stmt'),
 ('fg_control', 'fg_controls_reference_stmt', 'fg_reference_stmt'),
 ('fg_control', 'rev_fg_has_control', 'candidate_code'),
 ('fg_control', 'rev_fg_has_control', 'reference_code'),
 ('fg_control', 'rev_profile_to_fg_control', 'step5s_runtime_profile'),
 ('fg_diff_token', 'fg_refines_delta', 'semantic_delta'),
 ('fg_diff_token', 'rev_fg_matches_diff', 'fg_candidate_token'),
 ('fg_diff_token', 'rev_fg_matches_diff', 'fg_reference_token'),
 ('fg_reference_stmt', 'fg_next_stmt', 'fg_reference_stmt'),
 ('fg_reference_stmt', 'fg_uses_token', 'fg_reference_token'),
 ('fg_reference_stmt', 'fg_uses_var', 'fg_reference_var'),
 ('fg_reference_stmt', 'rev_fg_controls_reference_stmt', 'fg_control'),
 ('fg_reference_stmt', 'rev_fg_has_stmt', 'reference_code'),
 ('fg_reference_stmt', 'rev_fg_next_stmt', 'fg_reference_stmt'),
 ('fg_reference_token', 'fg_matches_diff', 'fg_diff_token'),
 ('fg_reference_token', 'rev_fg_uses_token', 'fg_reference_stmt'),
 ('fg_reference_var', 'rev_fg_uses_var', 'fg_reference_stmt'),
 ('reference_code', 'contrasts_with', 'candidate_code'),
 ('reference_code', 'fg_has_control', 'fg_control'),
 ('reference_code', 'fg_has_stmt', 'fg_reference_stmt'),
 ('reference_code', 'has_diff', 'diff_hunk'),
 ('reference_code', 'has_evidence', 'evidence'),
 ('reference_code', 'reference_code_to_profile', 'step5s_runtime_profile'),
 ('reference_code', 'reference_for', 'spec'),
 ('reference_code', 'rev_contrasts_with', 'candidate_code'),
 ('reference_code', 'rev_profile_to_reference_code', 'step5s_runtime_profile'),
 ('reference_code', 'rev_specifies_reference', 'spec'),
 ('reference_code', 'rev_tests_reference', 'test'),
 ('runtime_patch', 'fg_contextualizes_stmt', 'fg_candidate_stmt'),
 ('runtime_patch', 'observes', 'candidate_code'),
 ('runtime_patch', 'rev_has_runtime_result', 'test'),
 ('runtime_patch', 'rev_has_runtime', 'candidate_code'),
 ('runtime_patch', 'rev_profile_to_runtime_patch', 'step5s_runtime_profile'),
 ('runtime_patch', 'runs_on', 'test'),
 ('runtime_patch', 'runtime_patch_to_profile', 'step5s_runtime_profile'),
 ('semantic_delta', 'evidence_for', 'dimension'),
 ('semantic_delta', 'rev_fg_refines_delta', 'fg_diff_token'),
 ('semantic_delta', 'rev_induces', 'diff_hunk'),
 ('semantic_delta', 'rev_profile_to_semantic_delta', 'step5s_runtime_profile'),
 ('semantic_delta', 'semantic_delta_to_profile', 'step5s_runtime_profile'),
 ('semantic_delta', 'summarizes', 'diff_hunk'),
 ('spec', 'has_test', 'test'),
 ('spec', 'rev_implements', 'candidate_code'),
 ('spec', 'rev_reference_for', 'reference_code'),
 ('spec', 'specifies_reference', 'reference_code'),
 ('spec', 'specifies', 'candidate_code'),
 ('step5s_runtime_profile', 'profile_self', 'step5s_runtime_profile'),
 ('step5s_runtime_profile', 'profile_to_candidate_code', 'candidate_code'),
 ('step5s_runtime_profile', 'profile_to_diff_hunk', 'diff_hunk'),
 ('step5s_runtime_profile', 'profile_to_dimension', 'dimension'),
 ('step5s_runtime_profile', 'profile_to_fg_control', 'fg_control'),
 ('step5s_runtime_profile', 'profile_to_reference_code', 'reference_code'),
 ('step5s_runtime_profile', 'profile_to_runtime_patch', 'runtime_patch'),
 ('step5s_runtime_profile', 'profile_to_semantic_delta', 'semantic_delta'),
 ('step5s_runtime_profile', 'profile_to_test', 'test'),
 ('step5s_runtime_profile', 'rev_candidate_code_to_profile', 'candidate_code'),
 ('step5s_runtime_profile', 'rev_diff_hunk_to_profile', 'diff_hunk'),
 ('step5s_runtime_profile', 'rev_dimension_to_profile', 'dimension'),
 ('step5s_runtime_profile', 'rev_fg_control_to_profile', 'fg_control'),
 ('step5s_runtime_profile', 'rev_profile_self', 'step5s_runtime_profile'),
 ('step5s_runtime_profile', 'rev_reference_code_to_profile', 'reference_code'),
 ('step5s_runtime_profile', 'rev_runtime_patch_to_profile', 'runtime_patch'),
 ('step5s_runtime_profile', 'rev_semantic_delta_to_profile', 'semantic_delta'),
 ('step5s_runtime_profile', 'rev_test_to_profile', 'test'),
 ('test', 'has_runtime_result', 'runtime_patch'),
 ('test', 'rev_has_test', 'spec'),
 ('test', 'rev_profile_to_test', 'step5s_runtime_profile'),
 ('test', 'rev_runs_on', 'runtime_patch'),
 ('test', 'rev_tested_by', 'candidate_code'),
 ('test', 'test_to_profile', 'step5s_runtime_profile'),
 ('test', 'tests_candidate', 'candidate_code'),
 ('test', 'tests_reference', 'reference_code')]

FORWARD_EDGE_TYPES = [('candidate_code', 'candidate_code_to_profile', 'step5s_runtime_profile'),
 ('candidate_code', 'contrasts_with', 'reference_code'),
 ('candidate_code', 'fg_has_control', 'fg_control'),
 ('candidate_code', 'fg_has_stmt', 'fg_candidate_stmt'),
 ('candidate_code', 'has_diff', 'diff_hunk'),
 ('candidate_code', 'has_evidence', 'evidence'),
 ('candidate_code', 'has_runtime', 'runtime_patch'),
 ('candidate_code', 'implements', 'spec'),
 ('candidate_code', 'tested_by', 'test'),
 ('diff_hunk', 'diff_hunk_to_profile', 'step5s_runtime_profile'),
 ('diff_hunk', 'has_evidence', 'evidence'),
 ('diff_hunk', 'induces', 'semantic_delta'),
 ('dimension', 'constrains', 'candidate_code'),
 ('dimension', 'dimension_to_profile', 'step5s_runtime_profile'),
 ('evidence', 'evidence_for', 'dimension'),
 ('fg_candidate_stmt', 'fg_next_stmt', 'fg_candidate_stmt'),
 ('fg_candidate_stmt', 'fg_uses_token', 'fg_candidate_token'),
 ('fg_candidate_stmt', 'fg_uses_var', 'fg_candidate_var'),
 ('fg_candidate_token', 'fg_matches_diff', 'fg_diff_token'),
 ('fg_control', 'fg_control_to_profile', 'step5s_runtime_profile'),
 ('fg_control', 'fg_controls_candidate_stmt', 'fg_candidate_stmt'),
 ('fg_control', 'fg_controls_reference_stmt', 'fg_reference_stmt'),
 ('fg_diff_token', 'fg_refines_delta', 'semantic_delta'),
 ('fg_reference_stmt', 'fg_next_stmt', 'fg_reference_stmt'),
 ('fg_reference_stmt', 'fg_uses_token', 'fg_reference_token'),
 ('fg_reference_stmt', 'fg_uses_var', 'fg_reference_var'),
 ('fg_reference_token', 'fg_matches_diff', 'fg_diff_token'),
 ('reference_code', 'contrasts_with', 'candidate_code'),
 ('reference_code', 'fg_has_control', 'fg_control'),
 ('reference_code', 'fg_has_stmt', 'fg_reference_stmt'),
 ('reference_code', 'has_diff', 'diff_hunk'),
 ('reference_code', 'has_evidence', 'evidence'),
 ('reference_code', 'reference_code_to_profile', 'step5s_runtime_profile'),
 ('reference_code', 'reference_for', 'spec'),
 ('runtime_patch', 'fg_contextualizes_stmt', 'fg_candidate_stmt'),
 ('runtime_patch', 'observes', 'candidate_code'),
 ('runtime_patch', 'runs_on', 'test'),
 ('runtime_patch', 'runtime_patch_to_profile', 'step5s_runtime_profile'),
 ('semantic_delta', 'evidence_for', 'dimension'),
 ('semantic_delta', 'semantic_delta_to_profile', 'step5s_runtime_profile'),
 ('semantic_delta', 'summarizes', 'diff_hunk'),
 ('spec', 'has_test', 'test'),
 ('spec', 'specifies_reference', 'reference_code'),
 ('spec', 'specifies', 'candidate_code'),
 ('step5s_runtime_profile', 'profile_self', 'step5s_runtime_profile'),
 ('step5s_runtime_profile', 'profile_to_candidate_code', 'candidate_code'),
 ('step5s_runtime_profile', 'profile_to_diff_hunk', 'diff_hunk'),
 ('step5s_runtime_profile', 'profile_to_dimension', 'dimension'),
 ('step5s_runtime_profile', 'profile_to_fg_control', 'fg_control'),
 ('step5s_runtime_profile', 'profile_to_reference_code', 'reference_code'),
 ('step5s_runtime_profile', 'profile_to_runtime_patch', 'runtime_patch'),
 ('step5s_runtime_profile', 'profile_to_semantic_delta', 'semantic_delta'),
 ('step5s_runtime_profile', 'profile_to_test', 'test'),
 ('test', 'has_runtime_result', 'runtime_patch'),
 ('test', 'test_to_profile', 'step5s_runtime_profile'),
 ('test', 'tests_candidate', 'candidate_code'),
 ('test', 'tests_reference', 'reference_code')]

REVERSE_EDGE_TYPES = [('candidate_code', 'rev_constrains', 'dimension'),
 ('candidate_code', 'rev_contrasts_with', 'reference_code'),
 ('candidate_code', 'rev_observes', 'runtime_patch'),
 ('candidate_code', 'rev_profile_to_candidate_code', 'step5s_runtime_profile'),
 ('candidate_code', 'rev_specifies', 'spec'),
 ('candidate_code', 'rev_tests_candidate', 'test'),
 ('diff_hunk', 'rev_has_diff', 'candidate_code'),
 ('diff_hunk', 'rev_has_diff', 'reference_code'),
 ('diff_hunk', 'rev_profile_to_diff_hunk', 'step5s_runtime_profile'),
 ('diff_hunk', 'rev_summarizes', 'semantic_delta'),
 ('dimension', 'rev_evidence_for', 'evidence'),
 ('dimension', 'rev_evidence_for', 'semantic_delta'),
 ('dimension', 'rev_profile_to_dimension', 'step5s_runtime_profile'),
 ('evidence', 'rev_has_evidence', 'candidate_code'),
 ('evidence', 'rev_has_evidence', 'diff_hunk'),
 ('evidence', 'rev_has_evidence', 'reference_code'),
 ('fg_candidate_stmt', 'rev_fg_contextualizes_stmt', 'runtime_patch'),
 ('fg_candidate_stmt', 'rev_fg_controls_candidate_stmt', 'fg_control'),
 ('fg_candidate_stmt', 'rev_fg_has_stmt', 'candidate_code'),
 ('fg_candidate_stmt', 'rev_fg_next_stmt', 'fg_candidate_stmt'),
 ('fg_candidate_token', 'rev_fg_uses_token', 'fg_candidate_stmt'),
 ('fg_candidate_var', 'rev_fg_uses_var', 'fg_candidate_stmt'),
 ('fg_control', 'rev_fg_has_control', 'candidate_code'),
 ('fg_control', 'rev_fg_has_control', 'reference_code'),
 ('fg_control', 'rev_profile_to_fg_control', 'step5s_runtime_profile'),
 ('fg_diff_token', 'rev_fg_matches_diff', 'fg_candidate_token'),
 ('fg_diff_token', 'rev_fg_matches_diff', 'fg_reference_token'),
 ('fg_reference_stmt', 'rev_fg_controls_reference_stmt', 'fg_control'),
 ('fg_reference_stmt', 'rev_fg_has_stmt', 'reference_code'),
 ('fg_reference_stmt', 'rev_fg_next_stmt', 'fg_reference_stmt'),
 ('fg_reference_token', 'rev_fg_uses_token', 'fg_reference_stmt'),
 ('fg_reference_var', 'rev_fg_uses_var', 'fg_reference_stmt'),
 ('reference_code', 'rev_contrasts_with', 'candidate_code'),
 ('reference_code', 'rev_profile_to_reference_code', 'step5s_runtime_profile'),
 ('reference_code', 'rev_specifies_reference', 'spec'),
 ('reference_code', 'rev_tests_reference', 'test'),
 ('runtime_patch', 'rev_has_runtime_result', 'test'),
 ('runtime_patch', 'rev_has_runtime', 'candidate_code'),
 ('runtime_patch', 'rev_profile_to_runtime_patch', 'step5s_runtime_profile'),
 ('semantic_delta', 'rev_fg_refines_delta', 'fg_diff_token'),
 ('semantic_delta', 'rev_induces', 'diff_hunk'),
 ('semantic_delta', 'rev_profile_to_semantic_delta', 'step5s_runtime_profile'),
 ('spec', 'rev_implements', 'candidate_code'),
 ('spec', 'rev_reference_for', 'reference_code'),
 ('step5s_runtime_profile', 'rev_candidate_code_to_profile', 'candidate_code'),
 ('step5s_runtime_profile', 'rev_diff_hunk_to_profile', 'diff_hunk'),
 ('step5s_runtime_profile', 'rev_dimension_to_profile', 'dimension'),
 ('step5s_runtime_profile', 'rev_fg_control_to_profile', 'fg_control'),
 ('step5s_runtime_profile', 'rev_profile_self', 'step5s_runtime_profile'),
 ('step5s_runtime_profile', 'rev_reference_code_to_profile', 'reference_code'),
 ('step5s_runtime_profile', 'rev_runtime_patch_to_profile', 'runtime_patch'),
 ('step5s_runtime_profile', 'rev_semantic_delta_to_profile', 'semantic_delta'),
 ('step5s_runtime_profile', 'rev_test_to_profile', 'test'),
 ('test', 'rev_has_test', 'spec'),
 ('test', 'rev_profile_to_test', 'step5s_runtime_profile'),
 ('test', 'rev_runs_on', 'runtime_patch'),
 ('test', 'rev_tested_by', 'candidate_code')]

EDGE_TYPE_N = 114

FORWARD_EDGE_TYPE_N = 57

REVERSE_EDGE_TYPE_N = 57


# ======================================================================================
# Graph-level numeric input
# ======================================================================================

NUMERIC_FEATURE_DIM = 7


# ======================================================================================
# Fixed feature dimensions used by V76
# ======================================================================================

SPEC_DIM = NODE_DIMS["spec"]
CANDIDATE_CODE_DIM = NODE_DIMS["candidate_code"]
REFERENCE_CODE_DIM = NODE_DIMS["reference_code"]
DIFF_HUNK_DIM = NODE_DIMS["diff_hunk"]
SEMANTIC_DELTA_DIM = NODE_DIMS["semantic_delta"]
TEST_DIM = NODE_DIMS["test"]
EVIDENCE_DIM = NODE_DIMS["evidence"]
DIMENSION_DIM = NODE_DIMS["dimension"]

RUNTIME_PATCH_DIM = NODE_DIMS["runtime_patch"]

FG_CANDIDATE_STMT_DIM = NODE_DIMS["fg_candidate_stmt"]
FG_REFERENCE_STMT_DIM = NODE_DIMS["fg_reference_stmt"]

FG_CANDIDATE_TOKEN_DIM = NODE_DIMS["fg_candidate_token"]
FG_REFERENCE_TOKEN_DIM = NODE_DIMS["fg_reference_token"]

FG_CANDIDATE_VAR_DIM = NODE_DIMS["fg_candidate_var"]
FG_REFERENCE_VAR_DIM = NODE_DIMS["fg_reference_var"]

FG_DIFF_TOKEN_DIM = NODE_DIMS["fg_diff_token"]
FG_CONTROL_DIM = NODE_DIMS["fg_control"]

RUNTIME_PROFILE_DIM = NODE_DIMS["step5s_runtime_profile"]


# ======================================================================================
# Contract validation
# ======================================================================================

def validate_schema() -> None:

    if len(NODE_TYPES) != 18:
        raise RuntimeError(
            f"Expected 18 node types, got {len(NODE_TYPES)}"
        )

    if set(NODE_TYPES) != set(NODE_DIMS):
        raise RuntimeError(
            "NODE_TYPES and NODE_DIMS disagree."
        )

    if len(EDGE_TYPES) != 114:
        raise RuntimeError(
            f"Expected 114 model edge types, got {len(EDGE_TYPES)}"
        )

    if len(FORWARD_EDGE_TYPES) != 57:
        raise RuntimeError(
            f"Expected 57 forward edge types, got {len(FORWARD_EDGE_TYPES)}"
        )

    if len(REVERSE_EDGE_TYPES) != 57:
        raise RuntimeError(
            f"Expected 57 reverse edge types, got {len(REVERSE_EDGE_TYPES)}"
        )

    for src, rel, dst in FORWARD_EDGE_TYPES:

        reverse = (
            dst,
            f"rev_{rel}",
            src,
        )

        if reverse not in REVERSE_EDGE_TYPES:
            raise RuntimeError(
                f"Missing reverse relation for {(src, rel, dst)}"
            )

    if NUMERIC_FEATURE_DIM != 7:
        raise RuntimeError(
            "V76 numeric feature dimension must be 7."
        )


validate_schema()


__all__ = [
    "NODE_TYPES",
    "NODE_DIMS",
    "NODE_TYPE_N",
    "BASE_NODE_TYPES",
    "RUNTIME_NODE_TYPES",
    "FINEGRAINED_NODE_TYPES",
    "PROFILE_NODE_TYPES",
    "EDGE_TYPES",
    "FORWARD_EDGE_TYPES",
    "REVERSE_EDGE_TYPES",
    "EDGE_TYPE_N",
    "FORWARD_EDGE_TYPE_N",
    "REVERSE_EDGE_TYPE_N",
    "NUMERIC_FEATURE_DIM",
    "validate_schema",
]
