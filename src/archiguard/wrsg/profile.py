from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch

from .preprocessing import STEP5SC_PROFILE_FEATURE_NAMES
from .schema import NODE_DIMS


PROFILE_NODE_TYPE = "step5s_runtime_profile"
PROFILE_DIM = 48
MAX_TESTS = 16

ANCHOR_REGEX = re.compile(
    r"\_*archiguard_clean_pair_anchor*[0-9a-fA-F]{8,64}"
)
ANCHOR_GENERIC = "__archiguard_clean_pair_anchor__"

COUNT_ALIASES = {
    "spec": "n_spec_log",
    "candidate_code": "n_candidate_code_log",
    "reference_code": "n_reference_code_log",
    "diff_hunk": "n_diff_hunk_log",
    "semantic_delta": "n_semantic_delta_log",
    "test": "n_test_log",
    "evidence": "n_evidence_log",
    "dimension": "n_dimension_log",
    "runtime_patch": "n_runtime_patch_log",
    "fg_candidate_stmt": "n_fg_candidate_stmt_log",
    "fg_reference_stmt": "n_fg_reference_stmt_log",
    "fg_candidate_token": "n_fg_candidate_token_log",
    "fg_reference_token": "n_fg_reference_token_log",
    "fg_candidate_var": "n_fg_candidate_var_log",
    "fg_reference_var": "n_fg_reference_var_log",
    "fg_diff_token": "n_fg_diff_token_log",
    "fg_control": "n_fg_control_log",
}

PROFILE_FORWARD_EDGE_TYPES = (
    (PROFILE_NODE_TYPE, "profile_self", PROFILE_NODE_TYPE),
    (PROFILE_NODE_TYPE, "profile_to_candidate_code", "candidate_code"),
    (PROFILE_NODE_TYPE, "profile_to_reference_code", "reference_code"),
    (PROFILE_NODE_TYPE, "profile_to_diff_hunk", "diff_hunk"),
    (PROFILE_NODE_TYPE, "profile_to_semantic_delta", "semantic_delta"),
    (PROFILE_NODE_TYPE, "profile_to_runtime_patch", "runtime_patch"),
    (PROFILE_NODE_TYPE, "profile_to_dimension", "dimension"),
    (PROFILE_NODE_TYPE, "profile_to_test", "test"),
    (PROFILE_NODE_TYPE, "profile_to_fg_control", "fg_control"),
    ("candidate_code", "candidate_code_to_profile", PROFILE_NODE_TYPE),
    ("reference_code", "reference_code_to_profile", PROFILE_NODE_TYPE),
    ("diff_hunk", "diff_hunk_to_profile", PROFILE_NODE_TYPE),
    ("semantic_delta", "semantic_delta_to_profile", PROFILE_NODE_TYPE),
    ("runtime_patch", "runtime_patch_to_profile", PROFILE_NODE_TYPE),
    ("dimension", "dimension_to_profile", PROFILE_NODE_TYPE),
    ("test", "test_to_profile", PROFILE_NODE_TYPE),
    ("fg_control", "fg_control_to_profile", PROFILE_NODE_TYPE),
)


def normalize_code(code: Any) -> str:
    text = str(code if code is not None else "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def normalize_anchor(code: str) -> str:
    return ANCHOR_REGEX.sub(ANCHOR_GENERIC, normalize_code(code))


def normalize_language(value: Any, code: str = "") -> str:
    text = str(value if value is not None else "").strip().lower()
    aliases = {
        "py": "python",
        "python2": "python",
        "python3": "python",
        "pypy": "python",
        "pypy3": "python",
        "c++": "cpp",
        "cxx": "cpp",
        "g++": "cpp",
        "gnu++14": "cpp",
        "gnu++17": "cpp",
        "gnu++20": "cpp",
    }
    if text in aliases:
        return aliases[text]
    if text in {"python", "cpp"}:
        return text
    if "#include" in code or "using namespace std" in code or "int main" in code:
        return "cpp"
    if re.search(r"(^|\n)\s*(def|import|from)\s+", code):
        return "python"
    return text or "unknown"


def clean_public_tests(value: Any) -> List[Dict[str, str]]:
    tests: List[Dict[str, str]] = []
    if not isinstance(value, list):
        return tests
    for item in value[:MAX_TESTS]:
        if not isinstance(item, dict):
            continue
        test_input = item.get("input", item.get("stdin"))
        expected = item.get(
            "output",
            item.get("expected_output", item.get("stdout")),
        )
        if test_input is None or expected is None:
            continue
        tests.append({"input": str(test_input), "output": str(expected)})
    return tests


def syntax_status(code: str, language: str) -> Dict[str, float]:
    status = {
        "syntax_error": 0.0,
        "python_candidate": 1.0 if language == "python" else 0.0,
        "cpp_candidate": 1.0 if language == "cpp" else 0.0,
        "unknown_language": 1.0 if language not in {"python", "cpp"} else 0.0,
    }
    if language == "python":
        try:
            ast.parse(code)
        except Exception:
            status["syntax_error"] = 1.0
    elif language == "cpp":
        unbalanced = (
            code.count("{") != code.count("}")
            or code.count("(") != code.count(")")
            or code.count("[") != code.count("]")
        )
        if unbalanced:
            status["syntax_error"] = 1.0
    return status


def build_profile_vector(
    profile_feature_names: Sequence[str],
    language: str,
    candidate_code: str,
    reference_code: str,
    tests: Sequence[Dict[str, str]],
    node_counts: Mapping[str, int],
) -> torch.Tensor:
    if len(profile_feature_names) != PROFILE_DIM:
        raise ValueError("runtime profile feature list must contain 48 names")

    values = [0.0] * PROFILE_DIM
    syntax = syntax_status(candidate_code, language)
    semantic_values: Dict[str, float] = {
        "src_code_contests": 0.0,
        "src_apps": 0.0,
        "src_fixeval": 0.0,
        "candidate_dataset_code_contests": 0.0,
        "dataset_code_contests": 0.0,
        "python_candidate": syntax["python_candidate"],
        "is_python": syntax["python_candidate"],
        "lang_python": syntax["python_candidate"],
        "cpp_candidate": syntax["cpp_candidate"],
        "is_cpp": syntax["cpp_candidate"],
        "lang_cpp": syntax["cpp_candidate"],
        "syntax_error": syntax["syntax_error"],
        "unknown_language": syntax["unknown_language"],
        "python2_unsupported": 0.0,
        "runtime_patch_present": 0.0,
        "runtime_evidence_weight": 0.0,
        "has_runtime_patch_vector": 0.0,
        "has_runtime_patch_node": 1.0,
        "num_tests_log": math.log1p(len(tests)),
        "candidate_code_chars_log": math.log1p(len(candidate_code)),
        "reference_code_chars_log": math.log1p(len(reference_code)),
        "candidate_code_lines_log": math.log1p(len(candidate_code.splitlines())),
        "reference_code_lines_log": math.log1p(len(reference_code.splitlines())),
        "n_total_nodes_log": math.log1p(sum(node_counts.values())),
        "has_fg_nodes": 1.0,
        "has_diff_or_delta": 1.0,
        "has_tests": 1.0 if tests else 0.0,
    }
    for node_type, feature_name in COUNT_ALIASES.items():
        semantic_values[feature_name] = math.log1p(node_counts.get(node_type, 0))

    for index, name in enumerate(profile_feature_names):
        if name in semantic_values:
            values[index] = semantic_values[name]
            continue
        low = name.lower()
        if "runtime" in low and (
            "present" in low or "weight" in low or "patch_vector" in low
        ):
            values[index] = 0.0
        elif "code_contests" in low or "source" in low or low.startswith("src_"):
            values[index] = 0.0
        elif "python" in low and "unsupported" not in low:
            values[index] = syntax["python_candidate"]
        elif ("cpp" in low or "cxx" in low) and "unsupported" not in low:
            values[index] = syntax["cpp_candidate"]
        elif "syntax_error" in low:
            values[index] = syntax["syntax_error"]
        elif "unknown_language" in low:
            values[index] = syntax["unknown_language"]
        elif "num_tests" in low:
            values[index] = math.log1p(len(tests))
        elif "candidate" in low and "char" in low:
            values[index] = math.log1p(len(candidate_code))
        elif "reference" in low and "char" in low:
            values[index] = math.log1p(len(reference_code))
        elif "total_nodes" in low:
            values[index] = math.log1p(sum(node_counts.values()))
        elif "has_fg" in low:
            values[index] = 1.0
        elif "has_diff" in low or "has_delta" in low:
            values[index] = 1.0
        elif "has_tests" in low:
            values[index] = 1.0 if tests else 0.0
        else:
            for node_type in NODE_DIMS:
                if node_type in low and ("n_" in low or "count" in low):
                    values[index] = math.log1p(node_counts.get(node_type, 0))
                    break
    return torch.tensor(values, dtype=torch.float32).view(1, PROFILE_DIM)


def _node_count(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.shape[0]) if value.dim() > 0 else 0
    try:
        return len(value) if value is not None else 0
    except Exception:
        return 0


def _edge(rows: Sequence[int], cols: Sequence[int]) -> torch.Tensor:
    if not rows:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([list(rows), list(cols)], dtype=torch.long)


def augment_runtime_profile(
    graph: Dict[str, Any],
    candidate_code: Any,
    reference_code: Any,
    language: Any,
    public_tests: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Add the historical neutral 48-D profile node and its forward edges."""

    candidate = normalize_anchor(normalize_code(candidate_code))
    reference = normalize_anchor(normalize_code(reference_code))
    normalized_language = normalize_language(language, candidate)
    tests = clean_public_tests(public_tests)

    out = dict(graph)
    node_features = dict(graph.get("node_features", {}))
    edge_index = dict(graph.get("edge_index", {}))
    metadata = dict(graph.get("metadata", graph.get("meta", {})))
    out["node_features"] = node_features
    out["edge_index"] = edge_index
    out["metadata"] = metadata

    node_counts = {
        node_type: _node_count(node_features.get(node_type))
        for node_type in NODE_DIMS
    }
    node_counts[PROFILE_NODE_TYPE] = 1
    node_features[PROFILE_NODE_TYPE] = build_profile_vector(
        STEP5SC_PROFILE_FEATURE_NAMES,
        normalized_language,
        candidate,
        reference,
        tests,
        node_counts,
    )

    edge_index[(PROFILE_NODE_TYPE, "profile_self", PROFILE_NODE_TYPE)] = _edge([0], [0])

    relations = (
        ("candidate_code", "profile_to_candidate_code", "candidate_code_to_profile"),
        ("reference_code", "profile_to_reference_code", "reference_code_to_profile"),
        ("diff_hunk", "profile_to_diff_hunk", "diff_hunk_to_profile"),
        ("semantic_delta", "profile_to_semantic_delta", "semantic_delta_to_profile"),
        ("runtime_patch", "profile_to_runtime_patch", "runtime_patch_to_profile"),
        ("dimension", "profile_to_dimension", "dimension_to_profile"),
        ("test", "profile_to_test", "test_to_profile"),
        ("fg_control", "profile_to_fg_control", "fg_control_to_profile"),
    )
    for node_type, outbound_relation, inbound_relation in relations:
        count = node_counts.get(node_type, 0)
        if count <= 0:
            continue
        indices = list(range(count))
        zeros = [0] * count
        edge_index[(PROFILE_NODE_TYPE, outbound_relation, node_type)] = _edge(zeros, indices)
        edge_index[(node_type, inbound_relation, PROFILE_NODE_TYPE)] = _edge(indices, zeros)

    profile_edges = [
        edge_type
        for edge_type in edge_index
        if PROFILE_NODE_TYPE in (edge_type[0], edge_type[2])
    ]
    audit = {
        "profile_present": 1,
        "profile_dim": PROFILE_DIM,
        "profile_edge_types": len(profile_edges),
        "language": normalized_language,
        "public_tests": len(tests),
        "total_nodes": sum(node_counts.values()),
    }
    metadata["step5s_runtime_profile"] = {
        "source": "v95i_clean_label_free_graph_builder",
        "present": 1,
        "dimension": PROFILE_DIM,
        "profile_edge_types": len(profile_edges),
        "no_label_used": True,
        "dataset_used_as_feature": False,
        "runtime_signals_neutral": True,
    }
    return out, audit


__all__ = [
    "PROFILE_FORWARD_EDGE_TYPES",
    "PROFILE_NODE_TYPE",
    "augment_runtime_profile",
    "build_profile_vector",
    "clean_public_tests",
    "normalize_code",
    "normalize_language",
    "syntax_status",
]
