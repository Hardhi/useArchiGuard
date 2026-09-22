"""Complete public WRSG construction and V76 preprocessing."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from .base_builder import build_base_graph, canonical_code_for_diff, safe_tests
from .finegrained import augment_finegrained_graph
from .preprocessing import GraphSpec, preprocess_graph
from .profile import augment_runtime_profile, normalize_language
from .runtime import apply_runtime_patch, build_runtime_patch
from .schema import EDGE_TYPES, FORWARD_EDGE_TYPES, NODE_DIMS, NODE_TYPES


def build_frozen_graph_spec() -> GraphSpec:
    """Build the public V76 GraphSpec without reading training graphs."""

    schema_graph = {
        "node_features": {
            node_type: torch.zeros((1, NODE_DIMS[node_type]), dtype=torch.float32)
            for node_type in NODE_TYPES
        },
        "edge_index": {
            edge_type: torch.zeros((2, 1), dtype=torch.long)
            for edge_type in FORWARD_EDGE_TYPES
        },
    }
    spec = GraphSpec([schema_graph])

    if spec.node_dims != NODE_DIMS:
        raise RuntimeError("Generated GraphSpec node dimensions do not match V76.")
    if set(spec.edge_types) != set(EDGE_TYPES):
        raise RuntimeError("Generated GraphSpec edge types do not match V76.")

    return spec


def _row(pair: Mapping[str, Any], name: str) -> Dict[str, Any]:
    value = pair.get(name)
    if not isinstance(value, dict):
        raise TypeError(f"pair[{name!r}] must be a dict")
    return value


def _runtime_tests(pair: Mapping[str, Any]) -> list[Dict[str, str]]:
    """Return exactly the tests represented by the base graph."""

    candidate = _row(pair, "candidate_row")
    reference = _row(pair, "reference_row")
    represented = safe_tests(candidate) or safe_tests(reference)
    return [
        {
            "input": item["input"],
            "output": item["expected_output"],
        }
        for item in represented
    ]


def _validate_runtime_patch(patch: Any) -> Dict[str, Any]:
    if not isinstance(patch, dict):
        raise TypeError("runtime_patch must be a dict")

    required = {
        "present",
        "backend",
        "evidence_class",
        "evidence_weight",
        "compile_status",
    }
    missing = sorted(required - set(patch))
    if missing:
        raise ValueError(f"runtime_patch is missing required fields: {missing}")
    return dict(patch)


def build_complete_wrsg(
    pair: Dict[str, Any],
    *,
    runtime_patch: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose the certified base, runtime, fine-grained, and profile stages.

    ``runtime_patch`` may be supplied by a trusted caller to avoid executing
    candidate code again. When omitted, the candidate is executed against the
    public tests represented by the base graph.
    """

    if not isinstance(pair, dict):
        raise TypeError("pair must be a dict")

    candidate_row = _row(pair, "candidate_row")
    reference_row = _row(pair, "reference_row")
    candidate_code = canonical_code_for_diff(candidate_row)
    reference_code = canonical_code_for_diff(reference_row)
    language = normalize_language(
        candidate_row.get("language", reference_row.get("language", "")),
        candidate_code,
    )
    tests = _runtime_tests(pair)

    graph = build_base_graph(pair)
    graph["metadata"] = {
        "candidate_code_chars": len(candidate_code),
        "reference_code_chars": len(reference_code),
        "num_tests": len(tests),
    }

    patch = (
        _validate_runtime_patch(runtime_patch)
        if runtime_patch is not None
        else build_runtime_patch(candidate_code, language, tests)
    )
    graph = apply_runtime_patch(graph, patch)
    runtime_manifest = graph["metadata"].get(
        "step5c_v4b_runtime_manifest_expansion"
    )
    if isinstance(runtime_manifest, dict):
        runtime_manifest.pop("time", None)
    graph, finegrained_audit = augment_finegrained_graph(
        graph,
        candidate_code,
        reference_code,
        language,
    )
    graph, profile_audit = augment_runtime_profile(
        graph,
        candidate_code,
        reference_code,
        language,
        tests,
    )

    metadata = graph["metadata"]
    metadata["complete_wrsg"] = {
        "node_types": len(graph["node_features"]),
        "forward_edge_types": len(graph["edge_index"]),
        "runtime_patch_injected": runtime_patch is not None,
        "finegrained": {
            key: finegrained_audit[key]
            for key in (
                "fg_present",
                "candidate_stmts",
                "reference_stmts",
                "candidate_tokens",
                "reference_tokens",
                "candidate_vars",
                "reference_vars",
                "diff_tokens",
                "control_nodes",
            )
        },
        "profile": profile_audit,
        "no_training": True,
        "no_model_modification": True,
    }
    return graph


def prepare_complete_wrsg(
    pair: Dict[str, Any],
    *,
    runtime_mode: str = "full",
    profile_mode: str = "profile",
    runtime_patch: Optional[Dict[str, Any]] = None,
    spec: Optional[GraphSpec] = None,
) -> Dict[str, Any]:
    """Build one complete graph and convert it to frozen V76 model input."""

    graph = build_complete_wrsg(pair, runtime_patch=runtime_patch)
    frozen_spec = spec if spec is not None else build_frozen_graph_spec()
    return preprocess_graph(
        graph,
        frozen_spec,
        runtime_mode=runtime_mode,
        profile_mode=profile_mode,
    )


__all__ = [
    "build_complete_wrsg",
    "build_frozen_graph_spec",
    "prepare_complete_wrsg",
]
