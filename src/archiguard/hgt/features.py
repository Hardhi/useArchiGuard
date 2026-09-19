"""
V76 public preprocessing interface.

All core preprocessing functions are mechanically extracted from the exact
historical trainer into training_core.py.
"""

from .training_core import (
    extract_node_features,
    extract_edge_index,
    safe_graph_numeric_features,
)

try:
    from .training_core import step5sc_mask_runtime_profile_features
except ImportError:
    step5sc_mask_runtime_profile_features = None


def prepare_v76_graph(
    graph,
    spec,
    runtime_mode="full",
    profile_mode="profile",
):
    return {
        "node_features": extract_node_features(
            graph,
            spec,
            runtime_mode,
            profile_mode,
        ),
        "edge_index": extract_edge_index(
            graph,
            spec,
            profile_mode,
        ),
        "numeric_features": safe_graph_numeric_features(
            graph,
            runtime_mode,
        ),
    }


__all__ = [
    "extract_node_features",
    "extract_edge_index",
    "safe_graph_numeric_features",
    "step5sc_mask_runtime_profile_features",
    "prepare_v76_graph",
]
