"""
Weighted Repository Semantic Graph utilities used by ArchiGuard.
"""

from . import preprocessing
from . import schema
from .base_builder import build_base_graph
from .runtime import (
    apply_runtime_patch,
    build_runtime_patch,
    runtime_feature_vector,
)
from .finegrained import augment_finegrained_graph
from .profile import augment_runtime_profile, build_profile_vector
from .builder import (
    build_complete_wrsg,
    build_frozen_graph_spec,
    prepare_complete_wrsg,
)

__all__ = [
    "preprocessing",
    "schema",
    "build_base_graph",
    "apply_runtime_patch",
    "build_runtime_patch",
    "runtime_feature_vector",
    "augment_finegrained_graph",
    "augment_runtime_profile",
    "build_profile_vector",
    "build_complete_wrsg",
    "build_frozen_graph_spec",
    "prepare_complete_wrsg",
]
