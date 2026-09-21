from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

import torch


# ==================================================================================================
# Frozen V76 preprocessing policy
# ==================================================================================================

DROP_PATCH_PRESENCE = True
DROP_SUSPICIOUS_NODE_KEYS = True
ADD_REVERSE_EDGES = True

SUSPICIOUS_SUBSTRINGS = [
    "accepted",
    "incorrect",
    "buggy",
    "fixed",
    "mutated",
    "reference_solution",
    "wrong_answer",
    "hidden_failure",
    "failure_type",
    "correctness",
    "robustness",
    "label",
    "band",
    "dataset",
    "pair_source",
    "candidate_role",
    "reference_role",
    "role",
]


# ==================================================================================================
# V76 clean runtime-profile policy
# ==================================================================================================

STEP5SC_PROFILE_NODE = "step5s_runtime_profile"

STEP5SC_PROFILE_FEATURE_NAMES = [
    "src_code_contests",
    "src_apps",
    "src_apps_mutant",
    "src_fixeval",
    "src_unknown",
    "runtime_present",
    "ev_weak_public_pass",
    "ev_strong_negative",
    "ev_no_patch",
    "backend_cpp",
    "backend_java",
    "backend_python",
    "backend_unknown",
    "compile_ok",
    "compile_error",
    "compile_timeout",
    "syntax_error",
    "python2_unsupported",
    "unknown_language",
    "runtime_patch_present",
    "runtime_evidence_weight",
    "has_runtime_patch_vector",
    "num_tests_log",
    "candidate_code_chars_log",
    "reference_code_chars_log",
    "n_spec_log",
    "n_candidate_code_log",
    "n_reference_code_log",
    "n_diff_hunk_log",
    "n_semantic_delta_log",
    "n_test_log",
    "n_evidence_log",
    "n_dimension_log",
    "n_runtime_patch_log",
    "n_fg_candidate_stmt_log",
    "n_fg_reference_stmt_log",
    "n_fg_candidate_token_log",
    "n_fg_reference_token_log",
    "n_fg_candidate_var_log",
    "n_fg_reference_var_log",
    "n_fg_diff_token_log",
    "n_fg_control_log",
    "n_total_nodes_log",
    "has_runtime_patch_node",
    "has_fg_nodes",
    "has_diff_or_delta",
    "has_tests",
    "bias_one",
]

STEP5SC_PROFILE_INDEX = {
    name: i
    for i, name in enumerate(
        STEP5SC_PROFILE_FEATURE_NAMES
    )
}

STEP5SC_SOURCE_SHORTCUT_COLS = [
    STEP5SC_PROFILE_INDEX[x]
    for x in [
        "src_code_contests",
        "src_apps",
        "src_apps_mutant",
        "src_fixeval",
        "src_unknown",
    ]
]

STEP5SC_RUNTIME_SIGNAL_COLS = [
    STEP5SC_PROFILE_INDEX[x]
    for x in [
        "runtime_present",
        "ev_weak_public_pass",
        "ev_strong_negative",
        "ev_no_patch",
        "backend_cpp",
        "backend_java",
        "backend_python",
        "backend_unknown",
        "compile_ok",
        "compile_error",
        "compile_timeout",
        "syntax_error",
        "python2_unsupported",
        "unknown_language",
        "runtime_patch_present",
        "runtime_evidence_weight",
        "has_runtime_patch_vector",
        "has_runtime_patch_node",
    ]
]

STEP5SC_STRONG_FLAG_COL = (
    STEP5SC_PROFILE_INDEX[
        "ev_strong_negative"
    ]
)

STEP5SC_WEIGHT_COL = (
    STEP5SC_PROFILE_INDEX[
        "runtime_evidence_weight"
    ]
)

STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE = True


# ==================================================================================================
# Generic utilities
# ==================================================================================================

def safe_float(
    x: Any,
    default: float = 0.0,
) -> float:

    try:

        if x is None or x == "":
            return default

        if torch.is_tensor(x):

            if x.numel() == 1:
                return float(
                    x.detach()
                    .cpu()
                    .item()
                )

            return default

        return float(str(x))

    except Exception:
        return default


def sanitize_name(
    x: Any,
) -> str:

    s = str(x)

    s = re.sub(
        r"[^A-Za-z0-9_]+",
        "_",
        s,
    )

    if not s:
        s = "empty"

    if s[0].isdigit():
        s = "_" + s

    if len(s) > 80:

        h = hashlib.sha1(
            s.encode(
                "utf-8",
                errors="ignore",
            )
        ).hexdigest()[:10]

        s = (
            s[:60]
            + "_"
            + h
        )

    return s


def get_meta(
    g: Dict[str, Any],
) -> Dict[str, Any]:

    md = g.get(
        "metadata",
        {},
    )

    return (
        md
        if isinstance(md, dict)
        else {}
    )


def suspicious_key(
    k: str,
) -> bool:

    kl = str(k).lower()

    return any(
        s in kl
        for s in SUSPICIOUS_SUBSTRINGS
    )


def as_tensor(
    x: Any,
) -> Optional[torch.Tensor]:

    try:

        t = (
            x
            if torch.is_tensor(x)
            else torch.tensor(x)
        )

        t = (
            t.detach()
            .cpu()
            .float()
        )

        if t.numel() == 0:
            return None

        if t.dim() == 1:
            t = t.view(1, -1)

        if t.dim() > 2:
            t = t.view(
                t.shape[0],
                -1,
            )

        return t

    except Exception:
        return None


def as_edge_index(
    x: Any,
) -> Optional[torch.Tensor]:

    try:

        t = (
            x
            if torch.is_tensor(x)
            else torch.tensor(x)
        )

        t = (
            t.detach()
            .cpu()
            .long()
        )

        if t.numel() == 0:
            return torch.zeros(
                2,
                0,
                dtype=torch.long,
            )

        if t.dim() != 2:
            return None

        if t.shape[0] == 2:
            return t

        if t.shape[1] == 2:
            return (
                t.t()
                .contiguous()
            )

        return None

    except Exception:
        return None


# ==================================================================================================
# Runtime policy
# ==================================================================================================

def runtime_evidence_class(
    g: Dict[str, Any],
) -> str:

    rp = (
        get_meta(g)
        .get(
            "step5d_runtime_patch",
            {},
        )
    )

    if not isinstance(
        rp,
        dict,
    ):
        return "no_patch"

    return str(
        rp.get(
            "evidence_class",
            "no_patch",
        )
    )


def should_keep_runtime(
    g: Dict[str, Any],
    runtime_mode: str,
) -> bool:

    if runtime_mode == "none":
        return False

    if runtime_mode == "full":
        return True

    if runtime_mode == "strong_only":
        return (
            runtime_evidence_class(g)
            ==
            "trusted_strong_negative"
        )

    raise ValueError(
        f"unknown runtime_mode={runtime_mode}"
    )


def align_node_tensor(
    t: torch.Tensor,
    dim: int,
) -> torch.Tensor:

    if t.shape[-1] > dim:

        return t[
            :,
            :dim,
        ]

    if t.shape[-1] < dim:

        return torch.cat(
            [
                t,
                torch.zeros(
                    t.shape[0],
                    dim - t.shape[-1],
                ),
            ],
            dim=-1,
        )

    return t


# ==================================================================================================
# Edge utilities
# ==================================================================================================

def parse_edge_key(
    k: Any,
) -> Tuple[str, str, str]:

    if (
        isinstance(
            k,
            (tuple, list),
        )
        and
        len(k) == 3
    ):

        return (
            str(k[0]),
            str(k[1]),
            str(k[2]),
        )

    s = str(k)

    if "|" in s:

        parts = s.split("|")

        if len(parts) >= 3:

            return (
                str(parts[0]),
                "|".join(
                    parts[1:-1]
                ),
                str(parts[-1]),
            )

    if "__" in s:

        parts = s.split("__")

        if len(parts) >= 3:

            return (
                str(parts[0]),
                "__".join(
                    parts[1:-1]
                ),
                str(parts[-1]),
            )

    return (
        "unknown_src",
        sanitize_name(s),
        "unknown_dst",
    )


def edge_key_to_str(
    et: Tuple[str, str, str],
) -> str:

    return (
        f"{et[0]}"
        f"|{et[1]}"
        f"|{et[2]}"
    )


def reverse_edge_type(
    et: Tuple[str, str, str],
) -> Tuple[str, str, str]:

    return (
        et[2],
        f"rev_{et[1]}",
        et[0],
    )


def edge_module_name(
    et: Tuple[str, str, str],
) -> str:

    return sanitize_name(
        edge_key_to_str(et)
    )


# ==================================================================================================
# Runtime-profile masking
# ==================================================================================================

def step5sc_zero_cols(
    t: torch.Tensor,
    cols: List[int],
) -> torch.Tensor:

    if (
        t is None
        or
        t.numel() == 0
    ):
        return t

    out = t.clone()

    width = out.shape[-1]

    for c in cols:

        if 0 <= c < width:
            out[:, c] = 0.0

    return out


def step5sc_mask_runtime_profile_features(
    t: torch.Tensor,
    runtime_mode: str,
    profile_mode: str = "profile",
) -> torch.Tensor:

    if t is None:
        return t

    if profile_mode == "no_profile":

        return torch.zeros(
            0,
            t.shape[-1],
            dtype=torch.float32,
        )

    out = (
        t.float()
        .clone()
    )

    # Dataset/source identity is never available
    # to the frozen V76 encoder.
    out = step5sc_zero_cols(
        out,
        STEP5SC_SOURCE_SHORTCUT_COLS,
    )

    if runtime_mode == "full":
        return out

    if runtime_mode == "strong_only":

        width = out.shape[-1]

        strong_flag = None
        strong_weight = None

        if (
            STEP5SC_STRONG_FLAG_COL
            <
            width
        ):
            strong_flag = (
                out[
                    :,
                    STEP5SC_STRONG_FLAG_COL,
                ]
                .clone()
            )

        if (
            STEP5SC_WEIGHT_COL
            <
            width
        ):
            strong_weight = (
                out[
                    :,
                    STEP5SC_WEIGHT_COL,
                ]
                .clone()
            )

        out = step5sc_zero_cols(
            out,
            STEP5SC_RUNTIME_SIGNAL_COLS,
        )

        if (
            strong_flag is not None
            and
            STEP5SC_STRONG_FLAG_COL
            <
            width
        ):
            out[
                :,
                STEP5SC_STRONG_FLAG_COL,
            ] = strong_flag

        if (
            strong_weight is not None
            and
            STEP5SC_WEIGHT_COL
            <
            width
        ):

            if strong_flag is not None:

                out[
                    :,
                    STEP5SC_WEIGHT_COL,
                ] = (
                    strong_weight
                    *
                    strong_flag
                )

            else:

                out[
                    :,
                    STEP5SC_WEIGHT_COL,
                ] = strong_weight

        return out

    if runtime_mode == "none":

        return step5sc_zero_cols(
            out,
            STEP5SC_RUNTIME_SIGNAL_COLS,
        )

    raise ValueError(
        f"unknown runtime_mode={runtime_mode}"
    )


def step5sc_edge_touches_profile(
    et: Tuple[str, str, str],
) -> bool:

    return (
        et[0]
        ==
        STEP5SC_PROFILE_NODE
        or
        et[2]
        ==
        STEP5SC_PROFILE_NODE
    )


# ==================================================================================================
# Graph specification
# ==================================================================================================

class GraphSpec:

    def __init__(
        self,
        graphs: List[
            Dict[str, Any]
        ],
    ):

        node_dims: Dict[
            str,
            int,
        ] = {}

        dropped_nodes = set()

        edge_types = set()

        for g in graphs:

            nf = g.get(
                "node_features",
                {},
            )

            if isinstance(
                nf,
                dict,
            ):

                for k, v in nf.items():

                    nt = str(k)

                    if (
                        DROP_SUSPICIOUS_NODE_KEYS
                        and
                        suspicious_key(nt)
                    ):

                        dropped_nodes.add(
                            nt
                        )

                        continue

                    t = as_tensor(v)

                    if t is not None:

                        node_dims[nt] = max(
                            node_dims.get(
                                nt,
                                0,
                            ),
                            int(
                                t.shape[-1]
                            ),
                        )

            ei = g.get(
                "edge_index",
                {},
            )

            if isinstance(
                ei,
                dict,
            ):

                for k, v in ei.items():

                    et = parse_edge_key(k)

                    t = as_edge_index(v)

                    if t is None:
                        continue

                    edge_types.add(et)

                    if ADD_REVERSE_EDGES:

                        edge_types.add(
                            reverse_edge_type(
                                et
                            )
                        )

        self.node_types = sorted(
            node_dims.keys()
        )

        self.node_dims = node_dims

        self.edge_types = sorted(
            edge_types,
            key=edge_key_to_str,
        )

        self.edge_to_name = {
            edge_key_to_str(et):
                edge_module_name(et)
            for et in self.edge_types
        }

        self.dropped_suspicious_node_keys = (
            sorted(
                dropped_nodes
            )
        )

    def to_dict(
        self,
    ) -> Dict[str, Any]:

        return {
            "node_types":
                self.node_types,

            "node_dims":
                self.node_dims,

            "edge_types": [
                edge_key_to_str(et)
                for et
                in self.edge_types
            ],

            "num_edge_types":
                len(
                    self.edge_types
                ),

            "edge_to_name":
                self.edge_to_name,

            "dropped_suspicious_node_keys":
                self.dropped_suspicious_node_keys,
        }


# ==================================================================================================
# Model-input extraction
# ==================================================================================================

def extract_node_features(
    g: Dict[str, Any],
    spec: GraphSpec,
    runtime_mode: str,
    profile_mode: str = "profile",
) -> Dict[
    str,
    torch.Tensor,
]:

    nf = g.get(
        "node_features",
        {},
    )

    out: Dict[
        str,
        torch.Tensor,
    ] = {}

    for nt in spec.node_types:

        if (
            nt == "runtime_patch"
            and
            not should_keep_runtime(
                g,
                runtime_mode,
            )
        ):

            out[nt] = torch.zeros(
                0,
                spec.node_dims[nt],
                dtype=torch.float32,
            )

            continue

        t = None

        if (
            isinstance(
                nf,
                dict,
            )
            and
            nt in nf
        ):
            t = as_tensor(
                nf.get(nt)
            )

        if t is None:

            out[nt] = torch.zeros(
                0,
                spec.node_dims[nt],
                dtype=torch.float32,
            )

            continue

        # This is what converts historical
        # 20-D runtime_patch vectors to the
        # V76 25-D GraphSpec contract.
        t = align_node_tensor(
            t,
            spec.node_dims[nt],
        )

        if nt == "runtime_patch":

            if (
                DROP_PATCH_PRESENCE
                and
                t.shape[-1] > 0
            ):

                t = t.clone()

                t[:, 0] = 0.0

        if (
            nt
            ==
            STEP5SC_PROFILE_NODE
        ):

            t = (
                step5sc_mask_runtime_profile_features(
                    t=t,
                    runtime_mode=runtime_mode,
                    profile_mode=profile_mode,
                )
            )

        out[nt] = t.float()

    return out


def extract_edge_index(
    g: Dict[str, Any],
    spec: GraphSpec,
    profile_mode: str = "profile",
) -> Dict[
    Tuple[str, str, str],
    torch.Tensor,
]:

    raw = g.get(
        "edge_index",
        {},
    )

    out: Dict[
        Tuple[str, str, str],
        torch.Tensor,
    ] = {}

    if not isinstance(
        raw,
        dict,
    ):
        return out

    spec_set = set(
        spec.edge_types
    )

    for k, v in raw.items():

        et = parse_edge_key(k)

        ei = as_edge_index(v)

        if ei is None:
            continue

        if (
            profile_mode
            ==
            "no_profile"
            and
            STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE
            and
            step5sc_edge_touches_profile(
                et
            )
        ):
            continue

        if et in spec_set:
            out[et] = ei

        if ADD_REVERSE_EDGES:

            rev = reverse_edge_type(
                et
            )

            if (
                profile_mode
                ==
                "no_profile"
                and
                STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE
                and
                step5sc_edge_touches_profile(
                    rev
                )
            ):
                continue

            if rev in spec_set:

                out[rev] = (
                    ei.flip(0)
                    .contiguous()
                )

    return out


def safe_graph_numeric_features(
    g: Dict[str, Any],
    runtime_mode: str,
) -> torch.Tensor:

    md = get_meta(g)

    rp = md.get(
        "step5d_runtime_patch",
        {},
    )

    if not isinstance(
        rp,
        dict,
    ):
        rp = {}

    vals = [
        safe_float(
            md.get(
                "candidate_code_chars",
                md.get(
                    "code_chars",
                    0,
                ),
            )
        ),

        safe_float(
            md.get(
                "reference_code_chars",
                0,
            )
        ),

        safe_float(
            md.get(
                "num_tests",
                md.get(
                    "num_test_nodes",
                    0,
                ),
            )
        ),
    ]

    ev = str(
        rp.get(
            "evidence_class",
            "no_patch",
        )
    )

    if runtime_mode == "none":

        vals += [
            0.0,
            0.0,
            0.0,
            0.0,
        ]

    elif runtime_mode == "full":

        vals += [
            (
                0.0
                if DROP_PATCH_PRESENCE
                else safe_float(
                    rp.get(
                        "present",
                        0,
                    )
                )
            ),

            safe_float(
                rp.get(
                    "evidence_weight",
                    0,
                )
            ),

            float(
                ev
                ==
                "trusted_strong_negative"
            ),

            float(
                ev
                ==
                "trusted_weak_public_pass"
            ),
        ]

    elif runtime_mode == "strong_only":

        vals += [
            0.0,

            (
                safe_float(
                    rp.get(
                        "evidence_weight",
                        0,
                    )
                )
                if
                ev
                ==
                "trusted_strong_negative"
                else
                0.0
            ),

            float(
                ev
                ==
                "trusted_strong_negative"
            ),

            0.0,
        ]

    else:

        raise ValueError(
            f"unknown runtime_mode={runtime_mode}"
        )

    return torch.tensor(
        vals,
        dtype=torch.float32,
    )


def preprocess_graph(
    g: Dict[str, Any],
    spec: GraphSpec,
    runtime_mode: str = "full",
    profile_mode: str = "profile",
) -> Dict[str, Any]:

    return {
        "node_features":
            extract_node_features(
                g,
                spec,
                runtime_mode,
                profile_mode,
            ),

        "edge_index":
            extract_edge_index(
                g,
                spec,
                profile_mode,
            ),

        "numeric_features":
            safe_graph_numeric_features(
                g,
                runtime_mode,
            ),
    }


__all__ = [
    "ADD_REVERSE_EDGES",
    "DROP_PATCH_PRESENCE",
    "DROP_SUSPICIOUS_NODE_KEYS",
    "STEP5SC_PROFILE_FEATURE_NAMES",
    "GraphSpec",
    "align_node_tensor",
    "extract_edge_index",
    "extract_node_features",
    "preprocess_graph",
    "reverse_edge_type",
    "safe_graph_numeric_features",
    "step5sc_mask_runtime_profile_features",
]
