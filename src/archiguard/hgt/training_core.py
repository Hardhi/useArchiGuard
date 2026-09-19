"""
Mechanically extracted ArchiGuard V76 preprocessing/evaluation core.

Source:
/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v76_step5s_c_clean_masked_runtime_single_seed/step5s_c_clean_masked_runtime_hgt_trainer.py

Source SHA256:
d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8

This file is produced through AST dependency closure from the exact historical
V76 trainer. It is intentionally not a conceptual reimplementation.
"""

import hashlib
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
import torch


DROP_PATCH_PRESENCE = os.environ.get("DROP_PATCH_PRESENCE", "true").lower() in {"1", "true", "yes", "y"}


DROP_SUSPICIOUS_NODE_KEYS = os.environ.get("DROP_SUSPICIOUS_NODE_KEYS", "true").lower() in {"1", "true", "yes", "y"}


ADD_REVERSE_EDGES = os.environ.get("ADD_REVERSE_EDGES", "true").lower() in {"1", "true", "yes", "y"}


THRESHOLD_MIN = float(os.environ.get("THRESHOLD_MIN", "0.05"))


THRESHOLD_MAX = float(os.environ.get("THRESHOLD_MAX", "0.95"))


THRESHOLD_STEP = float(os.environ.get("THRESHOLD_STEP", "0.01"))


SUSPICIOUS_SUBSTRINGS = [
    "accepted", "incorrect", "buggy", "fixed", "mutated", "reference_solution",
    "wrong_answer", "hidden_failure", "failure_type", "correctness", "robustness",
    "label", "band", "dataset", "pair_source", "candidate_role", "reference_role",
    "role",
]


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or x == "":
            return default
        if torch.is_tensor(x):
            if x.numel() == 1:
                return float(x.detach().cpu().item())
            return default
        return float(str(x))
    except Exception:
        return default


def label_to_int(x: Any, default: int = -999) -> int:
    if x is None:
        return default
    if torch.is_tensor(x):
        if x.numel() == 1:
            return int(x.detach().cpu().item())
        return default
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return int(x)
    s = str(x).strip()
    m = re.match(r"tensor\(\s*([-+]?\d+(?:\.\d+)?)", s)
    if m:
        return int(float(m.group(1)))
    try:
        return int(float(s))
    except Exception:
        return default


def y_binary_from_label(y: int) -> int:
    if y == 0:
        return 0
    if y == 2:
        return 1
    raise ValueError(f"binary correctness expects labels 0/2, got {y}")


def sanitize_name(x: Any) -> str:
    s = str(x)
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    if not s:
        s = "empty"
    if s[0].isdigit():
        s = "_" + s
    if len(s) > 80:
        h = hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:10]
        s = s[:60] + "_" + h
    return s


def get_meta(g: Dict[str, Any]) -> Dict[str, Any]:
    md = g.get("metadata", {})
    return md if isinstance(md, dict) else {}


def get_labels(g: Dict[str, Any]) -> Dict[str, Any]:
    lab = g.get("labels", {})
    return lab if isinstance(lab, dict) else {}


def get_correctness_label(g: Dict[str, Any]) -> int:
    return label_to_int(get_labels(g).get("correctness_label"))


def get_robustness_label(g: Dict[str, Any]) -> int:
    y = label_to_int(get_labels(g).get("robustness_label"), default=1)
    return y if y in {0, 1, 2} else 1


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


STEP5SC_PROFILE_INDEX = {name: i for i, name in enumerate(STEP5SC_PROFILE_FEATURE_NAMES)}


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


STEP5SC_STRONG_FLAG_COL = STEP5SC_PROFILE_INDEX["ev_strong_negative"]


STEP5SC_WEIGHT_COL = STEP5SC_PROFILE_INDEX["runtime_evidence_weight"]


STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE = True


def step5sc_zero_cols(t, cols):
    if t is None or t.numel() == 0:
        return t
    out = t.clone()
    width = out.shape[-1]
    for c in cols:
        if 0 <= c < width:
            out[:, c] = 0.0
    return out


def step5sc_mask_runtime_profile_features(t, runtime_mode: str, profile_mode: str = "profile"):
    """
    Clean policy:
      - source columns are always zeroed.
      - full:
          keep runtime/compile/backend/evidence signals, but no source shortcut.
      - strong_only:
          keep only trusted strong-negative signal and its weight.
          weak_public_pass / no_patch / runtime_present / compile/backend are removed.
      - none:
          remove all runtime/compile/backend/evidence columns.
          keep only structural statistics and code/test size statistics.
      - no_profile:
          returns zero-node tensor; profile node has no message passing/readout signal.
    """
    if t is None:
        return t

    if profile_mode == "no_profile":
        return torch.zeros(0, t.shape[-1], dtype=torch.float32)

    out = t.float().clone()

    # Always remove source shortcut.
    out = step5sc_zero_cols(out, STEP5SC_SOURCE_SHORTCUT_COLS)

    if runtime_mode == "full":
        return out

    if runtime_mode == "strong_only":
        # Save strong flag and weight before zeroing runtime group.
        width = out.shape[-1]
        strong_flag = None
        strong_weight = None
        if STEP5SC_STRONG_FLAG_COL < width:
            strong_flag = out[:, STEP5SC_STRONG_FLAG_COL].clone()
        if STEP5SC_WEIGHT_COL < width:
            strong_weight = out[:, STEP5SC_WEIGHT_COL].clone()

        out = step5sc_zero_cols(out, STEP5SC_RUNTIME_SIGNAL_COLS)

        if strong_flag is not None and STEP5SC_STRONG_FLAG_COL < width:
            out[:, STEP5SC_STRONG_FLAG_COL] = strong_flag
        if strong_weight is not None and STEP5SC_WEIGHT_COL < width:
            if strong_flag is not None:
                out[:, STEP5SC_WEIGHT_COL] = strong_weight * strong_flag
            else:
                out[:, STEP5SC_WEIGHT_COL] = strong_weight

        return out

    if runtime_mode == "none":
        out = step5sc_zero_cols(out, STEP5SC_RUNTIME_SIGNAL_COLS)
        return out

    raise ValueError(f"unknown runtime_mode={runtime_mode}")


def step5sc_edge_touches_profile(et):
    try:
        return et[0] == STEP5SC_PROFILE_NODE or et[2] == STEP5SC_PROFILE_NODE
    except Exception:
        return False


def suspicious_key(k: str) -> bool:
    kl = str(k).lower()
    return any(s in kl for s in SUSPICIOUS_SUBSTRINGS)


def as_tensor(x: Any) -> Optional[torch.Tensor]:
    try:
        t = x if torch.is_tensor(x) else torch.tensor(x)
        t = t.detach().cpu().float()
        if t.numel() == 0:
            return None
        if t.dim() == 1:
            t = t.view(1, -1)
        if t.dim() > 2:
            t = t.view(t.shape[0], -1)
        return t
    except Exception:
        return None


def as_edge_index(x: Any) -> Optional[torch.Tensor]:
    try:
        t = x if torch.is_tensor(x) else torch.tensor(x)
        t = t.detach().cpu().long()
        if t.numel() == 0:
            return torch.zeros(2, 0, dtype=torch.long)
        if t.dim() != 2:
            return None
        if t.shape[0] == 2:
            return t
        if t.shape[1] == 2:
            return t.t().contiguous()
        return None
    except Exception:
        return None


def runtime_evidence_class(g: Dict[str, Any]) -> str:
    rp = get_meta(g).get("step5d_runtime_patch", {})
    if not isinstance(rp, dict):
        return "no_patch"
    return str(rp.get("evidence_class", "no_patch"))


def should_keep_runtime(g: Dict[str, Any], runtime_mode: str) -> bool:
    if runtime_mode == "none":
        return False
    if runtime_mode == "full":
        return True
    if runtime_mode == "strong_only":
        return runtime_evidence_class(g) == "trusted_strong_negative"
    raise ValueError(f"unknown runtime_mode={runtime_mode}")


def align_node_tensor(t: torch.Tensor, dim: int) -> torch.Tensor:
    if t.shape[-1] > dim:
        return t[:, :dim]
    if t.shape[-1] < dim:
        return torch.cat([t, torch.zeros(t.shape[0], dim - t.shape[-1])], dim=-1)
    return t


def parse_edge_key(k: Any) -> Tuple[str, str, str]:
    if isinstance(k, (tuple, list)) and len(k) == 3:
        return str(k[0]), str(k[1]), str(k[2])
    s = str(k)
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 3:
            return str(parts[0]), "|".join(parts[1:-1]), str(parts[-1])
    if "__" in s:
        parts = s.split("__")
        if len(parts) >= 3:
            return str(parts[0]), "__".join(parts[1:-1]), str(parts[-1])
    # Unknown edge key. Keep it but it will likely be skipped if src/dst node types do not exist.
    return "unknown_src", sanitize_name(s), "unknown_dst"


def edge_key_to_str(et: Tuple[str, str, str]) -> str:
    return f"{et[0]}|{et[1]}|{et[2]}"


def reverse_edge_type(et: Tuple[str, str, str]) -> Tuple[str, str, str]:
    return et[2], f"rev_{et[1]}", et[0]


def edge_module_name(et: Tuple[str, str, str]) -> str:
    return sanitize_name(edge_key_to_str(et))


class GraphSpec:
    def __init__(self, graphs: List[Dict[str, Any]]):
        node_dims: Dict[str, int] = {}
        dropped_nodes = set()
        edge_types = set()

        for g in graphs:
            nf = g.get("node_features", {})
            if isinstance(nf, dict):
                for k, v in nf.items():
                    nt = str(k)
                    if DROP_SUSPICIOUS_NODE_KEYS and suspicious_key(nt):
                        dropped_nodes.add(nt)
                        continue
                    t = as_tensor(v)
                    if t is not None:
                        node_dims[nt] = max(node_dims.get(nt, 0), int(t.shape[-1]))

            ei = g.get("edge_index", {})
            if isinstance(ei, dict):
                for k, v in ei.items():
                    et = parse_edge_key(k)
                    t = as_edge_index(v)
                    if t is None:
                        continue
                    edge_types.add(et)
                    if ADD_REVERSE_EDGES:
                        edge_types.add(reverse_edge_type(et))

        self.node_types = sorted(node_dims.keys())
        self.node_dims = node_dims
        self.edge_types = sorted(edge_types, key=edge_key_to_str)
        self.edge_to_name = {edge_key_to_str(et): edge_module_name(et) for et in self.edge_types}
        self.dropped_suspicious_node_keys = sorted(dropped_nodes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_types": self.node_types,
            "node_dims": self.node_dims,
            "edge_types": [edge_key_to_str(et) for et in self.edge_types],
            "num_edge_types": len(self.edge_types),
            "edge_to_name": self.edge_to_name,
            "dropped_suspicious_node_keys": self.dropped_suspicious_node_keys,
        }


def extract_node_features(
    g: Dict[str, Any],
    spec: GraphSpec,
    runtime_mode: str,
    profile_mode: str = "profile",
) -> Dict[str, torch.Tensor]:
    nf = g.get("node_features", {})
    out: Dict[str, torch.Tensor] = {}

    for nt in spec.node_types:
        if nt == "runtime_patch" and not should_keep_runtime(g, runtime_mode):
            # Treat old runtime_patch evidence as absent.
            out[nt] = torch.zeros(0, spec.node_dims[nt], dtype=torch.float32)
            continue

        t = None
        if isinstance(nf, dict) and nt in nf:
            t = as_tensor(nf.get(nt))

        if t is None:
            out[nt] = torch.zeros(0, spec.node_dims[nt], dtype=torch.float32)
            continue

        t = align_node_tensor(t, spec.node_dims[nt])

        if nt == "runtime_patch":
            if DROP_PATCH_PRESENCE and t.shape[-1] > 0:
                t = t.clone()
                t[:, 0] = 0.0

        if nt == STEP5SC_PROFILE_NODE:
            t = step5sc_mask_runtime_profile_features(
                t=t,
                runtime_mode=runtime_mode,
                profile_mode=profile_mode,
            )

        out[nt] = t.float()

    return out


def extract_edge_index(
    g: Dict[str, Any],
    spec: GraphSpec,
    profile_mode: str = "profile",
) -> Dict[Tuple[str, str, str], torch.Tensor]:
    raw = g.get("edge_index", {})
    out: Dict[Tuple[str, str, str], torch.Tensor] = {}

    if not isinstance(raw, dict):
        return out

    spec_set = set(spec.edge_types)
    for k, v in raw.items():
        et = parse_edge_key(k)
        ei = as_edge_index(v)
        if ei is None:
            continue

        if profile_mode == "no_profile" and STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE and step5sc_edge_touches_profile(et):
            continue

        if et in spec_set:
            out[et] = ei

        if ADD_REVERSE_EDGES:
            rev = reverse_edge_type(et)
            if profile_mode == "no_profile" and STEP5SC_SKIP_PROFILE_EDGES_WHEN_NO_PROFILE and step5sc_edge_touches_profile(rev):
                continue
            if rev in spec_set:
                out[rev] = ei.flip(0).contiguous()

    return out


def safe_graph_numeric_features(g: Dict[str, Any], runtime_mode: str) -> torch.Tensor:
    md = get_meta(g)
    rp = md.get("step5d_runtime_patch", {})
    if not isinstance(rp, dict):
        rp = {}

    vals = [
        safe_float(md.get("candidate_code_chars", md.get("code_chars", 0))),
        safe_float(md.get("reference_code_chars", 0)),
        safe_float(md.get("num_tests", md.get("num_test_nodes", 0))),
    ]

    ev = str(rp.get("evidence_class", "no_patch"))
    if runtime_mode == "none":
        vals += [0.0, 0.0, 0.0, 0.0]
    elif runtime_mode == "full":
        vals += [
            0.0 if DROP_PATCH_PRESENCE else safe_float(rp.get("present", 0)),
            safe_float(rp.get("evidence_weight", 0)),
            float(ev == "trusted_strong_negative"),
            float(ev == "trusted_weak_public_pass"),
        ]
    elif runtime_mode == "strong_only":
        vals += [
            0.0,
            safe_float(rp.get("evidence_weight", 0)) if ev == "trusted_strong_negative" else 0.0,
            float(ev == "trusted_strong_negative"),
            0.0,
        ]
    else:
        raise ValueError(f"unknown runtime_mode={runtime_mode}")

    return torch.tensor(vals, dtype=torch.float32)


def threshold_candidates() -> List[float]:
    xs = []
    t = THRESHOLD_MIN
    while t <= THRESHOLD_MAX + 1e-9:
        xs.append(round(t, 6))
        t += THRESHOLD_STEP
    return xs


def predict_labels_from_probs(p_high: List[float], threshold: float) -> List[int]:
    return [2 if p >= threshold else 0 for p in p_high]


def basic_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    n = len(y_true)
    low_total = sum(1 for y in y_true if y == 0)
    high_total = sum(1 for y in y_true if y == 2)
    false_high = sum(1 for t, p in zip(y_true, y_pred) if t != 2 and p == 2)
    false_low = sum(1 for t, p in zip(y_true, y_pred) if t == 2 and p != 2)
    tp_low = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    tp_high = sum(1 for t, p in zip(y_true, y_pred) if t == 2 and p == 2)

    def f1(c: int) -> float:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

    return {
        "n": n,
        "acc": sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, n),
        "macro_f1": (f1(0) + f1(2)) / 2,
        "f1_low": f1(0),
        "f1_high": f1(2),
        "balanced_acc": ((tp_low / max(1, low_total)) + (tp_high / max(1, high_total))) / 2,
        "false_high": false_high,
        "false_low": false_low,
        "false_high_rate": false_high / max(1, low_total),
        "false_low_rate": false_low / max(1, high_total),
        "recall_low": tp_low / max(1, low_total),
        "recall_high": tp_high / max(1, high_total),
        "true_low": low_total,
        "true_high": high_total,
        "pred_low": sum(1 for p in y_pred if p == 0),
        "pred_high": sum(1 for p in y_pred if p == 2),
    }


def subset_metrics(rows: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    y = [label_to_int(r["y_true_correctness"]) for r in rows]
    p = [safe_float(r["p_correctness_high"]) for r in rows]
    return basic_metrics(y, predict_labels_from_probs(p, threshold))


def metrics_from_rows(rows: List[Dict[str, Any]], threshold: float, selection_mode: str) -> Dict[str, Any]:
    y = [label_to_int(r["y_true_correctness"]) for r in rows]
    p = [safe_float(r["p_correctness_high"]) for r in rows]
    pred = predict_labels_from_probs(p, threshold)

    for r, yp in zip(rows, pred):
        r["y_pred_correctness"] = yp
        r["threshold"] = threshold
        r["correct"] = int(label_to_int(r["y_true_correctness"]) == yp)
        r["false_high"] = int(label_to_int(r["y_true_correctness"]) != 2 and yp == 2)
        r["false_low"] = int(label_to_int(r["y_true_correctness"]) == 2 and yp != 2)

    m = basic_metrics(y, pred)
    m["threshold"] = threshold
    m["selection_mode"] = selection_mode

    slice_defs = {
        "subset_code_contests": lambda r: str(r.get("candidate_dataset")) == "code_contests",
        "subset_fixeval": lambda r: str(r.get("candidate_dataset")) == "fixeval",
        "subset_apps": lambda r: str(r.get("candidate_dataset")) in {"apps", "apps_mutant"},
        "subset_patch_present": lambda r: str(r.get("runtime_patch_present")) == "1",
        "subset_strong_negative": lambda r: str(r.get("runtime_evidence_class")) == "trusted_strong_negative",
        "subset_weak_public_pass": lambda r: str(r.get("runtime_evidence_class")) == "trusted_weak_public_pass",
        "subset_no_patch": lambda r: str(r.get("runtime_patch_present")) != "1",
    }
    for name, fn in slice_defs.items():
        items = [r for r in rows if fn(r)]
        if items:
            m[name] = subset_metrics(items, threshold)

    m["selection_score"] = selection_score(m, selection_mode)
    return m


def selection_score(m: Dict[str, Any], selection_mode: str) -> float:
    if selection_mode == "performance":
        return 0.70 * m["macro_f1"] + 0.30 * m["balanced_acc"]
    if selection_mode == "safety":
        return 0.50 * m["recall_low"] + 0.25 * m["macro_f1"] + 0.25 * m["balanced_acc"]
    if selection_mode == "source_balanced":
        cc = m.get("subset_code_contests", {})
        cc_f1 = cc.get("macro_f1", m["macro_f1"]) if isinstance(cc, dict) else m["macro_f1"]
        return 0.45 * m["macro_f1"] + 0.30 * cc_f1 + 0.15 * m["recall_low"] + 0.10 * m["recall_high"]
    if selection_mode == "balanced":
        return 0.40 * m["macro_f1"] + 0.30 * m["recall_low"] + 0.30 * m["recall_high"]
    return m["macro_f1"]


def tune_threshold(rows: List[Dict[str, Any]], selection_mode: str) -> Tuple[float, Dict[str, Any]]:
    best_t, best_m, best_s = 0.5, None, -1e18
    for t in threshold_candidates():
        m = metrics_from_rows([dict(r) for r in rows], t, selection_mode)
        s = selection_score(m, selection_mode)
        if s > best_s:
            best_t, best_m, best_s = t, m, s
    assert best_m is not None
    return best_t, best_m
