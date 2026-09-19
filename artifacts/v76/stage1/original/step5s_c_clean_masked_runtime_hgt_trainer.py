#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 5G-B: HGT Pair-Contrast WRSG Encoder.

Motivation:
  The MLP / pooled-feature line has been systematically audited:
    - Step 5E/v35 reproduced leakage-safe MLP macro-F1≈0.8022.
    - Step 5G-A showed source weighting gives only small CodeContests gains with global trade-offs.
    - Step 5G-A-FIX ruled out feature-crop as the cause.
    - Step 5G-A-FIX-v2 found the best MLP operating point:
        strong-only runtime, macro-F1≈0.8044, CodeContests F1≈0.5829.
  The remaining bottleneck is that pooled MLP does not use typed WRSG edges or message passing.

This experiment trains a lightweight HGT/R-GCN-style heterogeneous message-passing encoder
directly over WRSG node types and typed edges.

No-leakage policy:
  - candidate_role / failure_type / pair_source / dataset are NOT used as input features.
  - They are used only for slice reporting and optional validation operating-point scoring.
  - Step 5F test hard manifests are NOT used for training.
  - Runtime default is strong_only:
      trusted_strong_negative is retained as negative runtime evidence;
      trusted_weak_public_pass is treated as uncertain and removed from runtime features.

Inputs:
  /home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/
    v25_step5d_patch_merged_pair_contrast_wrsg/
      step5d_patch_merged_graphs_train.pt
      step5d_patch_merged_graphs_val.pt
      step5d_patch_merged_graphs_test.pt

Outputs:
  /home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/
    v37_step5g_b_hgt_pair_contrast_wrsg/
      step5g_b_hgt_results_by_seed.csv
      step5g_b_hgt_results_aggregate.csv
      step5g_b_hgt_ensemble_results.csv
      step5g_b_hgt_train_summary.json

Recommended run:
  MODE=all SEEDS=42,43,44 RESUME_COMPLETED=true CLEAN_OUTPUT_ON_RUN=false \
  MAX_EPOCHS=50 PATIENCE=8 BATCH_SIZE=48 HIDDEN_DIM=128 HGT_LAYERS=2 \
  python step5g_b_hgt_pair_contrast_wrsg.py

Quick smoke run:
  MODE=all SEEDS=42 MAX_EPOCHS=3 VARIANT_SET=quick \
  LIMIT_TRAIN=1000 LIMIT_VAL=300 LIMIT_TEST=300 \
  python step5g_b_hgt_pair_contrast_wrsg.py

Aggregate only:
  MODE=all AGGREGATE_ONLY=true SEEDS=42,43,44 \
  python step5g_b_hgt_pair_contrast_wrsg.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import torch
# ======================================================================================
# STEP 5S-C PATCH: env graph dir + shape-compatible model-only warm start
# ======================================================================================

import os as _step5sc_os

_STEP5SC_WARM_START_MODEL = _step5sc_os.environ.get("STEP5SC_WARM_START_MODEL", "")
_STEP5SC_ENABLE_WARM_START = _step5sc_os.environ.get("STEP5SC_ENABLE_WARM_START", "true").lower() in {"1", "true", "yes", "y"}

def step5sc_extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ["model_state_dict", "model_state", "state_dict", "model"]:
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        if obj and all(isinstance(k, str) for k in obj.keys()):
            return obj
    return None

def step5sc_strip_module_prefix(sd):
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

def step5sc_model_setup(model):
    """
    v75 had a global one-time guard. That made only the first model in a multi-variant run
    warm-started. v76 intentionally tries warm start for every newly constructed model.
    """
    if not _STEP5SC_ENABLE_WARM_START:
        print("[STEP5S-C-WARMSTART] disabled", flush=True)
        return model

    if not _STEP5SC_WARM_START_MODEL or not _step5sc_os.path.exists(_STEP5SC_WARM_START_MODEL):
        print(f"[STEP5S-C-WARMSTART] missing={_STEP5SC_WARM_START_MODEL}", flush=True)
        return model

    try:
        try:
            ckpt = torch.load(_STEP5SC_WARM_START_MODEL, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(_STEP5SC_WARM_START_MODEL, map_location="cpu")

        sd = step5sc_extract_state_dict(ckpt)
        if sd is None:
            print("[STEP5S-C-WARMSTART] no state dict", flush=True)
            return model

        sd = step5sc_strip_module_prefix(sd)
        cur = model.state_dict()

        compatible = {}
        skipped_shape = []
        skipped_missing = []

        for k, v in sd.items():
            if k not in cur:
                skipped_missing.append(k)
                continue
            if hasattr(v, "shape") and hasattr(cur[k], "shape") and tuple(v.shape) == tuple(cur[k].shape):
                compatible[k] = v
            else:
                skipped_shape.append(k)

        ret = model.load_state_dict(compatible, strict=False)

        print(
            "[STEP5S-C-WARMSTART]",
            f"model_only_loaded={_STEP5SC_WARM_START_MODEL}",
            f"compatible={len(compatible)}",
            f"skipped_shape={len(skipped_shape)}",
            f"skipped_missing={len(skipped_missing)}",
            f"missing_after={len(getattr(ret, 'missing_keys', []))}",
            f"unexpected_after={len(getattr(ret, 'unexpected_keys', []))}",
            "optimizer_not_loaded=true scheduler_not_loaded=true",
            flush=True,
        )
    except Exception as e:
        print(f"[STEP5S-C-WARMSTART] failed={repr(e)}", flush=True)

    return model

# Backward-compatible alias because the old trainer calls step5sb_model_setup.
step5sb_model_setup = step5sc_model_setup

# ======================================================================================
# END STEP 5S-C PATCH
# ======================================================================================
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# Config
# =============================================================================

RUN_VERSION = "step5s_c_clean_masked_runtime_hgt_trainer"
MODE = os.environ.get("MODE", "all").strip().lower()
VARIANT_SET = os.environ.get("VARIANT_SET", "core").strip().lower()

BASE_DIR = Path("/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed")

MERGED_GRAPH_DIR = Path(os.environ.get(
    "MERGED_GRAPH_DIR",
    str(BASE_DIR / "v25_step5d_patch_merged_pair_contrast_wrsg")
)).resolve()

OUT_DIR = Path(os.environ.get(
    "OUT_DIR",
    str(BASE_DIR / "v37_step5g_b_hgt_pair_contrast_wrsg")
)).resolve()

SEEDS = [int(x.strip()) for x in os.environ.get("SEEDS", "42,43,44").split(",") if x.strip()]

CLEAN_OUTPUT_ON_RUN = os.environ.get("CLEAN_OUTPUT_ON_RUN", "false").lower() in {"1", "true", "yes", "y"}
RESUME_COMPLETED = os.environ.get("RESUME_COMPLETED", "true").lower() in {"1", "true", "yes", "y"}
FORCE_RERUN_COMPLETED = os.environ.get("FORCE_RERUN_COMPLETED", "false").lower() in {"1", "true", "yes", "y"}
CLEAN_INCOMPLETE_SEED_DIR = os.environ.get("CLEAN_INCOMPLETE_SEED_DIR", "true").lower() in {"1", "true", "yes", "y"}
AGGREGATE_ONLY = os.environ.get("AGGREGATE_ONLY", "false").lower() in {"1", "true", "yes", "y"}
REQUIRE_PREDICTIONS_FOR_COMPLETE = os.environ.get("REQUIRE_PREDICTIONS_FOR_COMPLETE", "true").lower() in {"1", "true", "yes", "y"}

# Resume-v2:
#   Original script skipped only fully completed variant×seed runs.
#   If the server disconnected mid-training, the old behavior could delete the
#   incomplete directory and restart that variant. These flags make training
#   resumable from the latest saved epoch checkpoint.
RESUME_EPOCH_CHECKPOINT = os.environ.get("RESUME_EPOCH_CHECKPOINT", "true").lower() in {"1", "true", "yes", "y"}
SAVE_LATEST_EVERY_EPOCH = os.environ.get("SAVE_LATEST_EVERY_EPOCH", "true").lower() in {"1", "true", "yes", "y"}
BOOTSTRAP_FROM_BEST_IF_NO_LATEST = os.environ.get("BOOTSTRAP_FROM_BEST_IF_NO_LATEST", "true").lower() in {"1", "true", "yes", "y"}
EVAL_BEST_ONLY_IF_NO_LATEST = os.environ.get("EVAL_BEST_ONLY_IF_NO_LATEST", "true").lower() in {"1", "true", "yes", "y"}
FINALIZE_IF_TRAINING_ALREADY_DONE = os.environ.get("FINALIZE_IF_TRAINING_ALREADY_DONE", "true").lower() in {"1", "true", "yes", "y"}

STRICT_NO_CODECRITIC = os.environ.get("STRICT_NO_CODECRITIC", "true").lower() in {"1", "true", "yes", "y"}
ALLOW_LEGACY_OUTPUT_DIR = os.environ.get("ALLOW_LEGACY_OUTPUT_DIR", "false").lower() in {"1", "true", "yes", "y"}

MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "50"))
PATIENCE = int(os.environ.get("PATIENCE", "8"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "48"))
HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", "128"))
HGT_LAYERS = int(os.environ.get("HGT_LAYERS", "2"))
MLP_LAYERS = int(os.environ.get("MLP_LAYERS", "2"))
DROPOUT = float(os.environ.get("DROPOUT", "0.20"))
LR = float(os.environ.get("LR", "7e-4"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP = float(os.environ.get("GRAD_CLIP", "1.0"))
ROBUSTNESS_LOSS_WEIGHT = float(os.environ.get("ROBUSTNESS_LOSS_WEIGHT", "0.20"))
CONTRASTIVE_LOSS_WEIGHT = float(os.environ.get("CONTRASTIVE_LOSS_WEIGHT", "0.00"))

FORCE_CPU = os.environ.get("FORCE_CPU", "false").lower() in {"1", "true", "yes", "y"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu")

LIMIT_TRAIN = int(os.environ.get("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.environ.get("LIMIT_VAL", "0"))
LIMIT_TEST = int(os.environ.get("LIMIT_TEST", "0"))

DROP_PATCH_PRESENCE = os.environ.get("DROP_PATCH_PRESENCE", "true").lower() in {"1", "true", "yes", "y"}
DROP_SUSPICIOUS_NODE_KEYS = os.environ.get("DROP_SUSPICIOUS_NODE_KEYS", "true").lower() in {"1", "true", "yes", "y"}
ADD_REVERSE_EDGES = os.environ.get("ADD_REVERSE_EDGES", "true").lower() in {"1", "true", "yes", "y"}
ADD_SELF_LOOPS_AS_SELF_LINEAR = os.environ.get("ADD_SELF_LOOPS_AS_SELF_LINEAR", "true").lower() in {"1", "true", "yes", "y"}

THRESHOLD_MIN = float(os.environ.get("THRESHOLD_MIN", "0.05"))
THRESHOLD_MAX = float(os.environ.get("THRESHOLD_MAX", "0.95"))
THRESHOLD_STEP = float(os.environ.get("THRESHOLD_STEP", "0.01"))

SUSPICIOUS_SUBSTRINGS = [
    "accepted", "incorrect", "buggy", "fixed", "mutated", "reference_solution",
    "wrong_answer", "hidden_failure", "failure_type", "correctness", "robustness",
    "label", "band", "dataset", "pair_source", "candidate_role", "reference_role",
    "role",
]

LEGACY_OUTPUT_MARKERS = [
    "v9_runtime_pair_contrast_eval_wrsg", "v10_runtime_pair_contrast_code_eval_head",
    "v11_runtime_fixed_pair_contrast_eval_wrsg", "v12_runtime_fixed_pair_contrast_head",
    "v13_runtime_compileaware_pair_contrast_eval_wrsg", "v14_runtime_compileaware_pair_contrast_head",
    "v15_runtime_clean_compileaware_pair_contrast_eval_wrsg", "v16_runtime_clean_compileaware_pair_contrast_head",
    "v17_runtime_cpu_safe_no_pollution_pair_contrast_eval_wrsg", "v18_runtime_cpu_safe_no_pollution_head",
    "v19_runtime_v6_selection_gating_pair_contrast_eval_wrsg", "v20_runtime_v6_selection_gating_head",
    "v21_step5c_codecontests_cpp_probe", "v22_step5c_v2_resource_safe_cpp_probe",
    "v23_step5c_v3_language_aware_runtime_probe", "v24_step5c_v3_1_trusted_cpp_python_runtime_audit",
    "v26_step5d_patch_merged_head", "v27_step5d_fix_v1_labelsafe_patch_merged_head",
    "v31_step5d_fix_v4_1_target_label_inference_head", "v32_step5e_high_f1_binary_threshold_ensemble",
    "v33_step5f_error_audit_hard_mining", "v34_step5g_a_codecontests_weighted_training",
    "v35_step5g_a_fix_parity_crop_audit", "v36_step5g_a_fix_v2_sanity_ablation",
]


# =============================================================================
# Basic utilities
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_jsonable(x: Any) -> Any:
    if x is None:
        return None
    if torch.is_tensor(x):
        if x.numel() == 1:
            return x.detach().cpu().item()
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_jsonable(v) for v in x]
    if isinstance(x, tuple):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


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


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or x == "":
            return default
        if torch.is_tensor(x):
            if x.numel() == 1:
                return int(x.detach().cpu().item())
            return default
        return int(float(str(x)))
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


def get_sample_id(g: Dict[str, Any]) -> str:
    return str(g.get("sample_id", get_meta(g).get("sample_id", "")))


def get_reference_sample_id(g: Dict[str, Any]) -> str:
    return str(g.get("reference_sample_id", get_meta(g).get("reference_sample_id", "")))


def sample_key(g: Dict[str, Any]) -> str:
    sid = get_sample_id(g)
    rid = get_reference_sample_id(g)
    return f"{sid}|||{rid}" if rid else sid


# =============================================================================
# Paths / sanity
# =============================================================================

def path_s(p: Path) -> str:
    return str(Path(p).resolve())


def is_legacy_output_dir(p: Path) -> bool:
    s = path_s(p)
    return any(marker in s for marker in LEGACY_OUTPUT_MARKERS)


def graph_paths() -> Dict[str, Path]:
    return {
        "train": MERGED_GRAPH_DIR / "step5d_patch_merged_graphs_train.pt",
        "val": MERGED_GRAPH_DIR / "step5d_patch_merged_graphs_val.pt",
        "test": MERGED_GRAPH_DIR / "step5d_patch_merged_graphs_test.pt",
    }


def preflight() -> Dict[str, Any]:
    report = {
        "run_version": RUN_VERSION,
        "mode": MODE,
        "variant_set": VARIANT_SET,
        "seeds": SEEDS,
        "merged_graph_dir": path_s(MERGED_GRAPH_DIR),
        "out_dir": path_s(OUT_DIR),
        "device": str(DEVICE),
        "limits": {"train": LIMIT_TRAIN, "val": LIMIT_VAL, "test": LIMIT_TEST},
        "train_config": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "hidden_dim": HIDDEN_DIM,
            "hgt_layers": HGT_LAYERS,
            "mlp_layers": MLP_LAYERS,
            "dropout": DROPOUT,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "robustness_loss_weight": ROBUSTNESS_LOSS_WEIGHT,
            "contrastive_loss_weight": CONTRASTIVE_LOSS_WEIGHT,
        },
        "graph_policy": {
            "drop_patch_presence": DROP_PATCH_PRESENCE,
            "drop_suspicious_node_keys": DROP_SUSPICIOUS_NODE_KEYS,
            "add_reverse_edges": ADD_REVERSE_EDGES,
            "self_linear": ADD_SELF_LOOPS_AS_SELF_LINEAR,
            "runtime_default": "strong_only",
        },
        "no_leakage_policy": {
            "candidate_role_failure_type_pair_source_dataset_as_input": False,
            "test_hard_manifest_used_for_training": False,
            "metadata_used_for_slice_reporting_only": True,
            "step5s_profile_source_columns_zeroed": True,
            "step5s_profile_runtime_masked_by_runtime_mode": True,
            "graphspec_train_only": True,
        },
    }

    if STRICT_NO_CODECRITIC:
        joined = " ".join([path_s(MERGED_GRAPH_DIR), path_s(OUT_DIR)]).lower()
        if "codecriticbench" in joined:
            raise RuntimeError("Potential CodeCriticBench contamination detected in path.")

    if not ALLOW_LEGACY_OUTPUT_DIR and is_legacy_output_dir(OUT_DIR):
        raise RuntimeError(f"Output directory pollution risk: {OUT_DIR}. Use a fresh v37+ output dir.")

    for split, p in graph_paths().items():
        if not p.exists():
            raise FileNotFoundError(f"Missing graph file for {split}: {p}")

    return report


def apply_limit(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit and limit > 0:
        return rows[:limit]
    return rows


def load_graphs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = graph_paths()
    train = apply_limit(torch_load(p["train"]), LIMIT_TRAIN)
    val = apply_limit(torch_load(p["val"]), LIMIT_VAL)
    test = apply_limit(torch_load(p["test"]), LIMIT_TEST)
    return train, val, test


def graph_counts(graphs: List[Dict[str, Any]]) -> Dict[str, Any]:
    correctness = [get_correctness_label(g) for g in graphs]
    robustness = [get_robustness_label(g) for g in graphs]
    ds, role, ps, ft, patch, ev = [], [], [], [], [], []
    nodes, edges = Counter(), Counter()

    for g in graphs:
        md = get_meta(g)
        lab = get_labels(g)
        rp = md.get("step5d_runtime_patch", {})
        if not isinstance(rp, dict):
            rp = {}
        ds.append(str(md.get("candidate_dataset", "")))
        role.append(str(md.get("candidate_role", "")))
        ps.append(str(g.get("pair_source", md.get("pair_source", ""))))
        ft.append(str(lab.get("failure_type", "")))
        patch.append(str(rp.get("present", 0)))
        ev.append(str(rp.get("evidence_class", "no_patch")))

        nf = g.get("node_features", {})
        if isinstance(nf, dict):
            for k, v in nf.items():
                t = as_tensor(v)
                if t is not None:
                    nodes[str(k)] += int(t.shape[0])

        ei = g.get("edge_index", {})
        if isinstance(ei, dict):
            for k, v in ei.items():
                et = parse_edge_key(k)
                t = as_edge_index(v)
                if t is not None:
                    edges[edge_key_to_str(et)] += int(t.shape[1])

    return {
        "n": len(graphs),
        "correctness": dict(Counter(str(x) for x in correctness)),
        "robustness": dict(Counter(str(x) for x in robustness)),
        "invalid_correctness_count": sum(1 for x in correctness if x not in {0, 2}),
        "invalid_robustness_count": sum(1 for x in robustness if x not in {0, 1, 2}),
        "candidate_dataset": dict(Counter(ds)),
        "candidate_role": dict(Counter(role)),
        "pair_source": dict(Counter(ps)),
        "failure_type": dict(Counter(ft)),
        "runtime_patch_present": dict(Counter(patch)),
        "runtime_evidence_class": dict(Counter(ev)),
        "node_occurrences_top": dict(nodes.most_common(30)),
        "edge_occurrences_top": dict(edges.most_common(30)),
    }


def sanity_check(train_graphs, val_graphs, test_graphs) -> Dict[str, Any]:
    out = {
        "train": graph_counts(train_graphs),
        "val": graph_counts(val_graphs),
        "test": graph_counts(test_graphs),
    }
    print("=" * 100)
    print("STEP 5G-B HGT SANITY")
    print("=" * 100)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("=" * 100)

    for split, info in out.items():
        if info["invalid_correctness_count"] > 0:
            raise RuntimeError(f"{split}: invalid correctness labels: {info}")
        if "0" not in info["correctness"] or "2" not in info["correctness"]:
            raise RuntimeError(f"{split}: expected labels 0 and 2, got {info['correctness']}")
    return out



# =============================================================================
# STEP 5S-C clean runtime-profile feature policy
# =============================================================================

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

# These are source/dataset shortcut columns. They are never allowed as HGT input.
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

# Runtime/evidence/compile/backend columns. These are controlled by runtime_mode.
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


# =============================================================================
# Graph feature utilities
# =============================================================================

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


# =============================================================================
# Dataset
# =============================================================================

class HGTGraphDataset(Dataset):
    def __init__(self, graphs: List[Dict[str, Any]], spec: GraphSpec, runtime_mode: str, profile_mode: str = "profile"):
        self.graphs = graphs
        self.spec = spec
        self.runtime_mode = runtime_mode
        self.profile_mode = profile_mode

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = self.graphs[idx]
        md = get_meta(g)
        lab = get_labels(g)
        rp = md.get("step5d_runtime_patch", {})
        if not isinstance(rp, dict):
            rp = {}

        yc = get_correctness_label(g)
        yr = get_robustness_label(g)

        return {
            "node_features": extract_node_features(g, self.spec, self.runtime_mode, self.profile_mode),
            "edge_index": extract_edge_index(g, self.spec, self.profile_mode),
            "numeric_features": safe_graph_numeric_features(g, self.runtime_mode),
            "y_binary": y_binary_from_label(yc),
            "y_correctness": yc,
            "y_robustness": yr,
            "meta": {
                "sample_id": get_sample_id(g),
                "reference_sample_id": get_reference_sample_id(g),
                "sample_key": sample_key(g),
                "split": g.get("split", md.get("split", "")),
                "candidate_dataset": md.get("candidate_dataset", ""),
                "candidate_role": md.get("candidate_role", ""),
                "pair_source": g.get("pair_source", md.get("pair_source", "")),
                "failure_type": lab.get("failure_type", ""),
                "runtime_patch_present": safe_int(rp.get("present", 0)),
                "runtime_evidence_class": rp.get("evidence_class", "no_patch"),
                "runtime_probe_signal": rp.get("probe_signal", "no_patch"),
                "runtime_evidence_weight": safe_float(rp.get("evidence_weight", 0)),
                "runtime_candidate_language": rp.get("candidate_detected_language", ""),
                "runtime_mode": self.runtime_mode,
                "profile_mode": self.profile_mode,
            },
        }


def collate_graphs(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return batch


# =============================================================================
# HGT model
# =============================================================================

class HGTLayer(nn.Module):
    def __init__(self, spec: GraphSpec, hidden_dim: int, dropout: float):
        super().__init__()
        self.spec = spec
        self.hidden_dim = hidden_dim

        self.self_lin = nn.ModuleDict({
            sanitize_name(nt): nn.Linear(hidden_dim, hidden_dim)
            for nt in spec.node_types
        })

        self.edge_lin = nn.ModuleDict({
            edge_module_name(et): nn.Linear(hidden_dim, hidden_dim)
            for et in spec.edge_types
        })

        self.norm = nn.ModuleDict({
            sanitize_name(nt): nn.LayerNorm(hidden_dim)
            for nt in spec.node_types
        })

        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Dict[str, torch.Tensor], edge_index: Dict[Tuple[str, str, str], torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device

        new_h: Dict[str, torch.Tensor] = {}
        msg_sum: Dict[str, torch.Tensor] = {}
        msg_deg: Dict[str, torch.Tensor] = {}

        for nt in self.spec.node_types:
            x = h.get(nt)
            if x is None or x.numel() == 0:
                new_h[nt] = torch.zeros(0, self.hidden_dim, device=device)
                msg_sum[nt] = torch.zeros(0, self.hidden_dim, device=device)
                msg_deg[nt] = torch.zeros(0, 1, device=device)
            else:
                if ADD_SELF_LOOPS_AS_SELF_LINEAR:
                    base = self.self_lin[sanitize_name(nt)](x)
                else:
                    base = x
                new_h[nt] = base
                msg_sum[nt] = torch.zeros_like(base)
                msg_deg[nt] = torch.zeros(x.shape[0], 1, device=device)

        for et, ei_cpu in edge_index.items():
            src, rel, dst = et
            if src not in h or dst not in h:
                continue
            if src not in self.spec.node_types or dst not in self.spec.node_types:
                continue

            hs = h[src]
            hd = h[dst]
            if hs.numel() == 0 or hd.numel() == 0:
                continue

            ei = ei_cpu.to(device)
            if ei.numel() == 0 or ei.shape[0] != 2:
                continue

            src_idx = ei[0]
            dst_idx = ei[1]
            valid = (src_idx >= 0) & (src_idx < hs.shape[0]) & (dst_idx >= 0) & (dst_idx < hd.shape[0])
            if valid.sum().item() == 0:
                continue
            src_idx = src_idx[valid]
            dst_idx = dst_idx[valid]

            e_name = edge_module_name(et)
            if e_name not in self.edge_lin:
                continue

            msg = self.edge_lin[e_name](hs.index_select(0, src_idx))
            msg_sum[dst].index_add_(0, dst_idx, msg)
            msg_deg[dst].index_add_(0, dst_idx, torch.ones(msg.shape[0], 1, device=device))

        out: Dict[str, torch.Tensor] = {}
        for nt in self.spec.node_types:
            x = new_h[nt]
            if x.numel() == 0:
                out[nt] = x
                continue
            deg = msg_deg[nt].clamp_min(1.0)
            x = x + msg_sum[nt] / deg
            x = self.norm[sanitize_name(nt)](x)
            x = F.gelu(x)
            x = self.dropout(x)
            out[nt] = x

        return out


class HGTPairContrastEncoder(nn.Module):
    def __init__(self, spec: GraphSpec, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.spec = spec
        self.hidden_dim = hidden_dim

        self.node_proj = nn.ModuleDict({
            sanitize_name(nt): nn.Linear(spec.node_dims[nt], hidden_dim)
            for nt in spec.node_types
        })

        self.node_type_embed = nn.ParameterDict({
            sanitize_name(nt): nn.Parameter(torch.zeros(hidden_dim))
            for nt in spec.node_types
        })

        self.layers = nn.ModuleList([
            HGTLayer(spec, hidden_dim, dropout)
            for _ in range(max(1, layers))
        ])

        # mean + max readout per type, plus safe numeric features.
        self.readout_dim = len(spec.node_types) * hidden_dim * 2 + 7

    def encode_graph(self, graph: Dict[str, Any]) -> torch.Tensor:
        device = next(self.parameters()).device
        node_features: Dict[str, torch.Tensor] = graph["node_features"]
        edge_index: Dict[Tuple[str, str, str], torch.Tensor] = graph["edge_index"]

        h: Dict[str, torch.Tensor] = {}
        for nt in self.spec.node_types:
            x = node_features.get(nt)
            if x is None or x.numel() == 0:
                h[nt] = torch.zeros(0, self.hidden_dim, device=device)
            else:
                x = x.to(device)
                z = self.node_proj[sanitize_name(nt)](x)
                z = z + self.node_type_embed[sanitize_name(nt)].view(1, -1)
                h[nt] = F.gelu(z)

        for layer in self.layers:
            h = layer(h, edge_index)

        parts = []
        for nt in self.spec.node_types:
            z = h.get(nt)
            if z is None or z.numel() == 0:
                parts.append(torch.zeros(self.hidden_dim * 2, device=device))
            else:
                mean = z.mean(dim=0)
                mx = z.max(dim=0).values
                parts.append(torch.cat([mean, mx], dim=0))

        num = graph["numeric_features"].to(device).float()
        parts.append(num)

        return torch.cat(parts, dim=0)

    def forward_batch_embeddings(self, batch: List[Dict[str, Any]]) -> torch.Tensor:
        return torch.stack([self.encode_graph(g) for g in batch], dim=0)


class HGTClassifier(nn.Module):
    def __init__(self, spec: GraphSpec):
        super().__init__()
        self.encoder = HGTPairContrastEncoder(spec, HIDDEN_DIM, HGT_LAYERS, DROPOUT)

        mlp: List[nn.Module] = [nn.LayerNorm(self.encoder.readout_dim)]
        d = self.encoder.readout_dim
        for _ in range(max(1, MLP_LAYERS)):
            mlp += [nn.Linear(d, HIDDEN_DIM), nn.GELU(), nn.Dropout(DROPOUT)]
            d = HIDDEN_DIM
        self.mlp = nn.Sequential(*mlp)
        self.binary = nn.Linear(HIDDEN_DIM, 2)
        self.robustness = nn.Linear(HIDDEN_DIM, 3)

    def forward(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        emb = self.encoder.forward_batch_embeddings(batch)
        h = self.mlp(emb)
        return {
            "binary_logits": self.binary(h),
            "robustness_logits": self.robustness(h),
            "embedding": h,
        }


# =============================================================================
# Metrics and loss
# =============================================================================

def class_weights_binary(graphs: List[Dict[str, Any]]) -> torch.Tensor:
    vals = [y_binary_from_label(get_correctness_label(g)) for g in graphs]
    cnt = Counter(vals)
    n = len(vals)
    return torch.tensor([n / max(1, 2 * cnt.get(0, 0)), n / max(1, 2 * cnt.get(1, 0))], dtype=torch.float32)


def class_weights_robustness(graphs: List[Dict[str, Any]]) -> torch.Tensor:
    vals = [get_robustness_label(g) for g in graphs]
    cnt = Counter(vals)
    n = len(vals)
    return torch.tensor([n / max(1, 3 * cnt.get(c, 0)) if cnt.get(c, 0) else 0.0 for c in [0, 1, 2]], dtype=torch.float32)


def batch_labels(batch: List[Dict[str, Any]], key: str, dtype=torch.long) -> torch.Tensor:
    return torch.tensor([g[key] for g in batch], dtype=dtype, device=DEVICE)


def supervised_contrastive_loss(emb: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Optional lightweight contrastive auxiliary.
    # Pull same labels together, push different labels apart.
    if emb.shape[0] < 4:
        return emb.sum() * 0.0
    z = F.normalize(emb, p=2, dim=-1)
    sim = z @ z.t()
    y = y.view(-1, 1)
    same = (y == y.t()).float()
    diff = 1.0 - same
    eye = torch.eye(emb.shape[0], device=emb.device)
    same = same * (1.0 - eye)
    diff = diff * (1.0 - eye)
    pos = (1.0 - sim) * same
    neg = F.relu(sim - 0.1) * diff
    denom = same.sum() + diff.sum()
    if denom.item() <= 0:
        return emb.sum() * 0.0
    return (pos.sum() + neg.sum()) / denom.clamp_min(1.0)


def compute_loss(out: Dict[str, torch.Tensor], batch: List[Dict[str, Any]], bw: torch.Tensor, rw: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    yb = batch_labels(batch, "y_binary")
    yr = batch_labels(batch, "y_robustness")

    lb = F.cross_entropy(out["binary_logits"], yb, weight=bw)
    lr = F.cross_entropy(out["robustness_logits"], yr, weight=rw) if ROBUSTNESS_LOSS_WEIGHT > 0 else out["robustness_logits"].sum() * 0.0
    lc = supervised_contrastive_loss(out["embedding"], yb) if CONTRASTIVE_LOSS_WEIGHT > 0 else out["embedding"].sum() * 0.0

    loss = lb + ROBUSTNESS_LOSS_WEIGHT * lr + CONTRASTIVE_LOSS_WEIGHT * lc
    return loss, {
        "loss": float(loss.detach().cpu()),
        "loss_binary": float(lb.detach().cpu()),
        "loss_robustness": float(lr.detach().cpu()),
        "loss_contrastive": float(lc.detach().cpu()),
    }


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


def robustness_macro_f1(y_true: List[int], y_pred: List[int]) -> float:
    present = sorted(set(y_true) | set(y_pred))
    vals = []
    for c in [0, 1, 2]:
        if c not in present:
            continue
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        vals.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return sum(vals) / max(1, len(vals))


@torch.no_grad()
def predict_rows(model: nn.Module, loader: DataLoader, bw: torch.Tensor, rw: torch.Tensor) -> Tuple[List[Dict[str, Any]], float]:
    model.eval()
    rows = []
    losses = []
    for batch in loader:
        out = model(batch)
        loss, lp = compute_loss(out, batch, bw, rw)
        losses.append(lp["loss"])

        p = torch.softmax(out["binary_logits"], dim=-1).detach().cpu()
        pr = out["robustness_logits"].argmax(-1).detach().cpu().tolist()

        for i, item in enumerate(batch):
            rows.append({
                **item["meta"],
                "y_true_correctness": item["y_correctness"],
                "p_correctness_low": float(p[i, 0]),
                "p_correctness_high": float(p[i, 1]),
                "y_true_robustness": item["y_robustness"],
                "y_pred_robustness": pr[i],
            })

    return rows, sum(losses) / max(1, len(losses))


# =============================================================================
# Variants
# =============================================================================

def make_variant_name(v: Dict[str, Any]) -> str:
    profile_mode = v.get("profile_mode", "profile")
    return (
        f"{v['name']}__profile_{profile_mode}"
        f"__rt_{v['runtime_mode']}__sel_{v['selection_mode']}"
        f"__h{HIDDEN_DIM}_l{HGT_LAYERS}"
    )


def variant_plan() -> List[Dict[str, Any]]:
    """
    v76 single-seed clean ablation.

    Important:
      source columns are always zeroed inside step5s_runtime_profile.
      runtime_mode controls runtime/compile/backend/evidence columns.
      profile_mode controls whether the new profile node/edges are visible at all.
    """
    base = [
        {
            "name": "hgt_full_profile_clean",
            "profile_mode": "profile",
            "runtime_mode": "full",
            "selection_mode": "performance",
            "hypothesis": "Clean profile node with full runtime/compile/backend signals; source shortcut removed.",
        },
        {
            "name": "hgt_strong_profile_clean",
            "profile_mode": "profile",
            "runtime_mode": "strong_only",
            "selection_mode": "performance",
            "hypothesis": "Clean profile node using only trusted strong-negative runtime evidence; weak/no-patch/source removed.",
        },
        {
            "name": "hgt_no_runtime_profile_struct",
            "profile_mode": "profile",
            "runtime_mode": "none",
            "selection_mode": "performance",
            "hypothesis": "Profile node keeps only structural and code/test-size statistics; all runtime/source signals removed.",
        },
        {
            "name": "hgt_no_profile_no_runtime",
            "profile_mode": "no_profile",
            "runtime_mode": "none",
            "selection_mode": "performance",
            "hypothesis": "Strict baseline: profile node and profile edges removed; runtime evidence removed.",
        },
        {
            "name": "hgt_strong_profile_source_balanced",
            "profile_mode": "profile",
            "runtime_mode": "strong_only",
            "selection_mode": "source_balanced",
            "hypothesis": "Strong-only clean profile with source-balanced validation selection.",
        },
        {
            "name": "hgt_strong_profile_safety",
            "profile_mode": "profile",
            "runtime_mode": "strong_only",
            "selection_mode": "safety",
            "hypothesis": "Strong-only clean profile with safety operating point.",
        },
    ]

    if VARIANT_SET == "quick":
        base = [base[1]]
    elif VARIANT_SET == "single_seed_core":
        base = base[:4]
    elif VARIANT_SET == "single_seed_full":
        base = base
    elif VARIANT_SET == "full_only":
        base = [base[0]]
    elif VARIANT_SET == "strong_only":
        base = [base[1]]
    elif VARIANT_SET == "no_runtime_only":
        base = [base[2]]
    elif VARIANT_SET == "no_profile_only":
        base = [base[3]]
    else:
        raise ValueError(
            "VARIANT_SET must be one of: "
            "quick/single_seed_core/single_seed_full/full_only/"
            "strong_only/no_runtime_only/no_profile_only"
        )

    out = []
    for v in base:
        vv = dict(v)
        vv["variant_name"] = make_variant_name(vv)
        out.append(vv)
    return out


# =============================================================================
# Resume / training
# =============================================================================

def expected_dir(variant_name: str, seed: int) -> Path:
    return OUT_DIR / variant_name / f"seed_{seed}"


def complete_result(r: Dict[str, Any], v: Dict[str, Any], seed: int) -> Tuple[bool, str]:
    try:
        if r.get("variant_name") != v["variant_name"]:
            return False, "variant_mismatch"
        if int(r.get("seed", -1)) != int(seed):
            return False, "seed_mismatch"
        if str(r.get("runtime_mode")) != str(v["runtime_mode"]):
            return False, "runtime_mode_mismatch"
        if str(r.get("selection_mode")) != str(v["selection_mode"]):
            return False, "selection_mode_mismatch"
        test = r.get("test", {})
        for k in ["macro_f1", "acc", "false_high", "false_low", "recall_low", "recall_high", "threshold"]:
            if k not in test:
                return False, f"missing_test_{k}"
        if not Path(r.get("paths", {}).get("best_model", "")).exists():
            return False, "missing_best_model"
        if REQUIRE_PREDICTIONS_FOR_COMPLETE:
            if not Path(r.get("paths", {}).get("predictions_test", "")).exists():
                return False, "missing_predictions_test"
            if not Path(r.get("paths", {}).get("predictions_val", "")).exists():
                return False, "missing_predictions_val"
        return True, "complete"
    except Exception as e:
        return False, f"exception:{repr(e)}"


def load_completed(v: Dict[str, Any], seed: int) -> Tuple[Optional[Dict[str, Any]], str]:
    mp = expected_dir(v["variant_name"], seed) / "metrics.json"
    if not mp.exists():
        return None, "missing_metrics"
    try:
        r = read_json(mp)
    except Exception as e:
        return None, f"read_failed:{repr(e)}"
    ok, reason = complete_result(r, v, seed)
    return (r, "complete") if ok else (None, reason)


def make_loader(ds: Dataset, train: bool) -> DataLoader:
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=train, collate_fn=collate_graphs, num_workers=0)



def atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    """Write a torch checkpoint atomically enough for disconnect-prone runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_training_log(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        rows = read_csv(path)
        out = []
        for r in rows:
            rr = dict(r)
            for k in ["epoch", "val_false_high", "val_false_low"]:
                if k in rr:
                    rr[k] = safe_int(rr[k])
            for k in [
                "train_loss", "train_loss_binary", "val_loss", "threshold",
                "val_score", "val_macro_f1", "val_acc", "val_recall_low",
                "val_recall_high", "val_codecontests_f1", "lr", "sec"
            ]:
                if k in rr:
                    rr[k] = safe_float(rr[k])
            out.append(rr)
        return out
    except Exception:
        return []


def latest_checkpoint_path(exp_dir: Path) -> Path:
    return exp_dir / "latest_checkpoint.pt"


def status_path(exp_dir: Path) -> Path:
    return exp_dir / "resume_status.json"


def save_resume_status(exp_dir: Path, status: Dict[str, Any]) -> None:
    status = dict(status)
    status["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(status_path(exp_dir), status)


def save_latest_checkpoint(
    exp_dir: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best: Dict[str, Any],
    bad: int,
    logs: List[Dict[str, Any]],
    v: Dict[str, Any],
    seed: int,
    spec: GraphSpec,
) -> None:
    if not SAVE_LATEST_EVERY_EPOCH:
        return

    ckpt = {
        "checkpoint_type": "latest_epoch",
        "run_version": RUN_VERSION,
        "variant": v,
        "variant_name": v["variant_name"],
        "seed": seed,
        "epoch": int(epoch),
        "next_epoch": int(epoch) + 1,
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
        "best": {
            "score": float(best.get("score", -1e18)),
            "epoch": int(best.get("epoch", -1)),
            "threshold": float(best.get("threshold", 0.5)),
            "path": str(best.get("path", exp_dir / "best_model.pt")),
        },
        "bad": int(bad),
        "logs": logs,
        "graph_spec": spec.to_dict(),
        "hidden_dim": HIDDEN_DIM,
        "hgt_layers": HGT_LAYERS,
        "max_epochs": MAX_EPOCHS,
    }
    atomic_torch_save(ckpt, latest_checkpoint_path(exp_dir))
    save_resume_status(exp_dir, {
        "state": "running",
        "variant_name": v["variant_name"],
        "seed": seed,
        "last_completed_epoch": int(epoch),
        "next_epoch": int(epoch) + 1,
        "best_epoch": int(best.get("epoch", -1)),
        "best_score": float(best.get("score", -1e18)),
        "best_model": str(best.get("path", exp_dir / "best_model.pt")),
        "latest_checkpoint": str(latest_checkpoint_path(exp_dir)),
    })


def try_resume_training_state(
    exp_dir: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: Any,
    v: Dict[str, Any],
    seed: int,
) -> Tuple[int, Dict[str, Any], int, List[Dict[str, Any]], str]:
    """
    Return:
      start_epoch, best, bad, logs, resume_mode

    exact_latest:
      restores model/optimizer/scheduler from latest_checkpoint.pt and continues
      from next_epoch.

    eval_best_only:
      for runs started with the older script, no latest checkpoint exists but
      best_model.pt exists. This mode evaluates best_model.pt and writes
      metrics/predictions without retraining.

    bootstrap_best:
      loads best_model.pt and continues training with a fresh optimizer. Use
      BOOTSTRAP_FROM_BEST_IF_NO_LATEST=true and EVAL_BEST_ONLY_IF_NO_LATEST=false.

    fresh:
      no usable checkpoint; start from epoch 1.
    """
    best = {"score": -1e18, "epoch": -1, "threshold": 0.5, "path": exp_dir / "best_model.pt"}
    logs: List[Dict[str, Any]] = []
    bad = 0
    start_epoch = 1

    latest = latest_checkpoint_path(exp_dir)
    if RESUME_EPOCH_CHECKPOINT and latest.exists():
        try:
            ckpt = torch.load(latest, map_location=DEVICE, weights_only=False)
            if ckpt.get("variant_name") == v["variant_name"] and int(ckpt.get("seed", -999)) == int(seed):
                model.load_state_dict(ckpt["model_state"])
                if ckpt.get("optimizer_state") is not None:
                    opt.load_state_dict(ckpt["optimizer_state"])
                if ckpt.get("scheduler_state") is not None and hasattr(scheduler, "load_state_dict"):
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                b = ckpt.get("best", {})
                best = {
                    "score": safe_float(b.get("score"), -1e18),
                    "epoch": safe_int(b.get("epoch"), -1),
                    "threshold": safe_float(b.get("threshold"), 0.5),
                    "path": Path(str(b.get("path", exp_dir / "best_model.pt"))),
                }
                bad = safe_int(ckpt.get("bad"), 0)
                logs = ckpt.get("logs", [])
                if not isinstance(logs, list):
                    logs = read_training_log(exp_dir / "training_log.csv")
                start_epoch = safe_int(ckpt.get("next_epoch"), safe_int(ckpt.get("epoch"), 0) + 1)
                print(f"[RESUME-EXACT] {v['variant_name']} seed={seed} from epoch {start_epoch} using {latest}")
                return start_epoch, best, bad, logs, "exact_latest"
        except Exception as e:
            print(f"[RESUME-WARN] failed to load latest checkpoint {latest}: {repr(e)}")

    best_model = exp_dir / "best_model.pt"
    log_path = exp_dir / "training_log.csv"
    if best_model.exists():
        try:
            ckpt = torch.load(best_model, map_location=DEVICE, weights_only=False)
            if "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
                logs = read_training_log(log_path)

                if logs:
                    last_epoch = max(safe_int(r.get("epoch"), 0) for r in logs)
                    best_row = max(logs, key=lambda r: safe_float(r.get("val_score"), -1e18))
                    best_epoch = safe_int(best_row.get("epoch"), safe_int(ckpt.get("epoch"), -1))
                    best_score = safe_float(best_row.get("val_score"), safe_float(ckpt.get("val_score"), -1e18))
                    best_threshold = safe_float(best_row.get("threshold"), safe_float(ckpt.get("threshold"), 0.5))
                    bad = max(0, last_epoch - best_epoch)
                else:
                    best_epoch = safe_int(ckpt.get("epoch"), -1)
                    best_score = safe_float(ckpt.get("val_score"), -1e18)
                    best_threshold = safe_float(ckpt.get("threshold"), 0.5)
                    last_epoch = best_epoch if best_epoch > 0 else 0
                    bad = 0

                best = {
                    "score": best_score,
                    "epoch": best_epoch,
                    "threshold": best_threshold,
                    "path": best_model,
                }

                if EVAL_BEST_ONLY_IF_NO_LATEST:
                    print(
                        f"[RESUME-EVAL-ONLY] {v['variant_name']} seed={seed}: "
                        f"best_model exists but no latest checkpoint; will evaluate without retraining."
                    )
                    return MAX_EPOCHS + 1, best, bad, logs, "eval_best_only"

                if BOOTSTRAP_FROM_BEST_IF_NO_LATEST:
                    start_epoch = max(1, last_epoch + 1)
                    print(
                        f"[RESUME-BOOTSTRAP] {v['variant_name']} seed={seed} from best_model; "
                        f"start_epoch={start_epoch}, optimizer is fresh"
                    )
                    return start_epoch, best, bad, logs, "bootstrap_best"

        except Exception as e:
            print(f"[RESUME-WARN] failed to use best_model {best_model}: {repr(e)}")

    return start_epoch, best, bad, logs, "fresh"


def remove_latest_checkpoint_if_done(exp_dir: Path) -> None:
    # Keep latest checkpoint by default because it is useful for auditing.
    # To reclaim disk manually, delete latest_checkpoint.pt after confirming metrics.json exists.
    save_resume_status(exp_dir, {
        "state": "complete",
        "metrics": str(exp_dir / "metrics.json"),
        "latest_checkpoint": str(latest_checkpoint_path(exp_dir)) if latest_checkpoint_path(exp_dir).exists() else "",
    })



def train_one(
    v: Dict[str, Any],
    seed: int,
    train_graphs: List[Dict[str, Any]],
    val_graphs: List[Dict[str, Any]],
    test_graphs: List[Dict[str, Any]],
    spec: GraphSpec,
) -> Dict[str, Any]:
    variant_name = v["variant_name"]
    exp_dir = expected_dir(variant_name, seed)

    if RESUME_COMPLETED and not FORCE_RERUN_COMPLETED:
        done, reason = load_completed(v, seed)
        if done is not None:
            print("=" * 100)
            print(f"[RESUME-SKIP] {variant_name} seed={seed}")
            print("=" * 100)
            return done
        if exp_dir.exists():
            print("=" * 100)
            print(f"[RESUME-PARTIAL] found incomplete run: {variant_name} seed={seed}; reason={reason}")
            print("=" * 100)
            has_resume_state = latest_checkpoint_path(exp_dir).exists() or (exp_dir / "best_model.pt").exists()
            if CLEAN_INCOMPLETE_SEED_DIR and not has_resume_state:
                print(f"[RESUME-CLEAN] no checkpoint/best_model found; cleaning {exp_dir}")
                shutil.rmtree(exp_dir)

    set_seed(seed)
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_resume_status(exp_dir, {
        "state": "initializing",
        "variant_name": variant_name,
        "seed": seed,
        "exp_dir": str(exp_dir),
    })

    profile_mode = v.get("profile_mode", "profile")
    train_ds = HGTGraphDataset(train_graphs, spec, v["runtime_mode"], profile_mode)
    val_ds = HGTGraphDataset(val_graphs, spec, v["runtime_mode"], profile_mode)
    test_ds = HGTGraphDataset(test_graphs, spec, v["runtime_mode"], profile_mode)

    train_loader = make_loader(train_ds, train=True)
    val_loader = make_loader(val_ds, train=False)
    test_loader = make_loader(test_ds, train=False)

    model = HGTClassifier(spec).to(DEVICE)
    model = step5sb_model_setup(model)
    bw = class_weights_binary(train_graphs).to(DEVICE)
    rw = class_weights_robustness(train_graphs).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    start_epoch, best, bad, logs, resume_mode = try_resume_training_state(
        exp_dir=exp_dir,
        model=model,
        opt=opt,
        scheduler=scheduler,
        v=v,
        seed=seed,
    )

    print("=" * 100)
    print(f"[TRAIN] {variant_name} seed={seed}")
    print(json.dumps(v, indent=2, ensure_ascii=False))
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} device={DEVICE}")
    print(f"node_types={len(spec.node_types)} edge_types={len(spec.edge_types)} readout_dim={model.encoder.readout_dim}")
    print(f"resume_mode={resume_mode} start_epoch={start_epoch} max_epochs={MAX_EPOCHS} best_epoch={best['epoch']}")
    print("=" * 100)

    if start_epoch <= MAX_EPOCHS:
        for epoch in range(start_epoch, MAX_EPOCHS + 1):
            t0 = time.time()
            model.train()
            losses = []

            save_resume_status(exp_dir, {
                "state": "running_epoch",
                "variant_name": variant_name,
                "seed": seed,
                "epoch": epoch,
                "start_epoch": start_epoch,
                "max_epochs": MAX_EPOCHS,
                "best_epoch": best.get("epoch", -1),
                "best_score": best.get("score", -1e18),
            })

            for batch in train_loader:
                opt.zero_grad(set_to_none=True)
                out = model(batch)
                loss, lp = compute_loss(out, batch, bw, rw)
                loss.backward()
                if GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
                losses.append(lp)

            val_rows, val_loss = predict_rows(model, val_loader, bw, rw)
            threshold, val_m = tune_threshold(val_rows, v["selection_mode"])
            scheduler.step(val_m["selection_score"])

            row = {
                "epoch": epoch,
                "train_loss": sum(x["loss"] for x in losses) / max(1, len(losses)),
                "train_loss_binary": sum(x["loss_binary"] for x in losses) / max(1, len(losses)),
                "val_loss": val_loss,
                "threshold": threshold,
                "val_score": val_m["selection_score"],
                "val_macro_f1": val_m["macro_f1"],
                "val_acc": val_m["acc"],
                "val_false_high": val_m["false_high"],
                "val_false_low": val_m["false_low"],
                "val_recall_low": val_m["recall_low"],
                "val_recall_high": val_m["recall_high"],
                "val_codecontests_f1": val_m.get("subset_code_contests", {}).get("macro_f1"),
                "lr": opt.param_groups[0]["lr"],
                "sec": time.time() - t0,
            }
            logs.append(row)

            if row["val_score"] > best["score"] + 1e-8:
                best = {"score": row["val_score"], "epoch": epoch, "threshold": threshold, "path": exp_dir / "best_model.pt"}
                atomic_torch_save({
                    "model_state": model.state_dict(),
                    "graph_spec": spec.to_dict(),
                    "variant": v,
                    "variant_name": variant_name,
                    "seed": seed,
                    "run_version": RUN_VERSION,
                    "threshold": threshold,
                    "hidden_dim": HIDDEN_DIM,
                    "hgt_layers": HGT_LAYERS,
                    "epoch": epoch,
                    "val_score": row["val_score"],
                }, best["path"])
                bad = 0
            else:
                bad += 1

            write_csv(exp_dir / "training_log.csv", logs)
            save_latest_checkpoint(exp_dir, model, opt, scheduler, epoch, best, bad, logs, v, seed, spec)

            print(
                f"[{variant_name} seed={seed}] epoch={epoch:03d} "
                f"val_f1={row['val_macro_f1']:.4f} cc_f1={row['val_codecontests_f1']} "
                f"fh={row['val_false_high']} fl={row['val_false_low']} "
                f"rlow={row['val_recall_low']:.4f} rhigh={row['val_recall_high']:.4f} "
                f"thr={threshold:.2f} score={row['val_score']:.4f} sec={row['sec']:.1f}"
            )

            if bad >= PATIENCE:
                print(f"[EARLY-STOP] {variant_name} seed={seed} epoch={epoch} best_epoch={best['epoch']}")
                break
    else:
        print(
            f"[RESUME-FINALIZE] {variant_name} seed={seed}: "
            f"start_epoch={start_epoch} > MAX_EPOCHS={MAX_EPOCHS}; evaluating best model only."
        )

    write_csv(exp_dir / "training_log.csv", logs)

    if not Path(best["path"]).exists():
        latest = latest_checkpoint_path(exp_dir)
        if FINALIZE_IF_TRAINING_ALREADY_DONE and latest.exists():
            ckpt_latest = torch.load(latest, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt_latest["model_state"])
            atomic_torch_save({
                "model_state": model.state_dict(),
                "graph_spec": spec.to_dict(),
                "variant": v,
                "variant_name": variant_name,
                "seed": seed,
                "run_version": RUN_VERSION,
                "threshold": safe_float(ckpt_latest.get("best", {}).get("threshold"), 0.5),
                "hidden_dim": HIDDEN_DIM,
                "hgt_layers": HGT_LAYERS,
                "epoch": safe_int(ckpt_latest.get("epoch"), -1),
            }, exp_dir / "best_model.pt")
            best["path"] = exp_dir / "best_model.pt"
        else:
            raise RuntimeError(f"No best model found for {variant_name} seed={seed}; cannot finalize.")

    save_resume_status(exp_dir, {
        "state": "evaluating_best",
        "variant_name": variant_name,
        "seed": seed,
        "best_model": str(best["path"]),
        "best_epoch": best.get("epoch", -1),
        "best_score": best.get("score", -1e18),
    })

    ckpt = torch.load(best["path"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    threshold = float(ckpt.get("threshold", best.get("threshold", 0.5)))

    val_rows, _ = predict_rows(model, val_loader, bw, rw)
    test_rows, _ = predict_rows(model, test_loader, bw, rw)

    val_m = metrics_from_rows(val_rows, threshold, v["selection_mode"])
    test_m = metrics_from_rows(test_rows, threshold, v["selection_mode"])

    for m, rows in [(val_m, val_rows), (test_m, test_rows)]:
        yr_true = [label_to_int(r["y_true_robustness"]) for r in rows]
        yr_pred = [label_to_int(r["y_pred_robustness"]) for r in rows]
        m["robustness_macro_f1"] = robustness_macro_f1(yr_true, yr_pred)

    write_csv(exp_dir / "predictions_val.csv", val_rows)
    write_csv(exp_dir / "predictions_test.csv", test_rows)

    result = {
        "run_version": RUN_VERSION,
        "resume_version": "epoch_checkpoint_v2",
        "variant_name": variant_name,
        "seed": seed,
        **{k: v[k] for k in ["runtime_mode", "selection_mode", "hypothesis"]},
        "hidden_dim": HIDDEN_DIM,
        "hgt_layers": HGT_LAYERS,
        "mlp_layers": MLP_LAYERS,
        "resume_mode": resume_mode,
        "best": {"epoch": best["epoch"], "score": best["score"], "threshold": threshold, "path": str(best["path"])},
        "val": val_m,
        "test": test_m,
        "paths": {
            "best_model": str(best["path"]),
            "latest_checkpoint": str(latest_checkpoint_path(exp_dir)),
            "resume_status": str(status_path(exp_dir)),
            "predictions_val": str(exp_dir / "predictions_val.csv"),
            "predictions_test": str(exp_dir / "predictions_test.csv"),
            "training_log": str(exp_dir / "training_log.csv"),
        },
    }
    write_json(exp_dir / "metrics.json", result)
    remove_latest_checkpoint_if_done(exp_dir)
    return result




# =============================================================================
# Aggregation and ensemble
# =============================================================================

def flatten_result(r: Dict[str, Any]) -> Dict[str, Any]:
    t = r["test"]
    cc = t.get("subset_code_contests", {})
    patch = t.get("subset_patch_present", {})
    strong = t.get("subset_strong_negative", {})
    weak = t.get("subset_weak_public_pass", {})
    return {
        "variant_name": r["variant_name"],
        "seed": r["seed"],
        "runtime_mode": r["runtime_mode"],
        "selection_mode": r["selection_mode"],
        "best_epoch": r["best"]["epoch"],
        "threshold": r["best"]["threshold"],
        "test_macro_f1": t["macro_f1"],
        "test_acc": t["acc"],
        "test_balanced_acc": t["balanced_acc"],
        "test_false_high": t["false_high"],
        "test_false_low": t["false_low"],
        "test_recall_low": t["recall_low"],
        "test_recall_high": t["recall_high"],
        "test_codecontests_f1": cc.get("macro_f1"),
        "test_codecontests_false_high": cc.get("false_high"),
        "test_codecontests_false_low": cc.get("false_low"),
        "test_patch_present_f1": patch.get("macro_f1"),
        "test_strong_negative_recall_low": strong.get("recall_low"),
        "test_weak_public_pass_f1": weak.get("macro_f1"),
        "test_weak_public_pass_false_high": weak.get("false_high"),
        "test_robustness_macro_f1": t.get("robustness_macro_f1"),
        "test_n": t["n"],
    }


def mean_std(xs: List[float]) -> Dict[str, Optional[float]]:
    vals = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not vals:
        return {"mean": None, "std": None}
    m = sum(vals) / len(vals)
    if len(vals) <= 1:
        return {"mean": m, "std": 0.0}
    return {"mean": m, "std": math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))}


def aggregate(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in results:
        groups[r["variant_name"]].append(flatten_result(r))

    out = []
    for name, rows in sorted(groups.items()):
        row = {
            "variant_name": name,
            "num_seeds": len(rows),
            "runtime_mode": rows[0]["runtime_mode"],
            "selection_mode": rows[0]["selection_mode"],
        }
        for k in [
            "test_macro_f1", "test_acc", "test_balanced_acc", "test_false_high", "test_false_low",
            "test_recall_low", "test_recall_high", "test_codecontests_f1",
            "test_codecontests_false_high", "test_codecontests_false_low",
            "test_patch_present_f1", "test_strong_negative_recall_low",
            "test_weak_public_pass_f1", "test_weak_public_pass_false_high",
            "test_robustness_macro_f1",
        ]:
            vals = [safe_float(r.get(k), float("nan")) for r in rows if r.get(k) is not None]
            ms = mean_std(vals)
            row[f"{k}_mean"] = ms["mean"]
            row[f"{k}_std"] = ms["std"]
        out.append(row)
    return out


def collect_results(plan: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    results, missing = [], []
    for seed in SEEDS:
        for v in plan:
            r, reason = load_completed(v, seed)
            if r is None:
                missing.append({"variant_name": v["variant_name"], "seed": seed, "reason": reason})
            else:
                results.append(r)
    write_json(OUT_DIR / "step5g_b_hgt_resume_missing.json", missing)
    return results, missing


def ensemble_variant(v: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    val_groups, test_groups = defaultdict(list), defaultdict(list)
    used = []
    for seed in SEEDS:
        r, _ = load_completed(v, seed)
        if r is None:
            continue
        pv = Path(r["paths"]["predictions_val"])
        pt = Path(r["paths"]["predictions_test"])
        if not pv.exists() or not pt.exists():
            continue
        for row in read_csv(pv):
            val_groups[str(row.get("sample_key", row.get("sample_id", "")))].append(row)
        for row in read_csv(pt):
            test_groups[str(row.get("sample_key", row.get("sample_id", "")))].append(row)
        used.append(seed)

    if len(used) < 2:
        return None

    def avg_rows(groups: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        rows = []
        for key, items in groups.items():
            base = dict(items[0])
            base["p_correctness_high"] = sum(safe_float(x.get("p_correctness_high")) for x in items) / len(items)
            base["p_correctness_low"] = sum(safe_float(x.get("p_correctness_low")) for x in items) / len(items)
            base["ensemble_num_seeds"] = len(items)
            rows.append(base)
        return rows

    val_rows = avg_rows(val_groups)
    test_rows = avg_rows(test_groups)
    thr, val_m = tune_threshold(val_rows, v["selection_mode"])
    test_m = metrics_from_rows(test_rows, thr, v["selection_mode"])

    edir = OUT_DIR / "ensembles" / v["variant_name"]
    edir.mkdir(parents=True, exist_ok=True)
    write_csv(edir / "ensemble_predictions_val.csv", val_rows)
    write_csv(edir / "ensemble_predictions_test.csv", test_rows)

    result = {
        "variant_name": v["variant_name"],
        **{k: v[k] for k in ["runtime_mode", "selection_mode", "hypothesis"]},
        "used_seeds": used,
        "threshold": thr,
        "val": val_m,
        "test": test_m,
        "paths": {
            "ensemble_predictions_val": str(edir / "ensemble_predictions_val.csv"),
            "ensemble_predictions_test": str(edir / "ensemble_predictions_test.csv"),
        },
    }
    write_json(edir / "ensemble_metrics.json", result)
    return result


def ensemble_rows(ensemble_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for er in ensemble_results:
        t = er["test"]
        cc = t.get("subset_code_contests", {})
        patch = t.get("subset_patch_present", {})
        strong = t.get("subset_strong_negative", {})
        weak = t.get("subset_weak_public_pass", {})
        rows.append({
            "variant_name": er["variant_name"],
            "runtime_mode": er["runtime_mode"],
            "selection_mode": er["selection_mode"],
            "used_seeds": ",".join(map(str, er["used_seeds"])),
            "threshold": er["threshold"],
            "test_macro_f1": t["macro_f1"],
            "test_acc": t["acc"],
            "test_balanced_acc": t["balanced_acc"],
            "test_false_high": t["false_high"],
            "test_false_low": t["false_low"],
            "test_recall_low": t["recall_low"],
            "test_recall_high": t["recall_high"],
            "test_codecontests_f1": cc.get("macro_f1"),
            "test_codecontests_false_high": cc.get("false_high"),
            "test_codecontests_false_low": cc.get("false_low"),
            "test_patch_present_f1": patch.get("macro_f1"),
            "test_strong_negative_recall_low": strong.get("recall_low"),
            "test_weak_public_pass_f1": weak.get("macro_f1"),
            "test_weak_public_pass_false_high": weak.get("false_high"),
            "test_n": t["n"],
        })
    return rows


def add_reference_deltas(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    mlp_ref = {
        "macro_f1": 0.804434,
        "false_high": 187,
        "false_low": 163,
        "codecontests_f1": 0.582870,
    }
    out = []
    for r in rows:
        rr = dict(r)
        rr["delta_vs_best_mlp_macro_f1"] = safe_float(rr.get("test_macro_f1")) - mlp_ref["macro_f1"]
        rr["delta_vs_best_mlp_false_high"] = safe_float(rr.get("test_false_high")) - mlp_ref["false_high"]
        rr["delta_vs_best_mlp_false_low"] = safe_float(rr.get("test_false_low")) - mlp_ref["false_low"]
        rr["delta_vs_best_mlp_codecontests_f1"] = safe_float(rr.get("test_codecontests_f1")) - mlp_ref["codecontests_f1"]
        out.append(rr)
    return out


# =============================================================================
# Main
# =============================================================================

def run_all() -> Dict[str, Any]:
    pf = preflight()

    if CLEAN_OUTPUT_ON_RUN and OUT_DIR.exists():
        if RESUME_COMPLETED:
            print("[WARNING] CLEAN_OUTPUT_ON_RUN ignored because RESUME_COMPLETED=true")
        else:
            shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("STEP 5G-B: HGT Pair-Contrast WRSG Encoder")
    print("=" * 100)
    print(json.dumps(pf, indent=2, ensure_ascii=False))

    train_graphs, val_graphs, test_graphs = load_graphs()
    sanity = sanity_check(train_graphs, val_graphs, test_graphs)
    write_json(OUT_DIR / "step5g_b_hgt_sanity.json", sanity)

    spec = GraphSpec(train_graphs)  # STEP 5S-C: train-only schema; no test schema exposure
    write_json(OUT_DIR / "step5g_b_hgt_graph_spec.json", spec.to_dict())

    plan = variant_plan()
    write_json(OUT_DIR / "step5g_b_hgt_variant_plan.json", {"variant_set": VARIANT_SET, "plan": plan})

    if MODE == "audit":
        summary = {
            "ok": True,
            "preflight": pf,
            "sanity": sanity,
            "graph_spec": spec.to_dict(),
            "variant_plan": plan,
            "outputs": {
                "summary_json": str(OUT_DIR / "step5g_b_hgt_train_summary.json"),
                "graph_spec_json": str(OUT_DIR / "step5g_b_hgt_graph_spec.json"),
                "variant_plan_json": str(OUT_DIR / "step5g_b_hgt_variant_plan.json"),
            },
        }
        write_json(OUT_DIR / "step5g_b_hgt_train_summary.json", summary)
        print(json.dumps({
            "ok": True,
            "node_types": len(spec.node_types),
            "edge_types": len(spec.edge_types),
            "summary": str(OUT_DIR / "step5g_b_hgt_train_summary.json"),
        }, indent=2, ensure_ascii=False))
        return summary

    if AGGREGATE_ONLY:
        results, missing = collect_results(plan)
        if not results:
            raise RuntimeError("AGGREGATE_ONLY=true but no completed metrics found.")
    else:
        results = []
        for seed in SEEDS:
            for v in plan:
                results.append(train_one(v, seed, train_graphs, val_graphs, test_graphs, spec))
        _, missing = collect_results(plan)

    by_seed = [flatten_result(r) for r in results]
    agg = aggregate(results)
    write_csv(OUT_DIR / "step5g_b_hgt_results_by_seed.csv", by_seed)
    write_csv(OUT_DIR / "step5g_b_hgt_results_aggregate.csv", agg)

    ens_results = []
    for v in plan:
        er = ensemble_variant(v)
        if er is not None:
            ens_results.append(er)

    ens_rows = ensemble_rows(ens_results)
    parity_rows = add_reference_deltas(ens_rows)
    write_csv(OUT_DIR / "step5g_b_hgt_ensemble_results.csv", ens_rows)
    write_csv(OUT_DIR / "step5g_b_hgt_vs_mlp_reference.csv", parity_rows)

    best_ensemble = max(ens_rows, key=lambda r: safe_float(r.get("test_macro_f1"), -1), default=None)
    best_codecontests = max(ens_rows, key=lambda r: safe_float(r.get("test_codecontests_f1"), -1), default=None)
    lowest_false_high = min(ens_rows, key=lambda r: safe_float(r.get("test_false_high"), 1e9), default=None)

    summary = {
        "ok": True,
        "run_version": RUN_VERSION,
        "preflight": pf,
        "sanity": sanity,
        "graph_spec": spec.to_dict(),
        "variant_plan": plan,
        "results_by_seed": by_seed,
        "aggregate": agg,
        "ensemble_results": ens_rows,
        "hgt_vs_best_mlp": parity_rows,
        "missing_or_incomplete": missing,
        "best_rows": {
            "best_ensemble_macro_f1": best_ensemble,
            "best_codecontests_ensemble": best_codecontests,
            "lowest_false_high_ensemble": lowest_false_high,
        },
        "mlp_reference": {
            "best_mlp_runtime_strong_only_macro_f1": 0.804434,
            "best_mlp_runtime_strong_only_false_high": 187,
            "best_mlp_runtime_strong_only_false_low": 163,
            "best_mlp_runtime_strong_only_codecontests_f1": 0.582870,
        },
        "interpretation_rules": [
            "If HGT improves CodeContests F1 without large overall F1 loss, message passing is useful.",
            "If HGT beats MLP 0.8044, update the main WRSG result.",
            "If HGT underperforms MLP but improves false-high, report it as a safety-oriented structural encoder.",
            "If HGT underperforms all MLP variants, inspect graph_spec: edge types may be too sparse or node schema may be too coarse.",
        ],
        "outputs": {
            "summary_json": str(OUT_DIR / "step5g_b_hgt_train_summary.json"),
            "graph_spec_json": str(OUT_DIR / "step5g_b_hgt_graph_spec.json"),
            "variant_plan_json": str(OUT_DIR / "step5g_b_hgt_variant_plan.json"),
            "by_seed_csv": str(OUT_DIR / "step5g_b_hgt_results_by_seed.csv"),
            "aggregate_csv": str(OUT_DIR / "step5g_b_hgt_results_aggregate.csv"),
            "ensemble_csv": str(OUT_DIR / "step5g_b_hgt_ensemble_results.csv"),
            "vs_mlp_csv": str(OUT_DIR / "step5g_b_hgt_vs_mlp_reference.csv"),
            "missing_json": str(OUT_DIR / "step5g_b_hgt_resume_missing.json"),
        },
    }
    write_json(OUT_DIR / "step5g_b_hgt_train_summary.json", summary)

    print("=" * 100)
    print("STEP 5G-B HGT DONE")
    print(json.dumps({
        "best_ensemble": best_ensemble,
        "best_codecontests": best_codecontests,
        "lowest_false_high": lowest_false_high,
        "summary": str(OUT_DIR / "step5g_b_hgt_train_summary.json"),
    }, indent=2, ensure_ascii=False))
    print("=" * 100)

    return summary


def main() -> None:
    if MODE not in {"all", "train", "audit"}:
        raise ValueError("MODE must be all/train/audit")
    run_all()


if __name__ == "__main__":
    main()
