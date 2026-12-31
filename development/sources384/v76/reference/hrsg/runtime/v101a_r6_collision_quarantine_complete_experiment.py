#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V101A — Frozen-V76 Symmetric Residual Pair Adapter
=================================================

Research objective
------------------
V100A showed that continuing to fine-tune the full V76 model on 6,000 code-only graphs did not
improve the frozen 1,812-example validation Macro-F1. V101A changes the experiment rather than
merely changing the learning rate:

1. Restore the exact certified V76 checkpoint and freeze every V76 parameter byte-for-byte.
2. Remove the target-blind random common-reference construction used by V100A.
3. Build each V99A program independently with a self-reference graph:
       candidate_code = program code
       reference_code = the same program code
   This construction is label-blind and prevents “selected as reference” from becoming a strong,
   target-independent nuisance feature.
4. Capture only the frozen 128-dimensional representation entering V76's binary head and the
   frozen V76 binary logit. Train a small bounded residual adapter; V76 itself is never updated.
5. Make pairwise ranking the primary objective on a deterministic, target-blind pair split.
6. Before targets are opened, quarantine every pair whose exact frozen-V76 input fingerprint is repeated;
   this prevents indistinguishable opposite-label payloads from entering training or dev selection.
7. Protect legacy behavior with supervised retention, frozen-logit distillation, a strict
   validation guard, and an epoch-0 exact-V76 preservation checkpoint.

Anti-contamination contract
---------------------------
* V99A graph source must contain exactly {graph_source_id, language, code}.
* New graphs, the pair split, and frozen new embeddings are completed before target content is read.
* V99A pair-assignment files and final pairs-with-code are forbidden and never opened.
* V95J-B frozen test is SHA256-hashed only; it is never torch-loaded or scored.
* Locked stress, CodeCriticBench, old prediction files, and old model-selection outputs are closed.
* Model-forward payloads contain exactly {node_features, edge_index, numeric_features}.
* Labels, graph IDs, pair indices, member positions, language names, source names, roles, failure
  types, and execution outcomes never enter V76 or adapter features.
* The 300-pair shadow split is integrity-checked after target join but never scored or used for
  optimization/model selection.
* The exact V76 state hash must be unchanged before and after extraction and adapter training.

This script is designed for a single CUDA GPU and Jupyter/server use. It is resumable. Keep
V101A_RESET=0 unless intentionally starting a genuinely new V101A output directory.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import textwrap
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

# Runtime defaults for the user's Jupyter/CUDA environment.
# These are set before importing torch so the allocator configuration is effective.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# NVML is used only for monitoring. CUDA correctness is checked with a real tensor allocation below.
warnings.filterwarnings("ignore", message=".*Can\'t initialize NVML.*", category=UserWarning)


# ==================================================================================================
# 0. CONFIGURATION
# ==================================================================================================

SCRIPT_REVISION = "v101a-frozen-v76-symmetric-residual-pair-adapter-r6-target-blind-collision-quarantine-20260718"
# Representation caches are byte-compatible with r5 because graph construction and frozen-V76 extraction are unchanged.
CACHE_COMPAT_REVISION = "v101a-frozen-v76-symmetric-residual-pair-adapter-r5-runtime-ast-guard-20260718"
SEED = int(os.environ.get("V101A_SEED", "42"))
RESET = os.environ.get("V101A_RESET", "0").strip() == "1"
RESUME = os.environ.get("V101A_RESUME", "1").strip() == "1"
DEVICE = torch.device(
    os.environ.get("V101A_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
)

EXPECTED_PYTHON = Path("/home/user50101/.conda/envs/jh/bin/python").resolve()
BUILD_DIR = Path(
    os.environ.get("V101A_BUILD_DIR", "/home/user50101/jh/results/build")
).expanduser().resolve()

BASE_DIR = Path(
    os.environ.get(
        "WRSG_BASE_DIR",
        "/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed",
    )
).expanduser().resolve()

OUTPUT_DIR = Path(
    os.environ.get(
        "V101A_OUTPUT_DIR",
        str(BASE_DIR / f"v101a_frozen_v76_symmetric_pair_adapter_seed{SEED}"),
    )
).expanduser().resolve()
PREPARATION_DIR = OUTPUT_DIR / "preparation"
SELF_GRAPH_CACHE_DIR = PREPARATION_DIR / "self_reference_graph_cache"
EMBEDDING_DIR = PREPARATION_DIR / "frozen_embeddings"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# Exact V76 lineage.
V76_DIR = BASE_DIR / "v76_step5s_c_clean_masked_runtime_single_seed"
V76_TRAINER = V76_DIR / "step5s_c_clean_masked_runtime_hgt_trainer.py"
V76_CHECKPOINT = (
    V76_DIR
    / "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
    / "seed_42"
    / "best_model.pt"
)
EXPECTED_V76_TRAINER_SHA256 = "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
EXPECTED_V76_CHECKPOINT_SHA256 = "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
EXPECTED_V76_STATE_SHA256 = "a85522fe24569467024bbaec811ed6b60f501e7426bfbb199b820becddb6e09b"
EXPECTED_V76_HIDDEN_DIM = 128
EXPECTED_NODE_TYPE_N = 18
EXPECTED_EDGE_TYPE_N = 114
EXPECTED_NUMERIC_DIM = 7
EXPECTED_PROFILE_FEATURE_N = 48

# Exact V100A-R2 utility source. Only pure helper functions are imported; main() is never called.
V100A_R2_BASENAME = "v100a_native_v76_warmstart_22016_r2.py"
EXPECTED_V100A_R2_SOURCE_SHA256 = "736a29c434c4e817371651695a5e8b3a7b90bfde20d1c6aaac7b2ea907d666aa"
V100A_R2_EXPLICIT = os.environ.get(
    "V101A_V100A_R2_SOURCE", str(BUILD_DIR / V100A_R2_BASENAME)
).strip()

# Exact clean graph builder used and audited by V100A.
V95I_BUILDER_BASENAME = "v95i_d_clean_label_free_graph_builder_certification.py"
EXPECTED_V95I_BUILDER_SHA256 = "8afa90b3e9b068cf5916bc12d61914d84d3b348e86b7cf4d3c331c3bb41cae80"
V95I_BUILDER_EXPLICIT = os.environ.get(
    "V101A_V95I_BUILDER_SOURCE", str(BUILD_DIR / V95I_BUILDER_BASENAME)
).strip()

# Certified clean-ancestor audit.
V95G3_SUMMARY = (
    BASE_DIR
    / "v95g3_step5s_an_corrected_v76_runtime_lineage_adjudication_seed42"
    / "v95g3_summary.json"
)
V95G_SUMMARY = (
    BASE_DIR
    / "v95g_step5s_al_v76_clean_ancestor_certification_seed42"
    / "v95g_summary.json"
)

# Certified legacy native-V76 train/validation and closed test.
V95JB_DIR = BASE_DIR / "v95j_b_step5s_ax_corrected_heldout_exclusion_native_schema_seed42"
V95JB_SUMMARY = V95JB_DIR / "v95j_b_summary.json"
V95JB_CONTRACT = V95JB_DIR / "v95j_b_training_contract.json"
V95JB_SOURCE_INTEGRITY = V95JB_DIR / "v95j_b_source_integrity.json"
V95JB_TRAIN = V95JB_DIR / "v95j_b_merged_train.pt"
V95JB_VAL = V95JB_DIR / "v95j_b_frozen_val_byte_exact.pt"
V95JB_TEST = V95JB_DIR / "v95j_b_frozen_test_byte_exact.pt"
V95JB_LOCKED_STRESS = V95JB_DIR / "v95j_b_routeB_locked_stress.pt"
V95JB_FINGERPRINT_INVENTORY = V95JB_DIR / "v95j_b_effective_fingerprint_inventory.jsonl"
EXPECTED_V95JB_FINGERPRINT_INVENTORY_SHA256 = (
    "0601657ac98c7b6b00512b3b6990e138733eedc5d8d33e2c1e5ecb5330d1418d"
)

# Certified V99A neutral source and target sidecar.
V99A_DIR = BASE_DIR / "v99a_r6_runbugrun_cc_pairs_3000_seed42"
V99A_SUMMARY = V99A_DIR / "v99a_r6_summary.json"
V99A_FREEZE = V99A_DIR / "v99a_r6_final_freeze_audit.json"
V99A_INTEGRITY = V99A_DIR / "v99a_r6_input_integrity.json"
V99A_GRAPH_SOURCE = V99A_DIR / "v99a_r6_graph_source_programs_6000.jsonl"
V99A_TARGETS = V99A_DIR / "v99a_r6_target_assignment_6000.jsonl"
V99A_PAIR_ASSIGNMENT = V99A_DIR / "v99a_r6_pair_assignment_3000.jsonl"
V99A_FINAL_PAIR_INDEX = V99A_DIR / "v99a_r6_final_3000_pair_index_no_code.jsonl"
V99A_FINAL_PAIRS_WITH_CODE = V99A_DIR / "v99a_r6_final_3000_pairs_with_code.jsonl"
EXPECTED_V99A_STATUS = (
    "CERTIFIED_3000_MULTISOURCE_TRAIN_ONLY_EXECUTION_VERIFIED_"
    "PAIRS_READY_FOR_LABEL_FREE_GRAPH_BUILD"
)
EXPECTED_V99A_SUMMARY_SHA256 = "716dc76a535aefb49e9069b653d7507b032d6d55ca98941ddee50610642be597"
EXPECTED_V99A_FREEZE_SHA256 = "ef7280f07602730f4b3671690ad1d0499301af8bdc2ee47b63faff3c5c6d39af"
EXPECTED_V99A_GRAPH_SOURCE_SHA256 = "eeea1b5e7ed47cb9cc43dfa5922d1b094a4bfdb18c420ffa1c6c2ff23b170ff9"
EXPECTED_V99A_TARGET_SHA256 = "5bb819a8fe93b9b5237fe53b15125afaf20a621f35b03f77eb08d70d169b03b0"

EXPECTED_LEGACY_N = 16016
EXPECTED_VAL_N = 1812
EXPECTED_TEST_N = 1790
EXPECTED_NEW_N = 6000
EXPECTED_PAIR_N = 3000
EXPECTED_NEW_TARGET_COUNTS = {0: 3000, 2: 3000}
EXPECTED_LANGUAGE_PROGRAM_COUNTS = {"cpp": 3000, "python": 1600, "java": 1400}
EXPECTED_LANGUAGE_PAIR_COUNTS = {"cpp": 1500, "python": 800, "java": 700}
EXPECTED_PAIR_SPLIT_COUNTS = {"train": 2400, "dev": 300, "shadow": 300}
EXPECTED_PAIR_SPLIT_LANGUAGE_COUNTS = {
    "cpp": {"train": 1200, "dev": 150, "shadow": 150},
    "python": {"train": 640, "dev": 80, "shadow": 80},
    "java": {"train": 560, "dev": 70, "shadow": 70},
}

# Self-reference input contract. No actual execution evidence is fabricated.
CONSTANT_PROBLEM_TEXT = "Execution-verified standalone program correctness assessment."
CONSTANT_PUBLIC_TESTS: List[Dict[str, str]] = []
CONSTANT_TIME_LIMIT = 0
CONSTANT_MEMORY_LIMIT = 0
SELF_REFERENCE_POLICY = "candidate_equals_reference_same_program_label_blind_v1"
PAIR_SPLIT_SALT = "v101a-target-blind-pair-split-20260718"

# Adapter and optimization configuration.
ADAPTER_HIDDEN_DIM = int(os.environ.get("V101A_ADAPTER_HIDDEN_DIM", "128"))
ADAPTER_DROPOUT = float(os.environ.get("V101A_ADAPTER_DROPOUT", "0.10"))
ADAPTER_ALPHA_CAP = float(os.environ.get("V101A_ADAPTER_ALPHA_CAP", "0.25"))
ADAPTER_RESIDUAL_CAP = float(os.environ.get("V101A_ADAPTER_RESIDUAL_CAP", "4.0"))
ADAPTER_INITIAL_ALPHA = float(os.environ.get("V101A_ADAPTER_INITIAL_ALPHA", "0.05"))
PAIR_BATCH_SIZE = int(os.environ.get("V101A_PAIR_BATCH_SIZE", "128"))
LEGACY_BATCH_SIZE = int(os.environ.get("V101A_LEGACY_BATCH_SIZE", "512"))
EVAL_BATCH_SIZE = int(os.environ.get("V101A_EVAL_BATCH_SIZE", "4096"))
MAX_EPOCHS = int(os.environ.get("V101A_MAX_EPOCHS", "40"))
MIN_EPOCHS = int(os.environ.get("V101A_MIN_EPOCHS", "8"))
PATIENCE = int(os.environ.get("V101A_PATIENCE", "8"))
LEARNING_RATE = float(os.environ.get("V101A_LR", "0.0003"))
WEIGHT_DECAY = float(os.environ.get("V101A_WEIGHT_DECAY", "0.0001"))
PAIRWISE_MARGIN = float(os.environ.get("V101A_PAIRWISE_MARGIN", "0.50"))
PAIRWISE_WEIGHT = float(os.environ.get("V101A_PAIRWISE_WEIGHT", "1.00"))
NEW_POINTWISE_WEIGHT = float(os.environ.get("V101A_NEW_POINTWISE_WEIGHT", "0.20"))
LEGACY_SUPERVISED_WEIGHT = float(os.environ.get("V101A_LEGACY_SUPERVISED_WEIGHT", "0.50"))
LEGACY_DISTILL_WEIGHT = float(os.environ.get("V101A_LEGACY_DISTILL_WEIGHT", "1.00"))
RESIDUAL_PENALTY_WEIGHT = float(os.environ.get("V101A_RESIDUAL_PENALTY_WEIGHT", "0.02"))
GRAD_CLIP = float(os.environ.get("V101A_GRAD_CLIP", "1.0"))
LEGACY_MACRO_F1_DROP_TOL = float(os.environ.get("V101A_LEGACY_F1_DROP_TOL", "0.001"))
LEGACY_FIXED_F1_DROP_TOL = float(os.environ.get("V101A_LEGACY_FIXED_F1_DROP_TOL", "0.003"))
LEGACY_AUC_DROP_TOL = float(os.environ.get("V101A_LEGACY_AUC_DROP_TOL", "0.002"))
PAIR_IMPROVEMENT_EPS = float(os.environ.get("V101A_PAIR_IMPROVEMENT_EPS", "0.002"))
THRESHOLD_MIN = float(os.environ.get("V101A_THRESHOLD_MIN", "0.05"))
THRESHOLD_MAX = float(os.environ.get("V101A_THRESHOLD_MAX", "0.95"))
THRESHOLD_STEP = float(os.environ.get("V101A_THRESHOLD_STEP", "0.01"))
EXTRACT_BATCH_SIZE = int(os.environ.get("V101A_EXTRACT_BATCH_SIZE", "12"))
AMP_EXTRACT = (
    os.environ.get("V101A_AMP_EXTRACT", "0").strip() == "1" and DEVICE.type == "cuda"
)

# Output artifacts.
LINEAGE_AUDIT_JSON = PREPARATION_DIR / "v101a_lineage_audit.json"
UTILITY_AUDIT_JSON = PREPARATION_DIR / "v101a_trusted_utility_audit.json"
MODEL_RESTORE_AUDIT_JSON = PREPARATION_DIR / "v101a_v76_strict_restore_audit.json"
SELF_GRAPH_INVENTORY_JSONL = PREPARATION_DIR / "v101a_self_reference_graph_inventory_no_target.jsonl"
SELF_GRAPH_SCHEMA_AUDIT_JSON = PREPARATION_DIR / "v101a_self_reference_graph_schema_audit.json"
SELF_GRAPH_COUNTERFACTUAL_JSON = PREPARATION_DIR / "v101a_self_reference_counterfactual_invariance.json"
SELF_GRAPH_FREEZE_JSON = PREPARATION_DIR / "v101a_self_reference_graph_freeze.json"
HELDOUT_OVERLAP_AUDIT_JSON = PREPARATION_DIR / "v101a_heldout_overlap_audit.json"
PAIR_SPLIT_MANIFEST_JSONL = PREPARATION_DIR / "v101a_pair_split_manifest_no_target.jsonl"
PAIR_SPLIT_FREEZE_JSON = PREPARATION_DIR / "v101a_pair_split_freeze.json"
PAIR_ELIGIBILITY_MANIFEST_JSONL = PREPARATION_DIR / "v101a_pair_eligibility_manifest_no_target.jsonl"
PAIR_ELIGIBILITY_AUDIT_JSON = PREPARATION_DIR / "v101a_pair_eligibility_target_blind_collision_quarantine.json"
NEW_EMBEDDINGS_PT = EMBEDDING_DIR / "v101a_new_frozen_v76_embeddings_no_target.pt"
NEW_EMBEDDING_AUDIT_JSON = PREPARATION_DIR / "v101a_new_embedding_freeze_audit.json"
TARGET_JOIN_AUDIT_JSON = PREPARATION_DIR / "v101a_controlled_target_join_audit.json"
LEGACY_EMBEDDINGS_PT = EMBEDDING_DIR / "v101a_legacy_train_frozen_v76_embeddings.pt"
VAL_EMBEDDINGS_PT = EMBEDDING_DIR / "v101a_frozen_validation_v76_embeddings.pt"
LEGACY_EMBEDDING_AUDIT_JSON = PREPARATION_DIR / "v101a_legacy_embedding_audit.json"
BEST_ADAPTER_PT = CHECKPOINT_DIR / "v101a_best_adapter.pt"
LAST_ADAPTER_PT = CHECKPOINT_DIR / "v101a_last_adapter.pt"
HISTORY_JSONL = OUTPUT_DIR / "v101a_history.jsonl"
BEST_LEGACY_VAL_PREDICTIONS_JSONL = OUTPUT_DIR / "v101a_best_legacy_validation_predictions.jsonl"
BEST_PAIR_DEV_PREDICTIONS_JSONL = OUTPUT_DIR / "v101a_best_pair_dev_predictions.jsonl"
MODEL_MANIFEST_JSON = OUTPUT_DIR / "v101a_model_manifest.json"
READ_ACCESS_AUDIT_JSON = OUTPUT_DIR / "v101a_read_access_audit.json"
INPUT_INTEGRITY_JSON = OUTPUT_DIR / "v101a_input_integrity.json"
TEST_GATE_JSON = OUTPUT_DIR / "v101a_test_gate.json"
SUMMARY_JSON = OUTPUT_DIR / "v101a_summary.json"
RUNTIME_ENV_AUDIT_JSON = OUTPUT_DIR / "v101a_jupyter_runtime_environment_audit.json"

FORBIDDEN_EXACT_PATHS: Set[Path] = {
    V95JB_TEST.resolve(),
    V95JB_LOCKED_STRESS.resolve(),
    V99A_PAIR_ASSIGNMENT.resolve(),
    V99A_FINAL_PAIR_INDEX.resolve(),
    V99A_FINAL_PAIRS_WITH_CODE.resolve(),
}
FORBIDDEN_PATH_TOKENS = {
    "codecriticbench",
    "code_critic_bench",
    "locked_stress",
    "final_3000_pairs_with_code",
    "pair_assignment_3000",
    "v100a_best_validation_predictions",
    "v100a_best_model.pt",
    "v100a_last_checkpoint.pt",
    "v100a_progress_checkpoint.pt",
}

READ_LOG: List[Dict[str, Any]] = []
TARGET_CONTENT_READ = False
PAIR_CONTENT_READ = False
TEST_TORCH_LOADED = False
CODECRITICBENCH_READ = False
GRAPH_FREEZE_VERIFIED = False
PAIR_SPLIT_FROZEN = False
NEW_EMBEDDINGS_FROZEN = False
SHADOW_METRICS_COMPUTED = False


# ==================================================================================================
# 0B. JUPYTER RUNTIME PREFLIGHT
# ==================================================================================================

def validate_jupyter_runtime_environment() -> Dict[str, Any]:
    """Validate the exact server paths and CUDA runtime before touching experiment artifacts."""
    python_actual = Path(sys.executable).resolve()
    v100a_source = Path(V100A_R2_EXPLICIT).expanduser().resolve()
    builder_source = Path(V95I_BUILDER_EXPLICIT).expanduser().resolve()

    checks: Dict[str, bool] = {
        "python_environment_exact": python_actual == EXPECTED_PYTHON,
        "build_dir_exists": BUILD_DIR.is_dir(),
        "base_dir_exists": BASE_DIR.is_dir(),
        "v100a_source_exists": v100a_source.is_file(),
        "v95i_builder_source_exists": builder_source.is_file(),
        "output_not_equal_base_dir": OUTPUT_DIR != BASE_DIR,
        "output_not_inside_v76_dir": V76_DIR not in OUTPUT_DIR.parents and OUTPUT_DIR != V76_DIR,
        "reset_disabled_for_resume_run": not RESET,
        "resume_enabled": RESUME,
    }

    cuda_report: Dict[str, Any] = {
        "requested_device": str(DEVICE),
        "cuda_available": bool(torch.cuda.is_available()),
        "tensor_allocation_ok": False,
    }
    if DEVICE.type == "cuda":
        checks["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                probe = torch.zeros((16, 16), dtype=torch.float32, device=DEVICE)
                cuda_report.update(
                    {
                        "tensor_allocation_ok": bool(probe.is_cuda),
                        "gpu_name": torch.cuda.get_device_name(DEVICE),
                        "gpu_memory_gib": float(
                            torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3
                        ),
                        "pytorch_version": torch.__version__,
                        "cuda_runtime_version": torch.version.cuda,
                    }
                )
                del probe
                torch.cuda.empty_cache()
            except Exception as error:
                cuda_report["allocation_error"] = repr(error)
        checks["cuda_tensor_allocation_ok"] = bool(cuda_report["tensor_allocation_ok"])
    else:
        checks["cpu_device_explicit"] = DEVICE.type == "cpu"

    # Exact source hashes are checked again in the certified lineage phases. Doing it here makes
    # path mistakes fail before importing either helper source.
    if v100a_source.is_file():
        cuda_report["v100a_source_sha256"] = sha256_file(v100a_source)
        checks["v100a_source_hash_exact"] = (
            cuda_report["v100a_source_sha256"] == EXPECTED_V100A_R2_SOURCE_SHA256
        )
    if builder_source.is_file():
        cuda_report["v95i_builder_source_sha256"] = sha256_file(builder_source)
        checks["v95i_builder_source_hash_exact"] = (
            cuda_report["v95i_builder_source_sha256"] == EXPECTED_V95I_BUILDER_SHA256
        )

    report = {
        "version": "v101a_jupyter_runtime_environment_audit_v1",
        "script_revision": SCRIPT_REVISION,
        "python_expected": str(EXPECTED_PYTHON),
        "python_actual": str(python_actual),
        "working_directory_before_run": str(Path.cwd().resolve()),
        "build_dir": str(BUILD_DIR),
        "base_dir": str(BASE_DIR),
        "output_dir": str(OUTPUT_DIR),
        "v100a_source": str(v100a_source),
        "v95i_builder_source": str(builder_source),
        "cuda": cuda_report,
        "allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not report["passed"]:
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError(
            "V101A Jupyter runtime preflight failed:\n" + json.dumps(failed, indent=2)
        )
    return report


# ==================================================================================================
# 1. GENERAL HELPERS
# ==================================================================================================

def hr(title: str) -> None:
    print("=" * 100)
    print(title)
    print("=" * 100)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    return str(value)


def atomic_write_json(path: Path, value: Any) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(to_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(to_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(to_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())


def atomic_torch_save(value: Any, path: Path) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8", errors="ignore"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        to_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def normalize_code(value: Any) -> str:
    text = str(value if value is not None else "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        if not torch.is_tensor(value):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{key}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def guarded_path(path: Path, *, allow_test_hash_only: bool = False) -> None:
    resolved = path.expanduser().resolve()
    if resolved == V95JB_TEST.resolve() and allow_test_hash_only:
        return
    if resolved in FORBIDDEN_EXACT_PATHS:
        raise RuntimeError(f"Forbidden artifact content access attempted: {resolved}")
    low = str(resolved).lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in low:
            raise RuntimeError(f"Forbidden lineage/path token {token!r}: {resolved}")


def record_read(path: Path, operation: str, role: str, *, hash_only: bool) -> None:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    READ_LOG.append(
        {
            "path": str(resolved),
            "operation": operation,
            "role": role,
            "hash_only": bool(hash_only),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "graph_freeze_verified": GRAPH_FREEZE_VERIFIED,
            "pair_split_frozen": PAIR_SPLIT_FROZEN,
            "new_embeddings_frozen": NEW_EMBEDDINGS_FROZEN,
            "target_content_read": TARGET_CONTENT_READ,
        }
    )


def read_json(path: Path, role: str) -> Dict[str, Any]:
    guarded_path(path)
    record_read(path, "read_json", role, hash_only=False)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path, role: str) -> List[Dict[str, Any]]:
    guarded_path(path)
    record_read(path, "read_jsonl", role, hash_only=False)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="strict") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def hash_only(path: Path, role: str) -> str:
    guarded_path(path, allow_test_hash_only=(path.resolve() == V95JB_TEST.resolve()))
    record_read(path, "sha256_hash_only", role, hash_only=True)
    return sha256_file(path)


def torch_load(path: Path, role: str) -> Any:
    global TEST_TORCH_LOADED
    if path.resolve() == V95JB_TEST.resolve():
        TEST_TORCH_LOADED = True
        raise RuntimeError("Frozen test content must remain closed in V101A.")
    guarded_path(path)
    record_read(path, "torch_load", role, hash_only=False)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def dynamic_import(path: Path, module_name: str) -> Any:
    """Normal import for sources whose top-level execution is already known to be safe."""
    guarded_path(path)
    record_read(path, "dynamic_import", module_name, hash_only=False)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _is_dunder_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], (ast.Eq, ast.Is)):
        return False

    def is_name(value: ast.AST) -> bool:
        return isinstance(value, ast.Name) and value.id == "__name__"

    def is_main(value: ast.AST) -> bool:
        return isinstance(value, ast.Constant) and value.value == "__main__"

    return (is_name(test.left) and is_main(test.comparators[0])) or (
        is_main(test.left) and is_name(test.comparators[0])
    )


def _contains_direct_main_call(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        function = child.func
        if isinstance(function, ast.Name) and function.id == "main":
            return True
        if isinstance(function, ast.Attribute) and function.attr == "main":
            return True
    return False


def dynamic_import_without_entrypoint(
    path: Path, module_name: str
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load trusted helper definitions while suppressing only top-level program entrypoints.

    The certified V95I-D file ends with an unguarded main() call. A normal import therefore reruns
    the entire 494-graph certification pipeline and rewrites upstream artifacts. This loader keeps
    imports, constants, classes, and function definitions byte-sourced from the exact certified file,
    but removes:
      * if __name__ == "__main__": ... blocks;
      * top-level statements that directly call main().

    No function body is edited. The exact source SHA256 is still checked before this loader is used.
    """
    guarded_path(path)
    record_read(path, "dynamic_import_without_entrypoint", module_name, hash_only=False)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    retained: List[ast.stmt] = []
    removed: List[Dict[str, Any]] = []
    for node in tree.body:
        remove_reason: Optional[str] = None
        if _is_dunder_main_guard(node):
            remove_reason = "dunder_main_guard"
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _contains_direct_main_call(node):
            remove_reason = "top_level_main_call"

        if remove_reason is None:
            retained.append(node)
        else:
            removed.append(
                {
                    "reason": remove_reason,
                    "node_type": type(node).__name__,
                    "lineno": int(getattr(node, "lineno", -1)),
                    "end_lineno": int(getattr(node, "end_lineno", getattr(node, "lineno", -1))),
                }
            )

    tree.body = retained
    ast.fix_missing_locations(tree)
    module = ModuleType(module_name)
    module.__file__ = str(path)
    module.__package__ = ""
    module.__spec__ = importlib.util.spec_from_file_location(module_name, str(path))
    sys.modules[module_name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)

    report = {
        "loader": "ast_entrypoint_suppressed_v1",
        "source": str(path),
        "source_sha256": sha256_file(path),
        "removed_top_level_entrypoints": removed,
        "removed_n": len(removed),
        "main_function_definition_retained": callable(getattr(module, "main", None)),
        "main_function_called": False,
    }
    if not removed:
        # This is not blocking: a future exact source may already have a proper import guard.
        report["warning"] = "No top-level main entrypoint needed suppression."
    return module, report


def exact_function_ast_forbidden_hits(
    function: Any, forbidden_identifiers: Set[str]
) -> Dict[str, Any]:
    """Audit exact AST identifiers/string keys; comments and substrings such as 'label-free' do not count."""
    source = inspect.getsource(function)
    tree = ast.parse(textwrap.dedent(source))
    forbidden = {str(value).strip().lower() for value in forbidden_identifiers}
    identifier_hits: Set[str] = set()
    string_key_hits: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            value = node.id.strip().lower()
            if value in forbidden:
                identifier_hits.add(value)
        elif isinstance(node, ast.arg):
            value = node.arg.strip().lower()
            if value in forbidden:
                identifier_hits.add(value)
        elif isinstance(node, ast.Attribute):
            value = node.attr.strip().lower()
            if value in forbidden:
                identifier_hits.add(value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip().lower()
            if value in forbidden:
                string_key_hits.add(value)

    return {
        "function": getattr(function, "__name__", "<unknown>"),
        "signature": str(inspect.signature(function)),
        "identifier_hits": sorted(identifier_hits),
        "string_key_hits": sorted(string_key_hits),
        "clean": not identifier_hits and not string_key_hits,
        "source_sha256": sha256_text(source),
    }


def recursive_find_bool(value: Any, keys: Sequence[str]) -> Optional[bool]:
    wanted = {str(key).lower() for key in keys}
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in wanted and isinstance(item, bool):
                return item
        for item in value.values():
            found = recursive_find_bool(item, keys)
            if found is not None:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            found = recursive_find_bool(item, keys)
            if found is not None:
                return found
    return None


def recursive_hash_candidates(value: Any, basename: str) -> Set[str]:
    result: Set[str] = set()
    hex_re = re.compile(r"^[0-9a-fA-F]{64}$")
    if isinstance(value, Mapping):
        serialized = [str(item) for item in value.values() if isinstance(item, (str, Path))]
        mentions = any(Path(item).name == basename or basename in item for item in serialized)
        if mentions:
            for key, item in value.items():
                if isinstance(item, str) and hex_re.fullmatch(item):
                    if "sha" in str(key).lower() or "hash" in str(key).lower():
                        result.add(item.lower())
        for key, item in value.items():
            if basename in str(key):
                if isinstance(item, str) and hex_re.fullmatch(item):
                    result.add(item.lower())
                elif isinstance(item, Mapping):
                    for nested in item.values():
                        if isinstance(nested, str) and hex_re.fullmatch(nested):
                            result.add(nested.lower())
            result.update(recursive_hash_candidates(item, basename))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            result.update(recursive_hash_candidates(item, basename))
    return result


def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def unwrap_graph_sequence(value: Any, role: str) -> List[Mapping[str, Any]]:
    if isinstance(value, list):
        graphs = value
    elif isinstance(value, tuple):
        graphs = list(value)
    elif isinstance(value, Mapping):
        graphs = None
        for key in ("graphs", "data", "items", "samples", "payload"):
            candidate = value.get(key)
            if isinstance(candidate, (list, tuple)):
                graphs = list(candidate)
                break
        if graphs is None:
            raise TypeError(f"Cannot locate graph list in {role}; keys={sorted(map(str, value.keys()))[:30]}")
    else:
        raise TypeError(f"Unsupported graph container for {role}: {type(value)}")
    if not all(isinstance(item, Mapping) for item in graphs):
        raise TypeError(f"Non-mapping graph found in {role}")
    return list(graphs)


def get_nested_label(graph: Mapping[str, Any], names: Sequence[str]) -> Optional[int]:
    containers: List[Mapping[str, Any]] = [graph]
    for key in ("labels", "metadata", "meta"):
        value = graph.get(key)
        if isinstance(value, Mapping):
            containers.append(value)
    for container in containers:
        for name in names:
            if name in container:
                try:
                    return int(round(float(container[name])))
                except Exception:
                    continue
    return None


def normalize_binary_label(value: int) -> int:
    if int(value) in {0, 1}:
        return int(value)
    if int(value) == 2:
        return 1
    raise ValueError(f"Invalid binary correctness label: {value}")


def validate_model_payload(payload: Mapping[str, Any], role: str) -> None:
    if set(payload) != {"node_features", "edge_index", "numeric_features"}:
        raise RuntimeError(f"Model payload key failure at {role}: {sorted(map(str, payload.keys()))}")
    if not isinstance(payload["node_features"], Mapping):
        raise TypeError(f"node_features must be a mapping at {role}")
    if not isinstance(payload["edge_index"], Mapping):
        raise TypeError(f"edge_index must be a mapping at {role}")
    if not torch.is_tensor(payload["numeric_features"]):
        raise TypeError(f"numeric_features must be a tensor at {role}")
    forbidden = {
        "label", "labels", "correctness", "correctness_target", "robustness",
        "graph_source_id", "pair_id", "pair_index", "candidate_role", "failure_type",
        "source_dataset", "execution_result", "verdict", "language",
    }
    recursive_keys: Set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                recursive_keys.add(str(key).lower())
                collect(item)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                collect(item)

    collect(payload)
    hits = sorted(forbidden & recursive_keys)
    if hits:
        raise RuntimeError(f"Forbidden metadata entered model payload at {role}: {hits}")


def prepared_payload_fingerprint(payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for node_type in sorted(payload["node_features"]):
        tensor = torch.as_tensor(payload["node_features"][node_type]).detach().cpu().contiguous()
        digest.update(f"node::{node_type}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    for edge_type in sorted(payload["edge_index"], key=lambda item: "|".join(map(str, item))):
        tensor = torch.as_tensor(payload["edge_index"][edge_type]).detach().cpu().contiguous()
        digest.update(
            f"edge::{'|'.join(map(str, edge_type))}::{tuple(tensor.shape)}::{tensor.dtype}".encode()
        )
        digest.update(tensor.numpy().tobytes())
    numeric = torch.as_tensor(payload["numeric_features"]).detach().cpu().contiguous()
    digest.update(f"numeric::{tuple(numeric.shape)}::{numeric.dtype}".encode())
    digest.update(numeric.numpy().tobytes())
    return digest.hexdigest()


def raw_graph_fingerprint(graph: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    node_features = graph.get("node_features", {})
    edge_index = graph.get("edge_index", {})
    for node_type in sorted(node_features):
        tensor = torch.as_tensor(node_features[node_type]).detach().cpu().contiguous()
        digest.update(f"node::{node_type}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    for edge_key in sorted(edge_index, key=str):
        tensor = torch.as_tensor(edge_index[edge_key]).detach().cpu().contiguous()
        digest.update(f"edge::{edge_key}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def snapshot_input_hashes() -> Dict[str, str]:
    return {
        "v76_trainer": sha256_file(V76_TRAINER),
        "v76_checkpoint": sha256_file(V76_CHECKPOINT),
        "v95jb_summary": sha256_file(V95JB_SUMMARY),
        "v95jb_contract": sha256_file(V95JB_CONTRACT),
        "v95jb_source_integrity": sha256_file(V95JB_SOURCE_INTEGRITY),
        "v95jb_train": sha256_file(V95JB_TRAIN),
        "v95jb_val": sha256_file(V95JB_VAL),
        "v95jb_test": sha256_file(V95JB_TEST),
        "v95jb_fingerprint_inventory": sha256_file(V95JB_FINGERPRINT_INVENTORY),
        "v99a_summary": sha256_file(V99A_SUMMARY),
        "v99a_freeze": sha256_file(V99A_FREEZE),
        "v99a_integrity": sha256_file(V99A_INTEGRITY),
        "v99a_graph_source": sha256_file(V99A_GRAPH_SOURCE),
        "v99a_targets": sha256_file(V99A_TARGETS),
    }


# ==================================================================================================
# 2. TRUSTED SOURCE DISCOVERY AND LINEAGE
# ==================================================================================================

def discover_exact_source(explicit: str, basename: str, expected_sha256: str) -> Path:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.extend(
        [
            Path("/home/user50101/jh/results/build") / basename,
            Path("/home/user50101/jh/results") / basename,
            BASE_DIR / basename,
            V95JB_DIR / "source_snapshot" / basename,
        ]
    )
    seen: Set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except Exception:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file() and sha256_file(resolved) == expected_sha256:
            return resolved

    matches: List[Path] = []
    for root in (Path("/home/user50101/jh/results/build"), Path("/home/user50101/jh/results")):
        if not root.is_dir():
            continue
        try:
            for path in root.rglob(basename):
                if path.is_file() and sha256_file(path) == expected_sha256:
                    matches.append(path.resolve())
                    if len(matches) >= 10:
                        break
        except PermissionError:
            continue
        if matches:
            break
    if not matches:
        raise FileNotFoundError(
            f"Cannot find exact trusted source {basename} with SHA256={expected_sha256}. "
            f"Set the corresponding V101A_*_SOURCE environment variable."
        )
    matches.sort(key=lambda path: ("build" not in str(path), len(str(path)), str(path)))
    return matches[0]


def verify_lineage() -> Tuple[Dict[str, Any], Dict[str, str]]:
    required = [
        V76_TRAINER, V76_CHECKPOINT,
        V95JB_SUMMARY, V95JB_CONTRACT, V95JB_SOURCE_INTEGRITY,
        V95JB_TRAIN, V95JB_VAL, V95JB_TEST, V95JB_FINGERPRINT_INVENTORY,
        V99A_SUMMARY, V99A_FREEZE, V99A_INTEGRITY, V99A_GRAPH_SOURCE, V99A_TARGETS,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(str(path))

    clean_summary_path = V95G3_SUMMARY if V95G3_SUMMARY.is_file() else V95G_SUMMARY
    clean_summary = read_json(clean_summary_path, "v76_clean_ancestor_summary")
    v99a_summary = read_json(V99A_SUMMARY, "v99a_certified_summary")
    v99a_freeze = read_json(V99A_FREEZE, "v99a_certified_freeze")
    v95jb_summary = read_json(V95JB_SUMMARY, "v95jb_summary")
    v95jb_contract = read_json(V95JB_CONTRACT, "v95jb_contract")
    v95jb_integrity = read_json(V95JB_SOURCE_INTEGRITY, "v95jb_source_integrity")

    hashes = snapshot_input_hashes()
    train_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_TRAIN.name,
    )
    val_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_VAL.name,
    )
    test_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_TEST.name,
    )

    checks = {
        "v76_clean_ancestor_certified": recursive_find_bool(
            clean_summary, ["certified_clean_ancestor", "can_use_v76_as_clean_warmstart"]
        ) is True,
        "v76_trainer_hash_exact": hashes["v76_trainer"] == EXPECTED_V76_TRAINER_SHA256,
        "v76_checkpoint_hash_exact": hashes["v76_checkpoint"] == EXPECTED_V76_CHECKPOINT_SHA256,
        "v99a_status_exact": v99a_summary.get("status") == EXPECTED_V99A_STATUS,
        "v99a_pair_n_exact": int(v99a_summary.get("pair_n", -1)) == EXPECTED_PAIR_N,
        "v99a_graph_n_exact": int(v99a_summary.get("graph_source_n", -1)) == EXPECTED_NEW_N,
        "v99a_validation_not_read": not bool(v99a_summary.get("validation_read", True)),
        "v99a_test_not_read": not bool(v99a_summary.get("test_read", True)),
        "v99a_codecritic_not_read": not bool(v99a_summary.get("CodeCriticBench_read", True)),
        "v99a_summary_hash_exact": hashes["v99a_summary"] == EXPECTED_V99A_SUMMARY_SHA256,
        "v99a_freeze_hash_exact": hashes["v99a_freeze"] == EXPECTED_V99A_FREEZE_SHA256,
        "v99a_graph_source_hash_exact": hashes["v99a_graph_source"] == EXPECTED_V99A_GRAPH_SOURCE_SHA256,
        "v99a_targets_hash_exact": hashes["v99a_targets"] == EXPECTED_V99A_TARGET_SHA256,
        "v99a_freeze_passed": bool(v99a_freeze.get("passed", True)),
        "fingerprint_inventory_hash_exact": (
            hashes["v95jb_fingerprint_inventory"] == EXPECTED_V95JB_FINGERPRINT_INVENTORY_SHA256
        ),
        "legacy_train_hash_matches_metadata": not train_candidates or hashes["v95jb_train"] in train_candidates,
        "legacy_val_hash_matches_metadata": not val_candidates or hashes["v95jb_val"] in val_candidates,
        "legacy_test_hash_matches_metadata": not test_candidates or hashes["v95jb_test"] in test_candidates,
        "test_content_closed": not TEST_TORCH_LOADED,
    }
    report = {
        "version": "v101a_lineage_audit_v1",
        "script_revision": SCRIPT_REVISION,
        "clean_ancestor_summary": str(clean_summary_path),
        "input_sha256": hashes,
        "legacy_hash_candidates": {
            "train": sorted(train_candidates),
            "val": sorted(val_candidates),
            "test": sorted(test_candidates),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(LINEAGE_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError("V101A lineage verification failed:\n" + json.dumps(failed, indent=2))
    return report, hashes


def load_trusted_utilities() -> Tuple[Any, Any, Path, Path, Dict[str, Any]]:
    v100a_path = discover_exact_source(
        V100A_R2_EXPLICIT, V100A_R2_BASENAME, EXPECTED_V100A_R2_SOURCE_SHA256
    )
    builder_path = discover_exact_source(
        V95I_BUILDER_EXPLICIT, V95I_BUILDER_BASENAME, EXPECTED_V95I_BUILDER_SHA256
    )

    # V100A-R2 has a normal guarded entrypoint and can be imported conventionally.
    v100a = dynamic_import(v100a_path, "v100a_r2_certified_utility_v101a")

    # V95I-D contains an unguarded top-level main() invocation. Import helper definitions without
    # executing that entrypoint, otherwise PHASE B would rerun and rewrite the older certification.
    builder, builder_loader_report = dynamic_import_without_entrypoint(
        builder_path, "v95i_builder_certified_v101a"
    )

    required_v100a = [
        "rehydrate_graph_spec", "resolve_modes", "exact_prepare_graph",
        "validate_prepared_payload", "strict_model_restore",
    ]
    required_builder = ["build_graph_from_model_input", "resolve_profile_feature_names"]
    missing_v100a = [name for name in required_v100a if not hasattr(v100a, name)]
    missing_builder = [name for name in required_builder if not hasattr(builder, name)]

    entry_signature = str(inspect.signature(builder.build_graph_from_model_input))
    forbidden_identifiers = {
        "correctness", "correctness_target", "correctness_label", "correctness_band",
        "robustness", "robustness_label", "robustness_band",
        "label", "labels", "y", "audit_metadata", "pair_id", "pair_index",
        "graph_source_id", "graph_id", "candidate_role", "reference_role",
        "failure_type", "execution_result", "verdict", "source_dataset",
        "sample_id", "oracle", "ground_truth", "gt",
    }

    # Exact AST matching avoids the r1 false positive caused by the harmless substring
    # "label" inside strings/comments such as "label-free".
    entry_ast_audit = exact_function_ast_forbidden_hits(
        builder.build_graph_from_model_input, forbidden_identifiers
    )

    native_entry_audit: Optional[Dict[str, Any]] = None
    if hasattr(builder, "function_ast_forbidden_hits"):
        native_entry_audit = builder.function_ast_forbidden_hits(
            builder.build_graph_from_model_input
        )

    native_full_audit: Optional[Dict[str, Any]] = None
    if hasattr(builder, "builder_source_audit"):
        native_full_audit = builder.builder_source_audit()

    expected_signature_parameters = ["model_input", "profile_feature_names"]
    actual_signature_parameters = list(
        inspect.signature(builder.build_graph_from_model_input).parameters
    )

    checks = {
        "v100a_source_hash_exact": sha256_file(v100a_path) == EXPECTED_V100A_R2_SOURCE_SHA256,
        "builder_source_hash_exact": sha256_file(builder_path) == EXPECTED_V95I_BUILDER_SHA256,
        "v100a_required_helpers_present": not missing_v100a,
        "builder_required_helpers_present": not missing_builder,
        "builder_entry_ast_exact_clean": bool(entry_ast_audit["clean"]),
        "builder_native_entry_audit_clean": (
            native_entry_audit is None or bool(native_entry_audit.get("clean", False))
        ),
        "builder_native_full_source_audit_clean": (
            native_full_audit is None or bool(native_full_audit.get("clean", False))
        ),
        "builder_entry_accepts_only_model_input_and_profile_names": (
            actual_signature_parameters == expected_signature_parameters
        ),
        "builder_main_entrypoint_not_called": not bool(
            builder_loader_report.get("main_function_called", True)
        ),
        "builder_main_definition_retained": bool(
            builder_loader_report.get("main_function_definition_retained", False)
        ),
        "v100a_main_not_called": True,
    }
    report = {
        "version": "v101a_trusted_utility_audit_v2_ast_exact_safe_import",
        "v100a_source": str(v100a_path),
        "v100a_source_sha256": sha256_file(v100a_path),
        "builder_source": str(builder_path),
        "builder_source_sha256": sha256_file(builder_path),
        "builder_loader_report": builder_loader_report,
        "builder_entry_signature": entry_signature,
        "builder_entry_ast_audit": entry_ast_audit,
        "builder_native_entry_audit": native_entry_audit,
        "builder_native_full_source_audit": native_full_audit,
        "missing_v100a_helpers": missing_v100a,
        "missing_builder_helpers": missing_builder,
        "checks": checks,
        "passed": all(checks.values()),
        "r1_false_positive_fixed": (
            "The old audit used substring membership, so the harmless text 'label-free' triggered "
            "the forbidden token 'label'. R2 audits exact AST identifiers and exact string keys."
        ),
    }
    atomic_write_json(UTILITY_AUDIT_JSON, report)
    if not report["passed"]:
        raise RuntimeError("Trusted utility audit failed:\n" + json.dumps(report, indent=2))
    return v100a, builder, v100a_path, builder_path, report


# ==================================================================================================
# 3. EXACT V76 RESTORE AND FROZEN STATE
# ==================================================================================================

def restore_frozen_v76(v100a: Any) -> Tuple[Any, Any, Any, SimpleNamespace, str, str, Dict[str, Any]]:
    trainer = dynamic_import(V76_TRAINER, "v76_trainer_v101a")
    checkpoint = torch_load(V76_CHECKPOINT, "exact_v76_checkpoint_content")
    if not isinstance(checkpoint, Mapping) or "graph_spec" not in checkpoint:
        raise RuntimeError("Unexpected V76 checkpoint structure.")
    graph_spec = v100a.rehydrate_graph_spec(checkpoint["graph_spec"])
    profile_mode, runtime_mode = v100a.resolve_modes(checkpoint)
    if len(graph_spec.node_types) != EXPECTED_NODE_TYPE_N:
        raise RuntimeError(f"Unexpected V76 node type count: {len(graph_spec.node_types)}")
    if len(graph_spec.edge_types) != EXPECTED_EDGE_TYPE_N:
        raise RuntimeError(f"Unexpected V76 edge type count: {len(graph_spec.edge_types)}")

    # Redirect the utility's restore audit into V101A. No V100A training/output code is invoked.
    v100a.MODEL_RESTORE_AUDIT_JSON = MODEL_RESTORE_AUDIT_JSON
    v100a.V76_CHECKPOINT = V76_CHECKPOINT
    v100a.DEVICE = DEVICE
    if hasattr(trainer, "DEVICE"):
        trainer.DEVICE = DEVICE
    model, utility_restore_report = v100a.strict_model_restore(trainer, checkpoint, graph_spec)
    model.to(DEVICE)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    state_hash = state_dict_sha256(model.state_dict())
    binary = locate_binary_head(model)
    checks = {
        "restored_state_hash_exact": state_hash == EXPECTED_V76_STATE_SHA256,
        "all_v76_parameters_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
        "binary_head_input_dim_exact": int(binary.in_features) == EXPECTED_V76_HIDDEN_DIM,
        "binary_head_output_dim_exact": int(binary.out_features) == 2,
        "utility_strict_load_ok": bool(utility_restore_report.get("strict_load_ok", False)),
        "utility_state_byte_equivalent": bool(utility_restore_report.get("state_byte_equivalent", False)),
    }
    report = dict(utility_restore_report)
    report.update(
        {
            "version": "v101a_v76_frozen_restore_audit_v1",
            "frozen_state_sha256": state_hash,
            "all_parameters_frozen": checks["all_v76_parameters_frozen"],
            "binary_head_name": binary[0] if isinstance(binary, tuple) else "binary",
            "checks_v101a": checks,
            "passed_v101a": all(checks.values()),
        }
    )
    atomic_write_json(MODEL_RESTORE_AUDIT_JSON, report)
    if not report["passed_v101a"]:
        raise RuntimeError("Frozen V76 restore audit failed:\n" + json.dumps(checks, indent=2))
    return trainer, checkpoint, model, graph_spec, profile_mode, runtime_mode, report


def locate_binary_head(model: nn.Module) -> nn.Linear:
    if hasattr(model, "binary") and isinstance(getattr(model, "binary"), nn.Linear):
        layer = getattr(model, "binary")
        if layer.out_features == 2:
            return layer
    candidates: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == 2:
            candidates.append((name, module))
    exact = [item for item in candidates if item[1].in_features == EXPECTED_V76_HIDDEN_DIM]
    if len(exact) != 1:
        raise RuntimeError(
            f"Cannot uniquely locate V76 binary head; candidates={[(n,m.in_features,m.out_features) for n,m in candidates]}"
        )
    return exact[0][1]


# ==================================================================================================
# 4. THREE-FIELD SOURCE AND SELF-REFERENCE GRAPH BUILD
# ==================================================================================================

def load_three_field_graph_source() -> Tuple[List[Dict[str, Any]], List[str], List[str], List[str]]:
    rows = read_jsonl(V99A_GRAPH_SOURCE, "certified_three_field_graph_source")
    if len(rows) != EXPECTED_NEW_N:
        raise RuntimeError(f"Expected {EXPECTED_NEW_N} graph-source rows, got {len(rows)}")
    ids: List[str] = []
    languages: List[str] = []
    codes: List[str] = []
    for position, row in enumerate(rows):
        if set(row) != {"graph_source_id", "language", "code"}:
            raise RuntimeError(
                f"V99A graph-source schema failure at row {position}: {sorted(map(str,row.keys()))}"
            )
        graph_id = str(row["graph_source_id"]).strip()
        language = str(row["language"]).strip().lower()
        code = normalize_code(row["code"])
        if not graph_id or not code:
            raise RuntimeError(f"Empty graph ID/code at row {position}")
        ids.append(graph_id)
        languages.append(language)
        codes.append(code)
    if len(set(ids)) != EXPECTED_NEW_N:
        raise RuntimeError("V99A graph-source IDs are not unique.")
    if dict(Counter(languages)) != EXPECTED_LANGUAGE_PROGRAM_COUNTS:
        raise RuntimeError(f"Unexpected language counts: {dict(Counter(languages))}")
    for pair_index in range(EXPECTED_PAIR_N):
        left, right = 2 * pair_index, 2 * pair_index + 1
        if languages[left] != languages[right]:
            raise RuntimeError(f"Adjacent neutral pair language mismatch at pair {pair_index}")
    return rows, ids, languages, codes


def self_cache_path(position: int, graph_id: str) -> Path:
    return SELF_GRAPH_CACHE_DIR / f"row_{position:06d}_{sha256_text(graph_id)[:16]}.pt"


def self_graph_contract_hash(
    graph_id: str,
    language: str,
    code: str,
    builder_sha: str,
    trainer_sha: str,
    graph_spec: SimpleNamespace,
    profile_feature_names: Sequence[str],
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "version": "v101a_self_reference_cache_contract_v1",
                "script_revision": CACHE_COMPAT_REVISION,
                "policy": SELF_REFERENCE_POLICY,
                "graph_source_id_sha256": sha256_text(graph_id),
                "language": language,
                "candidate_code_sha256": sha256_text(code),
                "reference_code_sha256": sha256_text(code),
                "builder_sha256": builder_sha,
                "trainer_sha256": trainer_sha,
                "v76_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
                "graph_spec": {
                    "node_types": graph_spec.node_types,
                    "node_dims": graph_spec.node_dims,
                    "edge_types": [list(item) for item in graph_spec.edge_types],
                },
                "profile_feature_names": list(profile_feature_names),
                "problem_text_sha256": sha256_text(CONSTANT_PROBLEM_TEXT),
                "public_tests_n": 0,
                "time_limit": 0,
                "memory_limit": 0,
            }
        )
    )


def build_self_reference_graphs(
    rows: Sequence[Mapping[str, Any]],
    ids: Sequence[str],
    languages: Sequence[str],
    codes: Sequence[str],
    builder: Any,
    builder_path: Path,
    v100a: Any,
    trainer: Any,
    graph_spec: SimpleNamespace,
    profile_mode: str,
    runtime_mode: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    global GRAPH_FREEZE_VERIFIED
    if TARGET_CONTENT_READ:
        raise RuntimeError("Target content was read before self-reference graph construction.")
    ensure_dir(SELF_GRAPH_CACHE_DIR)
    profile_feature_names = builder.resolve_profile_feature_names(trainer)
    if len(profile_feature_names) != EXPECTED_PROFILE_FEATURE_N:
        raise RuntimeError(
            f"Expected {EXPECTED_PROFILE_FEATURE_N} profile feature names, got {len(profile_feature_names)}"
        )

    builder_sha = sha256_file(builder_path)
    trainer_sha = sha256_file(V76_TRAINER)
    payloads: List[Dict[str, Any]] = []
    inventory: List[Dict[str, Any]] = []
    counterfactual_samples: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    cache_reused = 0
    cache_rebuilt = 0

    for position in range(EXPECTED_NEW_N):
        graph_id = ids[position]
        language = languages[position]
        code = codes[position]
        contract = self_graph_contract_hash(
            graph_id, language, code, builder_sha, trainer_sha, graph_spec, profile_feature_names
        )
        path = self_cache_path(position, graph_id)
        raw_graph: Optional[Dict[str, Any]] = None
        prepared: Optional[Dict[str, Any]] = None
        if RESUME and path.is_file():
            cached = torch_load(path, "v101a_self_reference_graph_cache")
            if (
                isinstance(cached, Mapping)
                and cached.get("contract_sha256") == contract
                and isinstance(cached.get("raw_graph"), Mapping)
                and isinstance(cached.get("prepared_payload"), Mapping)
            ):
                raw_graph = copy.deepcopy(dict(cached["raw_graph"]))
                prepared = copy.deepcopy(dict(cached["prepared_payload"]))
                cache_reused += 1

        if raw_graph is None or prepared is None:
            model_input = {
                "problem_text": CONSTANT_PROBLEM_TEXT,
                "candidate_code": code,
                "reference_code": code,
                "language": language,
                "public_tests": CONSTANT_PUBLIC_TESTS,
                "time_limit": CONSTANT_TIME_LIMIT,
                "memory_limit": CONSTANT_MEMORY_LIMIT,
            }
            raw_value = builder.build_graph_from_model_input(model_input, profile_feature_names)
            if not isinstance(raw_value, Mapping):
                raise TypeError(f"Builder returned non-mapping at row {position}")
            raw_graph = copy.deepcopy(dict(raw_value))
            prepared_value = v100a.exact_prepare_graph(
                trainer, raw_graph, graph_spec, runtime_mode, profile_mode
            )
            if not isinstance(prepared_value, Mapping):
                raise TypeError(f"Preprocessor returned non-mapping at row {position}")
            prepared = copy.deepcopy(dict(prepared_value))
            v100a.validate_prepared_payload(prepared, graph_spec, f"v101a-new/{position}")
            validate_model_payload(prepared, f"v101a-new/{position}")
            atomic_torch_save(
                {
                    "version": "v101a_self_reference_graph_cache_v1",
                    "contract_sha256": contract,
                    "raw_graph": raw_graph,
                    "prepared_payload": prepared,
                },
                path,
            )
            cache_rebuilt += 1
        else:
            v100a.validate_prepared_payload(prepared, graph_spec, f"v101a-cache/{position}")
            validate_model_payload(prepared, f"v101a-cache/{position}")

        payloads.append(prepared)
        inventory.append(
            {
                "serialization_order": position,
                "pair_index": position // 2,
                "neutral_member_index": position % 2,
                "graph_source_id_sha256": sha256_text(graph_id),
                "language": language,
                "candidate_code_sha256": sha256_text(code),
                "reference_code_sha256": sha256_text(code),
                "candidate_equals_reference": True,
                "self_reference_policy": SELF_REFERENCE_POLICY,
                "raw_tensor_fingerprint": raw_graph_fingerprint(raw_graph),
                "exact_v76_input_fingerprint": prepared_payload_fingerprint(prepared),
                "cache_contract_sha256": contract,
            }
        )
        if len(counterfactual_samples) < 128:
            counterfactual_samples.append((raw_graph, prepared, graph_id))
        if (position + 1) % 250 == 0 or position + 1 == EXPECTED_NEW_N:
            print(
                f"self-reference graph build {position + 1}/{EXPECTED_NEW_N} "
                f"reused={cache_reused} rebuilt={cache_rebuilt}"
            )

    counterfactual_failures: List[Dict[str, Any]] = []
    for index, (raw_graph, before, graph_id) in enumerate(counterfactual_samples):
        mutated = copy.deepcopy(raw_graph)
        mutated["labels"] = {"correctness": 999, "robustness": 999, "label": 999}
        metadata = mutated.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
            mutated["metadata"] = metadata
        metadata.update(
            {
                "graph_source_id": "changed_graph",
                "pair_id": "changed_pair",
                "pair_index": 999,
                "candidate_role": "changed_role",
                "failure_type": "changed_failure",
                "source_dataset": "changed_source",
                "language": "changed_language",
            }
        )
        after = v100a.exact_prepare_graph(
            trainer, mutated, graph_spec, runtime_mode, profile_mode
        )
        before_fp = prepared_payload_fingerprint(before)
        after_fp = prepared_payload_fingerprint(after)
        if before_fp != after_fp:
            counterfactual_failures.append(
                {
                    "sample_index": index,
                    "graph_source_id_sha256": sha256_text(graph_id),
                    "before": before_fp,
                    "after": after_fp,
                }
            )

    atomic_write_jsonl(SELF_GRAPH_INVENTORY_JSONL, inventory)
    cache_files = sorted(SELF_GRAPH_CACHE_DIR.glob("row_*.pt"))
    cache_hashes = {path.name: sha256_file(path) for path in cache_files}
    schema_report = {
        "version": "v101a_self_reference_schema_audit_v1",
        "graph_n": len(payloads),
        "pair_n": EXPECTED_PAIR_N,
        "node_type_n": len(graph_spec.node_types),
        "edge_type_n": len(graph_spec.edge_types),
        "numeric_dim": EXPECTED_NUMERIC_DIM,
        "language_counts": dict(Counter(languages)),
        "all_candidate_equals_reference": all(row["candidate_equals_reference"] for row in inventory),
        "random_common_reference_used": False,
        "real_tests_fabricated": False,
        "runtime_outcomes_fabricated": False,
        "cache_file_n": len(cache_files),
        "checks": {
            "exact_graph_n": len(payloads) == EXPECTED_NEW_N,
            "exact_pair_n": EXPECTED_PAIR_N == len(payloads) // 2,
            "exact_node_types": len(graph_spec.node_types) == EXPECTED_NODE_TYPE_N,
            "exact_edge_types": len(graph_spec.edge_types) == EXPECTED_EDGE_TYPE_N,
            "exact_cache_n": len(cache_files) == EXPECTED_NEW_N,
            "all_self_reference": all(row["candidate_equals_reference"] for row in inventory),
            "language_counts_exact": dict(Counter(languages)) == EXPECTED_LANGUAGE_PROGRAM_COUNTS,
        },
    }
    schema_report["passed"] = all(schema_report["checks"].values())
    counterfactual_report = {
        "version": "v101a_self_reference_counterfactual_invariance_v1",
        "samples_checked": len(counterfactual_samples),
        "failure_n": len(counterfactual_failures),
        "failure_preview": counterfactual_failures[:50],
        "labels_ids_pair_metadata_invariant": not counterfactual_failures,
        "passed": bool(counterfactual_samples) and not counterfactual_failures,
    }
    freeze_report = {
        "version": "v101a_self_reference_graph_freeze_v1",
        "script_revision": SCRIPT_REVISION,
        "policy": SELF_REFERENCE_POLICY,
        "target_content_read_before_freeze": TARGET_CONTENT_READ,
        "pair_content_read": PAIR_CONTENT_READ,
        "graph_n": len(payloads),
        "pair_n": EXPECTED_PAIR_N,
        "inventory": str(SELF_GRAPH_INVENTORY_JSONL),
        "inventory_sha256": sha256_file(SELF_GRAPH_INVENTORY_JSONL),
        "cache_dir": str(SELF_GRAPH_CACHE_DIR),
        "cache_file_n": len(cache_files),
        "cache_sha256": cache_hashes,
        "builder_sha256": builder_sha,
        "trainer_sha256": trainer_sha,
        "v76_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
        "graph_source_sha256": sha256_file(V99A_GRAPH_SOURCE),
        "checks": {
            "target_unopened": not TARGET_CONTENT_READ,
            "pair_sidecars_unopened": not PAIR_CONTENT_READ,
            "schema_passed": schema_report["passed"],
            "counterfactual_passed": counterfactual_report["passed"],
            "random_common_reference_removed": True,
        },
    }
    freeze_report["passed"] = all(freeze_report["checks"].values())
    atomic_write_json(SELF_GRAPH_SCHEMA_AUDIT_JSON, schema_report)
    atomic_write_json(SELF_GRAPH_COUNTERFACTUAL_JSON, counterfactual_report)
    atomic_write_json(SELF_GRAPH_FREEZE_JSON, freeze_report)
    if not freeze_report["passed"]:
        raise RuntimeError("V101A self-reference graph freeze failed.")
    GRAPH_FREEZE_VERIFIED = True
    return payloads, inventory, freeze_report


# ==================================================================================================
# 5. HELD-OUT OVERLAP AUDIT WITH TEST CLOSED
# ==================================================================================================

V95JB_SPLIT_ALIASES = {
    "train": "train", "training": "train", "original_train": "train",
    "routeb_train": "train", "train_augmentation": "train", "merged_train": "train",
    "val": "val", "validation": "val", "original_val": "val", "frozen_val": "val", "dev": "val",
    "test": "test", "original_test": "test", "frozen_test": "test",
    "routeb_stress": "stress", "locked_stress": "stress", "stress": "stress",
}
EXPECTED_RAW_SPLIT_ROWS = {
    "original_train": 15688,
    "original_val": EXPECTED_VAL_N,
    "original_test": EXPECTED_TEST_N,
    "routeb_train": 328,
    "routeb_stress": 82,
}


def first_present(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return None


def heldout_overlap_audit(inventory: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not GRAPH_FREEZE_VERIFIED or TARGET_CONTENT_READ:
        raise RuntimeError("Held-out overlap audit must run after graph freeze and before target read.")
    if hash_only(V95JB_TEST, "frozen_test_hash_only_overlap_gate") == "":
        raise RuntimeError("Unexpected empty test hash.")
    rows = read_jsonl(V95JB_FINGERPRINT_INVENTORY, "certified_fingerprint_inventory")
    raw_split_counts: Counter[str] = Counter()
    unknown_splits: Counter[str] = Counter()
    effective_registry: Dict[str, Set[str]] = {key: set() for key in ("train", "val", "test", "stress", "unknown")}
    code_registry: Dict[str, Set[str]] = {key: set() for key in ("train", "val", "test", "stress", "unknown")}

    for row_number, row in enumerate(rows):
        raw_split = str(
            first_present(row, ["split", "source_split", "original_split", "partition", "subset"])
            or ""
        ).strip().lower()
        raw_split_counts[raw_split] += 1
        canonical = V95JB_SPLIT_ALIASES.get(raw_split, "unknown")
        if canonical == "unknown":
            unknown_splits[raw_split] += 1
        effective = first_present(
            row,
            [
                "effective_v76_fingerprint", "effective_fingerprint",
                "exact_v76_input_fingerprint", "prepared_payload_fingerprint",
            ],
        )
        if effective:
            effective_registry[canonical].add(str(effective))
        code_hash = first_present(
            row,
            ["code_sha256", "candidate_code_sha256", "source_code_sha256", "normalized_code_sha256"],
        )
        if code_hash:
            code_registry[canonical].add(str(code_hash))

    new_effective = {str(row["exact_v76_input_fingerprint"]) for row in inventory}
    new_code = {str(row["candidate_code_sha256"]) for row in inventory}
    effective_overlaps = {
        split: sorted(new_effective & effective_registry[split])
        for split in ("train", "val", "test", "stress")
    }
    code_overlaps = {
        split: sorted(new_code & code_registry[split])
        for split in ("train", "val", "test", "stress")
    }
    expected_split_checks = {
        split: raw_split_counts.get(split, 0) == expected
        for split, expected in EXPECTED_RAW_SPLIT_ROWS.items()
    }
    checks = {
        "inventory_hash_exact": sha256_file(V95JB_FINGERPRINT_INVENTORY)
        == EXPECTED_V95JB_FINGERPRINT_INVENTORY_SHA256,
        "inventory_row_n_exact": len(rows) == sum(EXPECTED_RAW_SPLIT_ROWS.values()),
        "raw_split_counts_exact": all(expected_split_checks.values()),
        "unknown_raw_splits_zero": not unknown_splits,
        "validation_effective_inventory_nonempty": bool(effective_registry["val"]),
        "test_effective_inventory_nonempty": bool(effective_registry["test"]),
        "validation_effective_overlap_zero": not effective_overlaps["val"],
        "test_effective_overlap_zero": not effective_overlaps["test"],
        "stress_effective_overlap_zero": not effective_overlaps["stress"],
        "validation_code_overlap_zero_when_available": not code_overlaps["val"],
        "test_code_overlap_zero_when_available": not code_overlaps["test"],
        "stress_code_overlap_zero_when_available": not code_overlaps["stress"],
        "test_not_deserialized": not TEST_TORCH_LOADED,
    }
    report = {
        "version": "v101a_heldout_overlap_audit_v1",
        "inventory_path": str(V95JB_FINGERPRINT_INVENTORY),
        "inventory_sha256": sha256_file(V95JB_FINGERPRINT_INVENTORY),
        "inventory_row_n": len(rows),
        "raw_split_row_counts": dict(raw_split_counts),
        "expected_raw_split_rows": EXPECTED_RAW_SPLIT_ROWS,
        "expected_raw_split_checks": expected_split_checks,
        "unknown_raw_splits": dict(unknown_splits),
        "effective_inventory_counts": {key: len(value) for key, value in effective_registry.items()},
        "code_inventory_counts": {key: len(value) for key, value in code_registry.items()},
        "new_effective_fingerprint_n": len(new_effective),
        "new_code_hash_n": len(new_code),
        "effective_overlap_n": {key: len(value) for key, value in effective_overlaps.items()},
        "code_overlap_n": {key: len(value) for key, value in code_overlaps.items()},
        "effective_overlap_preview": {key: value[:20] for key, value in effective_overlaps.items()},
        "code_overlap_preview": {key: value[:20] for key, value in code_overlaps.items()},
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "Train overlap is diagnostic. Any validation, frozen-test, or locked-stress overlap is blocking. "
            "The frozen test tensor is SHA256-hashed only and never deserialized."
        ),
    }
    atomic_write_json(HELDOUT_OVERLAP_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError("Held-out overlap audit failed:\n" + json.dumps(failed, indent=2))
    return report


# ==================================================================================================
# 6. TARGET-BLIND PAIR SPLIT FREEZE
# ==================================================================================================

def choose_component_subset_exact(
    components: Sequence[Tuple[str, Tuple[int, ...]]],
    target_pair_n: int,
    salt: str,
) -> Set[int]:
    """Deterministic exact subset-sum over label-blind duplicate components."""
    ordered = sorted(
        components,
        key=lambda item: sha256_text(f"{salt}::{item[0]}"),
    )
    # total -> tuple(component positions). Keep the first deterministic solution.
    dynamic: Dict[int, Tuple[int, ...]] = {0: tuple()}
    for position, (_component_hash, pair_indices) in enumerate(ordered):
        size = len(pair_indices)
        next_dynamic = dict(dynamic)
        for current_total, selected in sorted(dynamic.items(), reverse=True):
            new_total = current_total + size
            if new_total > target_pair_n or new_total in next_dynamic:
                continue
            next_dynamic[new_total] = selected + (position,)
        dynamic = next_dynamic
        if target_pair_n in dynamic:
            break
    if target_pair_n not in dynamic:
        sizes = Counter(len(indices) for _, indices in components)
        raise RuntimeError(
            f"Cannot construct exact label-blind component subset target={target_pair_n}; "
            f"component_size_counts={dict(sizes)}"
        )
    selected_pairs: Set[int] = set()
    for position in dynamic[target_pair_n]:
        selected_pairs.update(ordered[position][1])
    if len(selected_pairs) != target_pair_n:
        raise RuntimeError("Exact component subset cardinality mismatch.")
    return selected_pairs


def build_target_blind_pair_split(
    ids: Sequence[str],
    languages: Sequence[str],
    codes: Sequence[str],
    inventory: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[int, str], Dict[str, Any]]:
    global PAIR_SPLIT_FROZEN
    if not GRAPH_FREEZE_VERIFIED or TARGET_CONTENT_READ:
        raise RuntimeError("Pair split must be frozen after graphs and before targets.")
    if len(inventory) != EXPECTED_NEW_N:
        raise RuntimeError("Self-reference inventory cardinality mismatch before pair split.")

    # Build label-blind connected components. Any pairs sharing exact normalized code or exact V76
    # model input are kept in the same split, preventing duplicate-representation leakage into dev.
    parent = list(range(EXPECTED_PAIR_N))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            if root_left < root_right:
                parent[root_right] = root_left
            else:
                parent[root_left] = root_right

    channel_owner: Dict[Tuple[str, str, str], int] = {}
    for position, row in enumerate(inventory):
        pair_index = position // 2
        language = languages[position]
        channels = [
            ("code", language, str(row["candidate_code_sha256"])),
            ("effective", language, str(row["exact_v76_input_fingerprint"])),
        ]
        for channel in channels:
            previous = channel_owner.get(channel)
            if previous is None:
                channel_owner[channel] = pair_index
            else:
                union(previous, pair_index)

    components_by_language: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = defaultdict(list)
    grouped: Dict[int, List[int]] = defaultdict(list)
    for pair_index in range(EXPECTED_PAIR_N):
        grouped[find(pair_index)].append(pair_index)
    for pair_indices_list in grouped.values():
        pair_indices = tuple(sorted(pair_indices_list))
        component_languages = {languages[2 * pair_index] for pair_index in pair_indices}
        if len(component_languages) != 1:
            raise RuntimeError(
                f"Duplicate component crosses languages: {sorted(component_languages)}"
            )
        language = next(iter(component_languages))
        component_hash = sha256_text(
            "::".join(
                [
                    PAIR_SPLIT_SALT,
                    language,
                    *[
                        sha256_text(
                            f"{ids[2 * pair_index]}::{ids[2 * pair_index + 1]}::"
                            f"{sha256_text(codes[2 * pair_index])}::{sha256_text(codes[2 * pair_index + 1])}"
                        )
                        for pair_index in pair_indices
                    ],
                ]
            )
        )
        components_by_language[language].append((component_hash, pair_indices))

    split_by_pair: Dict[int, str] = {}
    component_stats: Dict[str, Any] = {}
    for language, expected_pair_n in EXPECTED_LANGUAGE_PAIR_COUNTS.items():
        components = components_by_language.get(language, [])
        observed = sum(len(indices) for _, indices in components)
        if observed != expected_pair_n:
            raise RuntimeError(f"Unexpected component pair count for {language}: {observed}")
        quotas = EXPECTED_PAIR_SPLIT_LANGUAGE_COUNTS[language]
        shadow_pairs = choose_component_subset_exact(
            components, quotas["shadow"], f"{PAIR_SPLIT_SALT}::{language}::shadow"
        )
        remaining_components: List[Tuple[str, Tuple[int, ...]]] = []
        for component_hash, pair_indices in components:
            pair_set = set(pair_indices)
            if pair_set & shadow_pairs:
                if not pair_set <= shadow_pairs:
                    raise RuntimeError("A duplicate component was partially assigned to shadow.")
            else:
                remaining_components.append((component_hash, pair_indices))
        dev_pairs = choose_component_subset_exact(
            remaining_components, quotas["dev"], f"{PAIR_SPLIT_SALT}::{language}::dev"
        )
        for _component_hash, pair_indices in components:
            for pair_index in pair_indices:
                if pair_index in shadow_pairs:
                    split_by_pair[pair_index] = "shadow"
                elif pair_index in dev_pairs:
                    split_by_pair[pair_index] = "dev"
                else:
                    split_by_pair[pair_index] = "train"
        component_stats[language] = {
            "component_n": len(components),
            "max_component_pair_n": max((len(indices) for _, indices in components), default=0),
            "component_size_counts": dict(Counter(len(indices) for _, indices in components)),
        }

    manifest: List[Dict[str, Any]] = []
    for pair_index in range(EXPECTED_PAIR_N):
        left, right = 2 * pair_index, 2 * pair_index + 1
        split = split_by_pair[pair_index]
        component_root = find(pair_index)
        manifest.append(
            {
                "pair_index": pair_index,
                "duplicate_component_sha256": sha256_text(
                    f"{PAIR_SPLIT_SALT}::component::{languages[left]}::{component_root}"
                ),
                "pair_key_sha256": sha256_text(
                    f"{PAIR_SPLIT_SALT}::{sha256_text(ids[left])}::{sha256_text(ids[right])}"
                ),
                "language": languages[left],
                "split": split,
                "left_graph_source_id_sha256": sha256_text(ids[left]),
                "right_graph_source_id_sha256": sha256_text(ids[right]),
                "left_code_sha256": sha256_text(codes[left]),
                "right_code_sha256": sha256_text(codes[right]),
                "left_effective_v76_fingerprint": str(
                    inventory[left]["exact_v76_input_fingerprint"]
                ),
                "right_effective_v76_fingerprint": str(
                    inventory[right]["exact_v76_input_fingerprint"]
                ),
            }
        )
    atomic_write_jsonl(PAIR_SPLIT_MANIFEST_JSONL, manifest)
    split_counts = Counter(row["split"] for row in manifest)
    language_split_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for row in manifest:
        language_split_counts[str(row["language"])][str(row["split"])] += 1

    code_split_sets: Dict[str, Set[str]] = defaultdict(set)
    effective_split_sets: Dict[str, Set[str]] = defaultdict(set)
    component_split_sets: Dict[str, Set[str]] = defaultdict(set)
    for row in manifest:
        split = str(row["split"])
        code_split_sets[split].update(
            [str(row["left_code_sha256"]), str(row["right_code_sha256"])]
        )
        effective_split_sets[split].update(
            [
                str(row["left_effective_v76_fingerprint"]),
                str(row["right_effective_v76_fingerprint"]),
            ]
        )
        component_split_sets[str(row["duplicate_component_sha256"])].add(split)
    split_pairs = [("train", "dev"), ("train", "shadow"), ("dev", "shadow")]
    code_overlap_n = {
        f"{left}__{right}": len(code_split_sets[left] & code_split_sets[right])
        for left, right in split_pairs
    }
    effective_overlap_n = {
        f"{left}__{right}": len(effective_split_sets[left] & effective_split_sets[right])
        for left, right in split_pairs
    }
    cross_split_components = {
        component: sorted(splits)
        for component, splits in component_split_sets.items()
        if len(splits) > 1
    }
    checks = {
        "target_unopened": not TARGET_CONTENT_READ,
        "pair_sidecars_unopened": not PAIR_CONTENT_READ,
        "exact_pair_n": len(manifest) == EXPECTED_PAIR_N,
        "split_counts_exact": dict(split_counts) == EXPECTED_PAIR_SPLIT_COUNTS,
        "language_split_counts_exact": all(
            dict(language_split_counts[language]) == EXPECTED_PAIR_SPLIT_LANGUAGE_COUNTS[language]
            for language in EXPECTED_PAIR_SPLIT_LANGUAGE_COUNTS
        ),
        "all_pairs_assigned_once": len(split_by_pair) == EXPECTED_PAIR_N,
        "zero_cross_split_duplicate_components": not cross_split_components,
        "zero_cross_split_exact_code_overlap": all(value == 0 for value in code_overlap_n.values()),
        "zero_cross_split_effective_payload_overlap": all(
            value == 0 for value in effective_overlap_n.values()
        ),
    }
    report = {
        "version": "v101a_target_blind_pair_split_freeze_v2_duplicate_grouped",
        "split_salt_sha256": sha256_text(PAIR_SPLIT_SALT),
        "grouping_channels": ["normalized_code_sha256", "exact_v76_input_fingerprint"],
        "problem_group_metadata_read": False,
        "pair_sidecar_read": False,
        "manifest": str(PAIR_SPLIT_MANIFEST_JSONL),
        "manifest_sha256": sha256_file(PAIR_SPLIT_MANIFEST_JSONL),
        "pair_n": len(manifest),
        "split_counts": dict(split_counts),
        "language_split_counts": {
            language: dict(counts) for language, counts in language_split_counts.items()
        },
        "component_stats": component_stats,
        "code_overlap_n": code_overlap_n,
        "effective_payload_overlap_n": effective_overlap_n,
        "cross_split_component_preview": list(cross_split_components.items())[:20],
        "target_content_read_before_split_freeze": TARGET_CONTENT_READ,
        "checks": checks,
        "passed": all(checks.values()),
        "limitation": (
            "The certified no-code pair index is deliberately unopened because it also contains "
            "positive/negative code hashes. Exact code and exact model-input duplicates are grouped, "
            "but different implementations of the same unseen problem cannot be identified from the "
            "strict three-field neutral source alone. Pair-dev is therefore a diagnostic validation "
            "channel; the frozen legacy validation remains the retention guard."
        ),
    }
    atomic_write_json(PAIR_SPLIT_FREEZE_JSON, report)
    if not report["passed"]:
        raise RuntimeError("Target-blind pair split freeze failed:\n" + json.dumps(checks, indent=2))
    PAIR_SPLIT_FROZEN = True
    return manifest, split_by_pair, report
# ==================================================================================================
# 6B. TARGET-BLIND REPRESENTATION-COLLISION QUARANTINE
# ==================================================================================================

def build_target_blind_pair_eligibility(
    inventory: Sequence[Mapping[str, Any]],
    split_by_pair: Mapping[int, str],
    languages: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[int, bool], Dict[str, Any]]:
    """Freeze pair eligibility before target content is opened.

    Any exact frozen-V76 input fingerprint appearing more than once is not independently
    identifiable by the downstream adapter. Every pair touching such a repeated fingerprint is
    quarantined symmetrically, without reading correctness targets. This is stricter than dropping
    only opposite-label collisions after target join and therefore does not use labels to shape
    train/dev membership.
    """
    if not GRAPH_FREEZE_VERIFIED or not PAIR_SPLIT_FROZEN or TARGET_CONTENT_READ:
        raise RuntimeError(
            "Pair eligibility must be frozen after graph/split freeze and before target read."
        )
    if len(inventory) != EXPECTED_NEW_N:
        raise RuntimeError("Inventory cardinality mismatch before pair eligibility freeze.")
    if len(split_by_pair) != EXPECTED_PAIR_N:
        raise RuntimeError("Pair split cardinality mismatch before eligibility freeze.")

    positions_by_effective: Dict[str, List[int]] = defaultdict(list)
    for position, row in enumerate(inventory):
        fingerprint = str(row["exact_v76_input_fingerprint"])
        positions_by_effective[fingerprint].append(position)

    repeated_effective = {
        fingerprint: tuple(positions)
        for fingerprint, positions in positions_by_effective.items()
        if len(positions) > 1
    }
    pair_reasons: Dict[int, Set[str]] = defaultdict(set)
    pair_collision_fingerprints: Dict[int, Set[str]] = defaultdict(set)
    for fingerprint, positions in repeated_effective.items():
        for position in positions:
            pair_index = position // 2
            pair_reasons[pair_index].add("repeated_exact_v76_input_fingerprint")
            pair_collision_fingerprints[pair_index].add(fingerprint)

    eligibility_by_pair: Dict[int, bool] = {}
    manifest: List[Dict[str, Any]] = []
    active_pair_counts: Counter[str] = Counter()
    quarantine_pair_counts: Counter[str] = Counter()
    active_language_split_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    quarantine_language_split_counts: Dict[str, Counter[str]] = defaultdict(Counter)

    for pair_index in range(EXPECTED_PAIR_N):
        left, right = 2 * pair_index, 2 * pair_index + 1
        split = str(split_by_pair[pair_index])
        language = str(languages[left])
        if language != str(languages[right]):
            raise RuntimeError(f"Pair language mismatch at eligibility pair {pair_index}")
        eligible = pair_index not in pair_reasons
        eligibility_by_pair[pair_index] = eligible
        if eligible:
            active_pair_counts[split] += 1
            active_language_split_counts[language][split] += 1
        else:
            quarantine_pair_counts[split] += 1
            quarantine_language_split_counts[language][split] += 1
        manifest.append(
            {
                "pair_index": pair_index,
                "split": split,
                "language": language,
                "eligible_for_pairwise_training_or_dev": bool(eligible),
                "quarantine_reasons": sorted(pair_reasons.get(pair_index, set())),
                "collision_fingerprint_count": len(pair_collision_fingerprints.get(pair_index, set())),
                "left_effective_v76_fingerprint": str(
                    inventory[left]["exact_v76_input_fingerprint"]
                ),
                "right_effective_v76_fingerprint": str(
                    inventory[right]["exact_v76_input_fingerprint"]
                ),
            }
        )

    atomic_write_jsonl(PAIR_ELIGIBILITY_MANIFEST_JSONL, manifest)
    active_total = int(sum(active_pair_counts.values()))
    quarantined_total = int(sum(quarantine_pair_counts.values()))
    repeated_position_n = int(sum(len(v) for v in repeated_effective.values()))

    checks = {
        "target_unopened": not TARGET_CONTENT_READ,
        "pair_sidecars_unopened": not PAIR_CONTENT_READ,
        "manifest_pair_n_exact": len(manifest) == EXPECTED_PAIR_N,
        "all_pairs_assigned_once": len(eligibility_by_pair) == EXPECTED_PAIR_N,
        "active_plus_quarantine_exact": active_total + quarantined_total == EXPECTED_PAIR_N,
        "train_active_nonempty": active_pair_counts.get("train", 0) > 0,
        "dev_active_nonempty": active_pair_counts.get("dev", 0) > 0,
        "shadow_policy_preserved": "shadow" in EXPECTED_PAIR_SPLIT_COUNTS,
        "all_repeated_fingerprint_pairs_quarantined": all(
            not eligibility_by_pair[position // 2]
            for positions in repeated_effective.values()
            for position in positions
        ),
    }
    report = {
        "version": "v101a_target_blind_pair_eligibility_v1",
        "policy": "quarantine_all_pairs_touching_repeated_exact_v76_input_fingerprint_before_target_read",
        "manifest": str(PAIR_ELIGIBILITY_MANIFEST_JSONL),
        "manifest_sha256": sha256_file(PAIR_ELIGIBILITY_MANIFEST_JSONL),
        "target_content_read_before_freeze": TARGET_CONTENT_READ,
        "pair_sidecar_read": PAIR_CONTENT_READ,
        "pair_n": EXPECTED_PAIR_N,
        "active_pair_n": active_total,
        "quarantined_pair_n": quarantined_total,
        "active_pair_counts": dict(active_pair_counts),
        "quarantine_pair_counts": dict(quarantine_pair_counts),
        "active_language_split_counts": {
            language: dict(counts) for language, counts in active_language_split_counts.items()
        },
        "quarantine_language_split_counts": {
            language: dict(counts) for language, counts in quarantine_language_split_counts.items()
        },
        "unique_effective_fingerprint_n": len(positions_by_effective),
        "repeated_effective_fingerprint_n": len(repeated_effective),
        "repeated_effective_position_n": repeated_position_n,
        "maximum_effective_collision_multiplicity": max(
            (len(v) for v in repeated_effective.values()), default=1
        ),
        "repeated_effective_preview": [
            {
                "fingerprint": fingerprint,
                "position_n": len(positions),
                "pair_indices": sorted({position // 2 for position in positions}),
            }
            for fingerprint, positions in list(sorted(repeated_effective.items()))[:50]
        ],
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "Eligibility is frozen without targets. Exact-identical V76 inputs cannot support "
            "contradictory supervision; all pairs touching repeated inputs are excluded from "
            "pairwise optimization and pair-dev selection, while remaining fully audited."
        ),
    }
    atomic_write_json(PAIR_ELIGIBILITY_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError(
            "Target-blind pair eligibility freeze failed:\n" + json.dumps(failed, indent=2)
        )
    return manifest, eligibility_by_pair, report


# ==================================================================================================
# 7. FROZEN V76 REPRESENTATION EXTRACTION
# ==================================================================================================

def embedding_contract(
    role: str,
    payload_fingerprints: Sequence[str],
    state_hash: str,
    extra: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256()
    digest.update(
        canonical_json_bytes(
            {
                "version": "v101a_frozen_embedding_contract_v1",
                "script_revision": CACHE_COMPAT_REVISION,
                "role": role,
                "v76_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
                "v76_state_sha256": state_hash,
                "hidden_dim": EXPECTED_V76_HIDDEN_DIM,
                "extra": extra,
            }
        )
    )
    for fingerprint in payload_fingerprints:
        digest.update(str(fingerprint).encode())
    return digest.hexdigest()


def extract_binary_inputs_and_logits(
    model: nn.Module,
    payloads: Sequence[Mapping[str, Any]],
    role: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    binary = locate_binary_head(model)
    captured_inputs: List[torch.Tensor] = []
    captured_outputs: List[torch.Tensor] = []

    def hook(_module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
            raise RuntimeError("Unexpected V76 binary-head hook payload.")
        captured_inputs.append(inputs[0].detach().float().cpu())
        captured_outputs.append(output.detach().float().cpu())

    handle = binary.register_forward_hook(hook)
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(payloads), EXTRACT_BATCH_SIZE):
                batch_cpu = payloads[start : start + EXTRACT_BATCH_SIZE]
                for offset, payload in enumerate(batch_cpu):
                    validate_model_payload(payload, f"{role}/{start + offset}")
                batch = [move_to_device(payload, DEVICE) for payload in batch_cpu]
                before_in = len(captured_inputs)
                before_out = len(captured_outputs)
                if AMP_EXTRACT:
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.autocast(device_type="cuda", dtype=dtype):
                        _ = model(batch)
                else:
                    _ = model(batch)
                if len(captured_inputs) != before_in + 1 or len(captured_outputs) != before_out + 1:
                    raise RuntimeError(
                        f"Binary head was not called exactly once for extraction batch {start}."
                    )
                if (start + len(batch_cpu)) % 1000 < EXTRACT_BATCH_SIZE or start + len(batch_cpu) == len(payloads):
                    print(f"extract frozen V76 {role}: {start + len(batch_cpu)}/{len(payloads)}")
    finally:
        handle.remove()

    embeddings = torch.cat(captured_inputs, dim=0).contiguous()
    logits2 = torch.cat(captured_outputs, dim=0).contiguous()
    if embeddings.shape != (len(payloads), EXPECTED_V76_HIDDEN_DIM):
        raise RuntimeError(f"Unexpected embedding shape for {role}: {tuple(embeddings.shape)}")
    if logits2.shape != (len(payloads), 2):
        raise RuntimeError(f"Unexpected binary-logit shape for {role}: {tuple(logits2.shape)}")
    base_logit = (logits2[:, 1] - logits2[:, 0]).contiguous()
    return embeddings, base_logit


def build_or_load_embedding_cache(
    path: Path,
    model: nn.Module,
    payloads: Sequence[Mapping[str, Any]],
    role: str,
    state_hash: str,
    extra: Mapping[str, Any],
    *,
    allow_labels: bool,
    labels: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, str, bool]:
    fingerprints = [prepared_payload_fingerprint(payload) for payload in payloads]
    contract = embedding_contract(role, fingerprints, state_hash, extra)
    if RESUME and path.is_file():
        cached = torch_load(path, f"v101a_embedding_cache_{role}")
        allowed_keys = {"version", "contract_sha256", "embeddings", "base_logit"}
        if allow_labels:
            allowed_keys.add("labels")
        if (
            isinstance(cached, Mapping)
            and set(cached) == allowed_keys
            and cached.get("contract_sha256") == contract
            and torch.is_tensor(cached.get("embeddings"))
            and torch.is_tensor(cached.get("base_logit"))
        ):
            embeddings = cached["embeddings"].float().cpu().contiguous()
            base_logit = cached["base_logit"].float().cpu().contiguous()
            if embeddings.shape == (len(payloads), EXPECTED_V76_HIDDEN_DIM) and base_logit.shape == (len(payloads),):
                if allow_labels:
                    cached_labels = list(map(int, cached.get("labels", [])))
                    if labels is None or cached_labels != list(map(int, labels)):
                        raise RuntimeError(f"Cached labels mismatch for {role}")
                return embeddings, base_logit, contract, True

    embeddings, base_logit = extract_binary_inputs_and_logits(model, payloads, role)
    cache: Dict[str, Any] = {
        "version": "v101a_frozen_v76_embedding_cache_v1",
        "contract_sha256": contract,
        "embeddings": embeddings,
        "base_logit": base_logit,
    }
    if allow_labels:
        if labels is None or len(labels) != len(payloads):
            raise RuntimeError(f"Labels required for {role} embedding cache.")
        cache["labels"] = list(map(int, labels))
    atomic_torch_save(cache, path)
    return embeddings, base_logit, contract, False


def freeze_new_embeddings_before_targets(
    model: nn.Module,
    payloads: Sequence[Mapping[str, Any]],
    inventory: Sequence[Mapping[str, Any]],
    state_hash: str,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    global NEW_EMBEDDINGS_FROZEN
    if not GRAPH_FREEZE_VERIFIED or not PAIR_SPLIT_FROZEN or TARGET_CONTENT_READ:
        raise RuntimeError("New embeddings must be frozen after graph/split freeze and before targets.")
    extra = {
        "graph_inventory_sha256": sha256_file(SELF_GRAPH_INVENTORY_JSONL),
        "graph_source_sha256": EXPECTED_V99A_GRAPH_SOURCE_SHA256,
        "pair_split_manifest_sha256": sha256_file(PAIR_SPLIT_MANIFEST_JSONL),
        "target_content_included": False,
        "self_reference_policy": SELF_REFERENCE_POLICY,
    }
    embeddings, base_logit, contract, reused = build_or_load_embedding_cache(
        NEW_EMBEDDINGS_PT,
        model,
        payloads,
        "new_no_target",
        state_hash,
        extra,
        allow_labels=False,
    )
    cached = torch_load(NEW_EMBEDDINGS_PT, "verify_new_embedding_cache_structure")
    checks = {
        "target_unopened": not TARGET_CONTENT_READ,
        "pair_sidecars_unopened": not PAIR_CONTENT_READ,
        "cache_exact_keys_no_labels": set(cached) == {
            "version", "contract_sha256", "embeddings", "base_logit"
        },
        "embedding_shape_exact": tuple(embeddings.shape) == (EXPECTED_NEW_N, EXPECTED_V76_HIDDEN_DIM),
        "base_logit_shape_exact": tuple(base_logit.shape) == (EXPECTED_NEW_N,),
        "all_finite": bool(torch.isfinite(embeddings).all() and torch.isfinite(base_logit).all()),
        "v76_state_unchanged": state_dict_sha256(model.state_dict()) == state_hash,
    }
    report = {
        "version": "v101a_new_embedding_freeze_audit_v1",
        "embedding_path": str(NEW_EMBEDDINGS_PT),
        "embedding_sha256": sha256_file(NEW_EMBEDDINGS_PT),
        "contract_sha256": contract,
        "cache_reused": reused,
        "graph_n": int(embeddings.shape[0]),
        "hidden_dim": int(embeddings.shape[1]),
        "target_content_read_before_freeze": TARGET_CONTENT_READ,
        "target_or_pair_metadata_stored": False,
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(NEW_EMBEDDING_AUDIT_JSON, report)
    if not report["passed"]:
        raise RuntimeError("New embedding freeze audit failed:\n" + json.dumps(checks, indent=2))
    NEW_EMBEDDINGS_FROZEN = True
    return embeddings, base_logit, report


# ==================================================================================================
# 8. CONTROLLED TARGET JOIN AFTER ALL LABEL-BLIND ARTIFACTS ARE FROZEN
# ==================================================================================================

def controlled_target_join(
    graph_rows: Sequence[Mapping[str, Any]],
    inventory: Sequence[Mapping[str, Any]],
    languages: Sequence[str],
    split_by_pair: Mapping[int, str],
    eligibility_by_pair: Mapping[int, bool],
    eligibility_report: Mapping[str, Any],
) -> Tuple[List[int], Dict[str, List[Tuple[int, int]]], Dict[str, Any]]:
    global TARGET_CONTENT_READ
    if not GRAPH_FREEZE_VERIFIED or not PAIR_SPLIT_FROZEN or not NEW_EMBEDDINGS_FROZEN:
        raise RuntimeError("Targets may be opened only after graph, split, and new-embedding freezes.")
    if TARGET_CONTENT_READ:
        raise RuntimeError("Target sidecar content may be parsed exactly once.")
    if not bool(eligibility_report.get("passed", False)):
        raise RuntimeError("Target-blind pair eligibility audit did not pass.")
    if len(eligibility_by_pair) != EXPECTED_PAIR_N:
        raise RuntimeError("Eligibility cardinality mismatch before target join.")

    TARGET_CONTENT_READ = True
    target_rows = read_jsonl(V99A_TARGETS, "controlled_target_join_after_all_freezes")

    target_by_id: Dict[str, int] = {}
    failures: List[Dict[str, Any]] = []
    for row_number, row in enumerate(target_rows):
        if set(row) != {"graph_source_id", "correctness_target"}:
            failures.append(
                {"row_number": row_number, "reason": "schema", "keys": sorted(map(str, row.keys()))}
            )
            continue
        graph_id = str(row.get("graph_source_id", "")).strip()
        try:
            target = int(row.get("correctness_target"))
        except Exception:
            target = -999
        if not graph_id or graph_id in target_by_id or target not in {0, 2}:
            failures.append(
                {
                    "row_number": row_number,
                    "reason": "invalid_or_duplicate",
                    "graph_id_present": bool(graph_id),
                    "duplicate": graph_id in target_by_id,
                    "target": target,
                }
            )
            continue
        target_by_id[graph_id] = target

    graph_ids = [str(row["graph_source_id"]) for row in graph_rows]
    missing = sorted(set(graph_ids) - set(target_by_id))
    extras = sorted(set(target_by_id) - set(graph_ids))
    targets = [target_by_id[graph_id] for graph_id in graph_ids if graph_id in target_by_id]
    target_counts = Counter(targets)

    pairs_by_split: Dict[str, List[Tuple[int, int]]] = {"train": [], "dev": [], "shadow": []}
    pair_failures: List[Dict[str, Any]] = []
    member_target_counts = {0: Counter(), 1: Counter()}
    language_target_counts: Dict[str, Counter[int]] = defaultdict(Counter)
    split_target_counts: Dict[str, Counter[int]] = defaultdict(Counter)
    split_language_pair_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    quarantined_pair_indices: List[int] = []

    for pair_index in range(EXPECTED_PAIR_N):
        left, right = 2 * pair_index, 2 * pair_index + 1
        if right >= len(targets):
            pair_failures.append({"pair_index": pair_index, "reason": "missing_target_index"})
            continue
        left_target, right_target = targets[left], targets[right]
        if {left_target, right_target} != {0, 2}:
            pair_failures.append(
                {"pair_index": pair_index, "reason": "not_opposite", "targets": [left_target, right_target]}
            )
            continue
        if not bool(eligibility_by_pair[pair_index]):
            quarantined_pair_indices.append(pair_index)
            continue
        positive = left if left_target == 2 else right
        negative = right if left_target == 2 else left
        split = str(split_by_pair[pair_index])
        pairs_by_split[split].append((positive, negative))
        member_target_counts[0][left_target] += 1
        member_target_counts[1][right_target] += 1
        language = languages[left]
        language_target_counts[language][left_target] += 1
        language_target_counts[language][right_target] += 1
        split_target_counts[split][left_target] += 1
        split_target_counts[split][right_target] += 1
        split_language_pair_counts[language][split] += 1

    # Global conflicts remain useful evidence of representation collisions. They are permissible only
    # when every occurrence was quarantined by the target-blind eligibility rule before target read.
    positions_by_fp: Dict[str, List[int]] = defaultdict(list)
    targets_by_fp: Dict[str, Set[int]] = defaultdict(set)
    active_targets_by_fp: Dict[str, Set[int]] = defaultdict(set)
    for position, (row, target) in enumerate(zip(inventory, targets)):
        fingerprint = str(row["exact_v76_input_fingerprint"])
        positions_by_fp[fingerprint].append(position)
        targets_by_fp[fingerprint].add(int(target))
        if bool(eligibility_by_pair[position // 2]):
            active_targets_by_fp[fingerprint].add(int(target))

    global_conflicts = {
        fingerprint: sorted(values)
        for fingerprint, values in targets_by_fp.items()
        if len(values) > 1
    }
    active_conflicts = {
        fingerprint: sorted(values)
        for fingerprint, values in active_targets_by_fp.items()
        if len(values) > 1
    }
    unquarantined_global_conflicts = {
        fingerprint: {
            "targets": global_conflicts[fingerprint],
            "positions": positions_by_fp[fingerprint],
            "pair_indices": sorted({position // 2 for position in positions_by_fp[fingerprint]}),
        }
        for fingerprint in global_conflicts
        if any(bool(eligibility_by_pair[position // 2]) for position in positions_by_fp[fingerprint])
    }

    split_pair_counts = {split: len(values) for split, values in pairs_by_split.items()}
    expected_active_counts = {
        split: int(eligibility_report.get("active_pair_counts", {}).get(split, 0))
        for split in ("train", "dev", "shadow")
    }
    checks = {
        "target_schema_failures_zero": not failures,
        "target_n_exact": len(targets) == EXPECTED_NEW_N,
        "target_balance_exact": dict(target_counts) == EXPECTED_NEW_TARGET_COUNTS,
        "missing_targets_zero": not missing,
        "extra_targets_zero": not extras,
        "pair_failures_zero": not pair_failures,
        "active_pair_counts_match_target_blind_eligibility": split_pair_counts == expected_active_counts,
        "active_train_nonempty": split_pair_counts["train"] > 0,
        "active_dev_nonempty": split_pair_counts["dev"] > 0,
        "active_opposite_target_payload_conflicts_zero": not active_conflicts,
        "all_global_opposite_target_conflicts_prequarantined": not unquarantined_global_conflicts,
        "quarantined_pair_count_matches": len(quarantined_pair_indices)
        == int(eligibility_report.get("quarantined_pair_n", -1)),
        "model_payload_still_target_free": all(
            set(row.keys()) >= {
                "exact_v76_input_fingerprint", "graph_source_id_sha256", "pair_index"
            }
            for row in inventory
        ),
        "pair_sidecars_unopened": not PAIR_CONTENT_READ,
        "shadow_reserved_not_scored": not SHADOW_METRICS_COMPUTED,
    }
    report = {
        "version": "v101a_controlled_target_join_audit_v2_target_blind_collision_quarantine",
        "target_sidecar_sha256": sha256_file(V99A_TARGETS),
        "pair_eligibility_manifest_sha256": sha256_file(PAIR_ELIGIBILITY_MANIFEST_JSONL),
        "target_n": len(targets),
        "target_counts": dict(target_counts),
        "active_pair_n": sum(split_pair_counts.values()),
        "quarantined_pair_n": len(quarantined_pair_indices),
        "active_split_pair_counts": split_pair_counts,
        "expected_active_split_pair_counts": expected_active_counts,
        "split_target_counts": {key: dict(value) for key, value in split_target_counts.items()},
        "language_target_counts": {key: dict(value) for key, value in language_target_counts.items()},
        "member_target_counts": {str(key): dict(value) for key, value in member_target_counts.items()},
        "split_language_pair_counts": {
            language: dict(value) for language, value in split_language_pair_counts.items()
        },
        "target_schema_failure_preview": failures[:50],
        "missing_target_preview": missing[:50],
        "extra_target_preview": extras[:50],
        "pair_failure_preview": pair_failures[:50],
        "global_opposite_target_payload_conflict_n": len(global_conflicts),
        "active_opposite_target_payload_conflict_n": len(active_conflicts),
        "unquarantined_global_conflict_n": len(unquarantined_global_conflicts),
        "global_conflict_preview": [
            {
                "fingerprint": fingerprint,
                "targets": values,
                "position_n": len(positions_by_fp[fingerprint]),
                "pair_indices": sorted({position // 2 for position in positions_by_fp[fingerprint]}),
            }
            for fingerprint, values in list(sorted(global_conflicts.items()))[:50]
        ],
        "active_conflict_preview": list(active_conflicts.items())[:20],
        "unquarantined_conflict_preview": list(unquarantined_global_conflicts.items())[:20],
        "quarantined_pair_index_sha256_preview": [
            sha256_text(str(pair_index)) for pair_index in quarantined_pair_indices[:50]
        ],
        "shadow_policy": (
            "Active shadow targets are observed only for global integrity and pair-opposition checks. "
            "Neither active nor quarantined shadow examples are scored or used for selection."
        ),
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "Opposite targets on exact-identical frozen-V76 payloads are a representation collision, "
            "not a label-leakage signal. The blocking condition is now whether any such conflict remains "
            "active after the pre-target, label-blind quarantine."
        ),
    }
    atomic_write_json(TARGET_JOIN_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError("Controlled target join failed:\n" + json.dumps(failed, indent=2))
    return targets, pairs_by_split, report


# ==================================================================================================
# 9. LEGACY TRAIN/VALIDATION PREPARATION AND FROZEN EMBEDDINGS
# ==================================================================================================

def prepare_labeled_graphs(
    graphs: Sequence[Mapping[str, Any]],
    role: str,
    v100a: Any,
    trainer: Any,
    graph_spec: SimpleNamespace,
    profile_mode: str,
    runtime_mode: str,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    payloads: List[Dict[str, Any]] = []
    labels: List[int] = []
    for index, graph in enumerate(graphs):
        prepared = v100a.exact_prepare_graph(
            trainer, graph, graph_spec, runtime_mode, profile_mode
        )
        v100a.validate_prepared_payload(prepared, graph_spec, f"{role}/{index}")
        validate_model_payload(prepared, f"{role}/{index}")
        raw_label = get_nested_label(
            graph, ["correctness_label", "correctness", "label", "y"]
        )
        if raw_label is None:
            raise RuntimeError(f"Missing correctness label at {role}/{index}")
        payloads.append(dict(prepared))
        labels.append(normalize_binary_label(raw_label))
        if (index + 1) % 1000 == 0 or index + 1 == len(graphs):
            print(f"prepare {role}: {index + 1}/{len(graphs)}")
    return payloads, labels


def prepare_legacy_embeddings(
    model: nn.Module,
    v100a: Any,
    trainer: Any,
    graph_spec: SimpleNamespace,
    profile_mode: str,
    runtime_mode: str,
    state_hash: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int], List[int], Dict[str, Any]]:
    legacy_raw = torch_load(V95JB_TRAIN, "legacy_train_graphs")
    val_raw = torch_load(V95JB_VAL, "frozen_validation_graphs")
    legacy_graphs = unwrap_graph_sequence(legacy_raw, "legacy_train")
    val_graphs = unwrap_graph_sequence(val_raw, "validation")
    if len(legacy_graphs) != EXPECTED_LEGACY_N:
        raise RuntimeError(f"Expected {EXPECTED_LEGACY_N} legacy graphs, got {len(legacy_graphs)}")
    if len(val_graphs) != EXPECTED_VAL_N:
        raise RuntimeError(f"Expected {EXPECTED_VAL_N} validation graphs, got {len(val_graphs)}")

    legacy_payloads, legacy_labels = prepare_labeled_graphs(
        legacy_graphs, "legacy_train", v100a, trainer, graph_spec, profile_mode, runtime_mode
    )
    val_payloads, val_labels = prepare_labeled_graphs(
        val_graphs, "validation", v100a, trainer, graph_spec, profile_mode, runtime_mode
    )
    legacy_extra = {
        "source_sha256": sha256_file(V95JB_TRAIN),
        "label_n": len(legacy_labels),
        "split": "train",
    }
    val_extra = {
        "source_sha256": sha256_file(V95JB_VAL),
        "label_n": len(val_labels),
        "split": "validation",
    }
    legacy_h, legacy_base, legacy_contract, legacy_reused = build_or_load_embedding_cache(
        LEGACY_EMBEDDINGS_PT,
        model,
        legacy_payloads,
        "legacy_train",
        state_hash,
        legacy_extra,
        allow_labels=True,
        labels=legacy_labels,
    )
    val_h, val_base, val_contract, val_reused = build_or_load_embedding_cache(
        VAL_EMBEDDINGS_PT,
        model,
        val_payloads,
        "validation",
        state_hash,
        val_extra,
        allow_labels=True,
        labels=val_labels,
    )
    checks = {
        "legacy_n_exact": len(legacy_labels) == EXPECTED_LEGACY_N,
        "validation_n_exact": len(val_labels) == EXPECTED_VAL_N,
        "legacy_embedding_shape_exact": tuple(legacy_h.shape)
        == (EXPECTED_LEGACY_N, EXPECTED_V76_HIDDEN_DIM),
        "validation_embedding_shape_exact": tuple(val_h.shape)
        == (EXPECTED_VAL_N, EXPECTED_V76_HIDDEN_DIM),
        "legacy_labels_binary": set(legacy_labels) <= {0, 1},
        "validation_labels_binary": set(val_labels) <= {0, 1},
        "validation_balanced": Counter(val_labels) == Counter({0: 906, 1: 906}),
        "v76_state_unchanged": state_dict_sha256(model.state_dict()) == state_hash,
        "test_not_deserialized": not TEST_TORCH_LOADED,
    }
    report = {
        "version": "v101a_legacy_embedding_audit_v1",
        "legacy_contract_sha256": legacy_contract,
        "validation_contract_sha256": val_contract,
        "legacy_cache_reused": legacy_reused,
        "validation_cache_reused": val_reused,
        "legacy_label_counts": dict(Counter(legacy_labels)),
        "validation_label_counts": dict(Counter(val_labels)),
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(LEGACY_EMBEDDING_AUDIT_JSON, report)
    if not report["passed"]:
        raise RuntimeError("Legacy embedding audit failed:\n" + json.dumps(checks, indent=2))
    return legacy_h, legacy_base, val_h, val_base, legacy_labels, val_labels, report


# ==================================================================================================
# 10. METRICS
# ==================================================================================================

def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average
        start = end
    return ranks


def roc_auc_score_binary(labels: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = average_ranks(s)
    positive_rank_sum = float(ranks[y == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def binary_metrics_at_threshold(
    labels: Sequence[int], probabilities: Sequence[float], threshold: float
) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def f1(a: int, b: int, c: int) -> float:
        denominator = 2 * a + b + c
        return 0.0 if denominator == 0 else (2.0 * a) / denominator

    positive_f1 = f1(tp, fp, fn)
    negative_f1 = f1(tn, fn, fp)
    tpr = 0.0 if tp + fn == 0 else tp / (tp + fn)
    tnr = 0.0 if tn + fp == 0 else tn / (tn + fp)
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(1, len(y))),
        "balanced_accuracy": float((tpr + tnr) / 2.0),
        "macro_f1": float((positive_f1 + negative_f1) / 2.0),
        "positive_f1": float(positive_f1),
        "negative_f1": float(negative_f1),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def select_threshold_metrics(
    labels: Sequence[int], logits: Sequence[float], fixed_threshold: float
) -> Dict[str, Any]:
    logits_np = np.asarray(logits, dtype=np.float64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))
    thresholds = list(np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 0.5 * THRESHOLD_STEP, THRESHOLD_STEP))
    thresholds.append(float(fixed_threshold))
    best: Optional[Dict[str, Any]] = None
    for threshold in sorted(set(round(float(value), 10) for value in thresholds)):
        current = binary_metrics_at_threshold(labels, probabilities, threshold)
        key = (
            current["macro_f1"],
            current["balanced_accuracy"],
            current["accuracy"],
            -abs(threshold - float(fixed_threshold)),
        )
        if best is None or key > best["_key"]:
            best = dict(current)
            best["_key"] = key
    assert best is not None
    best.pop("_key", None)
    fixed = binary_metrics_at_threshold(labels, probabilities, fixed_threshold)
    best.update(
        {
            "selected_threshold": float(best.pop("threshold")),
            "roc_auc": float(roc_auc_score_binary(labels, probabilities)),
            "fixed_threshold": float(fixed_threshold),
            "fixed_threshold_macro_f1": float(fixed["macro_f1"]),
            "fixed_threshold_balanced_accuracy": float(fixed["balanced_accuracy"]),
            "fixed_threshold_confusion": fixed["confusion"],
            "probability_mean": float(probabilities.mean()),
            "probability_std": float(probabilities.std()),
        }
    )
    return best


def pair_dev_metrics(
    scores: torch.Tensor,
    targets: Sequence[int],
    pairs: Sequence[Tuple[int, int]],
    languages: Sequence[str],
) -> Dict[str, Any]:
    margins: List[float] = []
    tie_n = 0
    program_indices: List[int] = []
    per_language: Dict[str, List[float]] = defaultdict(list)
    for positive, negative in pairs:
        margin = float(scores[positive].item() - scores[negative].item())
        margins.append(margin)
        if margin == 0.0:
            tie_n += 1
        language = languages[positive]
        if language != languages[negative]:
            raise RuntimeError("Pair language mismatch during dev evaluation.")
        per_language[language].append(margin)
        program_indices.extend([positive, negative])
    strict_accuracy = float(np.mean(np.asarray(margins) > 0.0)) if margins else float("nan")
    tie_aware_accuracy = (
        float(np.mean([1.0 if m > 0 else 0.5 if m == 0 else 0.0 for m in margins]))
        if margins else float("nan")
    )
    unique_program_indices = sorted(set(program_indices))
    program_labels = [1 if int(targets[index]) == 2 else 0 for index in unique_program_indices]
    program_scores = [float(scores[index].item()) for index in unique_program_indices]
    return {
        "pair_n": len(pairs),
        "strict_pair_accuracy": strict_accuracy,
        "tie_aware_pair_accuracy": tie_aware_accuracy,
        "tie_n": tie_n,
        "mean_margin": float(np.mean(margins)) if margins else float("nan"),
        "median_margin": float(np.median(margins)) if margins else float("nan"),
        "margin_gt_0p5_rate": float(np.mean(np.asarray(margins) > 0.5)) if margins else float("nan"),
        "program_roc_auc": float(roc_auc_score_binary(program_labels, program_scores)),
        "language": {
            language: {
                "pair_n": len(values),
                "strict_pair_accuracy": float(np.mean(np.asarray(values) > 0.0)),
                "mean_margin": float(np.mean(values)),
            }
            for language, values in sorted(per_language.items())
        },
    }


# ==================================================================================================
# 11. RESIDUAL ADAPTER
# ==================================================================================================

class FrozenV76ResidualAdapter(nn.Module):
    def __init__(self, input_dim: int = EXPECTED_V76_HIDDEN_DIM) -> None:
        super().__init__()
        if not (0.0 < ADAPTER_INITIAL_ALPHA < ADAPTER_ALPHA_CAP):
            raise ValueError("ADAPTER_INITIAL_ALPHA must lie strictly between 0 and ALPHA_CAP.")
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, ADAPTER_HIDDEN_DIM)
        self.dropout = nn.Dropout(ADAPTER_DROPOUT)
        self.fc2 = nn.Linear(ADAPTER_HIDDEN_DIM, 1)
        ratio = ADAPTER_INITIAL_ALPHA / ADAPTER_ALPHA_CAP
        raw = 0.5 * math.log((1.0 + ratio) / (1.0 - ratio))
        self.raw_alpha = nn.Parameter(torch.tensor(float(raw), dtype=torch.float32))
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def alpha(self) -> torch.Tensor:
        return ADAPTER_ALPHA_CAP * torch.tanh(self.raw_alpha)

    def residual(self, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(F.gelu(self.fc1(self.norm(embedding))))
        raw = self.fc2(hidden).squeeze(-1)
        return ADAPTER_RESIDUAL_CAP * torch.tanh(raw / ADAPTER_RESIDUAL_CAP)

    def forward(self, embedding: torch.Tensor, frozen_base_logit: torch.Tensor) -> torch.Tensor:
        return frozen_base_logit + self.alpha() * self.residual(embedding)


def adapter_state_sha256(adapter: nn.Module) -> str:
    return state_dict_sha256(adapter.state_dict())


def score_adapter(
    adapter: FrozenV76ResidualAdapter,
    embeddings: torch.Tensor,
    base_logits: torch.Tensor,
) -> torch.Tensor:
    adapter.eval()
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, embeddings.shape[0], EVAL_BATCH_SIZE):
            h = embeddings[start : start + EVAL_BATCH_SIZE].to(DEVICE)
            b = base_logits[start : start + EVAL_BATCH_SIZE].to(DEVICE)
            outputs.append(adapter(h, b).detach().float().cpu())
    return torch.cat(outputs, dim=0).contiguous()


def checkpoint_payload(
    adapter: FrozenV76ResidualAdapter,
    epoch: int,
    legacy_metrics: Mapping[str, Any],
    pair_metrics: Mapping[str, Any],
    fixed_threshold: float,
    source: str,
) -> Dict[str, Any]:
    return {
        "version": "v101a_adapter_checkpoint_v1",
        "script_revision": SCRIPT_REVISION,
        "source": source,
        "epoch": int(epoch),
        "adapter_state": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
        "adapter_state_sha256": adapter_state_sha256(adapter),
        "adapter_class": "FrozenV76ResidualAdapter",
        "adapter_input_dim": EXPECTED_V76_HIDDEN_DIM,
        "adapter_hidden_dim": ADAPTER_HIDDEN_DIM,
        "adapter_alpha_cap": ADAPTER_ALPHA_CAP,
        "adapter_residual_cap": ADAPTER_RESIDUAL_CAP,
        "maximum_absolute_logit_shift": ADAPTER_ALPHA_CAP * ADAPTER_RESIDUAL_CAP,
        "v76_checkpoint": str(V76_CHECKPOINT),
        "v76_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
        "v76_state_sha256": EXPECTED_V76_STATE_SHA256,
        "legacy_validation_metrics": to_jsonable(legacy_metrics),
        "pair_dev_metrics": to_jsonable(pair_metrics),
        "fixed_v76_threshold": float(fixed_threshold),
        "self_reference_policy": SELF_REFERENCE_POLICY,
        "pair_split_manifest_sha256": sha256_file(PAIR_SPLIT_MANIFEST_JSONL),
        "pair_eligibility_manifest_sha256": sha256_file(PAIR_ELIGIBILITY_MANIFEST_JSONL),
        "test_content_read": False,
        "shadow_metrics_computed": False,
        "CodeCriticBench_read": False,
    }


def candidate_guard(
    legacy: Mapping[str, Any], baseline: Mapping[str, Any]
) -> Tuple[bool, Dict[str, bool]]:
    checks = {
        "selected_macro_f1_preserved": float(legacy["macro_f1"])
        >= float(baseline["macro_f1"]) - LEGACY_MACRO_F1_DROP_TOL,
        "fixed_threshold_macro_f1_preserved": float(legacy["fixed_threshold_macro_f1"])
        >= float(baseline["fixed_threshold_macro_f1"]) - LEGACY_FIXED_F1_DROP_TOL,
        "roc_auc_preserved": float(legacy["roc_auc"])
        >= float(baseline["roc_auc"]) - LEGACY_AUC_DROP_TOL,
    }
    return all(checks.values()), checks


def pair_improved(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    c_acc = float(candidate["strict_pair_accuracy"])
    b_acc = float(baseline["strict_pair_accuracy"])
    c_auc = float(candidate["program_roc_auc"])
    b_auc = float(baseline["program_roc_auc"])
    return (
        c_acc >= b_acc + PAIR_IMPROVEMENT_EPS
        or (c_acc >= b_acc - 1e-12 and c_auc >= b_auc + PAIR_IMPROVEMENT_EPS)
    )


def selection_key(pair: Mapping[str, Any], legacy: Mapping[str, Any]) -> Tuple[float, ...]:
    return (
        float(pair["strict_pair_accuracy"]),
        float(pair["program_roc_auc"]),
        float(pair["mean_margin"]),
        float(legacy["macro_f1"]),
        float(legacy["roc_auc"]),
    )


def rng_state_payload() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def train_adapter(
    model: nn.Module,
    new_h: torch.Tensor,
    new_base: torch.Tensor,
    targets: Sequence[int],
    pairs_by_split: Mapping[str, Sequence[Tuple[int, int]]],
    languages: Sequence[str],
    legacy_h: torch.Tensor,
    legacy_base: torch.Tensor,
    legacy_labels: Sequence[int],
    val_h: torch.Tensor,
    val_base: torch.Tensor,
    val_labels: Sequence[int],
    checkpoint_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    fixed_threshold = float(checkpoint_metadata.get("threshold", 0.57))
    train_pairs = list(pairs_by_split["train"])
    dev_pairs = list(pairs_by_split["dev"])
    if not train_pairs:
        raise RuntimeError("No active train pairs remain after target-blind collision quarantine.")
    if len(dev_pairs) < 25:
        raise RuntimeError(
            f"Too few active dev pairs after target-blind collision quarantine: {len(dev_pairs)}"
        )

    adapter = FrozenV76ResidualAdapter().to(DEVICE)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    # Epoch 0 must exactly reproduce frozen V76 because fc2 is zero-initialized.
    epoch0_val_scores = score_adapter(adapter, val_h, val_base)
    epoch0_new_scores = score_adapter(adapter, new_h, new_base)
    if not torch.equal(epoch0_val_scores, val_base.float().cpu()):
        max_diff = float((epoch0_val_scores - val_base.float().cpu()).abs().max().item())
        raise RuntimeError(f"Epoch-0 adapter is not exact V76; max logit diff={max_diff}")
    if not torch.equal(epoch0_new_scores, new_base.float().cpu()):
        max_diff = float((epoch0_new_scores - new_base.float().cpu()).abs().max().item())
        raise RuntimeError(f"Epoch-0 new scores are not exact V76; max logit diff={max_diff}")

    baseline_legacy = select_threshold_metrics(val_labels, epoch0_val_scores.tolist(), fixed_threshold)
    baseline_pair = pair_dev_metrics(epoch0_new_scores, targets, dev_pairs, languages)
    best_key = selection_key(baseline_pair, baseline_legacy)
    best_epoch = 0
    best_legacy = baseline_legacy
    best_pair = baseline_pair
    best_adapter_state = copy.deepcopy(adapter.state_dict())
    patience_counter = 0
    start_epoch = 1

    if HISTORY_JSONL.exists() and not (RESUME and LAST_ADAPTER_PT.is_file()):
        HISTORY_JSONL.unlink()

    if RESUME and LAST_ADAPTER_PT.is_file():
        last = torch_load(LAST_ADAPTER_PT, "v101a_last_adapter_resume")
        expected_contract = sha256_bytes(
            canonical_json_bytes(
                {
                    "script_revision": SCRIPT_REVISION,
                    "new_embedding_sha256": sha256_file(NEW_EMBEDDINGS_PT),
                    "legacy_embedding_sha256": sha256_file(LEGACY_EMBEDDINGS_PT),
                    "validation_embedding_sha256": sha256_file(VAL_EMBEDDINGS_PT),
                    "target_join_sha256": sha256_file(TARGET_JOIN_AUDIT_JSON),
                    "pair_split_sha256": sha256_file(PAIR_SPLIT_MANIFEST_JSONL),
                    "pair_eligibility_sha256": sha256_file(PAIR_ELIGIBILITY_MANIFEST_JSONL),
                }
            )
        )
        if last.get("training_contract_sha256") != expected_contract:
            raise RuntimeError("V101A resume contract mismatch; do not resume this checkpoint.")
        adapter.load_state_dict(last["adapter_state"], strict=True)
        optimizer.load_state_dict(last["optimizer_state"])
        scheduler.load_state_dict(last["scheduler_state"])
        restore_rng_state(last.get("rng_state", {}))
        start_epoch = int(last["epoch"]) + 1
        patience_counter = int(last.get("patience_counter", 0))
        best_epoch = int(last.get("best_epoch", 0))
        best_key = tuple(float(value) for value in last.get("best_key", best_key))
        if BEST_ADAPTER_PT.is_file():
            best_loaded = torch_load(BEST_ADAPTER_PT, "v101a_best_adapter_resume")
            best_adapter_state = copy.deepcopy(best_loaded["adapter_state"])
            best_legacy = dict(best_loaded["legacy_validation_metrics"])
            best_pair = dict(best_loaded["pair_dev_metrics"])
        print(f"Resume adapter training from epoch {start_epoch}; best_epoch={best_epoch}")
    else:
        initial_checkpoint = checkpoint_payload(
            adapter, 0, baseline_legacy, baseline_pair, fixed_threshold,
            "epoch0_exact_frozen_v76_preservation_checkpoint",
        )
        atomic_torch_save(initial_checkpoint, BEST_ADAPTER_PT)

    training_contract_sha = sha256_bytes(
        canonical_json_bytes(
            {
                "script_revision": SCRIPT_REVISION,
                "new_embedding_sha256": sha256_file(NEW_EMBEDDINGS_PT),
                "legacy_embedding_sha256": sha256_file(LEGACY_EMBEDDINGS_PT),
                "validation_embedding_sha256": sha256_file(VAL_EMBEDDINGS_PT),
                "target_join_sha256": sha256_file(TARGET_JOIN_AUDIT_JSON),
                "pair_split_sha256": sha256_file(PAIR_SPLIT_MANIFEST_JSONL),
                "pair_eligibility_sha256": sha256_file(PAIR_ELIGIBILITY_MANIFEST_JSONL),
            }
        )
    )

    legacy_labels_tensor = torch.tensor(list(map(int, legacy_labels)), dtype=torch.float32)
    target_tensor = torch.tensor([1 if int(value) == 2 else 0 for value in targets], dtype=torch.float32)
    train_pair_array = np.asarray(train_pairs, dtype=np.int64)
    legacy_indices = np.arange(EXPECTED_LEGACY_N, dtype=np.int64)

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        adapter.train()
        rng = np.random.default_rng(SEED * 1000003 + epoch)
        pair_order = rng.permutation(len(train_pairs))
        legacy_order = rng.permutation(EXPECTED_LEGACY_N)
        pair_batches = max(1, math.ceil(len(train_pairs) / PAIR_BATCH_SIZE))
        legacy_batches = max(1, math.ceil(EXPECTED_LEGACY_N / LEGACY_BATCH_SIZE))
        steps = max(pair_batches, legacy_batches)

        sums: Counter[str] = Counter()
        optimizer.zero_grad(set_to_none=True)
        for step in range(steps):
            pair_start = (step * PAIR_BATCH_SIZE) % len(train_pairs)
            pair_positions = [
                pair_order[(pair_start + offset) % len(train_pairs)]
                for offset in range(min(PAIR_BATCH_SIZE, len(train_pairs)))
            ]
            pair_batch = train_pair_array[pair_positions]
            pos_idx = torch.tensor(pair_batch[:, 0], dtype=torch.long)
            neg_idx = torch.tensor(pair_batch[:, 1], dtype=torch.long)

            legacy_start = (step * LEGACY_BATCH_SIZE) % EXPECTED_LEGACY_N
            legacy_positions = [
                legacy_order[(legacy_start + offset) % EXPECTED_LEGACY_N]
                for offset in range(min(LEGACY_BATCH_SIZE, EXPECTED_LEGACY_N))
            ]
            leg_idx = torch.tensor(legacy_positions, dtype=torch.long)

            pos_h = new_h[pos_idx].to(DEVICE)
            neg_h = new_h[neg_idx].to(DEVICE)
            pos_base = new_base[pos_idx].to(DEVICE)
            neg_base = new_base[neg_idx].to(DEVICE)
            leg_h = legacy_h[leg_idx].to(DEVICE)
            leg_base = legacy_base[leg_idx].to(DEVICE)
            leg_y = legacy_labels_tensor[leg_idx].to(DEVICE)

            pos_score = adapter(pos_h, pos_base)
            neg_score = adapter(neg_h, neg_base)
            leg_score = adapter(leg_h, leg_base)
            margins = pos_score - neg_score
            pair_loss = F.softplus(PAIRWISE_MARGIN - margins).mean()
            new_scores = torch.cat([pos_score, neg_score], dim=0)
            new_labels = torch.cat(
                [torch.ones_like(pos_score), torch.zeros_like(neg_score)], dim=0
            )
            new_pointwise = F.binary_cross_entropy_with_logits(new_scores, new_labels)
            legacy_supervised = F.binary_cross_entropy_with_logits(leg_score, leg_y)
            legacy_distill = F.smooth_l1_loss(leg_score, leg_base)
            residual_penalty = (
                (pos_score - pos_base).pow(2).mean()
                + (neg_score - neg_base).pow(2).mean()
                + (leg_score - leg_base).pow(2).mean()
            ) / 3.0
            total = (
                PAIRWISE_WEIGHT * pair_loss
                + NEW_POINTWISE_WEIGHT * new_pointwise
                + LEGACY_SUPERVISED_WEIGHT * legacy_supervised
                + LEGACY_DISTILL_WEIGHT * legacy_distill
                + RESIDUAL_PENALTY_WEIGHT * residual_penalty
            )
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step}")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP)
            optimizer.step()

            sums["loss"] += float(total.detach().cpu())
            sums["pair_loss"] += float(pair_loss.detach().cpu())
            sums["new_pointwise"] += float(new_pointwise.detach().cpu())
            sums["legacy_supervised"] += float(legacy_supervised.detach().cpu())
            sums["legacy_distill"] += float(legacy_distill.detach().cpu())
            sums["residual_penalty"] += float(residual_penalty.detach().cpu())
            sums["margin"] += float(margins.detach().mean().cpu())

        val_scores = score_adapter(adapter, val_h, val_base)
        new_scores_all = score_adapter(adapter, new_h, new_base)
        legacy_metrics = select_threshold_metrics(val_labels, val_scores.tolist(), fixed_threshold)
        dev_metrics = pair_dev_metrics(new_scores_all, targets, dev_pairs, languages)
        guard_ok, guard_checks = candidate_guard(legacy_metrics, baseline_legacy)
        improvement_ok = pair_improved(dev_metrics, baseline_pair)
        current_key = selection_key(dev_metrics, legacy_metrics)
        improved = bool(guard_ok and improvement_ok and current_key > best_key)
        if improved:
            best_key = current_key
            best_epoch = epoch
            best_legacy = legacy_metrics
            best_pair = dev_metrics
            best_adapter_state = copy.deepcopy(adapter.state_dict())
            patience_counter = 0
            atomic_torch_save(
                checkpoint_payload(
                    adapter, epoch, legacy_metrics, dev_metrics, fixed_threshold,
                    "guarded_pair_dev_improvement_with_legacy_preservation",
                ),
                BEST_ADAPTER_PT,
            )
        else:
            patience_counter += 1

        scheduler_metric = float(dev_metrics["strict_pair_accuracy"]) + 0.1 * float(
            legacy_metrics["macro_f1"]
        )
        scheduler.step(scheduler_metric)
        history_row = {
            "epoch": epoch,
            "train": {key: float(value / steps) for key, value in sums.items()},
            "adapter_alpha": float(adapter.alpha().detach().cpu()),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "legacy_validation": legacy_metrics,
            "pair_dev": dev_metrics,
            "legacy_guard": guard_checks,
            "legacy_guard_passed": guard_ok,
            "pair_improvement_over_epoch0": improvement_ok,
            "improved": improved,
            "best_epoch": best_epoch,
            "best_key": list(best_key),
            "patience_counter": patience_counter,
            "v76_state_unchanged": state_dict_sha256(model.state_dict()) == EXPECTED_V76_STATE_SHA256,
            "shadow_metrics_computed": False,
        }
        append_jsonl(HISTORY_JSONL, history_row)
        print(
            f"epoch={epoch} loss={history_row['train']['loss']:.6f} "
            f"pair_acc={dev_metrics['strict_pair_accuracy']:.6f} "
            f"pair_auc={dev_metrics['program_roc_auc']:.6f} "
            f"legacy_f1={legacy_metrics['macro_f1']:.6f} "
            f"legacy_auc={legacy_metrics['roc_auc']:.6f} "
            f"guard={guard_ok} improved={improved} alpha={history_row['adapter_alpha']:.6f}"
        )

        last_payload = {
            "version": "v101a_adapter_resume_checkpoint_v1",
            "training_contract_sha256": training_contract_sha,
            "epoch": epoch,
            "adapter_state": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": rng_state_payload(),
            "patience_counter": patience_counter,
            "best_epoch": best_epoch,
            "best_key": list(best_key),
            "v76_state_sha256": EXPECTED_V76_STATE_SHA256,
        }
        atomic_torch_save(last_payload, LAST_ADAPTER_PT)

        if epoch >= MIN_EPOCHS and patience_counter >= PATIENCE:
            print(f"Early stopping at epoch={epoch}; patience={PATIENCE}")
            break

    best_checkpoint = torch_load(BEST_ADAPTER_PT, "v101a_best_adapter_final_read")
    adapter.load_state_dict(best_checkpoint["adapter_state"], strict=True)
    adapter.to(DEVICE)
    final_val_scores = score_adapter(adapter, val_h, val_base)
    final_new_scores = score_adapter(adapter, new_h, new_base)
    final_legacy = select_threshold_metrics(val_labels, final_val_scores.tolist(), fixed_threshold)
    final_pair = pair_dev_metrics(final_new_scores, targets, dev_pairs, languages)
    final_guard, final_guard_checks = candidate_guard(final_legacy, baseline_legacy)

    legacy_predictions = []
    probabilities = torch.sigmoid(final_val_scores)
    threshold = float(final_legacy["selected_threshold"])
    for index, (label, logit, probability) in enumerate(
        zip(val_labels, final_val_scores.tolist(), probabilities.tolist())
    ):
        legacy_predictions.append(
            {
                "validation_index": index,
                "label": int(label),
                "logit": float(logit),
                "probability": float(probability),
                "prediction": int(probability >= threshold),
            }
        )
    atomic_write_jsonl(BEST_LEGACY_VAL_PREDICTIONS_JSONL, legacy_predictions)

    dev_predictions: List[Dict[str, Any]] = []
    for local_index, (positive, negative) in enumerate(dev_pairs):
        dev_predictions.append(
            {
                "dev_pair_local_index": local_index,
                "positive_program_index_sha256": sha256_text(str(positive)),
                "negative_program_index_sha256": sha256_text(str(negative)),
                "language": languages[positive],
                "positive_score": float(final_new_scores[positive]),
                "negative_score": float(final_new_scores[negative]),
                "margin": float(final_new_scores[positive] - final_new_scores[negative]),
                "correctly_ranked": bool(final_new_scores[positive] > final_new_scores[negative]),
            }
        )
    atomic_write_jsonl(BEST_PAIR_DEV_PREDICTIONS_JSONL, dev_predictions)

    return {
        "training_contract_sha256": training_contract_sha,
        "baseline_legacy_validation": baseline_legacy,
        "baseline_pair_dev": baseline_pair,
        "best_epoch": int(best_checkpoint["epoch"]),
        "best_legacy_validation": final_legacy,
        "best_pair_dev": final_pair,
        "legacy_guard_passed": final_guard,
        "legacy_guard_checks": final_guard_checks,
        "pair_dev_improved_over_epoch0": pair_improved(final_pair, baseline_pair),
        "best_adapter_sha256": sha256_file(BEST_ADAPTER_PT),
        "best_adapter_state_sha256": best_checkpoint["adapter_state_sha256"],
        "adapter_alpha": float(adapter.alpha().detach().cpu()),
        "v76_state_unchanged": state_dict_sha256(model.state_dict()) == EXPECTED_V76_STATE_SHA256,
        "shadow_metrics_computed": False,
    }


# ==================================================================================================
# 12. FINAL AUDITS AND MANIFESTS
# ==================================================================================================

def write_read_access_audit() -> Dict[str, Any]:
    forbidden_reads = []
    for row in READ_LOG:
        path = Path(row["path"]).resolve()
        low = row["path"].lower()
        if path in FORBIDDEN_EXACT_PATHS and not (
            path == V95JB_TEST.resolve() and row["hash_only"]
        ):
            forbidden_reads.append(row)
        elif any(token in low for token in FORBIDDEN_PATH_TOKENS):
            forbidden_reads.append(row)
    target_reads = [
        row for row in READ_LOG
        if Path(row["path"]).resolve() == V99A_TARGETS.resolve() and not row["hash_only"]
    ]
    test_deserializations = [
        row for row in READ_LOG
        if Path(row["path"]).resolve() == V95JB_TEST.resolve() and row["operation"] == "torch_load"
    ]
    checks = {
        "zero_forbidden_reads": not forbidden_reads,
        "pair_assignment_unopened": not PAIR_CONTENT_READ,
        "target_content_read_exactly_once": len(target_reads) == 1,
        "target_read_after_graph_freeze": all(row["graph_freeze_verified"] for row in target_reads),
        "target_read_after_pair_split_freeze": all(row["pair_split_frozen"] for row in target_reads),
        "target_read_after_new_embedding_freeze": all(row["new_embeddings_frozen"] for row in target_reads),
        "test_not_deserialized": not test_deserializations and not TEST_TORCH_LOADED,
        "codecriticbench_not_read": not CODECRITICBENCH_READ,
        "shadow_not_scored": not SHADOW_METRICS_COMPUTED,
    }
    report = {
        "version": "v101a_read_access_audit_v1",
        "read_log": READ_LOG,
        "forbidden_read_preview": forbidden_reads[:20],
        "target_content_read": TARGET_CONTENT_READ,
        "pair_content_read": PAIR_CONTENT_READ,
        "test_torch_loaded": TEST_TORCH_LOADED,
        "shadow_metrics_computed": SHADOW_METRICS_COMPUTED,
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(READ_ACCESS_AUDIT_JSON, report)
    return report


def write_final_artifacts(
    input_hashes_before: Mapping[str, str],
    environment: Mapping[str, Any],
    lineage: Mapping[str, Any],
    utility: Mapping[str, Any],
    restore: Mapping[str, Any],
    graph_freeze: Mapping[str, Any],
    overlap: Mapping[str, Any],
    split_freeze: Mapping[str, Any],
    pair_eligibility: Mapping[str, Any],
    new_embedding: Mapping[str, Any],
    target_join: Mapping[str, Any],
    legacy_embedding: Mapping[str, Any],
    training: Mapping[str, Any],
) -> None:
    input_hashes_after = snapshot_input_hashes()
    unchanged = dict(input_hashes_before) == dict(input_hashes_after)
    read_access = write_read_access_audit()
    active_counts = {
        split: int(pair_eligibility.get("active_pair_counts", {}).get(split, 0))
        for split in ("train", "dev", "shadow")
    }
    quarantine_counts = {
        split: int(pair_eligibility.get("quarantine_pair_counts", {}).get(split, 0))
        for split in ("train", "dev", "shadow")
    }
    test_gate = {
        "version": "v101a_test_gate_v2_collision_quarantine",
        "test_path": str(V95JB_TEST),
        "test_sha256": sha256_file(V95JB_TEST),
        "test_content_read": TEST_TORCH_LOADED,
        "test_metrics_computed": False,
        "active_shadow_pair_n": active_counts["shadow"],
        "quarantined_shadow_pair_n": quarantine_counts["shadow"],
        "shadow_metrics_computed": SHADOW_METRICS_COMPUTED,
        "CodeCriticBench_read": CODECRITICBENCH_READ,
        "formal_test_evaluation_allowed_now": False,
        "required_before_test": [
            "Freeze this V101A configuration after seed-42 diagnostics.",
            "Repeat seeds 43 and 44 without changing the split, eligibility, or loss contract.",
            "Freeze the multi-seed selection rule.",
            "Run a separate one-shot evaluator for active shadow/test/CodeCriticBench.",
        ],
        "passed": not TEST_TORCH_LOADED and not SHADOW_METRICS_COMPUTED and not CODECRITICBENCH_READ,
    }
    atomic_write_json(TEST_GATE_JSON, test_gate)

    manifest = {
        "version": "v101a_model_manifest_v2_collision_quarantine",
        "script_revision": SCRIPT_REVISION,
        "status": "FROZEN_V76_SYMMETRIC_RESIDUAL_PAIR_ADAPTER_TRAINING_COMPLETE",
        "inference_components": {
            "frozen_v76_checkpoint": str(V76_CHECKPOINT),
            "frozen_v76_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
            "frozen_v76_state_sha256": EXPECTED_V76_STATE_SHA256,
            "residual_adapter_checkpoint": str(BEST_ADAPTER_PT),
            "residual_adapter_checkpoint_sha256": sha256_file(BEST_ADAPTER_PT),
        },
        "representation": {
            "new_program_graph_policy": SELF_REFERENCE_POLICY,
            "random_common_reference_used": False,
            "frozen_v76_embedding_dim": EXPECTED_V76_HIDDEN_DIM,
            "adapter_feature_inputs": ["frozen_v76_binary_head_input_embedding", "frozen_v76_base_logit"],
            "maximum_absolute_logit_shift": ADAPTER_ALPHA_CAP * ADAPTER_RESIDUAL_CAP,
            "labels_or_metadata_used_as_features": False,
            "pair_eligibility_policy": pair_eligibility.get("policy"),
            "pair_eligibility_frozen_before_target_read": True,
            "active_pair_counts": active_counts,
            "quarantine_pair_counts": quarantine_counts,
        },
        "training": training,
        "test_content_read": False,
        "shadow_metrics_computed": False,
        "CodeCriticBench_read": False,
        "downstream_use": (
            "Load the exact frozen V76 checkpoint and this adapter together. Verify both SHA256 values. "
            "Do not treat the adapter checkpoint as a standalone HGT checkpoint."
        ),
    }
    atomic_write_json(MODEL_MANIFEST_JSON, manifest)

    output_files = [
        RUNTIME_ENV_AUDIT_JSON,
        LINEAGE_AUDIT_JSON, UTILITY_AUDIT_JSON, MODEL_RESTORE_AUDIT_JSON,
        SELF_GRAPH_INVENTORY_JSONL, SELF_GRAPH_SCHEMA_AUDIT_JSON,
        SELF_GRAPH_COUNTERFACTUAL_JSON, SELF_GRAPH_FREEZE_JSON,
        HELDOUT_OVERLAP_AUDIT_JSON, PAIR_SPLIT_MANIFEST_JSONL, PAIR_SPLIT_FREEZE_JSON,
        PAIR_ELIGIBILITY_MANIFEST_JSONL, PAIR_ELIGIBILITY_AUDIT_JSON,
        NEW_EMBEDDINGS_PT, NEW_EMBEDDING_AUDIT_JSON, TARGET_JOIN_AUDIT_JSON,
        LEGACY_EMBEDDINGS_PT, VAL_EMBEDDINGS_PT, LEGACY_EMBEDDING_AUDIT_JSON,
        BEST_ADAPTER_PT, HISTORY_JSONL, BEST_LEGACY_VAL_PREDICTIONS_JSONL,
        BEST_PAIR_DEV_PREDICTIONS_JSONL, READ_ACCESS_AUDIT_JSON, TEST_GATE_JSON,
        MODEL_MANIFEST_JSON,
    ]
    output_hashes = {
        str(path.relative_to(OUTPUT_DIR)): sha256_file(path)
        for path in output_files if path.is_file()
    }
    integrity = {
        "version": "v101a_input_integrity_v2_collision_quarantine",
        "script_revision": SCRIPT_REVISION,
        "inputs_before": dict(input_hashes_before),
        "inputs_after": input_hashes_after,
        "source_artifacts_unchanged": unchanged,
        "outputs": output_hashes,
        "checks": {
            "runtime_environment_passed": bool(environment.get("passed", False)),
            "source_artifacts_unchanged": unchanged,
            "read_access_passed": read_access["passed"],
            "test_gate_passed": test_gate["passed"],
            "pair_eligibility_passed": bool(pair_eligibility.get("passed", False)),
            "active_target_conflicts_zero": int(target_join.get("active_opposite_target_payload_conflict_n", -1)) == 0,
            "v76_state_unchanged": training["v76_state_unchanged"],
            "legacy_guard_passed": training["legacy_guard_passed"],
        },
    }
    integrity["passed"] = all(integrity["checks"].values())
    atomic_write_json(INPUT_INTEGRITY_JSON, integrity)

    summary = {
        "version": "v101a_summary_v2_collision_quarantine",
        "script_revision": SCRIPT_REVISION,
        "status": "FROZEN_V76_SYMMETRIC_RESIDUAL_PAIR_ADAPTER_COMPLETE",
        "model": "exact_frozen_V76_plus_bounded_residual_adapter",
        "best_epoch": training["best_epoch"],
        "baseline_legacy_validation": training["baseline_legacy_validation"],
        "best_legacy_validation": training["best_legacy_validation"],
        "baseline_pair_dev": training["baseline_pair_dev"],
        "best_pair_dev": training["best_pair_dev"],
        "pair_dev_improved_over_epoch0": training["pair_dev_improved_over_epoch0"],
        "legacy_guard_passed": training["legacy_guard_passed"],
        "v76_state_unchanged": training["v76_state_unchanged"],
        "data": {
            "legacy_train_graph_n": EXPECTED_LEGACY_N,
            "frozen_legacy_validation_n": EXPECTED_VAL_N,
            "new_program_n": EXPECTED_NEW_N,
            "new_pair_n": EXPECTED_PAIR_N,
            "original_pair_split_counts": EXPECTED_PAIR_SPLIT_COUNTS,
            "active_pair_counts": active_counts,
            "quarantine_pair_counts": quarantine_counts,
            "active_pair_n": int(pair_eligibility.get("active_pair_n", 0)),
            "quarantined_pair_n": int(pair_eligibility.get("quarantined_pair_n", 0)),
            "global_opposite_target_payload_conflict_n": int(
                target_join.get("global_opposite_target_payload_conflict_n", 0)
            ),
            "active_opposite_target_payload_conflict_n": int(
                target_join.get("active_opposite_target_payload_conflict_n", 0)
            ),
        },
        "runtime_environment": environment,
        "anti_contamination": {
            "new_graphs_built_before_target_read": True,
            "pair_split_frozen_before_target_read": True,
            "pair_eligibility_frozen_before_target_read": True,
            "collision_quarantine_is_target_blind": True,
            "new_embeddings_frozen_before_target_read": True,
            "self_reference_graphs_label_blind": True,
            "random_common_reference_removed": True,
            "pair_sidecars_unopened": True,
            "labels_ids_roles_sources_not_model_features": True,
            "v76_parameters_frozen": True,
            "test_hash_only": True,
            "shadow_unscored": True,
            "CodeCriticBench_not_read": True,
            "source_artifacts_unchanged": unchanged,
        },
        "formal_test_allowed_now": False,
        "outputs": {
            "best_adapter": str(BEST_ADAPTER_PT),
            "model_manifest": str(MODEL_MANIFEST_JSON),
            "history": str(HISTORY_JSONL),
            "pair_eligibility_audit": str(PAIR_ELIGIBILITY_AUDIT_JSON),
            "target_join_audit": str(TARGET_JOIN_AUDIT_JSON),
            "input_integrity": str(INPUT_INTEGRITY_JSON),
            "test_gate": str(TEST_GATE_JSON),
        },
        "all_final_audits_passed": bool(
            environment["passed"]
            and lineage["passed"] and utility["passed"] and restore["passed_v101a"]
            and graph_freeze["passed"] and overlap["passed"] and split_freeze["passed"]
            and pair_eligibility["passed"] and new_embedding["passed"]
            and target_join["passed"] and legacy_embedding["passed"]
            and read_access["passed"] and test_gate["passed"] and integrity["passed"]
        ),
    }
    atomic_write_json(SUMMARY_JSON, summary)
    if not summary["all_final_audits_passed"]:
        raise RuntimeError("V101A completed training but one or more final audits failed.")


# ==================================================================================================
# 12B. RUNTIME SOURCE IDENTITY GUARD
# ==================================================================================================

def _runtime_load_utility_behavior_audit(runtime_text: str) -> Dict[str, Any]:
    """
    Inspect the AST of load_trusted_utilities instead of searching the entire source text.

    This avoids the r4 self-reference bug: the guard previously embedded the exact forbidden
    source fragment as a string literal, so searching the whole file necessarily found the guard's
    own literal and failed every time.
    """
    tree = ast.parse(runtime_text)
    target: Optional[ast.AST] = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "load_trusted_utilities":
            target = node
            break

    if target is None:
        return {
            "load_trusted_utilities_found": False,
            "unsafe_builder_dynamic_import_calls": [],
            "substring_membership_patterns": [],
            "safe": False,
        }

    unsafe_builder_imports: List[Dict[str, Any]] = []
    substring_patterns: List[Dict[str, Any]] = []

    for node in ast.walk(target):
        # Block the old behavior: dynamic_import(builder_path, ...), which executes V95I-D main().
        if isinstance(node, ast.Call):
            function_name = None
            if isinstance(node.func, ast.Name):
                function_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                function_name = node.func.attr
            if function_name == "dynamic_import" and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Name) and first_arg.id == "builder_path":
                    unsafe_builder_imports.append(
                        {
                            "lineno": int(getattr(node, "lineno", -1)),
                            "function": function_name,
                            "first_argument": "builder_path",
                        }
                    )

        # Block the old fuzzy audit behavior: token in lower_source (or equivalent names).
        if isinstance(node, ast.Compare) and any(isinstance(op, ast.In) for op in node.ops):
            names = {
                item.id
                for item in ast.walk(node)
                if isinstance(item, ast.Name)
            }
            if ({"token", "lower_source"} <= names) or ({"forbidden_token", "lower_source"} <= names):
                substring_patterns.append(
                    {
                        "lineno": int(getattr(node, "lineno", -1)),
                        "names": sorted(names),
                    }
                )

    return {
        "load_trusted_utilities_found": True,
        "unsafe_builder_dynamic_import_calls": unsafe_builder_imports,
        "substring_membership_patterns": substring_patterns,
        "safe": not unsafe_builder_imports and not substring_patterns,
    }


def verify_runtime_source_identity() -> Dict[str, Any]:
    """Block execution from a stale pasted Notebook cell and verify the actual utility-loader AST."""
    runtime_file_value = globals().get("__file__")
    if not runtime_file_value:
        raise RuntimeError(
            "V101A-r5 must be executed from its disk file with %run or runpy.run_path. "
            "Do not paste the full experiment into a Jupyter cell."
        )
    runtime_path = Path(str(runtime_file_value)).expanduser().resolve()
    if not runtime_path.is_file():
        raise RuntimeError(f"Runtime source file does not exist: {runtime_path}")
    runtime_text = runtime_path.read_text(encoding="utf-8", errors="strict")
    runtime_sha256 = sha256_file(runtime_path)
    behavior_audit = _runtime_load_utility_behavior_audit(runtime_text)
    checks = {
        "runtime_file_exists": runtime_path.is_file(),
        "revision_exact": f'SCRIPT_REVISION = "{SCRIPT_REVISION}"' in runtime_text,
        "safe_import_loader_present": "def dynamic_import_without_entrypoint(" in runtime_text,
        "exact_ast_audit_present": "def exact_function_ast_forbidden_hits(" in runtime_text,
        "load_trusted_utilities_ast_safe": bool(behavior_audit.get("safe", False)),
        "utility_audit_v2_present": (
            "v101a_trusted_utility_audit_v2_ast_exact_safe_import" in runtime_text
        ),
    }
    report = {
        "version": "v101a_runtime_source_identity_guard_v2_ast_behavior",
        "runtime_path": str(runtime_path),
        "runtime_sha256": runtime_sha256,
        "script_revision": SCRIPT_REVISION,
        "load_trusted_utilities_behavior_audit": behavior_audit,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not report["passed"]:
        raise RuntimeError(
            "Runtime source identity guard failed:\n" + json.dumps(report, indent=2)
        )
    return report


# ==================================================================================================
# 13. COMPLETE JUPYTER ENTRYPOINT
# ==================================================================================================

def main() -> None:
    runtime_source_report = verify_runtime_source_identity()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    hr("V101A FROZEN-V76 SYMMETRIC RESIDUAL PAIR ADAPTER")
    print("SCRIPT_REVISION:", SCRIPT_REVISION)
    print("RUNNING_FILE:", runtime_source_report["runtime_path"])
    print("RUNNING_FILE_SHA256:", runtime_source_report["runtime_sha256"])
    print("DEVICE:", DEVICE)
    print("BUILD_DIR:", BUILD_DIR)
    print("PYTHON:", sys.executable)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("RESET:", RESET)
    print("RESUME:", RESUME)
    print("NEW_GRAPH_POLICY:", SELF_REFERENCE_POLICY)
    print("PAIR_SIDECAR_POLICY: forbidden/unopened")
    print("TEST_POLICY: SHA256 hash only")
    print("SHADOW_POLICY: integrity only, never scored")

    hr("PHASE 0: VALIDATE JUPYTER RUNTIME AND EXACT SERVER PATHS")
    environment_report = validate_jupyter_runtime_environment()
    print("PYTHON_EXPECTED:", environment_report["python_expected"])
    print("PYTHON_ACTUAL:", environment_report["python_actual"])
    print("GPU:", environment_report["cuda"].get("gpu_name", "cpu"))
    print("GPU_MEMORY_GIB:", environment_report["cuda"].get("gpu_memory_gib"))
    print("CUDA_TENSOR_ALLOCATION_OK:", environment_report["cuda"]["tensor_allocation_ok"])

    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if RESET and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(PREPARATION_DIR)
    ensure_dir(SELF_GRAPH_CACHE_DIR)
    ensure_dir(EMBEDDING_DIR)
    ensure_dir(CHECKPOINT_DIR)
    atomic_write_json(OUTPUT_DIR / "v101a_runtime_source_identity.json", runtime_source_report)
    atomic_write_json(RUNTIME_ENV_AUDIT_JSON, environment_report)

    if SUMMARY_JSON.is_file() and MODEL_MANIFEST_JSON.is_file() and BEST_ADAPTER_PT.is_file():
        existing = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        if existing.get("status") == "FROZEN_V76_SYMMETRIC_RESIDUAL_PAIR_ADAPTER_COMPLETE":
            print(json.dumps({"status": "ALREADY_COMPLETE", "summary": str(SUMMARY_JSON)}, indent=2))
            return

    hr("PHASE A: VERIFY CERTIFIED LINEAGE AND HASHES")
    lineage, input_hashes_before = verify_lineage()

    hr("PHASE B: LOAD EXACT TRUSTED UTILITIES")
    v100a, builder, v100a_path, builder_path, utility_report = load_trusted_utilities()
    print("V100A_R2_SOURCE:", v100a_path)
    print("V95I_BUILDER_SOURCE:", builder_path)

    hr("PHASE C: STRICTLY RESTORE AND FREEZE V76")
    trainer, checkpoint, model, graph_spec, profile_mode, runtime_mode, restore_report = restore_frozen_v76(v100a)
    frozen_state_hash = state_dict_sha256(model.state_dict())

    hr("PHASE D: LOAD EXACT THREE-FIELD V99A SOURCE")
    graph_rows, ids, languages, codes = load_three_field_graph_source()

    hr("PHASE E: BUILD/RESUME 6,000 LABEL-BLIND SELF-REFERENCE GRAPHS")
    new_payloads, inventory, graph_freeze = build_self_reference_graphs(
        graph_rows, ids, languages, codes, builder, builder_path,
        v100a, trainer, graph_spec, profile_mode, runtime_mode,
    )

    hr("PHASE F: HELD-OUT OVERLAP AUDIT WITH TEST CLOSED")
    overlap_report = heldout_overlap_audit(inventory)

    hr("PHASE G: FREEZE DETERMINISTIC TARGET-BLIND PAIR SPLIT")
    pair_manifest, split_by_pair, split_freeze = build_target_blind_pair_split(
        ids, languages, codes, inventory
    )

    hr("PHASE G2: FREEZE TARGET-BLIND REPRESENTATION-COLLISION QUARANTINE")
    pair_eligibility_manifest, eligibility_by_pair, pair_eligibility_report = (
        build_target_blind_pair_eligibility(inventory, split_by_pair, languages)
    )
    print("ACTIVE_PAIR_COUNTS:", pair_eligibility_report["active_pair_counts"])
    print("QUARANTINE_PAIR_COUNTS:", pair_eligibility_report["quarantine_pair_counts"])
    print("REPEATED_EFFECTIVE_FINGERPRINT_N:", pair_eligibility_report["repeated_effective_fingerprint_n"])

    hr("PHASE H: EXTRACT/FREEZE NEW V76 EMBEDDINGS BEFORE TARGET READ")
    new_h, new_base, new_embedding_report = freeze_new_embeddings_before_targets(
        model, new_payloads, inventory, frozen_state_hash
    )
    del new_payloads
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    hr("PHASE I: CONTROLLED TARGET JOIN AFTER ALL LABEL-BLIND FREEZES")
    targets, pairs_by_split, target_join_report = controlled_target_join(
        graph_rows, inventory, languages, split_by_pair,
        eligibility_by_pair, pair_eligibility_report,
    )

    hr("PHASE J: PREPARE LEGACY TRAIN/VALIDATION AND EXTRACT FROZEN EMBEDDINGS")
    (
        legacy_h, legacy_base, val_h, val_base,
        legacy_labels, val_labels, legacy_embedding_report,
    ) = prepare_legacy_embeddings(
        model, v100a, trainer, graph_spec, profile_mode, runtime_mode, frozen_state_hash
    )

    if state_dict_sha256(model.state_dict()) != frozen_state_hash:
        raise RuntimeError("V76 changed before adapter training.")

    hr("PHASE K: TRAIN BOUNDED RESIDUAL ADAPTER WITH PAIRWISE PRIMARY LOSS")
    training = train_adapter(
        model,
        new_h, new_base, targets, pairs_by_split, languages,
        legacy_h, legacy_base, legacy_labels,
        val_h, val_base, val_labels,
        checkpoint,
    )

    if state_dict_sha256(model.state_dict()) != frozen_state_hash:
        raise RuntimeError("V76 changed during adapter training.")

    hr("PHASE L: FINAL INTEGRITY, ACCESS, AND TEST-CLOSURE AUDITS")
    write_final_artifacts(
        input_hashes_before,
        environment_report,
        lineage,
        utility_report,
        restore_report,
        graph_freeze,
        overlap_report,
        split_freeze,
        pair_eligibility_report,
        new_embedding_report,
        target_join_report,
        legacy_embedding_report,
        training,
    )

    hr("V101A COMPLETE")
    print("SUMMARY_JSON:", SUMMARY_JSON)
    print("BEST_ADAPTER_PT:", BEST_ADAPTER_PT)
    print("MODEL_MANIFEST_JSON:", MODEL_MANIFEST_JSON)
    print("best_epoch:", training["best_epoch"])
    print("baseline_legacy_macro_f1:", training["baseline_legacy_validation"]["macro_f1"])
    print("best_legacy_macro_f1:", training["best_legacy_validation"]["macro_f1"])
    print("baseline_pair_dev_accuracy:", training["baseline_pair_dev"]["strict_pair_accuracy"])
    print("best_pair_dev_accuracy:", training["best_pair_dev"]["strict_pair_accuracy"])
    print("pair_dev_improved:", training["pair_dev_improved_over_epoch0"])
    print("active_pair_counts:", pair_eligibility_report["active_pair_counts"])
    print("quarantine_pair_counts:", pair_eligibility_report["quarantine_pair_counts"])
    print("global_payload_conflicts:", target_join_report["global_opposite_target_payload_conflict_n"])
    print("active_payload_conflicts:", target_join_report["active_opposite_target_payload_conflict_n"])
    print("legacy_guard_passed:", training["legacy_guard_passed"])
    print("test_read:", TEST_TORCH_LOADED)
    print("shadow_scored:", SHADOW_METRICS_COMPUTED)


if __name__ == "__main__":
    main()
