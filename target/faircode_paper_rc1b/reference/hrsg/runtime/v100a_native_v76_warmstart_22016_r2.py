#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V100A — Native-V76 Warm-Start Continued Training on 22,016 Graphs
=================================================================

Purpose
-------
Use the exact certified V76 HGTClassifier and strict V76 checkpoint as the sole model, rebuild the
6,000 V99A execution-verified programs into the native V76 graph schema without reading targets,
and then continue training on:

    16,016 certified legacy native-V76 graphs
  +  6,000 newly rebuilt native-V76 graphs
  = 22,016 correctness-supervised graphs

Contamination boundary
----------------------
1. V99A graph-source rows must contain exactly {graph_source_id, language, code}.
2. The new graph tensors are built and frozen before the target JSONL content is parsed; a preflight SHA256 hash-only read is allowed.
3. Pair assignment and final pairs-with-code are never opened.
4. Targets, graph IDs, A/B positions, pair membership, source names, roles and execution outcomes
   never enter model.forward().
5. New-graph robustness labels are never invented; robustness loss is masked for all 6,000 new rows.
6. Validation is used only for checkpoint/threshold selection.
7. Test is SHA256-hashed only and is never deserialized or scored.
8. CodeCriticBench is never read.
9. The epoch-0 strict V76 checkpoint is saved as the initial best model, so continued training can
   replace it only when validation performance actually improves.

Important representation note
-----------------------------
V99A exposes only individual code, language and opaque graph-source IDs. It does not expose the
original problem statement, public tests or an independently supplied correct reference program in
the label-free graph source. Therefore this script uses a predeclared target-blind pair construction:
consecutive A/B rows are treated as one neutral pair and a common reference member is selected by a
fixed SHA256 salt. This choice is audited after target opening; reference equality must not become a
near-deterministic target indicator. This is a code-only native-V76 transfer experiment, not a claim
that the original V76 problem/test context has been reconstructed.
"""

from __future__ import annotations

import copy
import csv
import gc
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
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ==================================================================================================
# 0. CONFIGURATION
# ==================================================================================================

SCRIPT_REVISION = "v100a-native-v76-warmstart-22016-r2-heldout-split-alias-fix-20260718"
SEED = int(os.environ.get("V100A_SEED", "42"))
RESET = os.environ.get("V100A_RESET", "0").strip() == "1"
RESUME = os.environ.get("V100A_RESUME", "1").strip() == "1"
DEVICE_NAME = os.environ.get(
    "V100A_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu",
)
DEVICE = torch.device(DEVICE_NAME)

BASE_DIR = Path(
    os.environ.get(
        "WRSG_BASE_DIR",
        "/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed",
    )
).expanduser().resolve()

# Certified V76 lineage.
V76_DIR = BASE_DIR / "v76_step5s_c_clean_masked_runtime_single_seed"
V76_TRAINER = V76_DIR / "step5s_c_clean_masked_runtime_hgt_trainer.py"
V76_CHECKPOINT = (
    V76_DIR
    / "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
    / "seed_42"
    / "best_model.pt"
)
EXPECTED_V76_TRAINER_SHA256 = (
    "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
)
EXPECTED_V76_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)

# V76 clean-ancestor certification. Prefer the corrected adjudication when present.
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

# Certified legacy native-V76 data.
V95JB_DIR = (
    BASE_DIR
    / "v95j_b_step5s_ax_corrected_heldout_exclusion_native_schema_seed42"
)
V95JB_SUMMARY = V95JB_DIR / "v95j_b_summary.json"
V95JB_CONTRACT = V95JB_DIR / "v95j_b_training_contract.json"
V95JB_SOURCE_INTEGRITY = V95JB_DIR / "v95j_b_source_integrity.json"
V95JB_TRAIN = V95JB_DIR / "v95j_b_merged_train.pt"
V95JB_VAL = V95JB_DIR / "v95j_b_frozen_val_byte_exact.pt"
V95JB_TEST = V95JB_DIR / "v95j_b_frozen_test_byte_exact.pt"
V95JB_LOCKED_STRESS = V95JB_DIR / "v95j_b_routeB_locked_stress.pt"
V95JB_FINGERPRINT_INVENTORY = (
    V95JB_DIR / "v95j_b_effective_fingerprint_inventory.jsonl"
)

# Certified V99A neutral programs and supervision sidecar.
V99A_DIR = BASE_DIR / "v99a_r6_runbugrun_cc_pairs_3000_seed42"
V99A_SUMMARY = V99A_DIR / "v99a_r6_summary.json"
V99A_FREEZE = V99A_DIR / "v99a_r6_final_freeze_audit.json"
V99A_INTEGRITY = V99A_DIR / "v99a_r6_input_integrity.json"
V99A_GRAPH_SOURCE = V99A_DIR / "v99a_r6_graph_source_programs_6000.jsonl"
V99A_TARGETS = V99A_DIR / "v99a_r6_target_assignment_6000.jsonl"

# Explicitly forbidden content files. The pair sidecar is not needed because pair membership is
# reconstructed from the certified consecutive A/B neutral ordering and verified after target join.
V99A_PAIR_ASSIGNMENT = V99A_DIR / "v99a_r6_pair_assignment_3000.jsonl"
V99A_FINAL_PAIR_INDEX = V99A_DIR / "v99a_r6_final_3000_pair_index_no_code.jsonl"
V99A_FINAL_PAIRS_WITH_CODE = V99A_DIR / "v99a_r6_final_3000_pairs_with_code.jsonl"
EXPECTED_V99A_STATUS = (
    "CERTIFIED_3000_MULTISOURCE_TRAIN_ONLY_EXECUTION_VERIFIED_"
    "PAIRS_READY_FOR_LABEL_FREE_GRAPH_BUILD"
)
EXPECTED_V99A_SUMMARY_SHA256 = (
    "716dc76a535aefb49e9069b653d7507b032d6d55ca98941ddee50610642be597"
)
EXPECTED_V99A_FREEZE_SHA256 = (
    "ef7280f07602730f4b3671690ad1d0499301af8bdc2ee47b63faff3c5c6d39af"
)
EXPECTED_V99A_GRAPH_SOURCE_SHA256 = (
    "eeea1b5e7ed47cb9cc43dfa5922d1b094a4bfdb18c420ffa1c6c2ff23b170ff9"
)
EXPECTED_V99A_TARGET_SHA256 = (
    "5bb819a8fe93b9b5237fe53b15125afaf20a621f35b03f77eb08d70d169b03b0"
)

# Trusted clean native-V76 graph-builder implementation. The exact source is discovered at runtime
# and then independently source-audited before use.
V95I_BUILDER_EXPLICIT = os.environ.get("V100A_V95I_BUILDER_SOURCE", "").strip()
V95I_BUILDER_BASENAME = "v95i_d_clean_label_free_graph_builder_certification.py"

EXPECTED_LEGACY_N = 16016
EXPECTED_NEW_N = 6000
EXPECTED_TOTAL_N = 22016
EXPECTED_PAIR_N = 3000
EXPECTED_VAL_N = 1812
EXPECTED_TEST_N = 1790
EXPECTED_NEW_TARGET_COUNTS = {0: 3000, 2: 3000}
EXPECTED_NEW_LANGUAGE_COUNTS = {"cpp": 3000, "python": 1600, "java": 1400}
EXPECTED_NODE_TYPE_N = 18
EXPECTED_EDGE_TYPE_N = 114
EXPECTED_NUMERIC_DIM = 7

# Target-blind new-graph construction contract.
REFERENCE_SELECTION_SALT = "v100a-native-v76-common-reference-r1-20260718"
CONSTANT_PROBLEM_TEXT = "Execution-verified standalone program correctness assessment."
CONSTANT_PUBLIC_TESTS: List[Dict[str, str]] = []
CONSTANT_TIME_LIMIT = 0
CONSTANT_MEMORY_LIMIT = 0
REFERENCE_TARGET_RATE_TOLERANCE = float(
    os.environ.get("V100A_REFERENCE_TARGET_RATE_TOLERANCE", "0.05")
)

# Training configuration.
BATCH_SIZE = int(os.environ.get("V100A_BATCH_SIZE", "8"))
EVAL_BATCH_SIZE = int(os.environ.get("V100A_EVAL_BATCH_SIZE", "12"))
PAIR_BATCH_SIZE = int(os.environ.get("V100A_PAIR_BATCH_SIZE", "8"))
MAX_EPOCHS = int(os.environ.get("V100A_MAX_EPOCHS", "10"))
MIN_EPOCHS = int(os.environ.get("V100A_MIN_EPOCHS", "3"))
PATIENCE = int(os.environ.get("V100A_PATIENCE", "3"))
BACKBONE_LR = float(os.environ.get("V100A_BACKBONE_LR", "0.00001"))
HEAD_LR = float(os.environ.get("V100A_HEAD_LR", "0.00003"))
WEIGHT_DECAY = float(os.environ.get("V100A_WEIGHT_DECAY", "0.0001"))
ROBUSTNESS_WEIGHT = float(os.environ.get("V100A_ROBUSTNESS_WEIGHT", "0.10"))
PAIRWISE_WEIGHT = float(os.environ.get("V100A_PAIRWISE_WEIGHT", "0.05"))
PAIRWISE_MARGIN = float(os.environ.get("V100A_PAIRWISE_MARGIN", "0.50"))
L2SP_WEIGHT = float(os.environ.get("V100A_L2SP_WEIGHT", "0.00001"))
GRAD_CLIP = float(os.environ.get("V100A_GRAD_CLIP", "1.0"))
AMP_ENABLED = (
    os.environ.get("V100A_AMP", "0").strip() == "1"
    and DEVICE.type == "cuda"
)
CHECKPOINT_EVERY_BATCHES = int(
    os.environ.get("V100A_CHECKPOINT_EVERY_BATCHES", "250")
)
THRESHOLD_MIN = float(os.environ.get("V100A_THRESHOLD_MIN", "0.05"))
THRESHOLD_MAX = float(os.environ.get("V100A_THRESHOLD_MAX", "0.95"))
THRESHOLD_STEP = float(os.environ.get("V100A_THRESHOLD_STEP", "0.01"))
IMPROVEMENT_EPS = float(os.environ.get("V100A_IMPROVEMENT_EPS", "0.000001"))

OUTPUT_DIR = Path(
    os.environ.get(
        "V100A_OUTPUT_DIR",
        str(BASE_DIR / f"v100a_native_v76_warmstart_22016_seed{SEED}"),
    )
).expanduser().resolve()
PREPARATION_DIR = OUTPUT_DIR / "preparation"
GRAPH_CACHE_DIR = PREPARATION_DIR / "new_native_v76_graph_cache"

LINEAGE_AUDIT_JSON = PREPARATION_DIR / "v100a_lineage_audit.json"
BUILDER_SOURCE_AUDIT_JSON = PREPARATION_DIR / "v100a_builder_source_audit.json"
NEW_GRAPH_FREEZE_JSON = PREPARATION_DIR / "v100a_new_graph_freeze.json"
NEW_GRAPH_INVENTORY_JSONL = PREPARATION_DIR / "v100a_new_graph_inventory_no_target.jsonl"
NEW_GRAPH_SCHEMA_AUDIT_JSON = PREPARATION_DIR / "v100a_new_graph_schema_audit.json"
NEW_GRAPH_COUNTERFACTUAL_JSON = PREPARATION_DIR / "v100a_new_graph_counterfactual_invariance.json"
HELDOUT_OVERLAP_AUDIT_JSON = PREPARATION_DIR / "v100a_heldout_overlap_audit.json"
TARGET_JOIN_AUDIT_JSON = PREPARATION_DIR / "v100a_controlled_target_join_audit.json"
MODEL_RESTORE_AUDIT_JSON = PREPARATION_DIR / "v100a_v76_strict_restore_audit.json"
PREPARATION_SUMMARY_JSON = PREPARATION_DIR / "v100a_preparation_summary.json"

BEST_MODEL_PT = OUTPUT_DIR / "v100a_best_model.pt"
LAST_CHECKPOINT_PT = OUTPUT_DIR / "v100a_last_checkpoint.pt"
PROGRESS_CHECKPOINT_PT = OUTPUT_DIR / "v100a_progress_checkpoint.pt"
HISTORY_JSONL = OUTPUT_DIR / "v100a_history.jsonl"
BEST_VAL_PREDICTIONS_JSONL = OUTPUT_DIR / "v100a_best_validation_predictions.jsonl"
MODEL_MANIFEST_JSON = OUTPUT_DIR / "v100a_model_manifest.json"
READ_ACCESS_AUDIT_JSON = OUTPUT_DIR / "v100a_read_access_audit.json"
INPUT_INTEGRITY_JSON = OUTPUT_DIR / "v100a_input_integrity.json"
TEST_GATE_JSON = OUTPUT_DIR / "v100a_test_gate.json"
SUMMARY_JSON = OUTPUT_DIR / "v100a_summary.json"

FORBIDDEN_EXACT_PATHS: Set[Path] = {
    V95JB_LOCKED_STRESS.resolve(),
    V99A_PAIR_ASSIGNMENT.resolve(),
    V99A_FINAL_PAIR_INDEX.resolve(),
    V99A_FINAL_PAIRS_WITH_CODE.resolve(),
}
FORBIDDEN_PATH_TOKENS = {
    "codecriticbench",
    "code_critic_bench",
    "v83b",
    "v95c_step5s_z",
    "v95d_step5s_af",
    "original_v80_routeb",
    "locked_stress",
    "final_3000_pairs_with_code",
}

READ_LOG: List[Dict[str, Any]] = []
GRAPH_FREEZE_VERIFIED = False
TARGET_CONTENT_READ = False
PAIR_CONTENT_READ = False
TEST_TORCH_LOADED = False
CODECRITICBENCH_READ = False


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
            file.write(
                json.dumps(to_jsonable(row), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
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


def atomic_copy(source: Path, destination: Path) -> None:
    ensure_dir(destination.parent)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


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
        to_jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def normalize_code(value: Any) -> str:
    text = str(value if value is not None else "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def torch_load(path: Path, role: str, *, allow_test: bool = False) -> Any:
    global TEST_TORCH_LOADED
    guarded_path(path)
    if path.resolve() == V95JB_TEST.resolve():
        if not allow_test:
            raise RuntimeError("Frozen test content must remain closed in V100A.")
        TEST_TORCH_LOADED = True
    record_read(path, "torch_load", role, hash_only=False)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def guarded_path(path: Path) -> None:
    resolved = path.expanduser().resolve()
    if resolved in FORBIDDEN_EXACT_PATHS:
        raise RuntimeError(f"Forbidden artifact access attempted: {resolved}")
    low = str(resolved).lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in low:
            raise RuntimeError(f"Forbidden lineage/path token {token!r}: {resolved}")


def record_read(
    path: Path,
    operation: str,
    role: str,
    *,
    hash_only: bool,
) -> None:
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
                raise TypeError(f"Expected JSON object: {path}:{line_number}")
            rows.append(row)
    return rows


def hash_only(path: Path, role: str) -> str:
    guarded_path(path)
    record_read(path, "sha256_hash_only", role, hash_only=True)
    return sha256_file(path)


def dynamic_import(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def recursive_find_bool(value: Any, keys: Sequence[str]) -> Optional[bool]:
    wanted = {key.lower() for key in keys}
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
    """Collect nearby 64-hex values from dictionaries mentioning basename."""
    result: Set[str] = set()
    hex_re = re.compile(r"^[0-9a-fA-F]{64}$")
    if isinstance(value, Mapping):
        serialized_values = [str(item) for item in value.values() if isinstance(item, (str, Path))]
        mentions = any(Path(item).name == basename or basename in item for item in serialized_values)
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


def rehydrate_graph_spec(raw_spec: Mapping[str, Any]) -> SimpleNamespace:
    def parse_edge(value: Any) -> Tuple[str, str, str]:
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return tuple(str(item) for item in value)
        if isinstance(value, str):
            parts = value.split("|", 2)
            if len(parts) == 3:
                return tuple(parts)
        raise ValueError(f"Invalid edge type: {value!r}")

    edge_to_name_raw = raw_spec.get("edge_to_name", {})
    return SimpleNamespace(
        node_types=[str(value) for value in raw_spec["node_types"]],
        node_dims={str(key): int(value) for key, value in raw_spec["node_dims"].items()},
        edge_types=[parse_edge(value) for value in raw_spec["edge_types"]],
        num_edge_types=int(raw_spec.get("num_edge_types", len(raw_spec["edge_types"]))),
        edge_to_name={parse_edge(key): str(value) for key, value in edge_to_name_raw.items()},
        dropped_suspicious_node_keys=list(
            raw_spec.get("dropped_suspicious_node_keys", [])
        ),
    )


def resolve_modes(checkpoint: Mapping[str, Any]) -> Tuple[str, str]:
    variant = checkpoint.get("variant", {})
    if not isinstance(variant, Mapping):
        variant = {}
    return (
        str(variant.get("profile_mode", "profile")),
        str(variant.get("runtime_mode", "full")),
    )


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
                    value = int(round(float(container[name])))
                    return value
                except Exception:
                    continue
    return None


def prepared_payload_fingerprint(payload: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    node_features = payload["node_features"]
    edge_index = payload["edge_index"]
    numeric = payload["numeric_features"]
    for node_type in sorted(node_features):
        tensor = node_features[node_type].detach().cpu().contiguous()
        digest.update(f"node::{node_type}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    for edge_type in sorted(edge_index, key=lambda item: "|".join(item)):
        tensor = edge_index[edge_type].detach().cpu().contiguous()
        digest.update(
            f"edge::{'|'.join(edge_type)}::{tuple(tensor.shape)}::{tensor.dtype}".encode()
        )
        digest.update(tensor.numpy().tobytes())
    tensor = numeric.detach().cpu().contiguous()
    digest.update(f"numeric::{tuple(tensor.shape)}::{tensor.dtype}".encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def raw_graph_fingerprint(graph: Mapping[str, Any]) -> str:
    payload = {
        "node_features": graph.get("node_features", {}),
        "edge_index": graph.get("edge_index", {}),
    }
    digest = hashlib.sha256()
    for node_type in sorted(payload["node_features"]):
        tensor = torch.as_tensor(payload["node_features"][node_type]).detach().cpu().contiguous()
        digest.update(f"node::{node_type}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    for edge_key in sorted(payload["edge_index"], key=str):
        tensor = torch.as_tensor(payload["edge_index"][edge_key]).detach().cpu().contiguous()
        digest.update(f"edge::{edge_key}::{tuple(tensor.shape)}::{tensor.dtype}".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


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


# ==================================================================================================
# 2. LINEAGE AND SOURCE AUDITS
# ==================================================================================================

def resolve_v95i_builder_source() -> Path:
    candidates: List[Path] = []
    if V95I_BUILDER_EXPLICIT:
        candidates.append(Path(V95I_BUILDER_EXPLICIT).expanduser())
    candidates.extend(
        [
            Path("/home/user50101/jh/results/build") / V95I_BUILDER_BASENAME,
            BASE_DIR / V95I_BUILDER_BASENAME,
            V95JB_DIR / "source_snapshot" / V95I_BUILDER_BASENAME,
            BASE_DIR
            / "v95i_d_step5s_av_clean_label_free_graph_builder_certification_seed42"
            / "source_snapshot"
            / V95I_BUILDER_BASENAME,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    search_roots = [Path("/home/user50101/jh/results/build"), Path("/home/user50101/jh/results")]
    matches: List[Path] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            for path in root.rglob(V95I_BUILDER_BASENAME):
                if path.is_file():
                    matches.append(path.resolve())
                    if len(matches) >= 20:
                        break
        except PermissionError:
            continue
        if matches:
            break
    if not matches:
        raise FileNotFoundError(
            "Cannot find the trusted V95I-D clean native-V76 builder source. Set "
            "V100A_V95I_BUILDER_SOURCE=/absolute/path/"
            + V95I_BUILDER_BASENAME
        )
    matches.sort(key=lambda path: ("build" not in str(path), len(str(path)), str(path)))
    return matches[0]


def require_v76_clean_ancestor() -> Tuple[Path, Dict[str, Any]]:
    path = V95G3_SUMMARY if V95G3_SUMMARY.is_file() else V95G_SUMMARY
    summary = read_json(path, "certified_v76_clean_ancestor_summary")
    certified = recursive_find_bool(
        summary,
        ["certified_clean_ancestor", "can_use_v76_as_clean_warmstart"],
    )
    if certified is not True:
        raise RuntimeError(f"V76 is not certified as a clean warm-start ancestor: {path}")
    return path, summary


def verify_lineage() -> Tuple[Dict[str, Any], Path]:
    required = [
        V76_TRAINER,
        V76_CHECKPOINT,
        V95JB_SUMMARY,
        V95JB_CONTRACT,
        V95JB_SOURCE_INTEGRITY,
        V95JB_TRAIN,
        V95JB_VAL,
        V95JB_TEST,
        V99A_SUMMARY,
        V99A_FREEZE,
        V99A_INTEGRITY,
        V99A_GRAPH_SOURCE,
        V99A_TARGETS,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(str(path))

    v95g_path, v95g_summary = require_v76_clean_ancestor()
    v99a_summary = read_json(V99A_SUMMARY, "certified_v99a_summary")
    v99a_freeze = read_json(V99A_FREEZE, "certified_v99a_freeze")
    v99a_integrity = read_json(V99A_INTEGRITY, "certified_v99a_integrity")
    v95jb_summary = read_json(V95JB_SUMMARY, "certified_v95jb_summary")
    v95jb_contract = read_json(V95JB_CONTRACT, "certified_v95jb_contract")
    v95jb_integrity = read_json(V95JB_SOURCE_INTEGRITY, "certified_v95jb_integrity")

    actual = {
        "v76_trainer": hash_only(V76_TRAINER, "exact_v76_trainer_hash"),
        "v76_checkpoint": hash_only(V76_CHECKPOINT, "certified_v76_checkpoint_hash"),
        "v99a_summary": hash_only(V99A_SUMMARY, "certified_v99a_summary_hash"),
        "v99a_freeze": hash_only(V99A_FREEZE, "certified_v99a_freeze_hash"),
        "v99a_graph_source": hash_only(V99A_GRAPH_SOURCE, "neutral_graph_source_hash"),
        "v99a_targets": hash_only(V99A_TARGETS, "target_sidecar_hash_only_pre_freeze"),
        "v95jb_train": hash_only(V95JB_TRAIN, "legacy_train_hash"),
        "v95jb_val": hash_only(V95JB_VAL, "frozen_validation_hash"),
        "v95jb_test": hash_only(V95JB_TEST, "frozen_test_hash_only"),
    }

    legacy_train_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_TRAIN.name,
    )
    legacy_val_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_VAL.name,
    )
    legacy_test_candidates = recursive_hash_candidates(
        {"summary": v95jb_summary, "contract": v95jb_contract, "integrity": v95jb_integrity},
        V95JB_TEST.name,
    )

    checks = {
        "v76_clean_ancestor_certified": True,
        "v76_trainer_hash_exact": actual["v76_trainer"] == EXPECTED_V76_TRAINER_SHA256,
        "v76_checkpoint_hash_exact": actual["v76_checkpoint"] == EXPECTED_V76_CHECKPOINT_SHA256,
        "v99a_status_exact": v99a_summary.get("status") == EXPECTED_V99A_STATUS,
        "v99a_pair_n_exact": int(v99a_summary.get("pair_n", -1)) == EXPECTED_PAIR_N,
        "v99a_graph_n_exact": int(v99a_summary.get("graph_source_n", -1)) == EXPECTED_NEW_N,
        "v99a_graph_build_allowed": bool(v99a_summary.get("graph_building_allowed_now", False)),
        "v99a_validation_not_read": not bool(v99a_summary.get("validation_read", True)),
        "v99a_test_not_read": not bool(v99a_summary.get("test_read", True)),
        "v99a_codecritic_not_read": not bool(v99a_summary.get("CodeCriticBench_read", True)),
        "v99a_summary_hash_exact": actual["v99a_summary"] == EXPECTED_V99A_SUMMARY_SHA256,
        "v99a_freeze_hash_exact": actual["v99a_freeze"] == EXPECTED_V99A_FREEZE_SHA256,
        "v99a_graph_source_hash_exact": actual["v99a_graph_source"] == EXPECTED_V99A_GRAPH_SOURCE_SHA256,
        "v99a_target_hash_exact": actual["v99a_targets"] == EXPECTED_V99A_TARGET_SHA256,
        "v99a_freeze_passed": bool(v99a_freeze.get("passed", True)),
        "legacy_train_hash_matches_certified_metadata": (
            not legacy_train_candidates or actual["v95jb_train"] in legacy_train_candidates
        ),
        "legacy_val_hash_matches_certified_metadata": (
            not legacy_val_candidates or actual["v95jb_val"] in legacy_val_candidates
        ),
        "legacy_test_hash_matches_certified_metadata": (
            not legacy_test_candidates or actual["v95jb_test"] in legacy_test_candidates
        ),
    }
    report = {
        "version": "v100a_lineage_audit_v1",
        "script_revision": SCRIPT_REVISION,
        "v76_clean_ancestor_summary": str(v95g_path),
        "actual_sha256": actual,
        "legacy_certified_hash_candidates": {
            "train": sorted(legacy_train_candidates),
            "val": sorted(legacy_val_candidates),
            "test": sorted(legacy_test_candidates),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(LINEAGE_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {name: value for name, value in checks.items() if not value}
        raise RuntimeError("V100A lineage verification failed:\n" + json.dumps(failed, indent=2))
    return report, v95g_path


def audit_builder_source(builder_path: Path, builder_module: Any) -> Dict[str, Any]:
    required_functions = [
        "build_graph_from_model_input",
        "resolve_profile_feature_names",
    ]
    missing = [name for name in required_functions if not hasattr(builder_module, name)]
    report: Dict[str, Any] = {
        "version": "v100a_builder_source_audit_v1",
        "builder_path": str(builder_path),
        "builder_sha256": sha256_file(builder_path),
        "required_functions": required_functions,
        "missing_functions": missing,
    }
    if missing:
        report["passed"] = False
        atomic_write_json(BUILDER_SOURCE_AUDIT_JSON, report)
        raise RuntimeError(f"V95I builder missing required functions: {missing}")

    if not hasattr(builder_module, "builder_source_audit"):
        report["passed"] = False
        report["reason"] = "builder_source_audit_not_exposed"
        atomic_write_json(BUILDER_SOURCE_AUDIT_JSON, report)
        raise RuntimeError("Trusted V95I builder does not expose builder_source_audit().")

    embedded = builder_module.builder_source_audit()
    entry_signature = str(inspect.signature(builder_module.build_graph_from_model_input))
    source = inspect.getsource(builder_module.build_graph_from_model_input)
    forbidden_tokens = {
        "correctness_target",
        "correctness_label",
        "candidate_role",
        "failure_type",
        "pair_id",
        "graph_source_id",
        "target_assignment",
        "pair_assignment",
    }
    lower_source = source.lower()
    direct_hits = sorted(token for token in forbidden_tokens if token in lower_source)
    checks = {
        "embedded_builder_audit_clean": bool(embedded.get("clean", False)),
        "entry_has_no_forbidden_tokens": not direct_hits,
        "entry_does_not_accept_label": "label" not in entry_signature.lower(),
        "entry_does_not_accept_audit_metadata": "audit" not in entry_signature.lower(),
    }
    report.update(
        {
            "entry_signature": entry_signature,
            "direct_forbidden_hits": direct_hits,
            "embedded_builder_audit": embedded,
            "checks": checks,
            "passed": all(checks.values()),
        }
    )
    atomic_write_json(BUILDER_SOURCE_AUDIT_JSON, report)
    if not report["passed"]:
        raise RuntimeError("V95I builder source contamination audit failed.")
    return report


# ==================================================================================================
# 3. EXACT V76 PREPROCESSING AND MODEL RESTORATION
# ==================================================================================================

def exact_prepare_graph(
    trainer_module: Any,
    graph: Mapping[str, Any],
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Dict[str, Any]:
    node_features = trainer_module.extract_node_features(
        graph, graph_spec, runtime_mode, profile_mode
    )
    edge_index = trainer_module.extract_edge_index(graph, graph_spec, profile_mode)
    numeric_features = trainer_module.safe_graph_numeric_features(graph, runtime_mode)
    prepared = {
        "node_features": {
            str(key): torch.as_tensor(value, dtype=torch.float32).detach().cpu().contiguous()
            for key, value in node_features.items()
        },
        "edge_index": {
            tuple(str(part) for part in key): torch.as_tensor(value, dtype=torch.long)
            .detach()
            .cpu()
            .contiguous()
            for key, value in edge_index.items()
        },
        "numeric_features": torch.as_tensor(numeric_features, dtype=torch.float32)
        .detach()
        .cpu()
        .reshape(-1)
        .contiguous(),
    }
    return prepared


def validate_prepared_payload(
    prepared: Mapping[str, Any],
    graph_spec: SimpleNamespace,
    context: str,
) -> None:
    if set(prepared) != {"node_features", "edge_index", "numeric_features"}:
        raise RuntimeError(f"Unexpected prepared keys at {context}: {set(prepared)}")
    node_features = prepared["node_features"]
    edge_index = prepared["edge_index"]
    numeric = prepared["numeric_features"]
    if set(node_features) != set(graph_spec.node_types):
        raise RuntimeError(f"Node-type set mismatch at {context}")
    for node_type in graph_spec.node_types:
        tensor = node_features[node_type]
        if tensor.ndim != 2 or tensor.shape[1] != int(graph_spec.node_dims[node_type]):
            raise RuntimeError(
                f"Node shape mismatch at {context}/{node_type}: {tuple(tensor.shape)}"
            )
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite node features at {context}/{node_type}")
    allowed_edges = set(graph_spec.edge_types)
    for edge_type, tensor in edge_index.items():
        if edge_type not in allowed_edges:
            raise RuntimeError(f"Unknown edge type at {context}: {edge_type}")
        if tensor.ndim != 2 or tensor.shape[0] != 2 or tensor.dtype != torch.long:
            raise RuntimeError(f"Invalid edge tensor at {context}/{edge_type}")
        src, _, dst = edge_type
        if tensor.numel():
            if int(tensor[0].min()) < 0 or int(tensor[0].max()) >= node_features[src].shape[0]:
                raise RuntimeError(f"Source edge index out of bounds at {context}/{edge_type}")
            if int(tensor[1].min()) < 0 or int(tensor[1].max()) >= node_features[dst].shape[0]:
                raise RuntimeError(f"Destination edge index out of bounds at {context}/{edge_type}")
    if numeric.ndim != 1 or numeric.shape[0] != EXPECTED_NUMERIC_DIM:
        raise RuntimeError(f"Numeric feature mismatch at {context}: {tuple(numeric.shape)}")
    if not torch.isfinite(numeric).all():
        raise RuntimeError(f"Non-finite numeric features at {context}")


def strict_model_restore(
    trainer_module: Any,
    checkpoint: Mapping[str, Any],
    graph_spec: SimpleNamespace,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not hasattr(trainer_module, "HGTClassifier"):
        raise RuntimeError("V76 trainer does not expose HGTClassifier.")
    if hasattr(trainer_module, "HIDDEN_DIM"):
        trainer_module.HIDDEN_DIM = int(checkpoint["hidden_dim"])
    if hasattr(trainer_module, "HGT_LAYERS"):
        trainer_module.HGT_LAYERS = int(checkpoint["hgt_layers"])
    model = trainer_module.HGTClassifier(graph_spec)
    model_state = checkpoint["model_state"]
    current_state = model.state_dict()
    model_keys = set(current_state)
    checkpoint_keys = set(model_state)
    missing = sorted(model_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - model_keys)
    shape_mismatch = []
    for key in sorted(model_keys & checkpoint_keys):
        if tuple(current_state[key].shape) != tuple(model_state[key].shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "model": list(current_state[key].shape),
                    "checkpoint": list(model_state[key].shape),
                }
            )
    report = {
        "version": "v100a_v76_strict_restore_audit_v1",
        "checkpoint": str(V76_CHECKPOINT),
        "checkpoint_sha256": sha256_file(V76_CHECKPOINT),
        "model_key_n": len(model_keys),
        "checkpoint_key_n": len(checkpoint_keys),
        "missing_n": len(missing),
        "unexpected_n": len(unexpected),
        "shape_mismatch_n": len(shape_mismatch),
        "missing_preview": missing[:30],
        "unexpected_preview": unexpected[:30],
        "shape_mismatch_preview": shape_mismatch[:30],
        "checkpoint_numel": int(
            sum(value.numel() for value in model_state.values() if torch.is_tensor(value))
        ),
        "model_parameter_n": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    if missing or unexpected or shape_mismatch:
        report["strict_load_ok"] = False
        atomic_write_json(MODEL_RESTORE_AUDIT_JSON, report)
        raise RuntimeError("Strict V76 checkpoint restoration failed.")
    model.load_state_dict(model_state, strict=True)
    report["strict_load_ok"] = True
    report["restored_state_sha256"] = state_dict_sha256(model.state_dict())
    report["checkpoint_state_sha256"] = state_dict_sha256(model_state)
    report["state_byte_equivalent"] = (
        report["restored_state_sha256"] == report["checkpoint_state_sha256"]
    )
    report["hidden_dim"] = int(checkpoint["hidden_dim"])
    report["hgt_layers"] = int(checkpoint["hgt_layers"])
    report["checkpoint_epoch"] = int(checkpoint.get("epoch", -1))
    report["checkpoint_val_score"] = float(checkpoint.get("val_score", float("nan")))
    report["checkpoint_threshold"] = float(checkpoint.get("threshold", 0.5))
    atomic_write_json(MODEL_RESTORE_AUDIT_JSON, report)
    if not report["state_byte_equivalent"]:
        raise RuntimeError("Strict restoration produced a different model-state fingerprint.")
    return model, report


# ==================================================================================================
# 4. LABEL-BLIND NEW NATIVE-V76 GRAPH BUILD
# ==================================================================================================

def reference_member_index(graph_id_a: str, graph_id_b: str) -> int:
    digest = hashlib.sha256(
        f"{REFERENCE_SELECTION_SALT}::{graph_id_a}::{graph_id_b}".encode("utf-8")
    ).digest()
    return int(digest[0] & 1)


def cache_path(position: int, graph_source_id: str) -> Path:
    opaque = sha256_text(graph_source_id)[:16]
    return GRAPH_CACHE_DIR / f"row_{position:06d}_{opaque}.pt"


def build_cache_contract_hash(
    graph_source_id: str,
    language: str,
    candidate_code: str,
    reference_code: str,
    builder_sha256: str,
    trainer_sha256: str,
    graph_spec: SimpleNamespace,
    profile_feature_names: Sequence[str],
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "version": "v100a_native_v76_cache_contract_v1",
                "graph_source_id_sha256": sha256_text(graph_source_id),
                "language": language,
                "candidate_code_sha256": sha256_text(candidate_code),
                "reference_code_sha256": sha256_text(reference_code),
                "builder_sha256": builder_sha256,
                "trainer_sha256": trainer_sha256,
                "graph_spec": {
                    "node_types": graph_spec.node_types,
                    "node_dims": graph_spec.node_dims,
                    "edge_types": [list(item) for item in graph_spec.edge_types],
                },
                "profile_feature_names": list(profile_feature_names),
                "constant_problem_text_sha256": sha256_text(CONSTANT_PROBLEM_TEXT),
                "public_tests_n": 0,
            }
        )
    )


def build_new_graphs_label_blind(
    graph_source_rows: Sequence[Mapping[str, Any]],
    builder_module: Any,
    builder_path: Path,
    trainer_module: Any,
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    global GRAPH_FREEZE_VERIFIED
    if TARGET_CONTENT_READ:
        raise RuntimeError("Target JSONL content was already parsed before graph construction.")
    ensure_dir(GRAPH_CACHE_DIR)
    if len(graph_source_rows) != EXPECTED_NEW_N:
        raise RuntimeError(f"Expected {EXPECTED_NEW_N} graph sources, got {len(graph_source_rows)}")

    ids: List[str] = []
    languages: List[str] = []
    codes: List[str] = []
    for position, row in enumerate(graph_source_rows):
        if set(row) != {"graph_source_id", "language", "code"}:
            raise RuntimeError(
                f"V99A graph-source schema failure at row {position}: {sorted(row)}"
            )
        graph_id = str(row["graph_source_id"])
        language = str(row["language"]).strip().lower()
        code = normalize_code(row["code"])
        if not graph_id or not code:
            raise RuntimeError(f"Empty graph ID or code at row {position}")
        ids.append(graph_id)
        languages.append(language)
        codes.append(code)
    if len(set(ids)) != EXPECTED_NEW_N:
        raise RuntimeError("V99A graph-source IDs are not unique.")
    language_counts = Counter(languages)
    if dict(language_counts) != EXPECTED_NEW_LANGUAGE_COUNTS:
        raise RuntimeError(f"Unexpected V99A language counts: {dict(language_counts)}")

    profile_feature_names = builder_module.resolve_profile_feature_names(trainer_module)
    if len(profile_feature_names) != 48:
        raise RuntimeError(f"Expected 48 V76 runtime-profile feature names, got {len(profile_feature_names)}")

    prepared_payloads: List[Dict[str, Any]] = []
    inventory: List[Dict[str, Any]] = []
    schema_failures: List[Dict[str, Any]] = []
    counterfactual_samples: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    builder_sha = sha256_file(builder_path)
    trainer_sha = sha256_file(V76_TRAINER)

    for pair_index in range(EXPECTED_PAIR_N):
        left = 2 * pair_index
        right = left + 1
        if languages[left] != languages[right]:
            raise RuntimeError(f"Adjacent neutral pair language mismatch at pair {pair_index}")
        ref_index = reference_member_index(ids[left], ids[right])
        absolute_ref = left + ref_index
        reference_code = codes[absolute_ref]

        for member_offset, position in enumerate((left, right)):
            graph_id = ids[position]
            language = languages[position]
            candidate_code = codes[position]
            input_hash = build_cache_contract_hash(
                graph_id,
                language,
                candidate_code,
                reference_code,
                builder_sha,
                trainer_sha,
                graph_spec,
                profile_feature_names,
            )
            current_cache = cache_path(position, graph_id)
            raw_graph: Optional[Dict[str, Any]] = None
            prepared: Optional[Dict[str, Any]] = None
            if RESUME and current_cache.is_file():
                cached = torch_load(current_cache, "label_blind_new_graph_cache")
                if (
                    isinstance(cached, Mapping)
                    and cached.get("input_hash") == input_hash
                    and isinstance(cached.get("raw_graph"), Mapping)
                    and isinstance(cached.get("prepared_payload"), Mapping)
                ):
                    raw_graph = dict(cached["raw_graph"])
                    prepared = dict(cached["prepared_payload"])

            if raw_graph is None or prepared is None:
                model_input = {
                    "problem_text": CONSTANT_PROBLEM_TEXT,
                    "candidate_code": candidate_code,
                    "reference_code": reference_code,
                    "language": language,
                    "public_tests": CONSTANT_PUBLIC_TESTS,
                    "time_limit": CONSTANT_TIME_LIMIT,
                    "memory_limit": CONSTANT_MEMORY_LIMIT,
                }
                raw_graph = builder_module.build_graph_from_model_input(
                    model_input, profile_feature_names
                )
                if not isinstance(raw_graph, Mapping):
                    raise TypeError(f"Builder returned non-mapping at row {position}")
                raw_graph = copy.deepcopy(dict(raw_graph))
                forbidden_raw_keys = {
                    "correctness",
                    "correctness_label",
                    "label",
                    "y",
                    "robustness",
                    "pair_id",
                    "graph_source_id",
                    "candidate_role",
                    "failure_type",
                }
                recursive_keys: Set[str] = set()

                def collect_keys(value: Any) -> None:
                    if isinstance(value, Mapping):
                        for key, item in value.items():
                            recursive_keys.add(str(key).lower())
                            collect_keys(item)
                        
                    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                        for item in value:
                            collect_keys(item)

                collect_keys(raw_graph)
                hits = sorted(forbidden_raw_keys & recursive_keys)
                if hits:
                    raise RuntimeError(f"Forbidden key(s) entered raw new graph at row {position}: {hits}")
                prepared = exact_prepare_graph(
                    trainer_module, raw_graph, graph_spec, runtime_mode, profile_mode
                )
                validate_prepared_payload(prepared, graph_spec, f"new/{position}")
                atomic_torch_save(
                    {
                        "version": "v100a_label_blind_native_v76_cache_v1",
                        "input_hash": input_hash,
                        "raw_graph": raw_graph,
                        "prepared_payload": prepared,
                    },
                    current_cache,
                )
            else:
                validate_prepared_payload(prepared, graph_spec, f"new-cache/{position}")

            raw_fp = raw_graph_fingerprint(raw_graph)
            prepared_fp = prepared_payload_fingerprint(prepared)
            prepared_payloads.append(prepared)
            inventory.append(
                {
                    "serialization_order": position,
                    "graph_source_id_sha256": sha256_text(graph_id),
                    "pair_index": pair_index,
                    "neutral_member_index": member_offset,
                    "language": language,
                    "candidate_code_sha256": sha256_text(candidate_code),
                    "reference_code_sha256": sha256_text(reference_code),
                    "candidate_equals_reference": candidate_code == reference_code,
                    "reference_member_index": ref_index,
                    "raw_tensor_fingerprint": raw_fp,
                    "exact_v76_input_fingerprint": prepared_fp,
                    "input_contract_sha256": input_hash,
                }
            )
            if len(counterfactual_samples) < 128:
                counterfactual_samples.append((raw_graph, prepared, graph_id))

        completed = pair_index + 1
        if completed % 50 == 0 or completed == EXPECTED_PAIR_N:
            print(f"native-v76 pair build {completed}/{EXPECTED_PAIR_N} graphs={2 * completed}/{EXPECTED_NEW_N}")

    # Label-free counterfactual invariance: adding labels/IDs/reporting metadata after construction
    # must not change exact V76 model inputs.
    counterfactual_failures: List[Dict[str, Any]] = []
    for index, (raw_graph, prepared_before, graph_id) in enumerate(counterfactual_samples):
        mutated = copy.deepcopy(raw_graph)
        mutated["labels"] = {
            "correctness": 999,
            "robustness": 999,
            "label": 999,
        }
        metadata = mutated.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
            mutated["metadata"] = metadata
        metadata.update(
            {
                "graph_source_id": "changed_graph",
                "pair_id": "changed_pair",
                "candidate_role": "changed_role",
                "failure_type": "changed_failure",
                "source_dataset": "changed_source",
            }
        )
        prepared_after = exact_prepare_graph(
            trainer_module, mutated, graph_spec, runtime_mode, profile_mode
        )
        before_fp = prepared_payload_fingerprint(prepared_before)
        after_fp = prepared_payload_fingerprint(prepared_after)
        if before_fp != after_fp:
            counterfactual_failures.append(
                {
                    "sample_index": index,
                    "graph_source_id_sha256": sha256_text(graph_id),
                    "before": before_fp,
                    "after": after_fp,
                }
            )

    atomic_write_jsonl(NEW_GRAPH_INVENTORY_JSONL, inventory)
    inventory_sha = sha256_file(NEW_GRAPH_INVENTORY_JSONL)
    cache_files = sorted(GRAPH_CACHE_DIR.glob("row_*.pt"))
    cache_hashes = {path.name: sha256_file(path) for path in cache_files}
    schema_report = {
        "version": "v100a_new_native_v76_schema_audit_v1",
        "graph_n": len(prepared_payloads),
        "pair_n": EXPECTED_PAIR_N,
        "node_type_n": len(graph_spec.node_types),
        "edge_type_n": len(graph_spec.edge_types),
        "numeric_dim": EXPECTED_NUMERIC_DIM,
        "language_counts": dict(language_counts),
        "java_representation_note": (
            "The trusted V95I-D builder uses generic hashed code features for Java and records the "
            "language as unknown in its syntax-status subvector; no Java parser result is fabricated."
        ),
        "java_graph_n": int(language_counts.get("java", 0)),
        "cache_file_n": len(cache_files),
        "schema_failure_n": len(schema_failures),
        "schema_failures": schema_failures[:50],
        "passed": (
            len(prepared_payloads) == EXPECTED_NEW_N
            and len(cache_files) == EXPECTED_NEW_N
            and len(graph_spec.node_types) == EXPECTED_NODE_TYPE_N
            and len(graph_spec.edge_types) == EXPECTED_EDGE_TYPE_N
            and not schema_failures
        ),
    }
    counterfactual_report = {
        "version": "v100a_new_graph_counterfactual_invariance_v1",
        "samples_checked": len(counterfactual_samples),
        "failure_n": len(counterfactual_failures),
        "failure_preview": counterfactual_failures[:50],
        "labels_ids_roles_source_invariant": not counterfactual_failures,
        "passed": bool(counterfactual_samples) and not counterfactual_failures,
    }
    freeze_report = {
        "version": "v100a_new_graph_freeze_v1",
        "script_revision": SCRIPT_REVISION,
        "target_content_read_before_freeze": TARGET_CONTENT_READ,
        "pair_content_read": PAIR_CONTENT_READ,
        "graph_n": len(prepared_payloads),
        "pair_n": EXPECTED_PAIR_N,
        "inventory": str(NEW_GRAPH_INVENTORY_JSONL),
        "inventory_sha256": inventory_sha,
        "cache_dir": str(GRAPH_CACHE_DIR),
        "cache_file_n": len(cache_files),
        "cache_sha256": cache_hashes,
        "builder_sha256": builder_sha,
        "trainer_sha256": trainer_sha,
        "graph_source_sha256": sha256_file(V99A_GRAPH_SOURCE),
        "checks": {
            "target_unopened": not TARGET_CONTENT_READ,
            "pair_sidecar_unopened": not PAIR_CONTENT_READ,
            "exact_graph_n": len(prepared_payloads) == EXPECTED_NEW_N,
            "exact_cache_n": len(cache_files) == EXPECTED_NEW_N,
            "schema_passed": schema_report["passed"],
            "counterfactual_passed": counterfactual_report["passed"],
        },
    }
    freeze_report["passed"] = all(freeze_report["checks"].values())
    atomic_write_json(NEW_GRAPH_SCHEMA_AUDIT_JSON, schema_report)
    atomic_write_json(NEW_GRAPH_COUNTERFACTUAL_JSON, counterfactual_report)
    atomic_write_json(NEW_GRAPH_FREEZE_JSON, freeze_report)
    if not freeze_report["passed"]:
        raise RuntimeError("New native-V76 graph freeze failed.")
    GRAPH_FREEZE_VERIFIED = True
    return prepared_payloads, inventory, freeze_report


# ==================================================================================================
# 5. HELD-OUT OVERLAP AUDIT WITHOUT DESERIALIZING TEST
# ==================================================================================================

V95JB_INVENTORY_SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "training": "train",
    "original_train": "train",
    "routeb_train": "train",
    "train_augmentation": "train",
    "merged_train": "train",
    "val": "val",
    "validation": "val",
    "original_val": "val",
    "frozen_val": "val",
    "dev": "val",
    "test": "test",
    "original_test": "test",
    "frozen_test": "test",
    "routeb_stress": "stress",
    "locked_stress": "stress",
    "stress": "stress",
}

EXPECTED_V95JB_INVENTORY_RAW_SPLIT_ROWS = {
    "original_train": 15688,
    "original_val": EXPECTED_VAL_N,
    "original_test": EXPECTED_TEST_N,
    "routeb_train": 328,
    "routeb_stress": 82,
}


def normalize_v95jb_inventory_split(value: Any) -> str:
    raw = str(value if value is not None else "").strip().lower()
    return V95JB_INVENTORY_SPLIT_ALIASES.get(raw, "unknown")


def extract_inventory_hashes(path: Path) -> Dict[str, Any]:
    buckets = ("train", "val", "test", "stress", "unknown")
    result: Dict[str, Any] = {
        "effective_v76": {bucket: set() for bucket in buckets},
        "code_sha256": {bucket: set() for bucket in buckets},
        "all_recognized_hashes": {bucket: set() for bucket in buckets},
        "canonical_row_counts": Counter(),
        "raw_split_row_counts": Counter(),
        "unknown_raw_splits": Counter(),
        "invalid_row_n": 0,
        "row_n": 0,
    }
    if not path.is_file():
        return result

    rows = read_jsonl(path, "certified_v95jb_effective_fingerprint_inventory")
    result["row_n"] = len(rows)
    hex_re = re.compile(r"^[0-9a-fA-F]{64}$")

    for row in rows:
        raw_split = str(
            row.get("split", row.get("source_split", "unknown"))
        ).strip().lower()
        bucket = normalize_v95jb_inventory_split(raw_split)
        result["raw_split_row_counts"][raw_split] += 1
        result["canonical_row_counts"][bucket] += 1
        if bucket == "unknown":
            result["unknown_raw_splits"][raw_split] += 1

        effective = row.get(
            "effective_v76_fingerprint",
            row.get("exact_v76_input_fingerprint"),
        )
        if isinstance(effective, str) and hex_re.fullmatch(effective):
            value = effective.lower()
            result["effective_v76"][bucket].add(value)
            result["all_recognized_hashes"][bucket].add(value)

        code_value = None
        for key in (
            "candidate_code_sha256",
            "code_sha256",
            "normalized_code_sha256",
        ):
            candidate = row.get(key)
            if isinstance(candidate, str) and hex_re.fullmatch(candidate):
                code_value = candidate.lower()
                break
        if code_value is not None:
            result["code_sha256"][bucket].add(code_value)
            result["all_recognized_hashes"][bucket].add(code_value)

        recognized_any = False
        for key, value in row.items():
            key_low = str(key).lower()
            if not isinstance(value, str) or not hex_re.fullmatch(value):
                continue
            if (
                "fingerprint" in key_low
                or "code_hash" in key_low
                or "sha256" in key_low
            ):
                result["all_recognized_hashes"][bucket].add(value.lower())
                recognized_any = True
        if not recognized_any:
            result["invalid_row_n"] += 1

    return result


def heldout_overlap_audit(new_inventory: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    registry = extract_inventory_hashes(V95JB_FINGERPRINT_INVENTORY)

    new_effective = {
        str(row["exact_v76_input_fingerprint"]).lower()
        for row in new_inventory
    }
    new_code = {
        str(row["candidate_code_sha256"]).lower()
        for row in new_inventory
    }

    effective_registry = registry["effective_v76"]
    code_registry = registry["code_sha256"]

    effective_train_overlap = sorted(new_effective & effective_registry["train"])
    effective_val_overlap = sorted(new_effective & effective_registry["val"])
    effective_test_overlap = sorted(new_effective & effective_registry["test"])
    effective_stress_overlap = sorted(new_effective & effective_registry["stress"])

    code_train_overlap = sorted(new_code & code_registry["train"])
    code_val_overlap = sorted(new_code & code_registry["val"])
    code_test_overlap = sorted(new_code & code_registry["test"])
    code_stress_overlap = sorted(new_code & code_registry["stress"])

    raw_split_row_counts = {
        str(key): int(value)
        for key, value in registry["raw_split_row_counts"].items()
    }
    canonical_row_counts = {
        str(key): int(value)
        for key, value in registry["canonical_row_counts"].items()
    }
    expected_raw_split_checks = {
        split_name: raw_split_row_counts.get(split_name, 0) == expected_n
        for split_name, expected_n
        in EXPECTED_V95JB_INVENTORY_RAW_SPLIT_ROWS.items()
    }

    checks = {
        "inventory_exists": V95JB_FINGERPRINT_INVENTORY.is_file(),
        "inventory_row_n_exact": int(registry["row_n"])
        == sum(EXPECTED_V95JB_INVENTORY_RAW_SPLIT_ROWS.values()),
        "raw_split_rows_exact": all(expected_raw_split_checks.values()),
        "canonical_train_rows_exact_16016": canonical_row_counts.get("train", 0)
        == EXPECTED_LEGACY_N,
        "canonical_validation_rows_exact": canonical_row_counts.get("val", 0)
        == EXPECTED_VAL_N,
        "canonical_test_rows_exact": canonical_row_counts.get("test", 0)
        == EXPECTED_TEST_N,
        "canonical_stress_rows_exact_82": canonical_row_counts.get("stress", 0)
        == 82,
        "unknown_split_rows_zero": canonical_row_counts.get("unknown", 0) == 0,
        "validation_effective_inventory_nonempty": bool(
            effective_registry["val"]
        ),
        "test_effective_inventory_nonempty": bool(
            effective_registry["test"]
        ),
        "stress_effective_inventory_nonempty": bool(
            effective_registry["stress"]
        ),
        "validation_effective_overlap_zero": not effective_val_overlap,
        "test_effective_overlap_zero": not effective_test_overlap,
        "stress_effective_overlap_zero": not effective_stress_overlap,
        "validation_code_overlap_zero": not code_val_overlap,
        "test_code_overlap_zero": not code_test_overlap,
        "stress_code_overlap_zero": not code_stress_overlap,
    }

    report = {
        "version": "v100a_heldout_overlap_audit_v2",
        "script_revision": SCRIPT_REVISION,
        "method": (
            "Normalize the certified V95J-B inventory split names "
            "(original_train/original_val/original_test/routeb_train/routeb_stress), "
            "compare exact V76 effective-input fingerprints by channel, and compare code "
            "hashes only when the upstream inventory actually provides code hashes. The "
            "frozen validation/test tensors are not deserialized."
        ),
        "bug_fixed": (
            "R1 recognized only literal train/val/test. The certified V95J-B inventory "
            "uses original_train/original_val/original_test/routeb_train/routeb_stress, "
            "so validation and test rows were incorrectly assigned to unknown."
        ),
        "inventory_path": str(V95JB_FINGERPRINT_INVENTORY),
        "inventory_sha256": (
            sha256_file(V95JB_FINGERPRINT_INVENTORY)
            if V95JB_FINGERPRINT_INVENTORY.is_file()
            else ""
        ),
        "inventory_row_n": int(registry["row_n"]),
        "raw_split_row_counts": raw_split_row_counts,
        "canonical_row_counts": canonical_row_counts,
        "expected_raw_split_rows": EXPECTED_V95JB_INVENTORY_RAW_SPLIT_ROWS,
        "expected_raw_split_checks": expected_raw_split_checks,
        "unknown_raw_splits": {
            str(key): int(value)
            for key, value in registry["unknown_raw_splits"].items()
        },
        "effective_inventory_counts": {
            key: len(value)
            for key, value in effective_registry.items()
        },
        "code_inventory_counts": {
            key: len(value)
            for key, value in code_registry.items()
        },
        "new_effective_fingerprint_n": len(new_effective),
        "new_code_hash_n": len(new_code),
        "effective_train_overlap_n": len(effective_train_overlap),
        "effective_validation_overlap_n": len(effective_val_overlap),
        "effective_test_overlap_n": len(effective_test_overlap),
        "effective_stress_overlap_n": len(effective_stress_overlap),
        "code_train_overlap_n": len(code_train_overlap),
        "code_validation_overlap_n": len(code_val_overlap),
        "code_test_overlap_n": len(code_test_overlap),
        "code_stress_overlap_n": len(code_stress_overlap),
        "effective_train_overlap_preview": effective_train_overlap[:20],
        "effective_validation_overlap_preview": effective_val_overlap[:20],
        "effective_test_overlap_preview": effective_test_overlap[:20],
        "effective_stress_overlap_preview": effective_stress_overlap[:20],
        "code_train_overlap_preview": code_train_overlap[:20],
        "code_validation_overlap_preview": code_val_overlap[:20],
        "code_test_overlap_preview": code_test_overlap[:20],
        "code_stress_overlap_preview": code_stress_overlap[:20],
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "Train overlap is reported but does not automatically block training. Any "
            "validation, frozen-test, or locked-stress overlap is blocking. Empty or "
            "malformed held-out inventories remain blocking; this patch corrects split-name "
            "normalization and does not relax the overlap gate."
        ),
    }

    atomic_write_json(HELDOUT_OVERLAP_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {
            key: value
            for key, value in checks.items()
            if not value
        }
        raise RuntimeError(
            "Held-out overlap audit failed after certified split-alias normalization:\n"
            + json.dumps(failed, ensure_ascii=False, indent=2)
            + f"\nInspect {HELDOUT_OVERLAP_AUDIT_JSON}."
        )
    return report


# ==================================================================================================
# 6. CONTROLLED TARGET JOIN AFTER GRAPH FREEZE
# ==================================================================================================

def controlled_target_join(
    graph_source_rows: Sequence[Mapping[str, Any]],
    prepared_payloads: Sequence[Mapping[str, Any]],
    inventory: Sequence[Mapping[str, Any]],
) -> Tuple[List[int], List[Tuple[int, int, int, int]], Dict[str, Any]]:
    global TARGET_CONTENT_READ
    if not GRAPH_FREEZE_VERIFIED:
        raise RuntimeError("Target sidecar cannot be opened before graph freeze verification.")
    if sha256_file(V99A_TARGETS) != EXPECTED_V99A_TARGET_SHA256:
        raise RuntimeError("V99A target sidecar hash changed after graph freeze.")
    TARGET_CONTENT_READ = True
    target_rows = read_jsonl(V99A_TARGETS, "controlled_post_freeze_target_join")
    if len(target_rows) != EXPECTED_NEW_N:
        raise RuntimeError(f"Expected {EXPECTED_NEW_N} target rows, got {len(target_rows)}")

    forbidden_target_keys = {
        "code",
        "node_features",
        "edge_index",
        "numeric_features",
        "language",
        "source_dataset",
        "failure_type",
        "execution_verdict",
        "candidate_role",
        "reference_role",
        "true_role",
        "pair_position",
    }
    target_by_id: Dict[str, int] = {}
    failures: List[Dict[str, Any]] = []
    for row_number, row in enumerate(target_rows):
        forbidden = forbidden_target_keys & set(row)
        graph_id = str(row.get("graph_source_id", ""))
        try:
            target = int(row.get("correctness_target"))
        except Exception:
            target = -999
        if forbidden or not graph_id or graph_id in target_by_id or target not in {0, 2}:
            failures.append(
                {
                    "row_number": row_number,
                    "forbidden": sorted(forbidden),
                    "graph_id_valid": bool(graph_id),
                    "duplicate": graph_id in target_by_id,
                    "target": target,
                }
            )
            continue
        target_by_id[graph_id] = target

    graph_ids = [str(row["graph_source_id"]) for row in graph_source_rows]
    missing = sorted(set(graph_ids) - set(target_by_id))
    extras = sorted(set(target_by_id) - set(graph_ids))
    targets = [target_by_id[graph_id] for graph_id in graph_ids if graph_id in target_by_id]
    target_counts = Counter(targets)

    pair_rows: List[Tuple[int, int, int, int]] = []
    pair_failures: List[Dict[str, Any]] = []
    reference_target_counts = Counter()
    member_target_counts = {0: Counter(), 1: Counter()}
    language_target_counts: Dict[str, Counter] = defaultdict(Counter)
    for pair_index in range(EXPECTED_PAIR_N):
        left, right = 2 * pair_index, 2 * pair_index + 1
        if left >= len(targets) or right >= len(targets):
            pair_failures.append({"pair_index": pair_index, "reason": "target_index_missing"})
            continue
        left_target, right_target = targets[left], targets[right]
        if {left_target, right_target} != {0, 2}:
            pair_failures.append(
                {
                    "pair_index": pair_index,
                    "reason": "not_opposite_targets",
                    "targets": [left_target, right_target],
                }
            )
            continue
        positive_index = left if left_target == 2 else right
        negative_index = right if left_target == 2 else left
        pair_rows.append((positive_index, negative_index, left, right))
        ref_member = int(inventory[left]["reference_member_index"])
        ref_absolute = left + ref_member
        reference_target_counts[targets[ref_absolute]] += 1
        member_target_counts[0][left_target] += 1
        member_target_counts[1][right_target] += 1
        language = str(inventory[left]["language"])
        language_target_counts[language][left_target] += 1
        language_target_counts[language][right_target] += 1

    # Exact payload collisions with opposite targets are blocking.
    fingerprint_targets: Dict[str, Set[int]] = defaultdict(set)
    for prepared, target in zip(prepared_payloads, targets):
        fingerprint_targets[prepared_payload_fingerprint(prepared)].add(target)
    conflict_groups = {
        fingerprint: sorted(values)
        for fingerprint, values in fingerprint_targets.items()
        if len(values) > 1
    }

    reference_total = sum(reference_target_counts.values())
    reference_high_rate = (
        reference_target_counts[2] / reference_total if reference_total else float("nan")
    )
    reference_rate_ok = (
        reference_total == EXPECTED_PAIR_N
        and abs(reference_high_rate - 0.5) <= REFERENCE_TARGET_RATE_TOLERANCE
    )
    member_rate_ok = all(
        abs(counter[2] / max(1, sum(counter.values())) - 0.5)
        <= REFERENCE_TARGET_RATE_TOLERANCE
        for counter in member_target_counts.values()
    )
    language_balance_ok = all(
        counter[0] == counter[2] for counter in language_target_counts.values()
    )

    checks = {
        "zero_target_schema_failures": not failures,
        "zero_missing_targets": not missing,
        "zero_extra_targets": not extras,
        "exact_target_balance": dict(target_counts) == EXPECTED_NEW_TARGET_COUNTS,
        "exact_pair_n": len(pair_rows) == EXPECTED_PAIR_N,
        "zero_pair_failures": not pair_failures,
        "reference_selection_target_independent_rate": reference_rate_ok,
        "neutral_member_position_target_balanced": member_rate_ok,
        "language_target_balance_exact": language_balance_ok,
        "zero_opposite_target_payload_collisions": not conflict_groups,
        "pair_sidecar_unopened": not PAIR_CONTENT_READ,
        "targets_not_inserted_into_prepared_payload": all(
            set(payload) == {"node_features", "edge_index", "numeric_features"}
            for payload in prepared_payloads
        ),
    }
    report = {
        "version": "v100a_controlled_target_join_audit_v1",
        "target_sidecar_sha256": sha256_file(V99A_TARGETS),
        "target_n": len(targets),
        "target_counts": dict(target_counts),
        "pair_n": len(pair_rows),
        "reference_target_counts": dict(reference_target_counts),
        "reference_high_target_rate": reference_high_rate,
        "reference_rate_tolerance": REFERENCE_TARGET_RATE_TOLERANCE,
        "neutral_member_target_counts": {
            str(key): dict(value) for key, value in member_target_counts.items()
        },
        "language_target_counts": {
            key: dict(value) for key, value in language_target_counts.items()
        },
        "target_schema_failures": failures[:50],
        "missing_target_preview": missing[:50],
        "extra_target_preview": extras[:50],
        "pair_failure_preview": pair_failures[:50],
        "opposite_target_payload_conflict_n": len(conflict_groups),
        "opposite_target_payload_conflict_preview": list(conflict_groups.items())[:20],
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(TARGET_JOIN_AUDIT_JSON, report)
    if not report["passed"]:
        failed = {name: value for name, value in checks.items() if not value}
        raise RuntimeError("Controlled target join failed:\n" + json.dumps(failed, indent=2))
    return targets, pair_rows, report


# ==================================================================================================
# 7. LEGACY / VALIDATION PREPARATION
# ==================================================================================================

def prepare_legacy_or_validation(
    graphs: Sequence[Mapping[str, Any]],
    trainer_module: Any,
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
    split_name: str,
) -> Tuple[List[Dict[str, Any]], List[int], List[int], List[bool]]:
    payloads: List[Dict[str, Any]] = []
    correctness: List[int] = []
    robustness: List[int] = []
    robustness_mask: List[bool] = []
    failures: List[Dict[str, Any]] = []
    for index, graph in enumerate(graphs):
        prepared = exact_prepare_graph(
            trainer_module, graph, graph_spec, runtime_mode, profile_mode
        )
        validate_prepared_payload(prepared, graph_spec, f"{split_name}/{index}")
        c = get_nested_label(
            graph,
            ["correctness_label", "correctness", "label", "y"],
        )
        r = get_nested_label(graph, ["robustness_label", "robustness"])
        if c not in {0, 2}:
            failures.append({"index": index, "correctness": c})
            continue
        payloads.append(prepared)
        correctness.append(c)
        if r in {0, 1, 2}:
            robustness.append(int(r))
            robustness_mask.append(True)
        else:
            robustness.append(0)
            robustness_mask.append(False)
        completed = index + 1
        if completed % 1000 == 0 or completed == len(graphs):
            print(f"prepare {split_name}: {completed}/{len(graphs)} failures={len(failures)}")
    if failures or len(payloads) != len(graphs):
        raise RuntimeError(
            f"{split_name} preparation failed: {len(failures)} invalid rows; preview={failures[:20]}"
        )
    return payloads, correctness, robustness, robustness_mask


# ==================================================================================================
# 8. METRICS
# ==================================================================================================

def binary_confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def f1_from_confusion(confusion: Mapping[str, int]) -> Dict[str, float]:
    tp, tn, fp, fn = (
        confusion["tp"],
        confusion["tn"],
        confusion["fp"],
        confusion["fn"],
    )
    positive_f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    negative_f1 = safe_div(2 * tn, 2 * tn + fp + fn)
    positive_recall = safe_div(tp, tp + fn)
    negative_recall = safe_div(tn, tn + fp)
    return {
        "positive_f1": positive_f1,
        "negative_f1": negative_f1,
        "macro_f1": 0.5 * (positive_f1 + negative_f1),
        "balanced_accuracy": 0.5 * (positive_recall + negative_recall),
        "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
        "positive_recall": positive_recall,
        "negative_recall": negative_recall,
    }


def roc_auc_rank(y_true: Sequence[int], scores: Sequence[float]) -> float:
    positives = [score for target, score in zip(y_true, scores) if target == 1]
    negatives = [score for target, score in zip(y_true, scores) if target == 0]
    if not positives or not negatives:
        return float("nan")
    ordered = sorted((score, target) for score, target in zip(scores, y_true))
    rank_sum = 0.0
    position = 1
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = 0.5 * (position + position + (end - index) - 1)
        positive_in_tie = sum(target == 1 for _, target in ordered[index:end])
        rank_sum += average_rank * positive_in_tie
        position += end - index
        index = end
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def select_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    preferred: float,
) -> Dict[str, Any]:
    candidates = []
    steps = int(round((THRESHOLD_MAX - THRESHOLD_MIN) / THRESHOLD_STEP))
    for step in range(steps + 1):
        threshold = THRESHOLD_MIN + step * THRESHOLD_STEP
        predictions = [int(score >= threshold) for score in scores]
        confusion = binary_confusion(y_true, predictions)
        metrics = f1_from_confusion(confusion)
        candidates.append(
            {
                "threshold": float(threshold),
                "confusion": confusion,
                **metrics,
            }
        )
    candidates.sort(
        key=lambda row: (
            row["macro_f1"],
            row["balanced_accuracy"],
            row["positive_f1"],
            -abs(row["threshold"] - preferred),
        ),
        reverse=True,
    )
    return candidates[0]


def multiclass_macro_f1(y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[int]) -> float:
    values = []
    for cls in classes:
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred))
        fp = sum(t != cls and p == cls for t, p in zip(y_true, y_pred))
        fn = sum(t == cls and p != cls for t, p in zip(y_true, y_pred))
        values.append(safe_div(2 * tp, 2 * tp + fp + fn))
    return float(np.mean(values)) if values else 0.0


# ==================================================================================================
# 9. EVALUATION
# ==================================================================================================

def evaluate_model(
    model: torch.nn.Module,
    payloads: Sequence[Mapping[str, Any]],
    correctness_labels: Sequence[int],
    robustness_labels: Sequence[int],
    robustness_mask: Sequence[bool],
    preferred_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    all_scores: List[float] = []
    all_robust_pred: List[int] = []
    all_robust_true: List[int] = []
    amp_dtype = torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for start in range(0, len(payloads), EVAL_BATCH_SIZE):
            batch = [
                move_to_device(payload, DEVICE)
                for payload in payloads[start : start + EVAL_BATCH_SIZE]
            ]
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=amp_dtype,
                enabled=AMP_ENABLED,
            ):
                output = model(batch)
            logits = output["binary_logits"].float()
            probabilities = torch.softmax(logits, dim=-1)[:, 1]
            all_scores.extend(probabilities.detach().cpu().tolist())
            if "robustness_logits" in output:
                robust_pred = output["robustness_logits"].float().argmax(dim=-1).detach().cpu().tolist()
                for local, prediction in enumerate(robust_pred):
                    global_index = start + local
                    if global_index < len(robustness_mask) and robustness_mask[global_index]:
                        all_robust_pred.append(int(prediction))
                        all_robust_true.append(int(robustness_labels[global_index]))

    y_true = [1 if label == 2 else 0 for label in correctness_labels]
    threshold_result = select_threshold(y_true, all_scores, preferred_threshold)
    fixed_predictions = [int(score >= preferred_threshold) for score in all_scores]
    fixed_confusion = binary_confusion(y_true, fixed_predictions)
    fixed_metrics = f1_from_confusion(fixed_confusion)
    auc = roc_auc_rank(y_true, all_scores)
    metrics = {
        "n": len(y_true),
        "correctness": {
            "selected_threshold": threshold_result["threshold"],
            "macro_f1": threshold_result["macro_f1"],
            "positive_f1": threshold_result["positive_f1"],
            "negative_f1": threshold_result["negative_f1"],
            "balanced_accuracy": threshold_result["balanced_accuracy"],
            "accuracy": threshold_result["accuracy"],
            "confusion": threshold_result["confusion"],
            "roc_auc": auc,
            "fixed_v76_threshold": preferred_threshold,
            "fixed_threshold_macro_f1": fixed_metrics["macro_f1"],
            "fixed_threshold_balanced_accuracy": fixed_metrics["balanced_accuracy"],
            "fixed_threshold_confusion": fixed_confusion,
        },
        "robustness": {
            "supervised_n": len(all_robust_true),
            "macro_f1": multiclass_macro_f1(
                all_robust_true, all_robust_pred, [0, 1, 2]
            ) if all_robust_true else float("nan"),
        },
    }
    predictions = [
        {
            "row_index": index,
            "true_correctness": int(correctness_labels[index]),
            "p_high": float(score),
            "predicted_correctness": 2 if score >= threshold_result["threshold"] else 0,
        }
        for index, score in enumerate(all_scores)
    ]
    return metrics, predictions


def metric_key(metrics: Mapping[str, Any]) -> Tuple[float, float, float]:
    correctness = metrics["correctness"]
    return (
        float(correctness["macro_f1"]),
        float(correctness["balanced_accuracy"]),
        float(correctness["roc_auc"]),
    )


# ==================================================================================================
# 10. TRAINING
# ==================================================================================================

def identify_parameter_groups(model: torch.nn.Module) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter], List[str]]:
    head_keywords = ("binary", "robust", "classifier", "head")
    backbone: List[torch.nn.Parameter] = []
    heads: List[torch.nn.Parameter] = []
    head_names: List[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(keyword in name.lower() for keyword in head_keywords):
            heads.append(parameter)
            head_names.append(name)
        else:
            backbone.append(parameter)
    if not heads:
        backbone = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return backbone, heads, head_names


def l2sp_penalty(
    model: torch.nn.Module,
    anchor: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    total: Optional[torch.Tensor] = None
    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or name not in anchor:
            continue
        difference = parameter.float() - anchor[name]
        current = torch.sum(difference * difference)
        total = current if total is None else total + current
        count += parameter.numel()
    if total is None or count == 0:
        return torch.zeros((), device=DEVICE)
    return total / float(count)


def batch_indices(order: Sequence[int], batch_size: int, start_batch: int = 0) -> Iterable[Tuple[int, List[int]]]:
    for batch_number, start in enumerate(range(0, len(order), batch_size)):
        if batch_number < start_batch:
            continue
        yield batch_number, list(order[start : start + batch_size])


def save_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    phase: str,
    next_batch: int,
    best_epoch: int,
    best_key: Tuple[float, float, float],
    patience_counter: int,
    contract_sha256: str,
) -> None:
    state = {
        "version": "v100a_training_checkpoint_v1",
        "script_revision": SCRIPT_REVISION,
        "contract_sha256": contract_sha256,
        "seed": SEED,
        "epoch": epoch,
        "phase": phase,
        "next_batch": next_batch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_epoch": best_epoch,
        "best_key": list(best_key),
        "patience_counter": patience_counter,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    atomic_torch_save(state, path)


def load_resume_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    contract_sha256: str,
) -> Dict[str, Any]:
    state = torch_load(path, "v100a_self_resume_checkpoint")
    if state.get("contract_sha256") != contract_sha256:
        raise RuntimeError("Resume checkpoint training contract differs from the current run.")
    if int(state.get("seed", -1)) != SEED:
        raise RuntimeError("Resume checkpoint seed mismatch.")
    model.load_state_dict(state["model_state"], strict=True)
    optimizer.load_state_dict(state["optimizer_state"])
    scheduler.load_state_dict(state["scheduler_state"])
    scaler.load_state_dict(state.get("scaler_state", {}))
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state"):
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    return state


def build_best_checkpoint(
    model: torch.nn.Module,
    checkpoint_metadata: Mapping[str, Any],
    metrics: Mapping[str, Any],
    epoch: int,
    threshold: float,
    source: str,
) -> Dict[str, Any]:
    return {
        "version": "v100a_native_v76_best_model_v1",
        "script_revision": SCRIPT_REVISION,
        "model_class": "HGTClassifier",
        "model_state": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "graph_spec": checkpoint_metadata["graph_spec"],
        "variant": checkpoint_metadata.get("variant", {}),
        "variant_name": checkpoint_metadata.get("variant_name", ""),
        "seed": SEED,
        "hidden_dim": int(checkpoint_metadata["hidden_dim"]),
        "hgt_layers": int(checkpoint_metadata["hgt_layers"]),
        "epoch": int(epoch),
        "threshold": float(threshold),
        "validation_metrics": to_jsonable(metrics),
        "initialization": "strict_certified_v76_checkpoint",
        "initial_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
        "selection_source": source,
        "train_graph_n": EXPECTED_TOTAL_N,
        "legacy_graph_n": EXPECTED_LEGACY_N,
        "new_graph_n": EXPECTED_NEW_N,
        "new_robustness_labels_invented": False,
        "test_read": False,
        "CodeCriticBench_read": False,
    }


def train_model(
    model: torch.nn.Module,
    checkpoint_metadata: Mapping[str, Any],
    legacy_payloads: Sequence[Mapping[str, Any]],
    legacy_correctness: Sequence[int],
    legacy_robustness: Sequence[int],
    legacy_robustness_mask: Sequence[bool],
    new_payloads: Sequence[Mapping[str, Any]],
    new_correctness: Sequence[int],
    new_pairs: Sequence[Tuple[int, int, int, int]],
    val_payloads: Sequence[Mapping[str, Any]],
    val_correctness: Sequence[int],
    val_robustness: Sequence[int],
    val_robustness_mask: Sequence[bool],
) -> Dict[str, Any]:
    if len(legacy_payloads) != EXPECTED_LEGACY_N or len(new_payloads) != EXPECTED_NEW_N:
        raise RuntimeError("Training payload count mismatch.")

    all_payloads = list(legacy_payloads) + list(new_payloads)
    all_correctness = list(legacy_correctness) + list(new_correctness)
    all_robustness = list(legacy_robustness) + [0] * EXPECTED_NEW_N
    all_robustness_mask = list(legacy_robustness_mask) + [False] * EXPECTED_NEW_N
    if len(all_payloads) != EXPECTED_TOTAL_N:
        raise RuntimeError("Combined train count mismatch.")

    model.to(DEVICE)
    initial_anchor = {
        name: parameter.detach().float().clone().to(DEVICE)
        for name, parameter in model.named_parameters()
    }
    backbone, heads, head_names = identify_parameter_groups(model)
    parameter_groups = [{"params": backbone, "lr": BACKBONE_LR, "name": "backbone"}]
    if heads:
        parameter_groups.append({"params": heads, "lr": HEAD_LR, "name": "heads"})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, min_lr=1e-7
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP_ENABLED)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED)
    amp_dtype = torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    training_contract = {
        "version": "v100a_training_contract_v1",
        "script_revision": SCRIPT_REVISION,
        "seed": SEED,
        "model": "exact_V76_HGTClassifier",
        "initial_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
        "train_graph_n": EXPECTED_TOTAL_N,
        "legacy_graph_n": EXPECTED_LEGACY_N,
        "new_graph_n": EXPECTED_NEW_N,
        "batch_size": BATCH_SIZE,
        "pair_batch_size": PAIR_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "min_epochs": MIN_EPOCHS,
        "patience": PATIENCE,
        "backbone_lr": BACKBONE_LR,
        "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "robustness_weight": ROBUSTNESS_WEIGHT,
        "pairwise_weight": PAIRWISE_WEIGHT,
        "pairwise_margin": PAIRWISE_MARGIN,
        "l2sp_weight": L2SP_WEIGHT,
        "amp": AMP_ENABLED,
        "test_closed": True,
    }
    contract_sha = sha256_bytes(canonical_json_bytes(training_contract))

    preferred_threshold = float(checkpoint_metadata.get("threshold", 0.5))
    baseline_metrics, baseline_predictions = evaluate_model(
        model,
        val_payloads,
        val_correctness,
        val_robustness,
        val_robustness_mask,
        preferred_threshold,
    )
    best_key = metric_key(baseline_metrics)
    best_epoch = 0
    patience_counter = 0
    best_checkpoint = build_best_checkpoint(
        model,
        checkpoint_metadata,
        baseline_metrics,
        epoch=0,
        threshold=float(baseline_metrics["correctness"]["selected_threshold"]),
        source="epoch0_strict_v76_warmstart_preservation_checkpoint",
    )
    resume_artifacts_present = bool(
        RESUME and (PROGRESS_CHECKPOINT_PT.is_file() or LAST_CHECKPOINT_PT.is_file())
    )
    if not resume_artifacts_present:
        if HISTORY_JSONL.exists():
            HISTORY_JSONL.unlink()
        atomic_torch_save(best_checkpoint, BEST_MODEL_PT)
        atomic_write_jsonl(BEST_VAL_PREDICTIONS_JSONL, baseline_predictions)
    elif not BEST_MODEL_PT.is_file():
        raise RuntimeError(
            "Resume checkpoint exists but v100a_best_model.pt is missing. "
            "Do not continue from a partial state; inspect the output directory or start an intentional clean rerun."
        )

    start_epoch = 1
    resume_phase = "standard"
    resume_next_batch = 0
    if RESUME and PROGRESS_CHECKPOINT_PT.is_file():
        state = load_resume_checkpoint(
            PROGRESS_CHECKPOINT_PT,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            contract_sha256=contract_sha,
        )
        start_epoch = int(state["epoch"])
        resume_phase = str(state["phase"])
        resume_next_batch = int(state["next_batch"])
        best_epoch = int(state["best_epoch"])
        best_key = tuple(float(value) for value in state["best_key"])
        patience_counter = int(state["patience_counter"])
        print(
            f"RESUME epoch={start_epoch} phase={resume_phase} next_batch={resume_next_batch} "
            f"best_epoch={best_epoch}"
        )
    elif RESUME and LAST_CHECKPOINT_PT.is_file():
        state = load_resume_checkpoint(
            LAST_CHECKPOINT_PT,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            contract_sha256=contract_sha,
        )
        start_epoch = int(state["epoch"]) + 1
        resume_phase = "standard"
        resume_next_batch = 0
        best_epoch = int(state["best_epoch"])
        best_key = tuple(float(value) for value in state["best_key"])
        patience_counter = int(state["patience_counter"])
        print(f"RESUME after completed epoch {start_epoch - 1}; next epoch={start_epoch}")

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        model.train()
        epoch_seed = SEED * 1000003 + epoch * 9176
        rng = random.Random(epoch_seed)
        standard_order = list(range(EXPECTED_TOTAL_N))
        rng.shuffle(standard_order)
        standard_start = resume_next_batch if epoch == start_epoch and resume_phase == "standard" else 0
        running = Counter()
        seen = 0

        for batch_number, indices in batch_indices(standard_order, BATCH_SIZE, standard_start):
            batch_payloads = [move_to_device(all_payloads[index], DEVICE) for index in indices]
            correctness_target = torch.tensor(
                [1 if all_correctness[index] == 2 else 0 for index in indices],
                dtype=torch.long,
                device=DEVICE,
            )
            robust_mask = torch.tensor(
                [all_robustness_mask[index] for index in indices],
                dtype=torch.bool,
                device=DEVICE,
            )
            robustness_target = torch.tensor(
                [all_robustness[index] for index in indices],
                dtype=torch.long,
                device=DEVICE,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=amp_dtype,
                enabled=AMP_ENABLED,
            ):
                output = model(batch_payloads)
                correctness_loss = F.cross_entropy(
                    output["binary_logits"].float(), correctness_target
                )
                if robust_mask.any() and "robustness_logits" in output:
                    robustness_loss = F.cross_entropy(
                        output["robustness_logits"].float()[robust_mask],
                        robustness_target[robust_mask],
                    )
                else:
                    robustness_loss = torch.zeros((), device=DEVICE)
                anchor_loss = l2sp_penalty(model, initial_anchor)
                loss = (
                    correctness_loss
                    + ROBUSTNESS_WEIGHT * robustness_loss
                    + L2SP_WEIGHT * anchor_loss
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            batch_n = len(indices)
            seen += batch_n
            running["loss_sum"] += float(loss.detach().cpu()) * batch_n
            running["correctness_sum"] += float(correctness_loss.detach().cpu()) * batch_n
            running["robustness_sum"] += float(robustness_loss.detach().cpu()) * batch_n
            running["anchor_sum"] += float(anchor_loss.detach().cpu()) * batch_n
            if (
                CHECKPOINT_EVERY_BATCHES > 0
                and (batch_number + 1) % CHECKPOINT_EVERY_BATCHES == 0
            ):
                save_training_checkpoint(
                    PROGRESS_CHECKPOINT_PT,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    phase="standard",
                    next_batch=batch_number + 1,
                    best_epoch=best_epoch,
                    best_key=best_key,
                    patience_counter=patience_counter,
                    contract_sha256=contract_sha,
                )
                print(
                    f"epoch={epoch} standard {seen}/{EXPECTED_TOTAL_N} "
                    f"loss={running['loss_sum'] / max(1, seen):.6f}"
                )

        # Pairwise ranking uses only independent model outputs. Pair IDs/positions are not passed to
        # the model. Skip this phase when the weight is zero.
        pair_seen = 0
        pair_loss_sum = 0.0
        if PAIRWISE_WEIGHT > 0:
            pair_order = list(range(len(new_pairs)))
            rng.shuffle(pair_order)
            pair_start = (
                resume_next_batch
                if epoch == start_epoch and resume_phase == "pairwise"
                else 0
            )
            for pair_batch_number, pair_indices in batch_indices(
                pair_order, PAIR_BATCH_SIZE, pair_start
            ):
                selected = [new_pairs[index] for index in pair_indices]
                positive_payloads = [
                    move_to_device(new_payloads[positive], DEVICE)
                    for positive, _, _, _ in selected
                ]
                negative_payloads = [
                    move_to_device(new_payloads[negative], DEVICE)
                    for _, negative, _, _ in selected
                ]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=DEVICE.type,
                    dtype=amp_dtype,
                    enabled=AMP_ENABLED,
                ):
                    positive_output = model(positive_payloads)["binary_logits"].float()
                    negative_output = model(negative_payloads)["binary_logits"].float()
                    positive_score = positive_output[:, 1] - positive_output[:, 0]
                    negative_score = negative_output[:, 1] - negative_output[:, 0]
                    ranking_loss = F.softplus(
                        PAIRWISE_MARGIN - (positive_score - negative_score)
                    ).mean()
                    anchor_loss = l2sp_penalty(model, initial_anchor)
                    loss = PAIRWISE_WEIGHT * ranking_loss + L2SP_WEIGHT * anchor_loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                current_n = len(selected)
                pair_seen += current_n
                pair_loss_sum += float(ranking_loss.detach().cpu()) * current_n
                if (
                    CHECKPOINT_EVERY_BATCHES > 0
                    and (pair_batch_number + 1) % CHECKPOINT_EVERY_BATCHES == 0
                ):
                    save_training_checkpoint(
                        PROGRESS_CHECKPOINT_PT,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        phase="pairwise",
                        next_batch=pair_batch_number + 1,
                        best_epoch=best_epoch,
                        best_key=best_key,
                        patience_counter=patience_counter,
                        contract_sha256=contract_sha,
                    )
                    print(
                        f"epoch={epoch} pairwise {pair_seen}/{EXPECTED_PAIR_N} "
                        f"ranking_loss={pair_loss_sum / max(1, pair_seen):.6f}"
                    )

        metrics, predictions = evaluate_model(
            model,
            val_payloads,
            val_correctness,
            val_robustness,
            val_robustness_mask,
            preferred_threshold,
        )
        current_key = metric_key(metrics)
        scheduler.step(current_key[0])
        improved = current_key[0] > best_key[0] + IMPROVEMENT_EPS or (
            abs(current_key[0] - best_key[0]) <= IMPROVEMENT_EPS
            and current_key[1:] > best_key[1:]
        )
        if improved:
            best_key = current_key
            best_epoch = epoch
            patience_counter = 0
            best_checkpoint = build_best_checkpoint(
                model,
                checkpoint_metadata,
                metrics,
                epoch=epoch,
                threshold=float(metrics["correctness"]["selected_threshold"]),
                source="continued_training_validation_improvement",
            )
            atomic_torch_save(best_checkpoint, BEST_MODEL_PT)
            atomic_write_jsonl(BEST_VAL_PREDICTIONS_JSONL, predictions)
        else:
            patience_counter += 1

        history_row = {
            "epoch": epoch,
            "train": {
                "n": seen,
                "loss": running["loss_sum"] / max(1, seen),
                "correctness_loss": running["correctness_sum"] / max(1, seen),
                "robustness_loss": running["robustness_sum"] / max(1, seen),
                "l2sp_penalty": running["anchor_sum"] / max(1, seen),
                "pair_n": pair_seen,
                "pairwise_ranking_loss": pair_loss_sum / max(1, pair_seen),
            },
            "validation": metrics,
            "improved": improved,
            "best_epoch": best_epoch,
            "best_key": list(best_key),
            "patience_counter": patience_counter,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        }
        append_jsonl(HISTORY_JSONL, history_row)
        save_training_checkpoint(
            LAST_CHECKPOINT_PT,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            phase="complete",
            next_batch=0,
            best_epoch=best_epoch,
            best_key=best_key,
            patience_counter=patience_counter,
            contract_sha256=contract_sha,
        )
        if PROGRESS_CHECKPOINT_PT.exists():
            PROGRESS_CHECKPOINT_PT.unlink()
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "validation_macro_f1": current_key[0],
                    "validation_balanced_accuracy": current_key[1],
                    "validation_roc_auc": current_key[2],
                    "best_epoch": best_epoch,
                    "best_macro_f1": best_key[0],
                    "patience_counter": patience_counter,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        resume_phase = "standard"
        resume_next_batch = 0
        if epoch >= MIN_EPOCHS and patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    best = torch_load(BEST_MODEL_PT, "v100a_best_model_final_read")
    baseline_key = metric_key(baseline_metrics)
    final_key = metric_key(best["validation_metrics"])
    return {
        "training_contract": training_contract,
        "training_contract_sha256": contract_sha,
        "head_parameter_names": head_names,
        "baseline_metrics": baseline_metrics,
        "baseline_key": list(baseline_key),
        "best_epoch": int(best["epoch"]),
        "best_metrics": best["validation_metrics"],
        "best_key": list(final_key),
        "improved_over_v76": final_key[0] > baseline_key[0] + IMPROVEMENT_EPS,
        "best_model_sha256": sha256_file(BEST_MODEL_PT),
        "best_model_state_sha256": state_dict_sha256(best["model_state"]),
    }


# ==================================================================================================
# 11. FINAL AUDITS
# ==================================================================================================

def write_read_access_audit() -> Dict[str, Any]:
    forbidden_reads = [
        row for row in READ_LOG
        if Path(row["path"]).resolve() in FORBIDDEN_EXACT_PATHS
        or any(token in row["path"].lower() for token in FORBIDDEN_PATH_TOKENS)
    ]
    target_reads = [row for row in READ_LOG if Path(row["path"]).resolve() == V99A_TARGETS.resolve() and not row["hash_only"]]
    test_deserializations = [
        row for row in READ_LOG
        if Path(row["path"]).resolve() == V95JB_TEST.resolve() and row["operation"] == "torch_load"
    ]
    checks = {
        "zero_forbidden_reads": not forbidden_reads,
        "pair_assignment_unopened": not PAIR_CONTENT_READ,
        "target_content_read_exactly_once": len(target_reads) == 1,
        "target_read_after_graph_freeze": all(row["graph_freeze_verified"] for row in target_reads),
        "test_not_deserialized": not test_deserializations and not TEST_TORCH_LOADED,
        "codecriticbench_not_read": not CODECRITICBENCH_READ,
    }
    report = {
        "version": "v100a_read_access_audit_v1",
        "read_log": READ_LOG,
        "forbidden_read_preview": forbidden_reads[:20],
        "target_content_read": TARGET_CONTENT_READ,
        "pair_content_read": PAIR_CONTENT_READ,
        "test_torch_loaded": TEST_TORCH_LOADED,
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(READ_ACCESS_AUDIT_JSON, report)
    return report


def write_integrity_and_summary(
    lineage: Mapping[str, Any],
    builder_audit: Mapping[str, Any],
    freeze: Mapping[str, Any],
    overlap: Mapping[str, Any],
    target_join: Mapping[str, Any],
    restore: Mapping[str, Any],
    training: Mapping[str, Any],
    v95g_path: Path,
) -> None:
    read_access = write_read_access_audit()
    test_gate = {
        "version": "v100a_test_gate_v1",
        "test_path": str(V95JB_TEST),
        "test_sha256": sha256_file(V95JB_TEST),
        "test_content_read": TEST_TORCH_LOADED,
        "test_metrics_computed": False,
        "CodeCriticBench_read": CODECRITICBENCH_READ,
        "formal_test_evaluation_allowed_now": False,
        "required_before_test": [
            "Complete seeds 42, 43 and 44 with the same frozen configuration.",
            "Freeze the multi-seed model-selection rule.",
            "Run a separate one-shot test evaluator.",
        ],
        "passed": not TEST_TORCH_LOADED and not CODECRITICBENCH_READ,
    }
    atomic_write_json(TEST_GATE_JSON, test_gate)

    output_files = [
        LINEAGE_AUDIT_JSON,
        BUILDER_SOURCE_AUDIT_JSON,
        NEW_GRAPH_FREEZE_JSON,
        NEW_GRAPH_INVENTORY_JSONL,
        NEW_GRAPH_SCHEMA_AUDIT_JSON,
        NEW_GRAPH_COUNTERFACTUAL_JSON,
        HELDOUT_OVERLAP_AUDIT_JSON,
        TARGET_JOIN_AUDIT_JSON,
        MODEL_RESTORE_AUDIT_JSON,
        BEST_MODEL_PT,
        BEST_VAL_PREDICTIONS_JSONL,
        HISTORY_JSONL,
        READ_ACCESS_AUDIT_JSON,
        TEST_GATE_JSON,
    ]
    output_hashes = {
        str(path.relative_to(OUTPUT_DIR)): sha256_file(path)
        for path in output_files
        if path.is_file()
    }
    integrity = {
        "version": "v100a_input_integrity_v1",
        "script_revision": SCRIPT_REVISION,
        "inputs": {
            "v76_trainer": sha256_file(V76_TRAINER),
            "v76_checkpoint": sha256_file(V76_CHECKPOINT),
            "v95g_clean_ancestor_summary": sha256_file(v95g_path),
            "legacy_train": sha256_file(V95JB_TRAIN),
            "frozen_validation": sha256_file(V95JB_VAL),
            "frozen_test_hash_only": sha256_file(V95JB_TEST),
            "v99a_summary": sha256_file(V99A_SUMMARY),
            "v99a_freeze": sha256_file(V99A_FREEZE),
            "v99a_graph_source": sha256_file(V99A_GRAPH_SOURCE),
            "v99a_target_sidecar": sha256_file(V99A_TARGETS),
        },
        "outputs": output_hashes,
        "source_artifacts_modified": False,
        "test_content_deserialized": TEST_TORCH_LOADED,
        "pair_sidecar_content_read": PAIR_CONTENT_READ,
        "passed": (
            bool(lineage.get("passed"))
            and bool(builder_audit.get("passed"))
            and bool(freeze.get("passed"))
            and bool(overlap.get("passed"))
            and bool(target_join.get("passed"))
            and bool(restore.get("strict_load_ok"))
            and bool(read_access.get("passed"))
            and bool(test_gate.get("passed"))
        ),
    }
    atomic_write_json(INPUT_INTEGRITY_JSON, integrity)
    if not integrity["passed"]:
        raise RuntimeError("V100A final integrity gate failed.")

    manifest = {
        "version": "v100a_model_manifest_v1",
        "script_revision": SCRIPT_REVISION,
        "status": "NATIVE_V76_WARMSTART_CONTINUED_TRAINING_COMPLETE",
        "model_class": "HGTClassifier",
        "model_architecture": "exact_certified_v76_HGT",
        "checkpoint": str(BEST_MODEL_PT),
        "checkpoint_sha256": sha256_file(BEST_MODEL_PT),
        "checkpoint_state_sha256": training["best_model_state_sha256"],
        "initial_checkpoint": str(V76_CHECKPOINT),
        "initial_checkpoint_sha256": EXPECTED_V76_CHECKPOINT_SHA256,
        "best_epoch": training["best_epoch"],
        "improved_over_v76": training["improved_over_v76"],
        "baseline_validation": training["baseline_metrics"],
        "best_validation": training["best_metrics"],
        "train_graph_n": EXPECTED_TOTAL_N,
        "legacy_graph_n": EXPECTED_LEGACY_N,
        "new_graph_n": EXPECTED_NEW_N,
        "new_graph_representation": "code_only_target_blind_native_v76_rebuild",
        "new_robustness_labels_invented": False,
        "pairwise_loss_weight": PAIRWISE_WEIGHT,
        "pair_metadata_used_as_model_feature": False,
        "test_content_read": False,
        "CodeCriticBench_read": False,
        "downstream_use": (
            "Verify this manifest and checkpoint SHA256 before loading. The selected checkpoint may "
            "remain the unchanged epoch-0 V76 model when continued training did not improve validation."
        ),
    }
    atomic_write_json(MODEL_MANIFEST_JSON, manifest)

    summary = {
        "version": "v100a_native_v76_warmstart_22016_summary_v1",
        "script_revision": SCRIPT_REVISION,
        "status": "VAL_ONLY_NATIVE_V76_WARMSTART_CONTINUED_TRAINING_COMPLETE",
        "model": "exact_V76_HGTClassifier",
        "strict_v76_warmstart": True,
        "train_graph_n": EXPECTED_TOTAL_N,
        "legacy_graph_n": EXPECTED_LEGACY_N,
        "new_graph_n": EXPECTED_NEW_N,
        "validation_graph_n": EXPECTED_VAL_N,
        "test_graph_n_metadata_only": EXPECTED_TEST_N,
        "best_epoch": training["best_epoch"],
        "improved_over_v76": training["improved_over_v76"],
        "baseline_validation": training["baseline_metrics"],
        "best_validation": training["best_metrics"],
        "anti_contamination": {
            "new_graphs_built_before_target_read": True,
            "targets_outside_model_payload": True,
            "pair_sidecar_unopened": True,
            "pairwise_loss_after_independent_forwards_only": PAIRWISE_WEIGHT > 0,
            "new_robustness_labels_invented": False,
            "test_hash_only": True,
            "CodeCriticBench_not_read": True,
            "source_artifacts_unchanged": True,
        },
        "representation_limit": (
            "V99A graph sources do not contain original problem statements, public tests or an "
            "independent correct reference. New graphs therefore use a predeclared target-blind "
            "common-reference construction and must be reported as code-only native-V76 transfer."
        ),
        "outputs": {
            "best_model": str(BEST_MODEL_PT),
            "model_manifest": str(MODEL_MANIFEST_JSON),
            "history": str(HISTORY_JSONL),
            "input_integrity": str(INPUT_INTEGRITY_JSON),
            "test_gate": str(TEST_GATE_JSON),
        },
        "training_allowed_next": True,
        "formal_test_allowed_now": False,
    }
    atomic_write_json(SUMMARY_JSON, summary)


# ==================================================================================================
# 12. MAIN
# ==================================================================================================

def main() -> None:
    global PAIR_CONTENT_READ
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    hr("V100A NATIVE-V76 WARM-START CONTINUED TRAINING ON 22,016 GRAPHS")
    print("SCRIPT_REVISION:", SCRIPT_REVISION)
    print("DEVICE:", DEVICE)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("RESET:", RESET)
    print("RESUME:", RESUME)
    print("PAIR_ASSIGNMENT_POLICY: unopened")
    print("TEST_POLICY: SHA256 hash only")

    if RESET and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(PREPARATION_DIR)

    if SUMMARY_JSON.is_file() and MODEL_MANIFEST_JSON.is_file() and BEST_MODEL_PT.is_file():
        existing = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        if existing.get("status") == "VAL_ONLY_NATIVE_V76_WARMSTART_CONTINUED_TRAINING_COMPLETE":
            print(json.dumps({"status": "ALREADY_COMPLETE", "summary": str(SUMMARY_JSON)}, indent=2))
            return

    hr("PHASE A: VERIFY CERTIFIED LINEAGE AND HASHES")
    lineage, v95g_path = verify_lineage()

    hr("PHASE B: LOAD EXACT V76 TRAINER/CHECKPOINT AND AUDIT CLEAN BUILDER")
    trainer_module = dynamic_import(V76_TRAINER, "v76_trainer_v100a")
    checkpoint = torch_load(V76_CHECKPOINT, "certified_v76_checkpoint_content")
    graph_spec = rehydrate_graph_spec(checkpoint["graph_spec"])
    profile_mode, runtime_mode = resolve_modes(checkpoint)
    if len(graph_spec.node_types) != EXPECTED_NODE_TYPE_N or len(graph_spec.edge_types) != EXPECTED_EDGE_TYPE_N:
        raise RuntimeError("Unexpected V76 graph-spec cardinality.")
    builder_path = resolve_v95i_builder_source()
    guarded_path(builder_path)
    record_read(builder_path, "dynamic_import", "trusted_v95i_clean_builder_source", hash_only=False)
    builder_module = dynamic_import(builder_path, "v95i_builder_v100a")
    builder_audit = audit_builder_source(builder_path, builder_module)
    model, restore_report = strict_model_restore(trainer_module, checkpoint, graph_spec)

    hr("PHASE C: LOAD EXACT THREE-FIELD V99A GRAPH SOURCE ONLY")
    graph_source_rows = read_jsonl(V99A_GRAPH_SOURCE, "certified_three_field_graph_source")

    hr("PHASE D: BUILD/RESUME 6,000 LABEL-BLIND NATIVE-V76 GRAPHS")
    new_payloads, new_inventory, freeze_report = build_new_graphs_label_blind(
        graph_source_rows,
        builder_module,
        builder_path,
        trainer_module,
        graph_spec,
        runtime_mode,
        profile_mode,
    )

    hr("PHASE E: HELD-OUT OVERLAP AUDIT WITH CERTIFIED SPLIT-ALIAS NORMALIZATION")
    overlap_report = heldout_overlap_audit(new_inventory)

    hr("PHASE F: CONTROLLED TARGET JOIN AFTER GRAPH FREEZE")
    new_correctness, new_pairs, target_join_report = controlled_target_join(
        graph_source_rows, new_payloads, new_inventory
    )

    # Pair assignment remains unopened by design throughout the experiment.
    PAIR_CONTENT_READ = False

    hr("PHASE G: LOAD/PREPARE 16,016 LEGACY TRAIN AND 1,812 FROZEN VALIDATION GRAPHS")
    legacy_graphs = torch_load(V95JB_TRAIN, "certified_legacy_native_v76_train")
    val_graphs = torch_load(V95JB_VAL, "frozen_validation_for_selection_only")
    if len(legacy_graphs) != EXPECTED_LEGACY_N:
        raise RuntimeError(f"Expected {EXPECTED_LEGACY_N} legacy graphs, got {len(legacy_graphs)}")
    if len(val_graphs) != EXPECTED_VAL_N:
        raise RuntimeError(f"Expected {EXPECTED_VAL_N} validation graphs, got {len(val_graphs)}")
    legacy_payloads, legacy_correctness, legacy_robustness, legacy_robustness_mask = prepare_legacy_or_validation(
        legacy_graphs,
        trainer_module,
        graph_spec,
        runtime_mode,
        profile_mode,
        "legacy_train",
    )
    val_payloads, val_correctness, val_robustness, val_robustness_mask = prepare_legacy_or_validation(
        val_graphs,
        trainer_module,
        graph_spec,
        runtime_mode,
        profile_mode,
        "validation",
    )
    del legacy_graphs, val_graphs
    gc.collect()

    preparation_summary = {
        "version": "v100a_preparation_summary_v1",
        "legacy_graph_n": len(legacy_payloads),
        "new_graph_n": len(new_payloads),
        "total_train_graph_n": len(legacy_payloads) + len(new_payloads),
        "validation_graph_n": len(val_payloads),
        "legacy_correctness_counts": dict(Counter(legacy_correctness)),
        "new_correctness_counts": dict(Counter(new_correctness)),
        "legacy_robustness_supervised_n": sum(legacy_robustness_mask),
        "new_robustness_supervised_n": 0,
        "new_pair_n": len(new_pairs),
        "prepared_model_payload_keys": ["node_features", "edge_index", "numeric_features"],
        "target_or_pair_fields_in_model_payload": False,
        "passed": (
            len(legacy_payloads) == EXPECTED_LEGACY_N
            and len(new_payloads) == EXPECTED_NEW_N
            and len(val_payloads) == EXPECTED_VAL_N
            and len(new_pairs) == EXPECTED_PAIR_N
        ),
    }
    atomic_write_json(PREPARATION_SUMMARY_JSON, preparation_summary)
    if not preparation_summary["passed"]:
        raise RuntimeError("V100A preparation summary failed.")

    hr("PHASE H: CONSERVATIVE V76 CONTINUED TRAINING WITH EPOCH-0 PRESERVATION")
    training_report = train_model(
        model,
        checkpoint,
        legacy_payloads,
        legacy_correctness,
        legacy_robustness,
        legacy_robustness_mask,
        new_payloads,
        new_correctness,
        new_pairs,
        val_payloads,
        val_correctness,
        val_robustness,
        val_robustness_mask,
    )

    hr("PHASE I: FINAL ACCESS, INTEGRITY, TEST-GATE AND MODEL MANIFEST")
    write_integrity_and_summary(
        lineage,
        builder_audit,
        freeze_report,
        overlap_report,
        target_join_report,
        restore_report,
        training_report,
        v95g_path,
    )

    hr("V100A COMPLETE")
    print(
        json.dumps(
            {
                "status": "VAL_ONLY_NATIVE_V76_WARMSTART_CONTINUED_TRAINING_COMPLETE",
                "best_model": str(BEST_MODEL_PT),
                "best_model_sha256": sha256_file(BEST_MODEL_PT),
                "best_epoch": training_report["best_epoch"],
                "improved_over_v76": training_report["improved_over_v76"],
                "best_correctness_macro_f1": training_report["best_metrics"]["correctness"]["macro_f1"],
                "test_content_read": TEST_TORCH_LOADED,
                "pair_sidecar_read": PAIR_CONTENT_READ,
                "summary": str(SUMMARY_JSON),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
