# ==================================================================================================
# V95I: Clean Label-Free Route-B Graph Builder + Tensor-Invariance Certification
# --------------------------------------------------------------------------------------------------
# Input
# -----
# - v95H4 certified model-input rows (494 rows = 247 positive/negative pairs)
# - v95H4 audit metadata, read only AFTER every graph tensor has been built
# - certified v76 trainer/checkpoint and original v75 train graphs for exact compatibility auditing
#
# This stage
# ----------
# 1. builds every Route-B graph from model_input only;
# 2. normalizes pair-specific anchor hashes to one common neutral anchor token;
# 3. creates all 18 v76 node types and the clean subset of the v76 edge schema;
# 4. keeps runtime evidence completely neutral/no-patch;
# 5. attaches targets/reporting metadata only after graph construction;
# 6. certifies raw-tensor and exact-v76-preprocessing invariance to labels/reporting/source metadata;
# 7. certifies exact graph-spec compatibility and performs a CPU forward smoke test;
# 8. audits direct target indicators, suspicious near-perfect metadata-like dimensions,
#    pair symmetry, anchor symmetry, and feature-distribution compatibility;
# 9. writes a certified train-only .pt only when every blocking audit passes.
#
# This stage DOES NOT
# -------------------
# - train or update any model;
# - select a checkpoint or threshold;
# - score CodeCriticBench;
# - read/import the original v80 Route-B builder or v80/v83b/v95C/v95D graph tensors;
# - use public/probe execution outcomes as features;
# - use failure_type, role, sample ID, pair ID, mutation policy, or labels as features.
# ==================================================================================================

from __future__ import annotations

import ast
import copy
import csv
import difflib
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


# ==================================================================================================
# 0. CONFIG
# ==================================================================================================

BASE_DIR = Path("/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed")

V95H4_DIR = (
    BASE_DIR
    / "v95h4_step5s_ar_quarantined_test_reconstruction_clean_pair_seed42"
)
V95H4_SUMMARY = V95H4_DIR / "v95h4_summary.json"
MODEL_INPUT_JSONL = (
    V95H4_DIR
    / "v95h4_recommended_strict_model_input_only.jsonl"
)
AUDIT_METADATA_JSONL = (
    V95H4_DIR
    / "v95h4_recommended_strict_audit_metadata_only.jsonl"
)

V95G3_SUMMARY = (
    BASE_DIR
    / "v95g3_step5s_an_corrected_v76_runtime_lineage_adjudication_seed42"
    / "v95g3_summary.json"
)

V76_DIR = BASE_DIR / "v76_step5s_c_clean_masked_runtime_single_seed"
V76_TRAINER = V76_DIR / "step5s_c_clean_masked_runtime_hgt_trainer.py"
V76_CHECKPOINT = (
    V76_DIR
    / "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
    / "seed_42"
    / "best_model.pt"
)

V75_GRAPH_DIR = (
    BASE_DIR
    / "v75_step5s_b_runtime_profile_real_nodefeatures"
    / "augmented_graphs"
)
V75_TRAIN_PT = V75_GRAPH_DIR / "step5d_patch_merged_graphs_train.pt"
V75_VAL_PT = V75_GRAPH_DIR / "step5d_patch_merged_graphs_val.pt"
V75_TEST_PT = V75_GRAPH_DIR / "step5d_patch_merged_graphs_test.pt"

OUTPUT_DIR = (
    BASE_DIR
    / "v95i_d_step5s_av_clean_label_free_graph_builder_certification_seed42"
)

CANDIDATE_GRAPHS_PT = OUTPUT_DIR / "v95i_d_candidate_clean_routeB_graphs_trainonly.pt"
CERTIFIED_GRAPHS_PT = OUTPUT_DIR / "v95i_d_certified_clean_routeB_graphs_trainonly.pt"
SUMMARY_JSON = OUTPUT_DIR / "v95i_d_summary.json"
GRAPH_SPEC_JSON = OUTPUT_DIR / "v95i_d_exact_v76_graph_spec.json"
BUILDER_AUDIT_JSON = OUTPUT_DIR / "v95i_d_builder_source_audit.json"
ANCHOR_AUDIT_JSON = OUTPUT_DIR / "v95i_d_anchor_symmetry_audit.json"
SCHEMA_AUDIT_JSON = OUTPUT_DIR / "v95i_d_schema_and_preprocessing_audit.json"
COUNTERFACTUAL_JSON = OUTPUT_DIR / "v95i_d_tensor_counterfactual_invariance.json"
PAIR_SYMMETRY_JSON = OUTPUT_DIR / "v95i_d_pair_graph_symmetry_audit.json"
FORWARD_SMOKE_JSON = OUTPUT_DIR / "v95i_d_v76_forward_smoke.json"
LEAKAGE_CSV = OUTPUT_DIR / "v95i_d_effective_input_target_leakage_audit.csv"
DIRECT_LEAK_CSV = OUTPUT_DIR / "v95i_d_direct_target_indicators.csv"
SUSPICIOUS_CSV = OUTPUT_DIR / "v95i_d_suspicious_nearperfect_channels.csv"
DISTRIBUTION_CSV = OUTPUT_DIR / "v95i_d_feature_distribution_audit.csv"
DISTRIBUTION_JSON = OUTPUT_DIR / "v95i_d_distribution_compatibility.json"
ROW_INVENTORY_JSONL = OUTPUT_DIR / "v95i_d_graph_row_inventory.jsonl"
GRAPH_FINGERPRINT_JSONL = OUTPUT_DIR / "v95i_d_graph_fingerprints.jsonl"

CACHE_DIR = OUTPUT_DIR / "_graph_cache"
RUN_STATE_JSON = OUTPUT_DIR / "v95i_d_run_state.json"

CLEAN_OUTPUT_DIR = False
RESET_RUN = False
RESUME_GRAPH_BUILD = True

SEED = 42
RNG = np.random.default_rng(SEED)
torch.manual_seed(SEED)

REFERENCE_TRAIN_SAMPLE_N = 1024
FORWARD_SMOKE_N = 4

# Fine-grained caps are aligned with the previous WRSG/HGT scale.
MAX_STMTS = 64
MAX_TOKENS = 128
MAX_VARS = 64
MAX_DIFF_TOKENS = 64
MAX_CONTROLS = 32
MAX_TESTS = 16
MAX_DIFF_TEXT_CHARS = 12000
MAX_EDGE_PER_RELATION = 4096

# Leakage alarms.
EXACT_MATCH_THRESHOLD = 0.999999
CORRELATION_THRESHOLD = 0.98
AUC_THRESHOLD = 0.995
MAX_UNIQUE_FOR_NEARPERFECT = 32
MIN_ROWS_FOR_STATS = 20

SUSPICIOUS_CHANNEL_PREFIXES = (
    "node::runtime_patch",
    "node::step5s_runtime_profile",
    "node::evidence",
    "node::dimension",
    "numeric_features",
)

# Extreme distribution blockers. Moderate differences are warnings only.
MAX_EXTREME_OOD_FLAGS = 0
FEATURE_ABS_MEAN_RATIO_HIGH = 100.0
FEATURE_ABS_MEAN_RATIO_LOW = 0.005
ROW_COUNT_P95_MULTIPLIER = 8.0
MAX_ABS_MULTIPLIER = 50.0
ABSOLUTE_MAX_FEATURE_VALUE = 1000.0

ANCHOR_REGEX = re.compile(
    r"__archiguard_clean_pair_anchor_[0-9a-fA-F]{8,64}"
)
ANCHOR_GENERIC = "__archiguard_clean_pair_anchor__"

FORBIDDEN_FEATURE_IDENTIFIERS = {
    "label",
    "labels",
    "y",
    "correctness",
    "correctness_label",
    "correctness_band",
    "robustness",
    "robustness_label",
    "robustness_band",
    "audit_metadata",
    "failure_type",
    "candidate_role",
    "reference_role",
    "sample_id",
    "reference_sample_id",
    "graph_id",
    "pair_id",
    "pair_source",
    "mutation_type",
    "mutation_policy",
    "policy_name",
    "policy_strength",
    "public_like_pass",
    "public_pass",
    "probe_fail",
    "probe_pass",
    "probe_result",
    "public_result",
    "runtime_evidence_class",
    "evidence_class",
    "evidence_weight",
    "oracle",
    "ground_truth",
    "gt",
}

ALLOWED_MODEL_INPUT_KEYS = {
    "problem_text",
    "candidate_code",
    "reference_code",
    "language",
    "public_tests",
    "time_limit",
    "memory_limit",
}

NODE_DIMS = {
    "spec": 32,
    "candidate_code": 64,
    "reference_code": 64,
    "diff_hunk": 48,
    "semantic_delta": 48,
    "test": 24,
    "evidence": 24,
    "dimension": 16,
    "runtime_patch": 25,
    "fg_candidate_stmt": 48,
    "fg_reference_stmt": 48,
    "fg_candidate_token": 32,
    "fg_reference_token": 32,
    "fg_candidate_var": 24,
    "fg_reference_var": 24,
    "fg_diff_token": 32,
    "fg_control": 24,
    "step5s_runtime_profile": 48,
}

RAW_EDGE_TYPES = [
    "candidate_code|implements|spec",
    "reference_code|reference_for|spec",
    "spec|specifies|candidate_code",
    "spec|specifies_reference|reference_code",
    "candidate_code|contrasts_with|reference_code",
    "reference_code|contrasts_with|candidate_code",
    "candidate_code|has_diff|diff_hunk",
    "reference_code|has_diff|diff_hunk",
    "diff_hunk|induces|semantic_delta",
    "semantic_delta|summarizes|diff_hunk",
    "candidate_code|has_evidence|evidence",
    "reference_code|has_evidence|evidence",
    "diff_hunk|has_evidence|evidence",
    "evidence|evidence_for|dimension",
    "semantic_delta|evidence_for|dimension",
    "dimension|constrains|candidate_code",
    "candidate_code|has_runtime|runtime_patch",
    "runtime_patch|observes|candidate_code",
    "runtime_patch|runs_on|test",
    "test|has_runtime_result|runtime_patch",
    "spec|has_test|test",
    "test|tests_candidate|candidate_code",
    "test|tests_reference|reference_code",
    "candidate_code|tested_by|test",
    "candidate_code|fg_has_stmt|fg_candidate_stmt",
    "reference_code|fg_has_stmt|fg_reference_stmt",
    "fg_candidate_stmt|fg_next_stmt|fg_candidate_stmt",
    "fg_reference_stmt|fg_next_stmt|fg_reference_stmt",
    "fg_candidate_stmt|fg_uses_token|fg_candidate_token",
    "fg_reference_stmt|fg_uses_token|fg_reference_token",
    "fg_candidate_stmt|fg_uses_var|fg_candidate_var",
    "fg_reference_stmt|fg_uses_var|fg_reference_var",
    "fg_candidate_token|fg_matches_diff|fg_diff_token",
    "fg_reference_token|fg_matches_diff|fg_diff_token",
    "fg_diff_token|fg_refines_delta|semantic_delta",
    "candidate_code|fg_has_control|fg_control",
    "reference_code|fg_has_control|fg_control",
    "fg_control|fg_controls_candidate_stmt|fg_candidate_stmt",
    "fg_control|fg_controls_reference_stmt|fg_reference_stmt",
    "runtime_patch|fg_contextualizes_stmt|fg_candidate_stmt",
    "step5s_runtime_profile|profile_self|step5s_runtime_profile",
    "step5s_runtime_profile|profile_to_candidate_code|candidate_code",
    "step5s_runtime_profile|profile_to_reference_code|reference_code",
    "step5s_runtime_profile|profile_to_diff_hunk|diff_hunk",
    "step5s_runtime_profile|profile_to_semantic_delta|semantic_delta",
    "step5s_runtime_profile|profile_to_runtime_patch|runtime_patch",
    "step5s_runtime_profile|profile_to_dimension|dimension",
    "step5s_runtime_profile|profile_to_test|test",
    "step5s_runtime_profile|profile_to_fg_control|fg_control",
    "candidate_code|candidate_code_to_profile|step5s_runtime_profile",
    "reference_code|reference_code_to_profile|step5s_runtime_profile",
    "diff_hunk|diff_hunk_to_profile|step5s_runtime_profile",
    "semantic_delta|semantic_delta_to_profile|step5s_runtime_profile",
    "runtime_patch|runtime_patch_to_profile|step5s_runtime_profile",
    "dimension|dimension_to_profile|step5s_runtime_profile",
    "test|test_to_profile|step5s_runtime_profile",
    "fg_control|fg_control_to_profile|step5s_runtime_profile",
]


# ==================================================================================================
# 1. GENERAL HELPERS
# ==================================================================================================

def hr(title: str) -> None:
    print("=" * 100)
    print(title)
    print("=" * 100)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def atomic_torch_save(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} must be a JSON object")

            rows.append(row)

    return rows


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    to_jsonable(row),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fields = sorted({key for row in rows for key in row})

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: to_jsonable(row.get(key, ""))
                    for key in fields
                }
            )


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(to_jsonable(key)): to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if torch.is_tensor(value):
        return value.detach().cpu().tolist()

    return str(value)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        to_jsonable(obj),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def dynamic_import(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(path))

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        converted = float(value)

        if math.isfinite(converted):
            return converted
    except Exception:
        pass

    return default


def stable_int(text: str) -> int:
    return int.from_bytes(
        hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()[:8],
        byteorder="big",
        signed=False,
    )


def tensor_fingerprint(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(str(tuple(tensor.shape)).encode("utf-8"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parse_edge_type(edge_type: Any) -> Tuple[str, str, str]:
    if isinstance(edge_type, tuple) and len(edge_type) == 3:
        return tuple(str(item) for item in edge_type)

    if isinstance(edge_type, list) and len(edge_type) == 3:
        return tuple(str(item) for item in edge_type)

    if isinstance(edge_type, str):
        parts = edge_type.split("|", 2)

        if len(parts) == 3:
            return tuple(parts)

    raise ValueError(f"Invalid edge type: {edge_type!r}")


def edge_to_string(edge_type: Any) -> str:
    src, relation, dst = parse_edge_type(edge_type)
    return f"{src}|{relation}|{dst}"


def get_prepared_edge_tensor(
    prepared: Dict[str, Any],
    edge_name: str,
) -> torch.Tensor:
    """
    Exact v76 preprocessing stores only non-empty relations.
    A relation missing from prepared["edge_index"] therefore means a valid zero-edge relation,
    not a schema error.
    """
    tensor = prepared.get("edge_index", {}).get(edge_name)

    if tensor is None:
        return torch.empty((2, 0), dtype=torch.long)

    if not torch.is_tensor(tensor):
        raise TypeError(
            f"Prepared edge relation {edge_name!r} is not a tensor: {type(tensor)!r}"
        )

    if tensor.ndim != 2 or tensor.shape[0] != 2:
        raise ValueError(
            f"Prepared edge relation {edge_name!r} has invalid shape {tuple(tensor.shape)}"
        )

    return tensor.detach().cpu().long().contiguous()


def rehydrate_graph_spec(graph_spec_dict: Dict[str, Any]) -> SimpleNamespace:
    node_types = [str(item) for item in graph_spec_dict["node_types"]]
    node_dims = {
        str(key): int(value)
        for key, value in graph_spec_dict["node_dims"].items()
    }
    edge_types = [
        parse_edge_type(item)
        for item in graph_spec_dict["edge_types"]
    ]

    raw_edge_to_name = graph_spec_dict["edge_to_name"]
    edge_to_name = {
        parse_edge_type(key): str(value)
        for key, value in raw_edge_to_name.items()
    }

    return SimpleNamespace(
        node_types=node_types,
        node_dims=node_dims,
        edge_types=edge_types,
        num_edge_types=int(
            graph_spec_dict.get("num_edge_types", len(edge_types))
        ),
        edge_to_name=edge_to_name,
        dropped_suspicious_node_keys=list(
            graph_spec_dict.get("dropped_suspicious_node_keys", [])
        ),
    )


# ==================================================================================================
# 2. CLEAN MODEL-INPUT VALIDATION
# ==================================================================================================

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

        tests.append(
            {
                "input": str(test_input),
                "output": str(expected),
            }
        )

    return tests


def validate_model_input(model_input: Dict[str, Any]) -> Dict[str, Any]:
    keys = set(model_input.keys())
    unknown = sorted(keys - ALLOWED_MODEL_INPUT_KEYS)
    missing = sorted(
        {"candidate_code", "reference_code", "language", "public_tests"} - keys
    )

    forbidden_recursive = sorted(
        recursive_keys(model_input) & FORBIDDEN_FEATURE_IDENTIFIERS
    )

    return {
        "valid": not unknown and not missing and not forbidden_recursive,
        "unknown_keys": unknown,
        "missing_keys": missing,
        "forbidden_recursive_keys": forbidden_recursive,
    }


def recursive_keys(value: Any) -> set[str]:
    result: set[str] = set()

    if isinstance(value, dict):
        for key, item in value.items():
            result.add(str(key))
            result.update(recursive_keys(item))

    elif isinstance(value, list):
        for item in value:
            result.update(recursive_keys(item))

    return result


def canonical_model_input(model_input: Dict[str, Any]) -> Dict[str, Any]:
    validation = validate_model_input(model_input)

    if not validation["valid"]:
        raise RuntimeError(
            "Invalid model_input: "
            + json.dumps(validation, ensure_ascii=False)
        )

    candidate = normalize_anchor(
        normalize_code(model_input.get("candidate_code", ""))
    )
    reference = normalize_anchor(
        normalize_code(model_input.get("reference_code", ""))
    )
    language = normalize_language(
        model_input.get("language", ""),
        candidate,
    )

    return {
        "problem_text": str(model_input.get("problem_text", "") or ""),
        "candidate_code": candidate,
        "reference_code": reference,
        "language": language,
        "public_tests": clean_public_tests(model_input.get("public_tests", [])),
        "time_limit": model_input.get("time_limit"),
        "memory_limit": model_input.get("memory_limit"),
    }


# ==================================================================================================
# 3. LABEL-FREE FEATURE EXTRACTION
# ==================================================================================================

TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|"
    r"\d+(?:\.\d+)?|"
    r"==|!=|<=|>=|\+\+|--|&&|\|\||<<|>>|->|"
    r"[{}()\[\];,.+\-*/%<>=!&|^~?:]"
)

CPP_KEYWORDS = {
    "alignas", "alignof", "and", "asm", "auto", "bitand", "bitor", "bool",
    "break", "case", "catch", "char", "class", "compl", "const", "constexpr",
    "continue", "default", "delete", "do", "double", "else", "enum", "explicit",
    "export", "extern", "false", "float", "for", "friend", "goto", "if",
    "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not",
    "nullptr", "operator", "or", "private", "protected", "public", "register",
    "reinterpret_cast", "return", "short", "signed", "sizeof", "static",
    "static_assert", "static_cast", "struct", "switch", "template", "this",
    "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t",
    "while", "xor", "std", "include",
}

PY_KEYWORDS = {
    "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "False", "finally", "for", "from",
    "global", "if", "import", "in", "is", "lambda", "None", "nonlocal", "not",
    "or", "pass", "raise", "return", "True", "try", "while", "with", "yield",
}


def tokenize_code(code: str) -> List[str]:
    return TOKEN_PATTERN.findall(code)[:MAX_TOKENS]


def extract_statement_lines(code: str) -> List[str]:
    lines = []

    for line in code.splitlines():
        stripped = line.strip()

        if not stripped:
            continue

        if stripped.startswith("#include"):
            lines.append(stripped)
            continue

        if stripped.startswith("//") or stripped.startswith("# "):
            continue

        lines.append(stripped)

    return lines[:MAX_STMTS] or ["<empty_statement>"]


def extract_variables(
    tokens: Sequence[str],
    language: str,
) -> List[str]:
    keywords = PY_KEYWORDS if language == "python" else CPP_KEYWORDS
    seen = set()
    variables = []

    for token in tokens:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
            continue

        if token in keywords:
            continue

        if token == ANCHOR_GENERIC:
            continue

        if token not in seen:
            seen.add(token)
            variables.append(token)

        if len(variables) >= MAX_VARS:
            break

    return variables or ["<no_variable>"]


def extract_controls(
    statements: Sequence[str],
    side: str,
) -> List[Dict[str, Any]]:
    controls = []

    control_pattern = re.compile(
        r"\b(if|elif|else|for|while|switch|case|try|except|catch|return|break|continue)\b"
    )

    for statement_index, statement in enumerate(statements):
        matches = control_pattern.findall(statement)

        for token in matches:
            controls.append(
                {
                    "side": side,
                    "statement_index": statement_index,
                    "text": f"{side}:{token}:{statement}",
                }
            )

            if len(controls) >= MAX_CONTROLS:
                return controls

    if not controls:
        controls.append(
            {
                "side": side,
                "statement_index": 0,
                "text": f"{side}:<no_control>",
            }
        )

    return controls


def diff_artifacts(
    candidate_code: str,
    reference_code: str,
    candidate_tokens: Sequence[str],
    reference_tokens: Sequence[str],
) -> Tuple[str, List[str], str]:
    diff_lines = list(
        difflib.unified_diff(
            reference_code.splitlines(),
            candidate_code.splitlines(),
            fromfile="reference",
            tofile="candidate",
            lineterm="",
            n=3,
        )
    )

    diff_text = "\n".join(diff_lines)[:MAX_DIFF_TEXT_CHARS]

    matcher = difflib.SequenceMatcher(
        a=list(reference_tokens),
        b=list(candidate_tokens),
        autojunk=False,
    )

    changed_tokens: List[str] = []
    delta_descriptions: List[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        reference_slice = list(reference_tokens[i1:i2])
        candidate_slice = list(candidate_tokens[j1:j2])

        delta_descriptions.append(
            f"{tag}:ref={' '.join(reference_slice[:12])}:cand={' '.join(candidate_slice[:12])}"
        )

        for token in reference_slice + candidate_slice:
            if token not in changed_tokens:
                changed_tokens.append(token)

            if len(changed_tokens) >= MAX_DIFF_TOKENS:
                break

        if len(changed_tokens) >= MAX_DIFF_TOKENS:
            break

    if not changed_tokens:
        changed_tokens = ["<no_changed_token>"]

    semantic_delta = "\n".join(delta_descriptions) or "<no_semantic_delta>"
    return diff_text or "<no_diff>", changed_tokens, semantic_delta


def hashed_text_vector(
    text: str,
    dim: int,
    scalar_extras: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """
    Deterministic signed hashing. It consumes only semantic text supplied by model_input.
    Pair-specific anchor hashes are normalized before this function is called.
    """
    vector = np.zeros(dim, dtype=np.float32)
    tokens = TOKEN_PATTERN.findall(text)

    if not tokens:
        tokens = ["<empty>"]

    frequencies = Counter(tokens)

    for token, count in frequencies.items():
        digest = hashlib.sha256(token.encode("utf-8", errors="ignore")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.0 + math.log1p(count)
        vector[index] += sign * weight

        second_index = int.from_bytes(digest[5:9], "big") % dim

        if second_index != index:
            second_sign = 1.0 if (digest[9] & 1) == 0 else -1.0
            vector[second_index] += second_sign * 0.5 * weight

    norm = float(np.linalg.norm(vector))

    if norm > 0:
        vector /= norm

    extras = list(scalar_extras or [])

    for offset, value in enumerate(reversed(extras[: min(dim, 8)]), start=1):
        vector[-offset] = float(np.clip(value, -10.0, 10.0))

    return torch.tensor(vector, dtype=torch.float32)


def stack_vectors(
    texts: Sequence[str],
    dim: int,
    extras: Optional[Sequence[Sequence[float]]] = None,
) -> torch.Tensor:
    rows = []

    for index, text in enumerate(texts):
        row_extras = None

        if extras is not None and index < len(extras):
            row_extras = extras[index]

        rows.append(
            hashed_text_vector(
                text,
                dim,
                row_extras,
            )
        )

    if not rows:
        rows = [torch.zeros(dim, dtype=torch.float32)]

    return torch.stack(rows, dim=0)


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
        braces = code.count("{") - code.count("}")
        parentheses = code.count("(") - code.count(")")
        brackets = code.count("[") - code.count("]")

        if braces != 0 or parentheses != 0 or brackets != 0:
            status["syntax_error"] = 1.0

    return status


def resolve_profile_feature_names(trainer_module: Any) -> List[str]:
    candidates = [
        "STEP5SC_PROFILE_FEATURE_NAMES",
        "PROFILE_FEATURE_NAMES",
        "RUNTIME_PROFILE_FEATURE_NAMES",
    ]

    for attribute in candidates:
        value = getattr(trainer_module, attribute, None)

        if isinstance(value, (list, tuple)) and len(value) == 48:
            return [str(item) for item in value]

    # Fallback names preserve width; unknown dimensions remain zero.
    return [f"profile_dim_{index}" for index in range(48)]


def build_profile_vector(
    profile_feature_names: Sequence[str],
    language: str,
    candidate_code: str,
    reference_code: str,
    tests: Sequence[Dict[str, str]],
    node_counts: Mapping[str, int],
) -> torch.Tensor:
    values = np.zeros(48, dtype=np.float32)
    syntax = syntax_status(candidate_code, language)

    count_aliases = {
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

    semantic_values: Dict[str, float] = {
        # Source identifiers are intentionally zero.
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

        # Runtime is deliberately neutral.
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

    for node_type, feature_name in count_aliases.items():
        semantic_values[feature_name] = math.log1p(node_counts.get(node_type, 0))

    for index, name in enumerate(profile_feature_names):
        if name in semantic_values:
            values[index] = semantic_values[name]
            continue

        low = name.lower()

        # Conservative name heuristics for trainer variants with equivalent naming.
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

    return torch.tensor(values, dtype=torch.float32).view(1, 48)


def static_evidence_text(
    diff_text: str,
    semantic_delta: str,
    tests: Sequence[Dict[str, str]],
) -> str:
    test_shapes = []

    for test in tests:
        input_tokens = len(TOKEN_PATTERN.findall(test["input"]))
        output_tokens = len(TOKEN_PATTERN.findall(test["output"]))
        test_shapes.append(f"in_tokens={input_tokens};out_tokens={output_tokens}")

    return (
        "static code comparison\n"
        + diff_text[:4000]
        + "\nsemantic change summary\n"
        + semantic_delta[:4000]
        + "\npublic test shapes\n"
        + "\n".join(test_shapes)
    )


# ==================================================================================================
# 4. CLEAN GRAPH CONSTRUCTION
# ==================================================================================================

def add_edge(
    edge_index: Dict[str, torch.Tensor],
    edge_type: str,
    source_indices: Sequence[int],
    target_indices: Sequence[int],
) -> None:
    if len(source_indices) != len(target_indices):
        raise ValueError(
            f"Edge length mismatch for {edge_type}: "
            f"{len(source_indices)} vs {len(target_indices)}"
        )

    if not source_indices:
        return

    source_indices = list(source_indices)[:MAX_EDGE_PER_RELATION]
    target_indices = list(target_indices)[:MAX_EDGE_PER_RELATION]

    edge_index[edge_type] = torch.tensor(
        [source_indices, target_indices],
        dtype=torch.long,
    )


def build_graph_from_model_input(
    model_input: Dict[str, Any],
    profile_feature_names: Sequence[str],
) -> Dict[str, Any]:
    """
    The only graph-building entry point.

    It accepts model_input and the fixed v76 profile-name list only.
    It has no target/reporting/source/runtime-outcome argument.
    """
    clean = canonical_model_input(model_input)

    candidate_code = clean["candidate_code"]
    reference_code = clean["reference_code"]
    language = clean["language"]
    tests = clean["public_tests"]

    candidate_statements = extract_statement_lines(candidate_code)
    reference_statements = extract_statement_lines(reference_code)

    candidate_tokens = tokenize_code(candidate_code)
    reference_tokens = tokenize_code(reference_code)

    if not candidate_tokens:
        candidate_tokens = ["<empty_candidate_token>"]

    if not reference_tokens:
        reference_tokens = ["<empty_reference_token>"]

    candidate_variables = extract_variables(candidate_tokens, language)
    reference_variables = extract_variables(reference_tokens, language)

    diff_text, diff_tokens, semantic_delta = diff_artifacts(
        candidate_code,
        reference_code,
        candidate_tokens,
        reference_tokens,
    )

    candidate_controls = extract_controls(candidate_statements, "candidate")
    reference_controls = extract_controls(reference_statements, "reference")
    controls = (candidate_controls + reference_controls)[:MAX_CONTROLS]

    if not controls:
        controls = [
            {
                "side": "candidate",
                "statement_index": 0,
                "text": "candidate:<no_control>",
            }
        ]

    problem_text = clean["problem_text"].strip()

    test_text = "\n".join(
        f"input:\n{test['input']}\nexpected:\n{test['output']}"
        for test in tests
    )

    spec_text = (
        problem_text
        if problem_text
        else "behavioral specification derived from public input-output examples\n" + test_text
    )

    evidence_text = static_evidence_text(
        diff_text,
        semantic_delta,
        tests,
    )

    node_counts = {
        "spec": 1,
        "candidate_code": 1,
        "reference_code": 1,
        "diff_hunk": 1,
        "semantic_delta": 1,
        "test": max(1, len(tests)),
        "evidence": 1,
        "dimension": 2,
        "runtime_patch": 1,
        "fg_candidate_stmt": len(candidate_statements),
        "fg_reference_stmt": len(reference_statements),
        "fg_candidate_token": len(candidate_tokens),
        "fg_reference_token": len(reference_tokens),
        "fg_candidate_var": len(candidate_variables),
        "fg_reference_var": len(reference_variables),
        "fg_diff_token": len(diff_tokens),
        "fg_control": len(controls),
        "step5s_runtime_profile": 1,
    }

    node_features: Dict[str, torch.Tensor] = {
        "spec": stack_vectors([spec_text], NODE_DIMS["spec"]),
        "candidate_code": stack_vectors(
            [candidate_code],
            NODE_DIMS["candidate_code"],
            [[
                math.log1p(len(candidate_code)),
                math.log1p(len(candidate_code.splitlines())),
                math.log1p(len(candidate_tokens)),
            ]],
        ),
        "reference_code": stack_vectors(
            [reference_code],
            NODE_DIMS["reference_code"],
            [[
                math.log1p(len(reference_code)),
                math.log1p(len(reference_code.splitlines())),
                math.log1p(len(reference_tokens)),
            ]],
        ),
        "diff_hunk": stack_vectors(
            [diff_text],
            NODE_DIMS["diff_hunk"],
            [[
                math.log1p(len(diff_text)),
                math.log1p(len(diff_tokens)),
            ]],
        ),
        "semantic_delta": stack_vectors(
            [semantic_delta],
            NODE_DIMS["semantic_delta"],
            [[math.log1p(len(diff_tokens))]],
        ),
        "test": stack_vectors(
            [
                f"{test['input']}\n=>\n{test['output']}"
                for test in tests
            ]
            or ["<no_public_test>"],
            NODE_DIMS["test"],
        ),
        "evidence": stack_vectors(
            [evidence_text],
            NODE_DIMS["evidence"],
        ),
        "dimension": stack_vectors(
            [
                "semantic validity",
                "input behavior consistency",
            ],
            NODE_DIMS["dimension"],
        ),

        # Runtime evidence is intentionally neutral.
        "runtime_patch": torch.zeros(
            (1, NODE_DIMS["runtime_patch"]),
            dtype=torch.float32,
        ),

        "fg_candidate_stmt": stack_vectors(
            candidate_statements,
            NODE_DIMS["fg_candidate_stmt"],
        ),
        "fg_reference_stmt": stack_vectors(
            reference_statements,
            NODE_DIMS["fg_reference_stmt"],
        ),
        "fg_candidate_token": stack_vectors(
            candidate_tokens,
            NODE_DIMS["fg_candidate_token"],
        ),
        "fg_reference_token": stack_vectors(
            reference_tokens,
            NODE_DIMS["fg_reference_token"],
        ),
        "fg_candidate_var": stack_vectors(
            candidate_variables,
            NODE_DIMS["fg_candidate_var"],
        ),
        "fg_reference_var": stack_vectors(
            reference_variables,
            NODE_DIMS["fg_reference_var"],
        ),
        "fg_diff_token": stack_vectors(
            diff_tokens,
            NODE_DIMS["fg_diff_token"],
        ),
        "fg_control": stack_vectors(
            [control["text"] for control in controls],
            NODE_DIMS["fg_control"],
        ),
    }

    node_features["step5s_runtime_profile"] = build_profile_vector(
        profile_feature_names,
        language,
        candidate_code,
        reference_code,
        tests,
        node_counts,
    )

    edge_index: Dict[str, torch.Tensor] = {}

    # Core WRSG relations.
    add_edge(edge_index, "candidate_code|implements|spec", [0], [0])
    add_edge(edge_index, "reference_code|reference_for|spec", [0], [0])
    add_edge(edge_index, "spec|specifies|candidate_code", [0], [0])
    add_edge(edge_index, "spec|specifies_reference|reference_code", [0], [0])
    add_edge(edge_index, "candidate_code|contrasts_with|reference_code", [0], [0])
    add_edge(edge_index, "reference_code|contrasts_with|candidate_code", [0], [0])
    add_edge(edge_index, "candidate_code|has_diff|diff_hunk", [0], [0])
    add_edge(edge_index, "reference_code|has_diff|diff_hunk", [0], [0])
    add_edge(edge_index, "diff_hunk|induces|semantic_delta", [0], [0])
    add_edge(edge_index, "semantic_delta|summarizes|diff_hunk", [0], [0])
    add_edge(edge_index, "candidate_code|has_evidence|evidence", [0], [0])
    add_edge(edge_index, "reference_code|has_evidence|evidence", [0], [0])
    add_edge(edge_index, "diff_hunk|has_evidence|evidence", [0], [0])
    add_edge(edge_index, "evidence|evidence_for|dimension", [0, 0], [0, 1])
    add_edge(edge_index, "semantic_delta|evidence_for|dimension", [0, 0], [0, 1])
    add_edge(edge_index, "dimension|constrains|candidate_code", [0, 1], [0, 0])

    # Neutral runtime topology. Values remain zero/no-patch.
    add_edge(edge_index, "candidate_code|has_runtime|runtime_patch", [0], [0])
    add_edge(edge_index, "runtime_patch|observes|candidate_code", [0], [0])

    test_n = int(node_features["test"].shape[0])
    test_indices = list(range(test_n))

    add_edge(
        edge_index,
        "runtime_patch|runs_on|test",
        [0] * test_n,
        test_indices,
    )
    add_edge(
        edge_index,
        "test|has_runtime_result|runtime_patch",
        test_indices,
        [0] * test_n,
    )
    add_edge(edge_index, "spec|has_test|test", [0] * test_n, test_indices)
    add_edge(
        edge_index,
        "test|tests_candidate|candidate_code",
        test_indices,
        [0] * test_n,
    )
    add_edge(
        edge_index,
        "test|tests_reference|reference_code",
        test_indices,
        [0] * test_n,
    )
    add_edge(
        edge_index,
        "candidate_code|tested_by|test",
        [0] * test_n,
        test_indices,
    )

    # Statement topology.
    candidate_stmt_n = len(candidate_statements)
    reference_stmt_n = len(reference_statements)

    add_edge(
        edge_index,
        "candidate_code|fg_has_stmt|fg_candidate_stmt",
        [0] * candidate_stmt_n,
        list(range(candidate_stmt_n)),
    )
    add_edge(
        edge_index,
        "reference_code|fg_has_stmt|fg_reference_stmt",
        [0] * reference_stmt_n,
        list(range(reference_stmt_n)),
    )

    if candidate_stmt_n > 1:
        add_edge(
            edge_index,
            "fg_candidate_stmt|fg_next_stmt|fg_candidate_stmt",
            list(range(candidate_stmt_n - 1)),
            list(range(1, candidate_stmt_n)),
        )

    if reference_stmt_n > 1:
        add_edge(
            edge_index,
            "fg_reference_stmt|fg_next_stmt|fg_reference_stmt",
            list(range(reference_stmt_n - 1)),
            list(range(1, reference_stmt_n)),
        )

    # Statement-token and statement-variable links.
    candidate_token_lookup: Dict[str, List[int]] = defaultdict(list)
    reference_token_lookup: Dict[str, List[int]] = defaultdict(list)

    for index, token in enumerate(candidate_tokens):
        candidate_token_lookup[token].append(index)

    for index, token in enumerate(reference_tokens):
        reference_token_lookup[token].append(index)

    candidate_var_lookup = {
        variable: index
        for index, variable in enumerate(candidate_variables)
    }
    reference_var_lookup = {
        variable: index
        for index, variable in enumerate(reference_variables)
    }

    candidate_stmt_sources: List[int] = []
    candidate_stmt_token_targets: List[int] = []
    candidate_stmt_var_sources: List[int] = []
    candidate_stmt_var_targets: List[int] = []

    for statement_index, statement in enumerate(candidate_statements):
        statement_tokens = TOKEN_PATTERN.findall(statement)
        used_token_indices = set()
        used_var_indices = set()

        for token in statement_tokens:
            for token_index in candidate_token_lookup.get(token, [])[:2]:
                used_token_indices.add(token_index)

            if token in candidate_var_lookup:
                used_var_indices.add(candidate_var_lookup[token])

        for token_index in sorted(used_token_indices):
            candidate_stmt_sources.append(statement_index)
            candidate_stmt_token_targets.append(token_index)

        for variable_index in sorted(used_var_indices):
            candidate_stmt_var_sources.append(statement_index)
            candidate_stmt_var_targets.append(variable_index)

    reference_stmt_sources: List[int] = []
    reference_stmt_token_targets: List[int] = []
    reference_stmt_var_sources: List[int] = []
    reference_stmt_var_targets: List[int] = []

    for statement_index, statement in enumerate(reference_statements):
        statement_tokens = TOKEN_PATTERN.findall(statement)
        used_token_indices = set()
        used_var_indices = set()

        for token in statement_tokens:
            for token_index in reference_token_lookup.get(token, [])[:2]:
                used_token_indices.add(token_index)

            if token in reference_var_lookup:
                used_var_indices.add(reference_var_lookup[token])

        for token_index in sorted(used_token_indices):
            reference_stmt_sources.append(statement_index)
            reference_stmt_token_targets.append(token_index)

        for variable_index in sorted(used_var_indices):
            reference_stmt_var_sources.append(statement_index)
            reference_stmt_var_targets.append(variable_index)

    add_edge(
        edge_index,
        "fg_candidate_stmt|fg_uses_token|fg_candidate_token",
        candidate_stmt_sources,
        candidate_stmt_token_targets,
    )
    add_edge(
        edge_index,
        "fg_reference_stmt|fg_uses_token|fg_reference_token",
        reference_stmt_sources,
        reference_stmt_token_targets,
    )
    add_edge(
        edge_index,
        "fg_candidate_stmt|fg_uses_var|fg_candidate_var",
        candidate_stmt_var_sources,
        candidate_stmt_var_targets,
    )
    add_edge(
        edge_index,
        "fg_reference_stmt|fg_uses_var|fg_reference_var",
        reference_stmt_var_sources,
        reference_stmt_var_targets,
    )

    # Changed-token alignment.
    diff_lookup = {
        token: index
        for index, token in enumerate(diff_tokens)
    }

    candidate_diff_sources = []
    candidate_diff_targets = []
    reference_diff_sources = []
    reference_diff_targets = []

    for index, token in enumerate(candidate_tokens):
        if token in diff_lookup:
            candidate_diff_sources.append(index)
            candidate_diff_targets.append(diff_lookup[token])

    for index, token in enumerate(reference_tokens):
        if token in diff_lookup:
            reference_diff_sources.append(index)
            reference_diff_targets.append(diff_lookup[token])

    add_edge(
        edge_index,
        "fg_candidate_token|fg_matches_diff|fg_diff_token",
        candidate_diff_sources,
        candidate_diff_targets,
    )
    add_edge(
        edge_index,
        "fg_reference_token|fg_matches_diff|fg_diff_token",
        reference_diff_sources,
        reference_diff_targets,
    )
    add_edge(
        edge_index,
        "fg_diff_token|fg_refines_delta|semantic_delta",
        list(range(len(diff_tokens))),
        [0] * len(diff_tokens),
    )

    # Shared control nodes retain side information in their text only.
    candidate_control_indices = []
    reference_control_indices = []
    candidate_control_stmt_targets = []
    reference_control_stmt_targets = []

    for control_index, control in enumerate(controls):
        statement_index = int(control["statement_index"])

        if control["side"] == "candidate":
            candidate_control_indices.append(control_index)
            candidate_control_stmt_targets.append(
                min(statement_index, candidate_stmt_n - 1)
            )
        else:
            reference_control_indices.append(control_index)
            reference_control_stmt_targets.append(
                min(statement_index, reference_stmt_n - 1)
            )

    add_edge(
        edge_index,
        "candidate_code|fg_has_control|fg_control",
        [0] * len(candidate_control_indices),
        candidate_control_indices,
    )
    add_edge(
        edge_index,
        "reference_code|fg_has_control|fg_control",
        [0] * len(reference_control_indices),
        reference_control_indices,
    )
    add_edge(
        edge_index,
        "fg_control|fg_controls_candidate_stmt|fg_candidate_stmt",
        candidate_control_indices,
        candidate_control_stmt_targets,
    )
    add_edge(
        edge_index,
        "fg_control|fg_controls_reference_stmt|fg_reference_stmt",
        reference_control_indices,
        reference_control_stmt_targets,
    )
    add_edge(
        edge_index,
        "runtime_patch|fg_contextualizes_stmt|fg_candidate_stmt",
        [0] * candidate_stmt_n,
        list(range(candidate_stmt_n)),
    )

    # Runtime-profile connectivity.
    add_edge(
        edge_index,
        "step5s_runtime_profile|profile_self|step5s_runtime_profile",
        [0],
        [0],
    )

    singleton_profile_targets = [
        ("candidate_code", "profile_to_candidate_code"),
        ("reference_code", "profile_to_reference_code"),
        ("diff_hunk", "profile_to_diff_hunk"),
        ("semantic_delta", "profile_to_semantic_delta"),
        ("runtime_patch", "profile_to_runtime_patch"),
    ]

    for target_type, relation in singleton_profile_targets:
        add_edge(
            edge_index,
            f"step5s_runtime_profile|{relation}|{target_type}",
            [0],
            [0],
        )

    add_edge(
        edge_index,
        "step5s_runtime_profile|profile_to_dimension|dimension",
        [0, 0],
        [0, 1],
    )
    add_edge(
        edge_index,
        "step5s_runtime_profile|profile_to_test|test",
        [0] * test_n,
        test_indices,
    )
    add_edge(
        edge_index,
        "step5s_runtime_profile|profile_to_fg_control|fg_control",
        [0] * len(controls),
        list(range(len(controls))),
    )

    add_edge(
        edge_index,
        "candidate_code|candidate_code_to_profile|step5s_runtime_profile",
        [0],
        [0],
    )
    add_edge(
        edge_index,
        "reference_code|reference_code_to_profile|step5s_runtime_profile",
        [0],
        [0],
    )
    add_edge(
        edge_index,
        "diff_hunk|diff_hunk_to_profile|step5s_runtime_profile",
        [0],
        [0],
    )
    add_edge(
        edge_index,
        "semantic_delta|semantic_delta_to_profile|step5s_runtime_profile",
        [0],
        [0],
    )
    add_edge(
        edge_index,
        "runtime_patch|runtime_patch_to_profile|step5s_runtime_profile",
        [0],
        [0],
    )
    add_edge(
        edge_index,
        "dimension|dimension_to_profile|step5s_runtime_profile",
        [0, 1],
        [0, 0],
    )
    add_edge(
        edge_index,
        "test|test_to_profile|step5s_runtime_profile",
        test_indices,
        [0] * test_n,
    )
    add_edge(
        edge_index,
        "fg_control|fg_control_to_profile|step5s_runtime_profile",
        list(range(len(controls))),
        [0] * len(controls),
    )

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "metadata": {
            # Only semantic size fields are emitted by the feature builder.
            # Runtime compatibility metadata is attached later as a constant, audited no-patch
            # contract, after all graph tensors have already been constructed.
            "language": language,

            # Exact v76 compatibility:
            # safe_graph_numeric_features() reads these two legacy metadata channels directly.
            # In the certified v76 train distribution both channels are identically zero.
            # True code lengths are already represented, label-free, in step5s_runtime_profile
            # as candidate_code_chars_log/reference_code_chars_log.
            "candidate_code_chars": 0.0,
            "reference_code_chars": 0.0,

            "num_tests": len(tests),
            "num_test_nodes": test_n,
            "builder_version": "v95i_d_clean_label_free_builder_v4",
            "anchor_normalized": True,
        },
    }


# ==================================================================================================
# 5. TARGET / AUDIT ATTACHMENT AFTER CONSTRUCTION
# ==================================================================================================

def attach_targets_after_graph_build(
    graph: Dict[str, Any],
    audit_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    result = copy.deepcopy(graph)

    correctness = int(audit_metadata["correctness_label"])
    robustness = 2 if correctness == 2 else 1

    correctness_band = "high" if correctness == 2 else "low"
    robustness_band = "mid_high" if robustness == 2 else "low_mid"

    result["labels"] = {
        "correctness": correctness,
        "correctness_label": correctness,
        "correctness_band": correctness_band,
        "label": correctness,
        "robustness": robustness,
        "robustness_label": robustness,
        "robustness_band": robustness_band,
    }

    result.update(
        {
            "correctness": correctness,
            "correctness_label": correctness,
            "correctness_band": correctness_band,
            "label": correctness,
            "robustness": robustness,
            "robustness_label": robustness,
            "robustness_band": robustness_band,
        }
    )

    metadata = result.setdefault("metadata", {})

    # Constant compatibility metadata for the exact v76 preprocessor.
    # These fields are not derived from labels, roles, execution outcomes, or audit metadata.
    metadata.update(
        {
            "step5d_runtime_patch": {
                "present": 0,
                "evidence_class": "no_patch",
                "evidence_weight": 0.0,
                "probe_signal": "no_patch",
                "no_label_patch": True,
                "source": "v95i_clean_neutral_runtime",
                "version": 1.0,
            },
            "runtime_patch_present": False,
            "runtime_evidence_class": "no_patch",
        }
    )

    metadata.update(
        {
            "dataset": "code_contests",
            "candidate_dataset": "code_contests",
            "split": "train",
            "train_only": True,
            "pair_id": str(audit_metadata.get("pair_id", "")),
            "problem_id": str(audit_metadata.get("problem_key", "")),
            "problem_key": str(audit_metadata.get("problem_key", "")),
            "sample_id": str(audit_metadata.get("source_sample_id", "")),
            "candidate_role": str(audit_metadata.get("candidate_role", "")),
            "failure_type": str(audit_metadata.get("failure_type", "")),
            "mutation_type": str(audit_metadata.get("mutation_type", "")),
            "policy_name": str(audit_metadata.get("policy_name", "")),
            "pair_tier": str(audit_metadata.get("pair_tier", "")),
            "member": str(audit_metadata.get("member", "")),
            "correctness_band": correctness_band,
            "robustness_band": robustness_band,
            "v95h4_row_index": int(audit_metadata["row_index"]),
            "generated_by": "v95i_clean_label_free_graph_builder",
            "v95i_builder_uses_model_input_only": True,
            "public_probe_outcomes_used_as_features": False,
            "runtime_outcomes_used_as_features": False,
        }
    )

    return result


# ==================================================================================================
# 6. BUILDER SOURCE AUDIT
# ==================================================================================================

FEATURE_PATH_FUNCTIONS = [
    canonical_model_input,
    normalize_anchor,
    tokenize_code,
    extract_statement_lines,
    extract_variables,
    extract_controls,
    diff_artifacts,
    hashed_text_vector,
    stack_vectors,
    syntax_status,
    build_profile_vector,
    static_evidence_text,
    add_edge,
    build_graph_from_model_input,
]


def function_ast_forbidden_hits(function: Any) -> Dict[str, Any]:
    source = inspect.getsource(function)
    tree = ast.parse(source)

    identifier_hits = set()
    string_key_hits = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name = node.id.lower()

            if name in FORBIDDEN_FEATURE_IDENTIFIERS:
                identifier_hits.add(name)

        elif isinstance(node, ast.arg):
            name = node.arg.lower()

            if name in FORBIDDEN_FEATURE_IDENTIFIERS:
                identifier_hits.add(name)

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip().lower()

            if value in FORBIDDEN_FEATURE_IDENTIFIERS:
                string_key_hits.add(value)

    return {
        "function": function.__name__,
        "signature": str(inspect.signature(function)),
        "identifier_hits": sorted(identifier_hits),
        "string_key_hits": sorted(string_key_hits),
        "clean": not identifier_hits and not string_key_hits,
        "source_sha256": sha256_text(source),
    }


def builder_source_audit() -> Dict[str, Any]:
    reports = [
        function_ast_forbidden_hits(function)
        for function in FEATURE_PATH_FUNCTIONS
    ]

    entry_signature = str(inspect.signature(build_graph_from_model_input))

    return {
        "entry_function": "build_graph_from_model_input",
        "entry_signature": entry_signature,
        "entry_accepts_audit_metadata": "audit" in entry_signature.lower(),
        "entry_accepts_label": "label" in entry_signature.lower(),
        "function_reports": reports,
        "forbidden_hit_n": sum(
            len(report["identifier_hits"]) + len(report["string_key_hits"])
            for report in reports
        ),
        "clean": all(report["clean"] for report in reports),
    }


# ==================================================================================================
# 7. EXACT V76 PREPROCESSING / MODEL
# ==================================================================================================

def exact_prepare_graph(
    trainer_module: Any,
    graph: Dict[str, Any],
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Dict[str, Any]:
    node_features = trainer_module.extract_node_features(
        graph,
        graph_spec,
        runtime_mode,
        profile_mode,
    )
    edge_index = trainer_module.extract_edge_index(
        graph,
        graph_spec,
        profile_mode,
    )
    numeric_features = trainer_module.safe_graph_numeric_features(
        graph,
        runtime_mode,
    )

    return {
        "node_features": {
            str(node_type): tensor.detach().cpu().float().contiguous()
            for node_type, tensor in node_features.items()
        },
        "edge_index": {
            edge_to_string(edge_type): tensor.detach().cpu().long().contiguous()
            for edge_type, tensor in edge_index.items()
        },
        "numeric_features": numeric_features.detach().cpu().float().view(-1).contiguous(),
    }


def prepare_graph_for_v76_model(
    trainer_module: Any,
    graph: Dict[str, Any],
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Dict[str, Any]:
    """
    Native input contract expected by v76 HGTClassifier.forward():
      - node_features: Dict[str, Tensor]
      - edge_index: Dict[Tuple[str, str, str], Tensor]
      - numeric_features: Tensor[7]

    Do not stringify edge keys here. HGTLayer.forward() unpacks each key as
    (src_type, relation, dst_type).
    """
    node_features_raw = trainer_module.extract_node_features(
        graph,
        graph_spec,
        runtime_mode,
        profile_mode,
    )
    edge_index_raw = trainer_module.extract_edge_index(
        graph,
        graph_spec,
        profile_mode,
    )
    numeric_features_raw = trainer_module.safe_graph_numeric_features(
        graph,
        runtime_mode,
    )

    node_features = {
        str(node_type): tensor.detach().cpu().float().contiguous()
        for node_type, tensor in node_features_raw.items()
    }

    edge_index: Dict[Tuple[str, str, str], torch.Tensor] = {}

    for edge_type, tensor in edge_index_raw.items():
        parsed = parse_edge_type(edge_type)
        edge_index[parsed] = tensor.detach().cpu().long().contiguous()

    numeric_features = (
        numeric_features_raw.detach().cpu().float().view(-1).contiguous()
    )

    if numeric_features.numel() != 7:
        raise RuntimeError(
            f"Native v76 numeric feature width must be 7, got "
            f"{numeric_features.numel()}"
        )

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "numeric_features": numeric_features,
    }


def exact_input_fingerprint(prepared: Dict[str, Any]) -> str:
    digest = hashlib.sha256()

    for node_type in sorted(prepared["node_features"]):
        digest.update(node_type.encode("utf-8"))
        digest.update(
            tensor_fingerprint(prepared["node_features"][node_type]).encode("utf-8")
        )

    for edge_type in sorted(prepared["edge_index"]):
        digest.update(edge_type.encode("utf-8"))
        digest.update(
            tensor_fingerprint(
                get_prepared_edge_tensor(prepared, edge_type)
            ).encode("utf-8")
        )

    digest.update(
        tensor_fingerprint(prepared["numeric_features"]).encode("utf-8")
    )
    return digest.hexdigest()


def raw_tensor_fingerprint(graph: Dict[str, Any]) -> str:
    digest = hashlib.sha256()

    for node_type in sorted(graph["node_features"]):
        digest.update(node_type.encode("utf-8"))
        digest.update(
            tensor_fingerprint(graph["node_features"][node_type]).encode("utf-8")
        )

    for edge_type in sorted(graph["edge_index"]):
        digest.update(edge_type.encode("utf-8"))
        digest.update(
            tensor_fingerprint(graph["edge_index"][edge_type]).encode("utf-8")
        )

    return digest.hexdigest()


def strict_restore_v76(
    trainer_module: Any,
    checkpoint: Dict[str, Any],
    graph_spec: SimpleNamespace,
) -> Any:
    if hasattr(trainer_module, "HIDDEN_DIM"):
        trainer_module.HIDDEN_DIM = int(checkpoint["hidden_dim"])

    if hasattr(trainer_module, "HGT_LAYERS"):
        trainer_module.HGT_LAYERS = int(checkpoint["hgt_layers"])

    if hasattr(trainer_module, "DEVICE"):
        trainer_module.DEVICE = torch.device("cpu")

    model = trainer_module.HGTClassifier(graph_spec)
    model_state = checkpoint["model_state"]
    current_state = model.state_dict()

    missing = sorted(set(current_state) - set(model_state))
    unexpected = sorted(set(model_state) - set(current_state))
    shape_mismatches = []

    for key in sorted(set(current_state) & set(model_state)):
        if tuple(current_state[key].shape) != tuple(model_state[key].shape):
            shape_mismatches.append(key)

    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Strict v76 restore failed: "
            + json.dumps(
                {
                    "missing": missing[:20],
                    "unexpected": unexpected[:20],
                    "shape_mismatches": shape_mismatches[:20],
                },
                ensure_ascii=False,
            )
        )

    model.load_state_dict(model_state, strict=True)
    model.to(torch.device("cpu"))
    model.eval()
    return model


# ==================================================================================================
# 8. ANCHOR / PAIR SYMMETRY
# ==================================================================================================

def anchor_audit_rows(
    model_rows: Sequence[Dict[str, Any]],
    audit_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    rows = []
    pair_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for model_row, audit_row in zip(model_rows, audit_rows):
        model_input = model_row["model_input"]
        candidate_raw = normalize_code(model_input["candidate_code"])
        reference_raw = normalize_code(model_input["reference_code"])
        candidate_normalized = normalize_anchor(candidate_raw)
        reference_normalized = normalize_anchor(reference_raw)

        raw_matches = ANCHOR_REGEX.findall(candidate_raw)
        reference_raw_matches = ANCHOR_REGEX.findall(reference_raw)

        row = {
            "row_index": int(model_row["row_index"]),
            "pair_id": str(audit_row.get("pair_id", "")),
            "member": str(audit_row.get("member", "")),
            "raw_candidate_anchor_n": len(raw_matches),
            "raw_reference_anchor_n": len(reference_raw_matches),
            "normalized_candidate_generic_anchor_n": candidate_normalized.count(
                ANCHOR_GENERIC
            ),
            "normalized_reference_generic_anchor_n": reference_normalized.count(
                ANCHOR_GENERIC
            ),
            "pair_specific_anchor_survives_normalization": bool(
                ANCHOR_REGEX.search(candidate_normalized)
            ),
        }

        rows.append(row)
        pair_groups[row["pair_id"]].append(row)

    row_failures = [
        row
        for row in rows
        if row["raw_candidate_anchor_n"] != 1
        or row["raw_reference_anchor_n"] != 0
        or row["normalized_candidate_generic_anchor_n"] != 1
        or row["normalized_reference_generic_anchor_n"] != 0
        or row["pair_specific_anchor_survives_normalization"]
    ]

    pair_failures = []

    for pair_id, pair_rows in pair_groups.items():
        members = {row["member"] for row in pair_rows}

        if len(pair_rows) != 2 or members != {"positive", "negative"}:
            pair_failures.append(
                {
                    "pair_id": pair_id,
                    "reason": "invalid_pair_members",
                    "members": sorted(members),
                    "rows_n": len(pair_rows),
                }
            )
            continue

        counts = {
            row["member"]: row["normalized_candidate_generic_anchor_n"]
            for row in pair_rows
        }

        if counts["positive"] != counts["negative"]:
            pair_failures.append(
                {
                    "pair_id": pair_id,
                    "reason": "anchor_count_imbalance",
                    "counts": counts,
                }
            )

    return {
        "rows_n": len(rows),
        "pairs_n": len(pair_groups),
        "row_failure_n": len(row_failures),
        "pair_failure_n": len(pair_failures),
        "row_failures": row_failures[:100],
        "pair_failures": pair_failures[:100],
        "passed": not row_failures and not pair_failures,
    }


def compare_pair_fixed_channels(
    graphs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for graph in graphs:
        metadata = graph["metadata"]
        groups[str(metadata.get("pair_id", ""))].append(graph)

    fixed_node_types = {
        "spec",
        "reference_code",
        "test",
        "dimension",
        "runtime_patch",
    }

    failures = []

    for pair_id, pair_graphs in groups.items():
        if len(pair_graphs) != 2:
            failures.append(
                {
                    "pair_id": pair_id,
                    "reason": "pair_graph_count_not_two",
                    "graphs_n": len(pair_graphs),
                }
            )
            continue

        by_member = {
            graph["metadata"].get("member"): graph
            for graph in pair_graphs
        }

        if set(by_member) != {"positive", "negative"}:
            failures.append(
                {
                    "pair_id": pair_id,
                    "reason": "missing_positive_or_negative",
                    "members": sorted(str(key) for key in by_member),
                }
            )
            continue

        positive = by_member["positive"]
        negative = by_member["negative"]

        for node_type in sorted(fixed_node_types):
            if not torch.equal(
                positive["node_features"][node_type],
                negative["node_features"][node_type],
            ):
                failures.append(
                    {
                        "pair_id": pair_id,
                        "reason": "fixed_node_channel_differs",
                        "node_type": node_type,
                    }
                )

        positive_runtime = positive["metadata"]["step5d_runtime_patch"]
        negative_runtime = negative["metadata"]["step5d_runtime_patch"]

        if positive_runtime != negative_runtime:
            failures.append(
                {
                    "pair_id": pair_id,
                    "reason": "neutral_runtime_metadata_differs",
                }
            )

    return {
        "pairs_checked": len(groups),
        "failure_n": len(failures),
        "failures": failures[:100],
        "passed": bool(groups) and not failures,
    }


# ==================================================================================================
# 9. COUNTERFACTUAL INVARIANCE
# ==================================================================================================

def mutate_targets_and_reporting(graph: Dict[str, Any]) -> Dict[str, Any]:
    mutated = copy.deepcopy(graph)

    current = int(mutated.get("correctness", 0))
    changed = 2 if current == 0 else 0
    changed_robustness = 2 if changed == 2 else 1

    mutated["correctness"] = changed
    mutated["correctness_label"] = changed
    mutated["correctness_band"] = "changed_band"
    mutated["label"] = changed
    mutated["robustness"] = changed_robustness
    mutated["robustness_label"] = changed_robustness
    mutated["robustness_band"] = "changed_robustness_band"

    if isinstance(mutated.get("labels"), dict):
        mutated["labels"].update(
            {
                "correctness": changed,
                "correctness_label": changed,
                "correctness_band": "changed_band",
                "label": changed,
                "robustness": changed_robustness,
                "robustness_label": changed_robustness,
                "robustness_band": "changed_robustness_band",
            }
        )

    metadata = mutated.setdefault("metadata", {})
    metadata.update(
        {
            "candidate_role": "changed_role",
            "reference_role": "changed_reference_role",
            "failure_type": "changed_failure",
            "mutation_type": "changed_mutation",
            "policy_name": "changed_policy",
            "pair_id": "changed_pair",
            "problem_id": "changed_problem",
            "problem_key": "changed_problem",
            "sample_id": "changed_sample",
            "reference_sample_id": "changed_reference",
            "graph_id": "changed_graph",
            "pair_source": "changed_pair_source",
            "dataset": "changed_dataset",
            "candidate_dataset": "changed_candidate_dataset",
            "source": "changed_source",
            "subset": "changed_subset",
            "manifest_version": "changed_manifest",
            "correctness_band": "changed_band",
            "robustness_band": "changed_robustness_band",
        }
    )

    return mutated


def counterfactual_invariance_audit(
    graphs: Sequence[Dict[str, Any]],
    trainer_module: Any,
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Dict[str, Any]:
    failures = []

    for index, graph in enumerate(graphs):
        mutated = mutate_targets_and_reporting(graph)

        raw_before = raw_tensor_fingerprint(graph)
        raw_after = raw_tensor_fingerprint(mutated)

        prepared_before = exact_prepare_graph(
            trainer_module,
            graph,
            graph_spec,
            runtime_mode,
            profile_mode,
        )
        prepared_after = exact_prepare_graph(
            trainer_module,
            mutated,
            graph_spec,
            runtime_mode,
            profile_mode,
        )

        effective_before = exact_input_fingerprint(prepared_before)
        effective_after = exact_input_fingerprint(prepared_after)

        if raw_before != raw_after or effective_before != effective_after:
            failures.append(
                {
                    "row_index": index,
                    "pair_id": graph["metadata"].get("pair_id"),
                    "member": graph["metadata"].get("member"),
                    "raw_tensor_equal": raw_before == raw_after,
                    "exact_v76_input_equal": effective_before == effective_after,
                }
            )

    return {
        "graphs_checked": len(graphs),
        "failure_n": len(failures),
        "failures": failures[:100],
        "raw_tensor_invariant": len(failures) == 0,
        "exact_v76_preprocessing_invariant": len(failures) == 0,
        "non_vacuous": len(graphs) > 0,
        "passed": len(graphs) > 0 and not failures,
    }


# ==================================================================================================
# 10. SCHEMA / PREPROCESSING COMPATIBILITY
# ==================================================================================================

def schema_and_preprocessing_audit(
    graphs: Sequence[Dict[str, Any]],
    trainer_module: Any,
    graph_spec: SimpleNamespace,
    runtime_mode: str,
    profile_mode: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    invalid = []
    prepared_graphs = []

    expected_node_types = set(graph_spec.node_types)
    expected_edge_types = {
        edge_to_string(edge_type)
        for edge_type in graph_spec.edge_types
    }

    raw_edge_not_in_spec = sorted(
        set(RAW_EDGE_TYPES) - expected_edge_types
    )

    for index, graph in enumerate(graphs):
        try:
            raw_nodes = graph.get("node_features", {})
            raw_edges = graph.get("edge_index", {})

            missing_nodes = sorted(expected_node_types - set(raw_nodes))
            extra_nodes = sorted(set(raw_nodes) - expected_node_types)
            dim_mismatches = []
            nonfinite_n = 0
            edge_shape_mismatches = []

            for node_type in expected_node_types:
                tensor = raw_nodes.get(node_type)

                if not torch.is_tensor(tensor):
                    continue

                if tensor.ndim != 2 or tensor.shape[1] != graph_spec.node_dims[node_type]:
                    dim_mismatches.append(
                        {
                            "node_type": node_type,
                            "shape": list(tensor.shape),
                            "expected_dim": graph_spec.node_dims[node_type],
                        }
                    )

                nonfinite_n += int((~torch.isfinite(tensor)).sum().item())

            for edge_type, tensor in raw_edges.items():
                if (
                    not torch.is_tensor(tensor)
                    or tensor.ndim != 2
                    or tensor.shape[0] != 2
                ):
                    edge_shape_mismatches.append(
                        {
                            "edge_type": edge_type,
                            "shape": list(tensor.shape)
                            if torch.is_tensor(tensor)
                            else None,
                        }
                    )

            prepared = exact_prepare_graph(
                trainer_module,
                graph,
                graph_spec,
                runtime_mode,
                profile_mode,
            )

            numeric_width = int(prepared["numeric_features"].numel())
            prepared_nonfinite_n = int(
                sum(
                    (~torch.isfinite(tensor)).sum().item()
                    for tensor in prepared["node_features"].values()
                )
                + sum(
                    (~torch.isfinite(tensor.float())).sum().item()
                    for tensor in prepared["edge_index"].values()
                )
                + (~torch.isfinite(prepared["numeric_features"])).sum().item()
            )

            problems = []

            if missing_nodes:
                problems.append("missing_node_types")

            if extra_nodes:
                problems.append("extra_node_types")

            if dim_mismatches:
                problems.append("node_dim_mismatch")

            if nonfinite_n or prepared_nonfinite_n:
                problems.append("nonfinite_values")

            if edge_shape_mismatches:
                problems.append("invalid_edge_shape")

            if numeric_width != 7:
                problems.append("numeric_width_not_7")

            if problems:
                invalid.append(
                    {
                        "row_index": index,
                        "problems": problems,
                        "missing_nodes": missing_nodes,
                        "extra_nodes": extra_nodes,
                        "dim_mismatches": dim_mismatches,
                        "nonfinite_n": nonfinite_n,
                        "prepared_nonfinite_n": prepared_nonfinite_n,
                        "edge_shape_mismatches": edge_shape_mismatches,
                        "numeric_width": numeric_width,
                    }
                )

            prepared_graphs.append(prepared)

        except Exception as exception:
            invalid.append(
                {
                    "row_index": index,
                    "problems": ["exception"],
                    "exception": repr(exception),
                }
            )

    report = {
        "graphs_n": len(graphs),
        "expected_node_types_n": len(expected_node_types),
        "expected_edge_types_n": len(expected_edge_types),
        "raw_builder_edge_types_n": len(RAW_EDGE_TYPES),
        "raw_builder_edges_missing_from_checkpoint_spec": raw_edge_not_in_spec,
        "invalid_graph_n": len(invalid),
        "invalid_preview": invalid[:50],
        "all_numeric_width_7": all(
            prepared["numeric_features"].numel() == 7
            for prepared in prepared_graphs
        ),
        "passed": (
            len(graphs) > 0
            and not invalid
            and not raw_edge_not_in_spec
            and len(prepared_graphs) == len(graphs)
        ),
    }

    return report, prepared_graphs


# ==================================================================================================
# 11. EFFECTIVE-INPUT LEAKAGE AUDIT
# ==================================================================================================

def binary_auc(values: np.ndarray, targets: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)

    positive = targets == 1
    negative = targets == 0
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())

    if n_positive == 0 or n_negative == 0:
        return 0.5

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)

    start = 0

    while start < len(values):
        end = start + 1

        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1

        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = ranks[positive].sum()
    auc = (
        positive_rank_sum
        - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)

    return float(auc)


def correlation(values: np.ndarray, targets: np.ndarray) -> float:
    if len(values) < 2 or np.std(values) < 1e-12 or np.std(targets) < 1e-12:
        return 0.0

    return float(np.corrcoef(values, targets)[0, 1])


def collect_effective_channels(
    prepared_graphs: Sequence[Dict[str, Any]],
    graph_spec: SimpleNamespace,
) -> Dict[str, np.ndarray]:
    rows_n = len(prepared_graphs)
    channels: Dict[str, np.ndarray] = {}

    for node_type in graph_spec.node_types:
        width = int(graph_spec.node_dims[node_type])
        first = np.zeros((rows_n, width), dtype=np.float32)
        mean = np.zeros((rows_n, width), dtype=np.float32)
        presence = np.zeros(rows_n, dtype=np.float32)
        row_count = np.zeros(rows_n, dtype=np.float32)

        for index, prepared in enumerate(prepared_graphs):
            tensor = prepared["node_features"][node_type].numpy()

            if tensor.shape[0] > 0:
                first[index] = tensor[0]
                mean[index] = tensor.mean(axis=0)
                presence[index] = 1.0
                row_count[index] = math.log1p(tensor.shape[0])

        for feature_index in range(width):
            channels[
                f"node::{node_type}::first::{feature_index}"
            ] = first[:, feature_index]
            channels[
                f"node::{node_type}::mean::{feature_index}"
            ] = mean[:, feature_index]

        channels[f"node::{node_type}::presence"] = presence
        channels[f"node::{node_type}::row_count_log"] = row_count

    for edge_type in graph_spec.edge_types:
        edge_name = edge_to_string(edge_type)
        presence = np.zeros(rows_n, dtype=np.float32)
        count = np.zeros(rows_n, dtype=np.float32)

        for index, prepared in enumerate(prepared_graphs):
            tensor = get_prepared_edge_tensor(prepared, edge_name)
            edge_n = int(tensor.shape[1])
            presence[index] = 1.0 if edge_n > 0 else 0.0
            count[index] = math.log1p(edge_n)

        channels[f"edge::{edge_name}::presence"] = presence
        channels[f"edge::{edge_name}::count_log"] = count

    numeric = np.stack(
        [
            prepared["numeric_features"].numpy()
            for prepared in prepared_graphs
        ],
        axis=0,
    )

    for feature_index in range(numeric.shape[1]):
        channels[
            f"numeric_features::{feature_index}"
        ] = numeric[:, feature_index]

    return channels


def leakage_audit(
    prepared_graphs: Sequence[Dict[str, Any]],
    graphs: Sequence[Dict[str, Any]],
    graph_spec: SimpleNamespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    targets = np.asarray(
        [
            1 if int(graph["correctness"]) == 2 else 0
            for graph in graphs
        ],
        dtype=np.int64,
    )

    channels = collect_effective_channels(prepared_graphs, graph_spec)
    rows = []

    for channel_name, values in sorted(channels.items()):
        values = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(values)

        if finite.sum() < MIN_ROWS_FOR_STATS:
            continue

        current_values = values[finite]
        current_targets = targets[finite]
        unique_n = int(
            len(np.unique(np.round(current_values, decimals=8)))
        )

        exact_target = float(
            np.mean(
                np.isclose(
                    current_values,
                    current_targets.astype(np.float64),
                    atol=1e-6,
                    rtol=0.0,
                )
            )
        )
        exact_inverse = float(
            np.mean(
                np.isclose(
                    current_values,
                    1.0 - current_targets.astype(np.float64),
                    atol=1e-6,
                    rtol=0.0,
                )
            )
        )

        corr = correlation(current_values, current_targets)
        auc = binary_auc(current_values, current_targets)
        best_auc = max(auc, 1.0 - auc)

        direct = (
            exact_target >= EXACT_MATCH_THRESHOLD
            or exact_inverse >= EXACT_MATCH_THRESHOLD
        )

        suspicious_prefix = any(
            channel_name.startswith(prefix)
            for prefix in SUSPICIOUS_CHANNEL_PREFIXES
        )

        nearperfect = (
            suspicious_prefix
            and unique_n <= MAX_UNIQUE_FOR_NEARPERFECT
            and (
                abs(corr) >= CORRELATION_THRESHOLD
                or best_auc >= AUC_THRESHOLD
            )
        )

        rows.append(
            {
                "channel": channel_name,
                "rows_n": int(finite.sum()),
                "unique_n": unique_n,
                "mean": float(np.mean(current_values)),
                "std": float(np.std(current_values)),
                "min": float(np.min(current_values)),
                "max": float(np.max(current_values)),
                "exact_target_match_rate": exact_target,
                "exact_inverse_match_rate": exact_inverse,
                "correlation": corr,
                "auc": auc,
                "best_auc": best_auc,
                "suspicious_prefix": suspicious_prefix,
                "direct_target_indicator": direct,
                "suspicious_nearperfect": nearperfect,
            }
        )

    direct_rows = [
        row
        for row in rows
        if row["direct_target_indicator"]
    ]
    suspicious_rows = [
        row
        for row in rows
        if row["suspicious_nearperfect"]
    ]

    return rows, direct_rows, suspicious_rows


# ==================================================================================================
# 12. DISTRIBUTION AUDIT
# ==================================================================================================

def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0

    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def summarize_prepared_group(
    group_name: str,
    prepared_graphs: Sequence[Dict[str, Any]],
    graph_spec: SimpleNamespace,
) -> List[Dict[str, Any]]:
    rows = []

    for node_type in graph_spec.node_types:
        tensors = [
            prepared["node_features"][node_type]
            for prepared in prepared_graphs
        ]
        row_counts = [int(tensor.shape[0]) for tensor in tensors]
        nonempty = [tensor for tensor in tensors if tensor.numel() > 0]

        if nonempty:
            values = torch.cat(nonempty, dim=0).float()
            row_l2 = torch.linalg.vector_norm(values, dim=1)
            feature_abs_mean = float(values.abs().mean().item())
            feature_std = float(values.std(unbiased=False).item())
            zero_rate = float((values == 0).float().mean().item())
            max_abs = float(values.abs().max().item())
            row_l2_mean = float(row_l2.mean().item())
            row_l2_p95 = quantile(row_l2.tolist(), 0.95)
        else:
            feature_abs_mean = 0.0
            feature_std = 0.0
            zero_rate = 1.0
            max_abs = 0.0
            row_l2_mean = 0.0
            row_l2_p95 = 0.0

        rows.append(
            {
                "group": group_name,
                "kind": "node",
                "name": node_type,
                "graphs_n": len(prepared_graphs),
                "presence_rate": float(np.mean([count > 0 for count in row_counts])),
                "row_count_mean": float(np.mean(row_counts)),
                "row_count_p50": quantile(row_counts, 0.50),
                "row_count_p95": quantile(row_counts, 0.95),
                "feature_abs_mean": feature_abs_mean,
                "feature_std": feature_std,
                "zero_rate": zero_rate,
                "max_abs": max_abs,
                "row_l2_mean": row_l2_mean,
                "row_l2_p95": row_l2_p95,
            }
        )

    for edge_type in graph_spec.edge_types:
        edge_name = edge_to_string(edge_type)
        counts = [
            int(get_prepared_edge_tensor(prepared, edge_name).shape[1])
            for prepared in prepared_graphs
        ]

        rows.append(
            {
                "group": group_name,
                "kind": "edge",
                "name": edge_name,
                "graphs_n": len(prepared_graphs),
                "presence_rate": float(np.mean([count > 0 for count in counts])),
                "row_count_mean": float(np.mean(counts)),
                "row_count_p50": quantile(counts, 0.50),
                "row_count_p95": quantile(counts, 0.95),
            }
        )

    numeric = np.stack(
        [
            prepared["numeric_features"].numpy()
            for prepared in prepared_graphs
        ],
        axis=0,
    )

    for index in range(numeric.shape[1]):
        values = numeric[:, index]

        rows.append(
            {
                "group": group_name,
                "kind": "numeric",
                "name": f"numeric_{index}",
                "graphs_n": len(prepared_graphs),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p05": float(np.quantile(values, 0.05)),
                "p50": float(np.quantile(values, 0.50)),
                "p95": float(np.quantile(values, 0.95)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )

    return rows


def distribution_compatibility(
    reference_rows: Sequence[Dict[str, Any]],
    new_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    reference_index = {
        (row["kind"], row["name"]): row
        for row in reference_rows
        if row["group"] == "v76_train_sample"
    }
    new_index = {
        (row["kind"], row["name"]): row
        for row in new_rows
        if row["group"] == "new_all"
    }

    flags = []

    for key in sorted(set(reference_index) & set(new_index)):
        reference = reference_index[key]
        new = new_index[key]
        kind, name = key

        if kind == "node":
            reference_abs_mean = float(reference.get("feature_abs_mean", 0.0))
            new_abs_mean = float(new.get("feature_abs_mean", 0.0))

            if reference_abs_mean > 1e-8 and new_abs_mean > 1e-8:
                ratio = new_abs_mean / reference_abs_mean

                if ratio > FEATURE_ABS_MEAN_RATIO_HIGH:
                    flags.append(
                        {
                            "kind": kind,
                            "name": name,
                            "reason": "feature_abs_mean_ratio_too_high",
                            "ratio": ratio,
                        }
                    )

                if ratio < FEATURE_ABS_MEAN_RATIO_LOW:
                    flags.append(
                        {
                            "kind": kind,
                            "name": name,
                            "reason": "feature_abs_mean_ratio_too_low",
                            "ratio": ratio,
                        }
                    )

            reference_p95 = float(reference.get("row_count_p95", 0.0))
            new_p95 = float(new.get("row_count_p95", 0.0))

            if new_p95 > max(
                reference_p95 * ROW_COUNT_P95_MULTIPLIER,
                reference_p95 + 64.0,
            ):
                flags.append(
                    {
                        "kind": kind,
                        "name": name,
                        "reason": "row_count_p95_extreme",
                        "reference_p95": reference_p95,
                        "new_p95": new_p95,
                    }
                )

            reference_max = float(reference.get("max_abs", 0.0))
            new_max = float(new.get("max_abs", 0.0))

            if new_max > max(
                ABSOLUTE_MAX_FEATURE_VALUE,
                reference_max * MAX_ABS_MULTIPLIER + 1.0,
            ):
                flags.append(
                    {
                        "kind": kind,
                        "name": name,
                        "reason": "feature_max_abs_extreme",
                        "reference_max": reference_max,
                        "new_max": new_max,
                    }
                )

        elif kind == "numeric":
            reference_scale = max(
                abs(float(reference.get("p95", 0.0))),
                abs(float(reference.get("min", 0.0))),
                abs(float(reference.get("max", 0.0))),
                1.0,
            )
            new_scale = max(
                abs(float(new.get("p95", 0.0))),
                abs(float(new.get("min", 0.0))),
                abs(float(new.get("max", 0.0))),
            )

            if new_scale > reference_scale * 20.0 + 100.0:
                flags.append(
                    {
                        "kind": kind,
                        "name": name,
                        "reason": "numeric_scale_extreme",
                        "reference_scale": reference_scale,
                        "new_scale": new_scale,
                    }
                )

    return {
        "extreme_ood_flag_n": len(flags),
        "extreme_ood_flags": flags[:100],
        "passed": len(flags) <= MAX_EXTREME_OOD_FLAGS,
        "note": (
            "This is an extreme-OOD guard, not a claim that the new builder exactly reproduces "
            "the old builder distribution."
        ),
    }


# ==================================================================================================
# 13. GRAPH CACHE / BUILD
# ==================================================================================================

def input_row_hash(
    model_row: Dict[str, Any],
    profile_feature_names: Sequence[str],
) -> str:
    payload = {
        "builder_version": "v95i_d_clean_label_free_builder_v4",
        "model_row": model_row,
        "profile_feature_names": list(profile_feature_names),
    }
    return sha256_text(canonical_json_bytes(payload).decode("utf-8"))


def cache_path(row_index: int) -> Path:
    return CACHE_DIR / f"row_{row_index:06d}.pt"


def build_graphs_resumable(
    model_rows: Sequence[Dict[str, Any]],
    audit_rows: Sequence[Dict[str, Any]],
    profile_feature_names: Sequence[str],
) -> List[Dict[str, Any]]:
    ensure_dir(CACHE_DIR)
    graphs = []
    inventory_rows = []
    fingerprint_rows = []

    total = len(model_rows)

    for position, (model_row, audit_row) in enumerate(
        zip(model_rows, audit_rows)
    ):
        row_index = int(model_row["row_index"])

        if row_index != int(audit_row["row_index"]):
            raise RuntimeError(
                f"Row alignment mismatch: model={row_index}, audit={audit_row['row_index']}"
            )

        expected_hash = input_row_hash(
            model_row,
            profile_feature_names,
        )
        current_cache = cache_path(row_index)
        graph = None

        if RESUME_GRAPH_BUILD and current_cache.exists():
            cached = torch_load(current_cache)

            if (
                isinstance(cached, dict)
                and cached.get("input_hash") == expected_hash
                and isinstance(cached.get("graph"), dict)
            ):
                graph = cached["graph"]

        if graph is None:
            raw_graph = build_graph_from_model_input(
                model_row["model_input"],
                profile_feature_names,
            )
            graph = attach_targets_after_graph_build(
                raw_graph,
                audit_row,
            )

            atomic_torch_save(
                {
                    "input_hash": expected_hash,
                    "graph": graph,
                },
                current_cache,
            )

        graphs.append(graph)

        inventory_rows.append(
            {
                "row_index": row_index,
                "pair_id": audit_row.get("pair_id"),
                "member": audit_row.get("member"),
                "correctness": int(graph["correctness"]),
                "robustness": int(graph["robustness"]),
                "language": graph["metadata"].get("language"),
                "node_counts": {
                    node_type: int(tensor.shape[0])
                    for node_type, tensor in graph["node_features"].items()
                },
                "edge_counts": {
                    edge_type: int(tensor.shape[1])
                    for edge_type, tensor in graph["edge_index"].items()
                },
                "runtime_patch": graph["metadata"]["step5d_runtime_patch"],
                "input_hash": expected_hash,
            }
        )

        fingerprint_rows.append(
            {
                "row_index": row_index,
                "pair_id": audit_row.get("pair_id"),
                "member": audit_row.get("member"),
                "raw_tensor_fingerprint": raw_tensor_fingerprint(graph),
            }
        )

        completed = position + 1

        if completed % 25 == 0 or completed == total:
            print(f"graph build {completed}/{total}")

            write_json(
                RUN_STATE_JSON,
                {
                    "stage": "graph_build",
                    "processed": completed,
                    "total": total,
                    "last_row_index": row_index,
                    "completed": completed == total,
                },
            )

    write_jsonl(ROW_INVENTORY_JSONL, inventory_rows)
    write_jsonl(GRAPH_FINGERPRINT_JSONL, fingerprint_rows)
    return graphs


# ==================================================================================================
# 14. MAIN
# ==================================================================================================

def main() -> None:
    hr("V95I-D CLEAN LABEL-FREE GRAPH BUILDER + NATIVE-v76 FORWARD CERTIFICATION")

    required = [
        V95H4_SUMMARY,
        MODEL_INPUT_JSONL,
        AUDIT_METADATA_JSONL,
        V95G3_SUMMARY,
        V76_TRAINER,
        V76_CHECKPOINT,
        V75_TRAIN_PT,
        V75_VAL_PT,
        V75_TEST_PT,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(str(path))

    if RESET_RUN and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    ensure_dir(OUTPUT_DIR)

    # ----------------------------------------------------------------------------------------------
    hr("REQUIRE CERTIFIED v76 AND v95H4")

    v95g3 = read_json(V95G3_SUMMARY)
    v95h4 = read_json(V95H4_SUMMARY)

    if not v95g3.get("decision", {}).get("certified_clean_ancestor", False):
        raise RuntimeError("v76 is not certified by v95G3")

    if not v95h4.get("decision", {}).get(
        "clean_pair_contract_certified",
        False,
    ):
        raise RuntimeError("v95H4 clean pair contract is not certified")

    if v95h4.get("decision", {}).get("recommended_tier") != (
        "symmetric_anchor_verified"
    ):
        raise RuntimeError(
            "This v95I version expects the certified symmetric-anchor tier."
        )

    # ----------------------------------------------------------------------------------------------
    hr("LOAD EXACT v76 TRAINER / CHECKPOINT")

    trainer_module = dynamic_import(
        V76_TRAINER,
        "v76_trainer_v95i_clean_builder",
    )
    checkpoint = torch_load(V76_CHECKPOINT)

    graph_spec = rehydrate_graph_spec(checkpoint["graph_spec"])
    variant = checkpoint.get("variant", {})
    profile_mode = str(variant.get("profile_mode", "profile"))
    runtime_mode = str(variant.get("runtime_mode", "full"))
    profile_feature_names = resolve_profile_feature_names(trainer_module)

    spec_node_dim_match = (
        graph_spec.node_dims == NODE_DIMS
    )
    expected_raw_edges_in_spec = sorted(
        set(RAW_EDGE_TYPES)
        - {
            edge_to_string(edge_type)
            for edge_type in graph_spec.edge_types
        }
    )

    write_json(
        GRAPH_SPEC_JSON,
        {
            "node_types": graph_spec.node_types,
            "node_dims": graph_spec.node_dims,
            "edge_types": [
                edge_to_string(edge_type)
                for edge_type in graph_spec.edge_types
            ],
            "num_edge_types": graph_spec.num_edge_types,
            "profile_mode": profile_mode,
            "runtime_mode": runtime_mode,
            "profile_feature_names": profile_feature_names,
            "node_dim_match_with_builder": spec_node_dim_match,
            "builder_raw_edges_missing_from_spec": expected_raw_edges_in_spec,
        },
    )

    if not spec_node_dim_match:
        raise RuntimeError(
            "Builder NODE_DIMS do not exactly match the v76 checkpoint graph spec."
        )

    if expected_raw_edges_in_spec:
        raise RuntimeError(
            "Builder raw edge relations missing from v76 graph spec: "
            + json.dumps(expected_raw_edges_in_spec, ensure_ascii=False)
        )

    # ----------------------------------------------------------------------------------------------
    hr("BUILDER SOURCE AUDIT")

    builder_audit = builder_source_audit()
    write_json(BUILDER_AUDIT_JSON, builder_audit)

    if not builder_audit["clean"]:
        raise RuntimeError(
            "Feature-path source audit found forbidden target/reporting identifiers."
        )

    # ----------------------------------------------------------------------------------------------
    hr("LOAD CERTIFIED MODEL INPUT / AUDIT METADATA")

    model_rows = read_jsonl(MODEL_INPUT_JSONL)
    audit_rows = read_jsonl(AUDIT_METADATA_JSONL)

    if len(model_rows) != len(audit_rows):
        raise RuntimeError(
            f"model/audit row mismatch: {len(model_rows)} vs {len(audit_rows)}"
        )

    if len(model_rows) != 494:
        raise RuntimeError(
            f"Expected 494 certified rows from v95H4, got {len(model_rows)}"
        )

    model_validation_failures = []

    for row in model_rows:
        validation = validate_model_input(row["model_input"])

        if not validation["valid"]:
            model_validation_failures.append(
                {
                    "row_index": row["row_index"],
                    **validation,
                }
            )

    if model_validation_failures:
        raise RuntimeError(
            "Invalid model-input rows: "
            + json.dumps(model_validation_failures[:20], ensure_ascii=False)
        )

    # ----------------------------------------------------------------------------------------------
    hr("ANCHOR NORMALIZATION / SYMMETRY AUDIT")

    anchor_report = anchor_audit_rows(model_rows, audit_rows)
    write_json(ANCHOR_AUDIT_JSON, anchor_report)

    if not anchor_report["passed"]:
        raise RuntimeError("Anchor normalization/symmetry audit failed")

    # ----------------------------------------------------------------------------------------------
    hr("BUILD CLEAN GRAPHS FROM MODEL INPUT ONLY")

    graphs = build_graphs_resumable(
        model_rows,
        audit_rows,
        profile_feature_names,
    )

    atomic_torch_save(graphs, CANDIDATE_GRAPHS_PT)

    # ----------------------------------------------------------------------------------------------
    hr("PAIR GRAPH SYMMETRY AUDIT")

    pair_symmetry = compare_pair_fixed_channels(graphs)
    write_json(PAIR_SYMMETRY_JSON, pair_symmetry)

    # ----------------------------------------------------------------------------------------------
    hr("EXACT v76 SCHEMA / PREPROCESSING AUDIT")

    schema_report, prepared_new = schema_and_preprocessing_audit(
        graphs,
        trainer_module,
        graph_spec,
        runtime_mode,
        profile_mode,
    )
    write_json(SCHEMA_AUDIT_JSON, schema_report)

    # ----------------------------------------------------------------------------------------------
    hr("LABEL / REPORTING / SOURCE COUNTERFACTUAL INVARIANCE")

    counterfactual = counterfactual_invariance_audit(
        graphs,
        trainer_module,
        graph_spec,
        runtime_mode,
        profile_mode,
    )
    write_json(COUNTERFACTUAL_JSON, counterfactual)

    # ----------------------------------------------------------------------------------------------
    hr("DIRECT TARGET-INDICATOR / SUSPICIOUS-CHANNEL AUDIT")

    leakage_rows, direct_rows, suspicious_rows = leakage_audit(
        prepared_new,
        graphs,
        graph_spec,
    )

    write_csv(LEAKAGE_CSV, leakage_rows)
    write_csv(DIRECT_LEAK_CSV, direct_rows)
    write_csv(SUSPICIOUS_CSV, suspicious_rows)

    print(
        json.dumps(
            {
                "effective_channels_n": len(leakage_rows),
                "direct_target_indicator_n": len(direct_rows),
                "suspicious_nearperfect_n": len(suspicious_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    # ----------------------------------------------------------------------------------------------
    hr("FEATURE DISTRIBUTION COMPATIBILITY")

    original_train = torch_load(V75_TRAIN_PT)

    if len(original_train) <= REFERENCE_TRAIN_SAMPLE_N:
        reference_graphs = original_train
    else:
        selected_indices = np.sort(
            RNG.choice(
                len(original_train),
                size=REFERENCE_TRAIN_SAMPLE_N,
                replace=False,
            )
        )
        reference_graphs = [
            original_train[int(index)]
            for index in selected_indices
        ]

    prepared_reference = [
        exact_prepare_graph(
            trainer_module,
            graph,
            graph_spec,
            runtime_mode,
            profile_mode,
        )
        for graph in reference_graphs
    ]

    positive_indices = [
        index
        for index, graph in enumerate(graphs)
        if int(graph["correctness"]) == 2
    ]
    negative_indices = [
        index
        for index, graph in enumerate(graphs)
        if int(graph["correctness"]) == 0
    ]

    distribution_rows = []
    distribution_rows.extend(
        summarize_prepared_group(
            "v76_train_sample",
            prepared_reference,
            graph_spec,
        )
    )
    distribution_rows.extend(
        summarize_prepared_group(
            "new_all",
            prepared_new,
            graph_spec,
        )
    )
    distribution_rows.extend(
        summarize_prepared_group(
            "new_positive",
            [prepared_new[index] for index in positive_indices],
            graph_spec,
        )
    )
    distribution_rows.extend(
        summarize_prepared_group(
            "new_negative",
            [prepared_new[index] for index in negative_indices],
            graph_spec,
        )
    )

    write_csv(DISTRIBUTION_CSV, distribution_rows)

    distribution_report = distribution_compatibility(
        [
            row
            for row in distribution_rows
            if row["group"] == "v76_train_sample"
        ],
        [
            row
            for row in distribution_rows
            if row["group"] == "new_all"
        ],
    )
    write_json(DISTRIBUTION_JSON, distribution_report)

    # ----------------------------------------------------------------------------------------------
    hr("STRICT v76 FORWARD SMOKE TEST")

    forward_report: Dict[str, Any]

    try:
        model = strict_restore_v76(
            trainer_module,
            checkpoint,
            graph_spec,
        )

        smoke_source_graphs = graphs[: min(FORWARD_SMOKE_N, len(graphs))]

        smoke_graphs = [
            prepare_graph_for_v76_model(
                trainer_module,
                graph,
                graph_spec,
                runtime_mode,
                profile_mode,
            )
            for graph in smoke_source_graphs
        ]

        native_edge_key_types = sorted(
            {
                type(edge_type).__name__
                for graph in smoke_graphs
                for edge_type in graph["edge_index"].keys()
            }
        )

        native_numeric_widths = sorted(
            {
                int(graph["numeric_features"].numel())
                for graph in smoke_graphs
            }
        )

        with torch.no_grad():
            output = model(smoke_graphs)

        tensor_outputs = {
            str(key): value.detach().cpu()
            for key, value in output.items()
            if torch.is_tensor(value)
        }

        nonfinite_n = int(
            sum(
                (~torch.isfinite(value.float())).sum().item()
                for value in tensor_outputs.values()
            )
        )

        forward_report = {
            "graphs_n": len(smoke_graphs),
            "input_contract": "native_v76_preprocessed",
            "edge_key_types": native_edge_key_types,
            "numeric_widths": native_numeric_widths,
            "output_keys": sorted(str(key) for key in output.keys()),
            "tensor_shapes": {
                key: list(value.shape)
                for key, value in tensor_outputs.items()
            },
            "nonfinite_n": nonfinite_n,
            "strict_checkpoint_load": True,
            "passed": (
                nonfinite_n == 0
                and bool(tensor_outputs)
                and native_edge_key_types == ["tuple"]
                and native_numeric_widths == [7]
            ),
            "metrics_computed": False,
            "threshold_selected": False,
            "checkpoint_selected": False,
        }

    except Exception as exception:
        forward_report = {
            "passed": False,
            "exception": repr(exception),
            "metrics_computed": False,
            "threshold_selected": False,
            "checkpoint_selected": False,
        }

    write_json(FORWARD_SMOKE_JSON, forward_report)

    # ----------------------------------------------------------------------------------------------
    hr("FAIL-SAFE CERTIFICATION DECISION")

    runtime_neutral_failures = []
    legacy_numeric_compatibility_failures = []

    for index, graph in enumerate(graphs):
        runtime_node = graph["node_features"]["runtime_patch"]
        runtime_metadata = graph["metadata"]["step5d_runtime_patch"]

        if not torch.equal(runtime_node, torch.zeros_like(runtime_node)):
            runtime_neutral_failures.append(
                {
                    "row_index": index,
                    "reason": "runtime_node_not_zero",
                }
            )

        expected_runtime = {
            "present": 0,
            "evidence_class": "no_patch",
            "evidence_weight": 0.0,
            "probe_signal": "no_patch",
            "no_label_patch": True,
            "source": "v95i_clean_neutral_runtime",
            "version": 1.0,
        }

        if runtime_metadata != expected_runtime:
            runtime_neutral_failures.append(
                {
                    "row_index": index,
                    "reason": "runtime_metadata_not_exact_neutral",
                    "runtime_metadata": runtime_metadata,
                }
            )

        exact_numeric = trainer_module.safe_graph_numeric_features(
            graph,
            runtime_mode,
        ).detach().cpu().float().view(-1)

        if exact_numeric.numel() != 7:
            legacy_numeric_compatibility_failures.append(
                {
                    "row_index": index,
                    "reason": "numeric_width_not_7",
                    "width": int(exact_numeric.numel()),
                }
            )
        elif (
            float(exact_numeric[0].item()) != 0.0
            or float(exact_numeric[1].item()) != 0.0
        ):
            legacy_numeric_compatibility_failures.append(
                {
                    "row_index": index,
                    "reason": "legacy_code_length_numeric_channels_not_neutral",
                    "numeric_0": float(exact_numeric[0].item()),
                    "numeric_1": float(exact_numeric[1].item()),
                }
            )

    blockers = []
    warnings = []

    if not builder_audit["clean"]:
        blockers.append("Builder feature-path source audit failed.")

    if not anchor_report["passed"]:
        blockers.append("Anchor normalization/symmetry audit failed.")

    if not pair_symmetry["passed"]:
        blockers.append("Pair fixed-channel graph symmetry audit failed.")

    if not schema_report["passed"]:
        blockers.append("Exact v76 schema/preprocessing compatibility failed.")

    if not counterfactual["passed"]:
        blockers.append("Label/reporting/source tensor invariance failed.")

    if direct_rows:
        blockers.append(
            f"{len(direct_rows)} exact direct target indicators were found."
        )

    if suspicious_rows:
        blockers.append(
            f"{len(suspicious_rows)} suspicious near-perfect metadata-like channels were found."
        )

    if runtime_neutral_failures:
        blockers.append(
            f"{len(runtime_neutral_failures)} runtime-neutrality violations were found."
        )

    if legacy_numeric_compatibility_failures:
        blockers.append(
            f"{len(legacy_numeric_compatibility_failures)} exact-v76 legacy numeric "
            "compatibility violations were found."
        )

    if not distribution_report["passed"]:
        blockers.append(
            f"{distribution_report['extreme_ood_flag_n']} extreme feature-distribution OOD flags were found."
        )

    if not forward_report.get("passed", False):
        blockers.append("Strict v76 forward smoke test failed.")

    if len(graphs) != 494:
        blockers.append(f"Expected 494 graphs, got {len(graphs)}.")

    label_counts = Counter(int(graph["correctness"]) for graph in graphs)

    if label_counts != Counter({0: 247, 2: 247}):
        blockers.append(
            f"Unexpected correctness balance: {dict(label_counts)}"
        )

    if distribution_report["extreme_ood_flag_n"] == 0:
        warnings.append(
            "Distribution guard checks only extreme incompatibility; v95J must still keep an ablation against the frozen v76 baseline."
        )

    certified = len(blockers) == 0

    if certified:
        shutil.copy2(CANDIDATE_GRAPHS_PT, CERTIFIED_GRAPHS_PT)
    elif CERTIFIED_GRAPHS_PT.exists():
        CERTIFIED_GRAPHS_PT.unlink()

    summary = {
        "version": (
            "v95i_d_step5s_av_clean_label_free_graph_builder_certification_seed42"
        ),
        "mode": "graph_build_and_read_only_certification",
        "no_training": True,
        "no_checkpoint_update": True,
        "no_threshold_selection": True,
        "no_checkpoint_selection": True,
        "no_hard_mining": True,
        "CodeCriticBench_not_used": True,
        "validation_test_not_used_for_feature_design_or_tuning": True,
        "inputs": {
            "v95h4_summary": str(V95H4_SUMMARY),
            "model_input_jsonl": str(MODEL_INPUT_JSONL),
            "audit_metadata_jsonl": str(AUDIT_METADATA_JSONL),
            "v95g3_summary": str(V95G3_SUMMARY),
            "v76_trainer": str(V76_TRAINER),
            "v76_checkpoint": str(V76_CHECKPOINT),
            "v75_train_pt": str(V75_TRAIN_PT),
            "v75_val_pt": str(V75_VAL_PT),
            "v75_test_pt": str(V75_TEST_PT),
        },
        "integrity": {
            "model_input_sha256": sha256_file(MODEL_INPUT_JSONL),
            "audit_metadata_sha256": sha256_file(AUDIT_METADATA_JSONL),
            "v76_trainer_sha256": sha256_file(V76_TRAINER),
            "v76_checkpoint_sha256": sha256_file(V76_CHECKPOINT),
            "v75_train_sha256": sha256_file(V75_TRAIN_PT),
            "v75_val_sha256": sha256_file(V75_VAL_PT),
            "v75_test_sha256": sha256_file(V75_TEST_PT),
        },
        "counts": {
            "graphs_n": len(graphs),
            "pairs_n": len(
                {graph["metadata"]["pair_id"] for graph in graphs}
            ),
            "correctness_counts": dict(label_counts),
            "robustness_counts": dict(
                Counter(int(graph["robustness"]) for graph in graphs)
            ),
            "language_counts": dict(
                Counter(graph["metadata"]["language"] for graph in graphs)
            ),
            "node_types_n": len(graph_spec.node_types),
            "edge_types_n": len(graph_spec.edge_types),
            "raw_builder_edge_types_n": len(RAW_EDGE_TYPES),
        },
        "audits": {
            "builder_source": builder_audit,
            "anchor": anchor_report,
            "pair_symmetry": pair_symmetry,
            "schema": schema_report,
            "counterfactual": counterfactual,
            "direct_target_indicator_n": len(direct_rows),
            "suspicious_nearperfect_n": len(suspicious_rows),
            "runtime_neutral_failure_n": len(runtime_neutral_failures),
            "runtime_neutral_failure_preview": runtime_neutral_failures[:50],
            "legacy_numeric_compatibility_failure_n": len(
                legacy_numeric_compatibility_failures
            ),
            "legacy_numeric_compatibility_failure_preview": (
                legacy_numeric_compatibility_failures[:50]
            ),
            "distribution": distribution_report,
            "forward_smoke": forward_report,
        },
        "decision": {
            "status": (
                "CERTIFIED_CLEAN_ROUTE_B_GRAPHS"
                if certified
                else "NOT_CERTIFIED"
            ),
            "certified_clean_routeB_graphs": certified,
            "can_start_v95j_train_only_merge": certified,
            "training_allowed_now": False,
            "can_use_v76_as_clean_warmstart_later": True,
            "can_use_v83b_or_descendants": False,
            "can_use_original_v80_routeB_builder": False,
            "can_use_original_v80_routeB_graphs": False,
            "can_use_v95c_graphs": False,
            "can_use_v95d_modelhard_graphs": False,
            "blockers": blockers,
            "warnings": warnings,
            "recommended_next_step": (
                "v95j_merge_certified_graphs_into_train_only_and_freeze_val_test_byte_exact"
                if certified
                else "inspect_v95i_blocking_audits_before_any_training"
            ),
        },
        "anti_pollution": {
            "builder_accepts_model_input_only": True,
            "audit_metadata_attached_after_graph_build": True,
            "labels_used_only_as_targets": True,
            "failure_type_not_used_as_feature": True,
            "candidate_role_not_used_as_feature": True,
            "sample_id_not_used_as_feature": True,
            "pair_id_not_used_as_feature": True,
            "mutation_policy_not_used_as_feature": True,
            "public_probe_outcomes_not_used_as_feature": True,
            "runtime_evidence_neutral_no_patch": True,
            "pair_specific_anchor_hash_removed_before_features": True,
            "old_routeB_builder_not_imported": True,
            "old_routeB_graphs_not_loaded": True,
            "v83b_v95c_v95d_not_loaded": True,
            "CodeCriticBench_not_used": True,
        },
        "outputs": {
            "candidate_graphs_pt": str(CANDIDATE_GRAPHS_PT),
            "certified_graphs_pt": (
                str(CERTIFIED_GRAPHS_PT)
                if certified
                else None
            ),
            "summary_json": str(SUMMARY_JSON),
            "graph_spec_json": str(GRAPH_SPEC_JSON),
            "builder_audit_json": str(BUILDER_AUDIT_JSON),
            "anchor_audit_json": str(ANCHOR_AUDIT_JSON),
            "schema_audit_json": str(SCHEMA_AUDIT_JSON),
            "counterfactual_json": str(COUNTERFACTUAL_JSON),
            "pair_symmetry_json": str(PAIR_SYMMETRY_JSON),
            "forward_smoke_json": str(FORWARD_SMOKE_JSON),
            "leakage_csv": str(LEAKAGE_CSV),
            "direct_leak_csv": str(DIRECT_LEAK_CSV),
            "suspicious_csv": str(SUSPICIOUS_CSV),
            "distribution_csv": str(DISTRIBUTION_CSV),
            "distribution_json": str(DISTRIBUTION_JSON),
            "row_inventory_jsonl": str(ROW_INVENTORY_JSONL),
            "graph_fingerprint_jsonl": str(GRAPH_FINGERPRINT_JSONL),
        },
    }

    write_json(SUMMARY_JSON, summary)

    print(
        json.dumps(
            summary["decision"],
            ensure_ascii=False,
            indent=2,
        )
    )

    hr("DONE")
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("SUMMARY_JSON:", SUMMARY_JSON)
    print("CANDIDATE_GRAPHS_PT:", CANDIDATE_GRAPHS_PT)
    print("CERTIFIED_GRAPHS_PT:", CERTIFIED_GRAPHS_PT if certified else "not written")
    print("DIRECT_LEAK_CSV:", DIRECT_LEAK_CSV)
    print("SUSPICIOUS_CSV:", SUSPICIOUS_CSV)
    print("DISTRIBUTION_JSON:", DISTRIBUTION_JSON)


main()
