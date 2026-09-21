#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 5A: Build Pair-Contrast Eval-WRSG graphs.

Why Step 5A:
  Step 4B showed that the minimal Eval-WRSG Head still has many false-high errors,
  especially:
    - APPS synthetic mutants are predicted as high.
    - CodeContests incorrect solutions can be high-confidence false-high.
  The cause is that the v4 graph sees only a single candidate code node and weak
  static features. It does not explicitly encode "what changed" between a correct
  / fixed code and a buggy / mutated / incorrect code.

This script builds Pair-Contrast Eval-WRSG graphs with explicit paired code and
diff/semantic-delta nodes.

Input:
  Prefer Step 2C raw manifest because it contains all candidate codes:
    /home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v3_fixeval_codehacks_manifest/eval_wrsg_manifest_raw_v3.jsonl

Fallback:
    /home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v3_fixeval_codehacks_manifest/eval_wrsg_manifest_balanced_v3.jsonl

Output:
  /home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v7_pair_contrast_eval_wrsg/
    pair_contrast_graphs_all.pt
    pair_contrast_graphs_train.pt
    pair_contrast_graphs_val.pt
    pair_contrast_graphs_test.pt
    pair_contrast_graph_manifest.jsonl
    pair_contrast_graph_audit.csv
    pair_contrast_graph_summary.json
    pair_contrast_label_map.json
    pair_contrast_pair_manifest.jsonl
    README_pair_contrast_eval_wrsg_v7.md

Graph schema:
  Node types:
    spec            : problem statement / task spec
    candidate_code  : code being scored
    reference_code  : paired correct/fixed/counterpart code
    diff_hunk       : token/line-level diff features between candidate and reference
    semantic_delta  : semantic mutation / operator / structure delta features
    test            : test nodes, capped by MAX_TEST_NODES
    evidence        : non-oracle evidence/provenance node
    dimension       : Correctness Verification + Robustness Validation

  Main edge types:
    spec -> candidate_code
    spec -> reference_code
    candidate_code <-> reference_code
    candidate_code -> diff_hunk
    reference_code -> diff_hunk
    diff_hunk -> semantic_delta
    semantic_delta -> dimension
    test -> candidate_code
    evidence -> dimension
    dimension -> candidate_code

Labels:
  correctness_label: low/mid/high
  robustness_label : low/mid/high

Paper-safety:
  - CodeCriticBench is NOT used here.
  - The label is still external training supervision from APPS/FixEval/CodeContests.
  - Diff/semantic features are computed from code text only, not from the label.
  - Dataset provenance is stored in metadata/audit but not encoded as a feature by default.
  - Oracle fields such as failure_type are stored in labels/metadata for audit, not as features.

Recommended:
  python step5a_build_pair_contrast_eval_wrsg.py

Smoke:
  LIMIT_PAIRS=500 python step5a_build_pair_contrast_eval_wrsg.py

Then train a new head on pair-contrast graphs in Step 5A-Train.
"""

from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

try:
    import torch
except Exception as e:
    raise RuntimeError("PyTorch is required for Step 5A graph construction.") from e


# =============================================================================
# Config
# =============================================================================

DEFAULT_RAW_MANIFEST = Path(
    "/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v3_fixeval_codehacks_manifest/eval_wrsg_manifest_raw_v3.jsonl"
)
DEFAULT_BALANCED_MANIFEST = Path(
    "/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v3_fixeval_codehacks_manifest/eval_wrsg_manifest_balanced_v3.jsonl"
)

MANIFEST_PATH = Path(os.environ["MANIFEST_PATH"]).expanduser().resolve() if os.environ.get("MANIFEST_PATH") else None

OUT_DIR = Path(os.environ.get(
    "OUT_DIR",
    "/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v7_pair_contrast_eval_wrsg"
)).resolve()

SEED = int(os.environ.get("SEED", "42"))

LIMIT_PAIRS = int(os.environ.get("LIMIT_PAIRS", "0"))  # 0 = all
MAX_TEST_NODES = int(os.environ.get("MAX_TEST_NODES", "10"))
MAX_CODE_CHARS = int(os.environ.get("MAX_CODE_CHARS", "24000"))
MAX_SPEC_CHARS = int(os.environ.get("MAX_SPEC_CHARS", "20000"))

# Per group pairing caps.
MAX_APPS_PAIRS_PER_PROBLEM = int(os.environ.get("MAX_APPS_PAIRS_PER_PROBLEM", "2"))
MAX_FIXEVAL_PAIRS = int(os.environ.get("MAX_FIXEVAL_PAIRS", "8000"))
MAX_CODE_CONTESTS_PAIRS_PER_PROBLEM = int(os.environ.get("MAX_CODE_CONTESTS_PAIRS_PER_PROBLEM", "2"))

# Create both directions for fixeval and apps_mutant:
#   candidate=buggy/mutant low, reference=fixed/high
#   candidate=fixed/high, reference=buggy/mutant low
# This helps the head learn both false-high and false-low boundaries.
BIDIRECTIONAL_PAIRS = os.environ.get("BIDIRECTIONAL_PAIRS", "true").lower() in {"1", "true", "yes", "y"}

STRICT_SPLIT_LEAKAGE_CHECK = os.environ.get("STRICT_SPLIT_LEAKAGE_CHECK", "true").lower() in {"1", "true", "yes", "y"}

# Feature dimensions.
SPEC_FEAT_DIM = 32
CODE_FEAT_DIM = 64
DIFF_FEAT_DIM = 48
SEM_DELTA_FEAT_DIM = 48
TEST_FEAT_DIM = 24
EVIDENCE_FEAT_DIM = 24
DIMENSION_FEAT_DIM = 16


# =============================================================================
# Label / categorical maps
# =============================================================================

CORRECTNESS_MAP = {
    "low": 0,
    "mid": 1,
    "mid_high": 2,
    "high": 2,
}

ROBUSTNESS_MAP = {
    "low": 0,
    "low_mid": 1,
    "mid": 1,
    "mid_high": 2,
    "high": 2,
}

BAND_NAME = {
    0: "low",
    1: "mid",
    2: "high",
}

TASK_STYLE_MAP = {
    "unknown": 0,
    "stdin_stdout_or_contest": 1,
    "cpp_contest": 2,
    "java_contest": 3,
    "python_function": 4,
    "leetcode_or_class": 5,
}

LANG_MAP = {
    "unknown": 0,
    "python": 1,
    "py": 1,
    "2": 2,
    "cpp": 2,
    "c++": 2,
    "0": 0,
    "1": 1,
    "3": 3,
    "java": 3,
    "4": 4,
    "javascript": 4,
    "js": 4,
    "c": 5,
}

OUTPUT_POLICY_MAP = {
    "no_tests": 0,
    "exact_or_sample_io": 1,
    "non_unique_or_property_based": 2,
}

PAIR_SOURCE_MAP = {
    "apps_mutant_vs_reference": 0,
    "fixeval_buggy_fixed": 1,
    "code_contests_incorrect_correct": 2,
    "unknown": 3,
}

DIMENSION_NODE_MAP = {
    "Correctness Verification": 0,
    "Robustness Validation": 1,
}


# =============================================================================
# Helpers
# =============================================================================

def choose_manifest() -> Path:
    if MANIFEST_PATH is not None:
        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(f"MANIFEST_PATH does not exist: {MANIFEST_PATH}")
        return MANIFEST_PATH
    if DEFAULT_RAW_MANIFEST.exists():
        return DEFAULT_RAW_MANIFEST
    if DEFAULT_BALANCED_MANIFEST.exists():
        return DEFAULT_BALANCED_MANIFEST
    raise FileNotFoundError(
        "No manifest found. Run Step 2C first or set MANIFEST_PATH.\n"
        f"raw: {DEFAULT_RAW_MANIFEST}\n"
        f"balanced: {DEFAULT_BALANCED_MANIFEST}"
    )


def stable_hash(x: Any, n: int = 16) -> str:
    s = json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:n]


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    torch.manual_seed(seed)


def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def iter_manifest(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = safe_json_loads(line.strip())
            if obj is not None:
                yield obj


def trunc(text: Any, max_chars: int) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    text = text.replace("\r\n", "\n")
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2] + "\n...[TRUNCATED]...\n" + text[-max_chars // 2:]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def norm_log(x: float, scale: float = 10.0) -> float:
    if x <= 0:
        return 0.0
    return clamp(math.log1p(x) / scale)


def count_regex(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text or "", flags=re.MULTILINE))


def has(pattern: str, text: str) -> float:
    return 1.0 if re.search(pattern, text or "", flags=re.MULTILINE | re.IGNORECASE) else 0.0


def tokenize_rough(text: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|[-+*/%<>]=?|[(){}\[\],.:;]", text or "")


def pad(xs: List[float], dim: int) -> List[float]:
    if len(xs) >= dim:
        return xs[:dim]
    return xs + [0.0] * (dim - len(xs))


def one_hot(idx: int, size: int) -> List[float]:
    xs = [0.0] * size
    if 0 <= idx < size:
        xs[idx] = 1.0
    return xs


def edge_index(src: List[int], dst: List[int]) -> torch.Tensor:
    if not src:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src, dst], dtype=torch.long)


def normalized_language(lang: Any) -> str:
    return str(lang or "unknown").lower()


def safe_tests(row: Dict[str, Any]) -> List[Dict[str, str]]:
    t = row.get("tests") or []
    if not isinstance(t, list):
        return []
    out = []
    for item in t[:MAX_TEST_NODES]:
        if isinstance(item, dict):
            out.append({
                "input": str(item.get("input", "")),
                "expected_output": str(item.get("expected_output", "")),
            })
    return out


def problem_group_key(row: Dict[str, Any]) -> str:
    return f"{row.get('dataset','unknown')}::{row.get('problem_id','')}"


def split_by_pair(candidate_row: Dict[str, Any], reference_row: Dict[str, Any]) -> str:
    # Prefer candidate split. Step 2C uses problem-disjoint split, so pair should stay consistent.
    return str(candidate_row.get("split") or reference_row.get("split") or "train")


def is_high(row: Dict[str, Any]) -> bool:
    return CORRECTNESS_MAP.get(str(row.get("correctness_band", "")), 0) == 2


def is_low(row: Dict[str, Any]) -> bool:
    return CORRECTNESS_MAP.get(str(row.get("correctness_band", "")), 0) == 0


def row_code(row: Dict[str, Any]) -> str:
    return trunc(row.get("candidate_code", ""), MAX_CODE_CHARS)


def row_question(row: Dict[str, Any]) -> str:
    return trunc(row.get("question", ""), MAX_SPEC_CHARS)


# =============================================================================
# Detokenize / text normalization
# =============================================================================

def detokenize_fixeval_like(code: str) -> str:
    """
    FixEval often stores tokenized code:
      NEW_LINE, INDENT, DEDENT
    This returns a human-readable approximation.
    It is not guaranteed executable, but improves diff quality.
    """
    if "NEW_LINE" not in code and "INDENT" not in code and "DEDENT" not in code:
        return code

    toks = code.split()
    lines: List[str] = []
    cur: List[str] = []
    indent = 0

    def flush():
        nonlocal cur
        if cur:
            line = " ".join(cur)
            # Clean common spacing.
            line = re.sub(r"\s+([()\[\]{},.:])", r"\1", line)
            line = re.sub(r"([(\[\{])\s+", r"\1", line)
            line = re.sub(r"\s+([+\-*/%<>=!]=?)\s+", r" \1 ", line)
            line = re.sub(r"\s+", " ", line).strip()
            lines.append("    " * indent + line)
            cur = []

    for tok in toks:
        if tok == "NEW_LINE":
            flush()
        elif tok == "INDENT":
            flush()
            indent += 1
        elif tok == "DEDENT":
            flush()
            indent = max(0, indent - 1)
        else:
            cur.append(tok)
    flush()
    return "\n".join(lines)


def canonical_code_for_diff(row: Dict[str, Any]) -> str:
    code = row_code(row)
    if row.get("dataset") == "fixeval" or "NEW_LINE" in code:
        return detokenize_fixeval_like(code)
    return code


# =============================================================================
# Pair construction
# =============================================================================

def build_pairs(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Return pair records:
      {
        pair_graph_id,
        pair_source,
        candidate_row,
        reference_row,
        candidate_role,
        reference_role
      }

    Pair sources:
      - apps_mutant_vs_reference:
          pair_id shared by apps reference and apps_mutant row
      - fixeval_buggy_fixed:
          pair_id shared by buggy/fixed rows
      - code_contests_incorrect_correct:
          same problem_id: pair incorrect human solution with accepted solution
    """
    diag: Dict[str, Any] = {}
    pairs: List[Dict[str, Any]] = []

    # Group by pair_id and problem.
    by_pair_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_dataset_problem: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        pid = str(r.get("pair_id", "") or "")
        if pid:
            by_pair_id[pid].append(r)
        by_dataset_problem[(str(r.get("dataset", "")), str(r.get("problem_id", "")))].append(r)

    # 1) APPS mutant vs reference, by pair_id.
    apps_pair_count = 0
    for pid, items in by_pair_id.items():
        apps = [r for r in items if r.get("dataset") == "apps" and is_high(r)]
        muts = [r for r in items if r.get("dataset") == "apps_mutant" and is_low(r)]
        if not apps or not muts:
            continue

        for ref in apps[:MAX_APPS_PAIRS_PER_PROBLEM]:
            for mut in muts[:MAX_APPS_PAIRS_PER_PROBLEM]:
                if apps_pair_count >= MAX_APPS_PAIRS_PER_PROBLEM * len(by_pair_id):
                    pass
                pair_base = f"apps_pair::{pid}::{stable_hash(mut.get('sample_id','') + ref.get('sample_id',''), 8)}"
                pairs.append({
                    "pair_graph_id": pair_base + "::candidate_mutant",
                    "pair_source": "apps_mutant_vs_reference",
                    "candidate_row": mut,
                    "reference_row": ref,
                    "candidate_role": "mutated_candidate",
                    "reference_role": "reference_solution",
                })
                if BIDIRECTIONAL_PAIRS:
                    pairs.append({
                        "pair_graph_id": pair_base + "::candidate_reference",
                        "pair_source": "apps_mutant_vs_reference",
                        "candidate_row": ref,
                        "reference_row": mut,
                        "candidate_role": "reference_solution",
                        "reference_role": "mutated_counterpart",
                    })
                apps_pair_count += 1
                break

    # 2) FixEval buggy/fixed, by pair_id.
    fix_pairs_seen = 0
    for pid, items in by_pair_id.items():
        fix_items = [r for r in items if r.get("dataset") == "fixeval"]
        if not fix_items:
            continue
        buggy = [r for r in fix_items if str(r.get("failure_type", "")) == "buggy_source" or str(r.get("verdict", "")) == "buggy_source"]
        fixed = [r for r in fix_items if str(r.get("failure_type", "")) == "fixed" or str(r.get("verdict", "")) == "fixed_target"]
        if not buggy or not fixed:
            continue
        b = buggy[0]
        f = fixed[0]
        pair_base = f"fixeval_pair::{pid}::{stable_hash(b.get('sample_id','') + f.get('sample_id',''), 8)}"
        pairs.append({
            "pair_graph_id": pair_base + "::candidate_buggy",
            "pair_source": "fixeval_buggy_fixed",
            "candidate_row": b,
            "reference_row": f,
            "candidate_role": "buggy_candidate",
            "reference_role": "fixed_reference",
        })
        if BIDIRECTIONAL_PAIRS:
            pairs.append({
                "pair_graph_id": pair_base + "::candidate_fixed",
                "pair_source": "fixeval_buggy_fixed",
                "candidate_row": f,
                "reference_row": b,
                "candidate_role": "fixed_candidate",
                "reference_role": "buggy_counterpart",
            })
        fix_pairs_seen += 1
        if fix_pairs_seen >= MAX_FIXEVAL_PAIRS:
            break

    # 3) CodeContests incorrect vs correct, by problem_id.
    cc_pairs = 0
    cc_groups = defaultdict(list)
    for r in rows:
        if r.get("dataset") == "code_contests":
            cc_groups[str(r.get("problem_id", ""))].append(r)

    for prob, items in cc_groups.items():
        correct = [r for r in items if is_high(r)]
        incorrect = [r for r in items if is_low(r)]
        if not correct or not incorrect:
            continue
        k = 0
        for inc in incorrect:
            ref = correct[k % len(correct)]
            pair_base = f"cc_pair::{prob}::{stable_hash(inc.get('sample_id','') + ref.get('sample_id',''), 8)}"
            pairs.append({
                "pair_graph_id": pair_base + "::candidate_incorrect",
                "pair_source": "code_contests_incorrect_correct",
                "candidate_row": inc,
                "reference_row": ref,
                "candidate_role": "incorrect_candidate",
                "reference_role": "accepted_reference",
            })
            if BIDIRECTIONAL_PAIRS:
                pairs.append({
                    "pair_graph_id": pair_base + "::candidate_correct",
                    "pair_source": "code_contests_incorrect_correct",
                    "candidate_row": ref,
                    "reference_row": inc,
                    "candidate_role": "accepted_candidate",
                    "reference_role": "incorrect_counterpart",
                })
            k += 1
            cc_pairs += 1
            if k >= MAX_CODE_CONTESTS_PAIRS_PER_PROBLEM:
                break

    # Dedup by pair_graph_id.
    dedup = {}
    for p in pairs:
        dedup[p["pair_graph_id"]] = p
    pairs = list(dedup.values())

    # Deterministic ordering.
    pairs.sort(key=lambda p: p["pair_graph_id"])

    if LIMIT_PAIRS and LIMIT_PAIRS > 0:
        pairs = pairs[:LIMIT_PAIRS]

    diag = {
        "input_rows": len(rows),
        "pair_id_groups": len(by_pair_id),
        "dataset_problem_groups": len(by_dataset_problem),
        "num_pairs": len(pairs),
        "pair_source_counts": dict(Counter(p["pair_source"] for p in pairs)),
        "candidate_role_counts": dict(Counter(p["candidate_role"] for p in pairs)),
        "bidirectional_pairs": BIDIRECTIONAL_PAIRS,
        "limit_pairs": LIMIT_PAIRS,
    }
    return pairs, diag


# =============================================================================
# Feature builders
# =============================================================================

def parse_python_ast_stats(code: str) -> Dict[str, int]:
    try:
        tree = ast.parse(code)
    except Exception:
        return {
            "syntax_ok": 0,
            "ast_nodes": 0,
            "ast_functions": 0,
            "ast_classes": 0,
            "ast_loops": 0,
            "ast_ifs": 0,
            "ast_returns": 0,
            "ast_calls": 0,
            "ast_assigns": 0,
        }
    stats = Counter(type(n).__name__ for n in ast.walk(tree))
    return {
        "syntax_ok": 1,
        "ast_nodes": sum(stats.values()),
        "ast_functions": stats.get("FunctionDef", 0) + stats.get("AsyncFunctionDef", 0),
        "ast_classes": stats.get("ClassDef", 0),
        "ast_loops": stats.get("For", 0) + stats.get("While", 0) + stats.get("AsyncFor", 0),
        "ast_ifs": stats.get("If", 0),
        "ast_returns": stats.get("Return", 0),
        "ast_calls": stats.get("Call", 0),
        "ast_assigns": stats.get("Assign", 0) + stats.get("AnnAssign", 0) + stats.get("AugAssign", 0),
    }


def spec_features(pair: Dict[str, Any]) -> List[float]:
    cand = pair["candidate_row"]
    ref = pair["reference_row"]
    q = row_question(cand) or row_question(ref)
    lower = q.lower()
    tokens = tokenize_rough(q)

    feats = [
        norm_log(len(q), 12),
        norm_log(len(tokens), 10),
        norm_log(q.count("\n"), 8),
        has(r"input|stdin|-----input-----", lower),
        has(r"output|stdout|-----output-----", lower),
        has(r"constraints|constraint|1\s*<=|≤|maximum|minimum", lower),
        has(r"sample input|example input|examples", lower),
        has(r"multiple test cases|test cases|each case", lower),
        has(r"time limit|memory limit", lower),
        has(r"return any|any valid|any string|any array", lower),
        has(r"graph|tree|shortest path|dfs|bfs", lower),
        has(r"dynamic programming|dp", lower),
        has(r"sort|sorted|order", lower),
        has(r"binary search|two pointers", lower),
        has(r"string|substring|palindrome", lower),
        has(r"array|sequence|list", lower),
        has(r"integer|number|sum|count", lower),
    ]

    task_style = str(cand.get("task_style") or ref.get("task_style") or "unknown")
    feats += one_hot(TASK_STYLE_MAP.get(task_style, 0), 6)

    out_policy = str(cand.get("output_policy") or ref.get("output_policy") or "no_tests")
    feats += one_hot(OUTPUT_POLICY_MAP.get(out_policy, 0), 3)

    # Pair source, not dataset source. This is less shortcut-prone than dataset id and
    # is needed because graph topology differs by pair construction.
    feats += one_hot(PAIR_SOURCE_MAP.get(pair.get("pair_source", "unknown"), 3), 4)

    return pad(feats, SPEC_FEAT_DIM)


def code_features(row: Dict[str, Any]) -> List[float]:
    code = canonical_code_for_diff(row)
    lower = code.lower()
    tokens = tokenize_rough(code)
    lines = code.splitlines()
    nonempty = [x for x in lines if x.strip()]
    lang = normalized_language(row.get("language", "unknown"))
    lang_idx = LANG_MAP.get(lang, 0)

    py_ast = parse_python_ast_stats(code) if lang_idx == 1 or "def " in code or "import " in code else {
        "syntax_ok": 0,
        "ast_nodes": 0,
        "ast_functions": 0,
        "ast_classes": 0,
        "ast_loops": 0,
        "ast_ifs": 0,
        "ast_returns": 0,
        "ast_calls": 0,
        "ast_assigns": 0,
    }

    feats = [
        norm_log(len(code), 12),
        norm_log(len(tokens), 10),
        norm_log(len(lines), 8),
        norm_log(len(nonempty), 8),
        clamp(sum(len(x) for x in nonempty) / max(1, len(nonempty)) / 120.0),
        norm_log(count_regex(r"\bdef\s+\w+", code), 4),
        norm_log(count_regex(r"\bclass\s+\w+", code), 4),
        norm_log(count_regex(r"\bfor\b", code), 4),
        norm_log(count_regex(r"\bwhile\b", code), 4),
        norm_log(count_regex(r"\bif\b", code), 4),
        norm_log(count_regex(r"\belse\b|\belif\b", code), 4),
        norm_log(count_regex(r"\breturn\b", code), 4),
        norm_log(count_regex(r"\btry\b|\bexcept\b", code), 3),
        norm_log(count_regex(r"\bimport\b|#include|using namespace", code), 4),
        norm_log(count_regex(r"\binput\s*\(|sys\.stdin|readline|cin\s*>>|Scanner|BufferedReader", code), 4),
        norm_log(count_regex(r"\bprint\s*\(|cout\s*<<|System\.out", code), 4),
        norm_log(count_regex(r"\bsort\s*\(|sorted\s*\(|\.sort\s*\(|reverse\s*\(", code), 3),
        norm_log(count_regex(r"\bset\s*\(|unordered_set|HashSet", code), 3),
        norm_log(count_regex(r"\bdict\s*\(|defaultdict|map<|unordered_map|HashMap", code), 3),
        norm_log(count_regex(r"\bmax\s*\(|\bmin\s*\(", code), 3),
        norm_log(count_regex(r"\brange\s*\(|len\s*\(", code), 3),
        norm_log(count_regex(r"\bint\s*\(|long long|Integer|Long", code), 3),
        norm_log(count_regex(r"\bfloat\s*\(|double", code), 3),
        has(r"random|rand\(|shuffle", lower),
        has(r"eval\s*\(|exec\s*\(", lower),
        has(r"nonexistent_module|todo|pass\s*$", lower),
        has(r"input\(\)\.split|map\(int|sys\.stdin", lower),
        has(r"int main|#include", lower),
        has(r"public class|static void main", lower),
        float(py_ast["syntax_ok"]),
        norm_log(py_ast["ast_nodes"], 8),
        norm_log(py_ast["ast_functions"], 4),
        norm_log(py_ast["ast_classes"], 3),
        norm_log(py_ast["ast_loops"], 4),
        norm_log(py_ast["ast_ifs"], 4),
        norm_log(py_ast["ast_returns"], 4),
        norm_log(py_ast["ast_calls"], 5),
        norm_log(py_ast["ast_assigns"], 5),
    ]

    feats += one_hot(lang_idx, 6)

    # More semantic/static features.
    feats += [
        norm_log(count_regex(r"\+", code), 4),
        norm_log(count_regex(r"-", code), 4),
        norm_log(count_regex(r"\*", code), 4),
        norm_log(count_regex(r"/|//|%", code), 4),
        norm_log(count_regex(r"==|!=", code), 4),
        norm_log(count_regex(r"<=|>=|<|>", code), 4),
        norm_log(count_regex(r"\band\b|\bor\b|&&|\|\|", code), 4),
        norm_log(count_regex(r"\bbreak\b|\bcontinue\b", code), 3),
        norm_log(count_regex(r"\bappend\b|push_back|add\(", code), 3),
        norm_log(count_regex(r"\bpop\b|erase|remove", code), 3),
        norm_log(count_regex(r"\[.*\]", code), 4),
        norm_log(count_regex(r"\{.*\}", code), 4),
        has(r"return\s+0\b|return\s+false\b|return\s+none\b", lower),
        has(r"while\s+true|for\s*\(\s*;\s*;", lower),
    ]

    return pad(feats, CODE_FEAT_DIM)


def test_features(test: Dict[str, Any], index: int) -> List[float]:
    inp = str(test.get("input", ""))
    out = str(test.get("expected_output", ""))
    feats = [
        norm_log(index + 1, 3),
        norm_log(len(inp), 10),
        norm_log(len(out), 10),
        norm_log(inp.count("\n") + 1, 6),
        norm_log(out.count("\n") + 1, 6),
        norm_log(len(re.findall(r"-?\d+", inp)), 6),
        norm_log(len(re.findall(r"-?\d+", out)), 6),
        norm_log(len(re.findall(r"[A-Za-z]+", inp)), 6),
        norm_log(len(re.findall(r"[A-Za-z]+", out)), 6),
        has(r"\n", inp),
        has(r"\n", out),
        has(r"-\d+", inp),
        has(r"\d{6,}", inp),
        has(r"\[|\]|\{|\}", inp),
        has(r"\[|\]|\{|\}", out),
        has(r"YES|NO|Yes|No|true|false", out),
        has(r"\s$", out),
        1.0 if inp.strip() else 0.0,
        1.0 if out.strip() else 0.0,
    ]
    return pad(feats, TEST_FEAT_DIM)


def line_diff_stats(candidate: str, reference: str) -> Dict[str, Any]:
    cand_lines = candidate.splitlines()
    ref_lines = reference.splitlines()
    sm = difflib.SequenceMatcher(None, ref_lines, cand_lines)
    added = removed = replaced = equal = 0
    diff_ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            equal += (i2 - i1)
        elif tag == "insert":
            added += (j2 - j1)
        elif tag == "delete":
            removed += (i2 - i1)
        elif tag == "replace":
            replaced += max(i2 - i1, j2 - j1)
        diff_ops.append((tag, i1, i2, j1, j2))

    ratio = sm.ratio()
    return {
        "line_added": added,
        "line_removed": removed,
        "line_replaced": replaced,
        "line_equal": equal,
        "line_ratio": ratio,
        "ref_lines": len(ref_lines),
        "cand_lines": len(cand_lines),
        "diff_ops": diff_ops,
    }


def token_diff_stats(candidate: str, reference: str) -> Dict[str, Any]:
    cand_tok = tokenize_rough(candidate)
    ref_tok = tokenize_rough(reference)
    sm = difflib.SequenceMatcher(None, ref_tok, cand_tok)
    added = removed = replaced = equal = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            equal += (i2 - i1)
        elif tag == "insert":
            added += (j2 - j1)
        elif tag == "delete":
            removed += (i2 - i1)
        elif tag == "replace":
            replaced += max(i2 - i1, j2 - j1)
    return {
        "tok_added": added,
        "tok_removed": removed,
        "tok_replaced": replaced,
        "tok_equal": equal,
        "tok_ratio": sm.ratio(),
        "ref_tok": len(ref_tok),
        "cand_tok": len(cand_tok),
        "ref_tokens": ref_tok,
        "cand_tokens": cand_tok,
    }


def token_counts(tokens: List[str]) -> Counter:
    return Counter(tokens)


def operator_delta_features(candidate: str, reference: str) -> Dict[str, float]:
    cand_tok = tokenize_rough(candidate)
    ref_tok = tokenize_rough(reference)
    c = token_counts(cand_tok)
    r = token_counts(ref_tok)

    def delta(tok: str) -> float:
        return float(c.get(tok, 0) - r.get(tok, 0))

    def changed(tok: str) -> float:
        return 1.0 if c.get(tok, 0) != r.get(tok, 0) else 0.0

    ops = ["+", "-", "*", "/", "//", "%", "==", "!=", "<", ">", "<=", ">="]
    out = {}
    for op in ops:
        out[f"delta_{op}"] = delta(op)
        out[f"changed_{op}"] = changed(op)

    # Pattern-level changes.
    out["plus_minus_imbalance"] = abs(delta("+")) + abs(delta("-"))
    out["comparison_imbalance"] = sum(abs(delta(op)) for op in ["==", "!=", "<", ">", "<=", ">="])
    out["mul_div_mod_imbalance"] = sum(abs(delta(op)) for op in ["*", "/", "//", "%"])
    out["boundary_op_changed"] = max(changed("<"), changed(">"), changed("<="), changed(">="))
    out["equality_op_changed"] = max(changed("=="), changed("!="))
    return out


def semantic_delta_stats(candidate: str, reference: str) -> Dict[str, Any]:
    op = operator_delta_features(candidate, reference)

    cand_lower = candidate.lower()
    ref_lower = reference.lower()

    def cnt(p: str, s: str) -> int:
        return count_regex(p, s)

    stats = {
        **op,
        "return_count_delta": cnt(r"\breturn\b", candidate) - cnt(r"\breturn\b", reference),
        "return_zero_added": 1.0 if has(r"return\s+0\b|return\s+false\b|return\s+none\b", cand_lower) and not has(r"return\s+0\b|return\s+false\b|return\s+none\b", ref_lower) else 0.0,
        "sort_changed": 1.0 if cnt(r"sort|sorted|reverse", candidate) != cnt(r"sort|sorted|reverse", reference) else 0.0,
        "loop_count_delta": cnt(r"\bfor\b|\bwhile\b", candidate) - cnt(r"\bfor\b|\bwhile\b", reference),
        "if_count_delta": cnt(r"\bif\b|\belif\b|\belse\b", candidate) - cnt(r"\bif\b|\belif\b|\belse\b", reference),
        "io_count_delta": cnt(r"input\s*\(|sys\.stdin|cin\s*>>|Scanner|BufferedReader", candidate) - cnt(r"input\s*\(|sys\.stdin|cin\s*>>|Scanner|BufferedReader", reference),
        "print_count_delta": cnt(r"print\s*\(|cout\s*<<|System\.out", candidate) - cnt(r"print\s*\(|cout\s*<<|System\.out", reference),
        "exception_count_delta": cnt(r"\btry\b|\bexcept\b|\bcatch\b", candidate) - cnt(r"\btry\b|\bexcept\b|\bcatch\b", reference),
        "random_added": 1.0 if has(r"random|rand\(|shuffle", cand_lower) and not has(r"random|rand\(|shuffle", ref_lower) else 0.0,
        "danger_eval_added": 1.0 if has(r"eval\s*\(|exec\s*\(", cand_lower) and not has(r"eval\s*\(|exec\s*\(", ref_lower) else 0.0,
    }

    # Rough AST delta for Python-like code.
    ca = parse_python_ast_stats(candidate)
    ra = parse_python_ast_stats(reference)
    for k in ["syntax_ok", "ast_nodes", "ast_functions", "ast_classes", "ast_loops", "ast_ifs", "ast_returns", "ast_calls", "ast_assigns"]:
        stats[f"delta_{k}"] = ca.get(k, 0) - ra.get(k, 0)

    return stats


def diff_features(candidate: str, reference: str) -> List[float]:
    ld = line_diff_stats(candidate, reference)
    td = token_diff_stats(candidate, reference)
    op = operator_delta_features(candidate, reference)

    feats = [
        norm_log(ld["line_added"], 5),
        norm_log(ld["line_removed"], 5),
        norm_log(ld["line_replaced"], 5),
        norm_log(ld["line_equal"], 8),
        1.0 - float(ld["line_ratio"]),
        norm_log(ld["ref_lines"], 8),
        norm_log(ld["cand_lines"], 8),
        clamp(abs(ld["cand_lines"] - ld["ref_lines"]) / max(1, ld["ref_lines"], ld["cand_lines"])),

        norm_log(td["tok_added"], 6),
        norm_log(td["tok_removed"], 6),
        norm_log(td["tok_replaced"], 6),
        norm_log(td["tok_equal"], 9),
        1.0 - float(td["tok_ratio"]),
        norm_log(td["ref_tok"], 9),
        norm_log(td["cand_tok"], 9),
        clamp(abs(td["cand_tok"] - td["ref_tok"]) / max(1, td["ref_tok"], td["cand_tok"])),

        norm_log(abs(op["delta_+"]), 3),
        norm_log(abs(op["delta_-"]), 3),
        norm_log(abs(op["delta_*"]), 3),
        norm_log(abs(op["delta_/"]) + abs(op["delta_//"]) + abs(op["delta_%"]), 3),
        norm_log(abs(op["delta_=="]) + abs(op["delta_!="]), 3),
    ]

    feats += [
        norm_log(abs(op["delta_<"]) + abs(op["delta_>"]) + abs(op["delta_<="]) + abs(op["delta_>="]), 3),
        float(op["boundary_op_changed"]),
        float(op["equality_op_changed"]),
        norm_log(float(op["plus_minus_imbalance"]), 3),
        norm_log(float(op["comparison_imbalance"]), 3),
        norm_log(float(op["mul_div_mod_imbalance"]), 3),
    ]

    # Similarity buckets.
    ratio = float(td["tok_ratio"])
    feats += [
        1.0 if ratio > 0.95 else 0.0,
        1.0 if 0.80 < ratio <= 0.95 else 0.0,
        1.0 if 0.50 < ratio <= 0.80 else 0.0,
        1.0 if ratio <= 0.50 else 0.0,
    ]

    return pad(feats, DIFF_FEAT_DIM)


def semantic_delta_features(candidate: str, reference: str) -> List[float]:
    sd = semantic_delta_stats(candidate, reference)

    def val(k: str) -> float:
        return float(sd.get(k, 0.0))

    feats = [
        norm_log(abs(val("delta_+")), 3),
        norm_log(abs(val("delta_-")), 3),
        norm_log(abs(val("delta_*")), 3),
        norm_log(abs(val("delta_/")) + abs(val("delta_//")) + abs(val("delta_%")), 3),
        norm_log(abs(val("delta_==")) + abs(val("delta_!=")), 3),
        norm_log(abs(val("delta_<")) + abs(val("delta_>")) + abs(val("delta_<=")) + abs(val("delta_>=")), 3),
        clamp(val("boundary_op_changed")),
        clamp(val("equality_op_changed")),
        norm_log(abs(val("return_count_delta")), 3),
        clamp(val("return_zero_added")),
        clamp(val("sort_changed")),
        norm_log(abs(val("loop_count_delta")), 3),
        norm_log(abs(val("if_count_delta")), 3),
        norm_log(abs(val("io_count_delta")), 3),
        norm_log(abs(val("print_count_delta")), 3),
        norm_log(abs(val("exception_count_delta")), 3),
        clamp(val("random_added")),
        clamp(val("danger_eval_added")),

        # AST deltas.
        clamp(1.0 if val("delta_syntax_ok") != 0 else 0.0),
        norm_log(abs(val("delta_ast_nodes")), 8),
        norm_log(abs(val("delta_ast_functions")), 3),
        norm_log(abs(val("delta_ast_classes")), 3),
        norm_log(abs(val("delta_ast_loops")), 3),
        norm_log(abs(val("delta_ast_ifs")), 3),
        norm_log(abs(val("delta_ast_returns")), 3),
        norm_log(abs(val("delta_ast_calls")), 4),
        norm_log(abs(val("delta_ast_assigns")), 4),
    ]

    # Directional indicators. These do not use label; only candidate-reference direction.
    feats += [
        1.0 if val("delta_+") > 0 else 0.0,
        1.0 if val("delta_+") < 0 else 0.0,
        1.0 if val("delta_-") > 0 else 0.0,
        1.0 if val("delta_-") < 0 else 0.0,
        1.0 if val("return_count_delta") > 0 else 0.0,
        1.0 if val("return_count_delta") < 0 else 0.0,
        1.0 if val("loop_count_delta") > 0 else 0.0,
        1.0 if val("loop_count_delta") < 0 else 0.0,
    ]

    return pad(feats, SEM_DELTA_FEAT_DIM)


def evidence_features(pair: Dict[str, Any]) -> List[float]:
    cand = pair["candidate_row"]
    ref = pair["reference_row"]
    tests = safe_tests(cand) or safe_tests(ref)
    source = pair.get("pair_source", "unknown")

    # No oracle label flags. This node tells what non-oracle evidence exists.
    feats = [
        1.0 if tests else 0.0,
        norm_log(len(tests), 4),
        1.0 if cand.get("pair_id") else 0.0,
        1.0 if ref.get("pair_id") else 0.0,
        1.0 if source == "apps_mutant_vs_reference" else 0.0,
        1.0 if source == "fixeval_buggy_fixed" else 0.0,
        1.0 if source == "code_contests_incorrect_correct" else 0.0,
        1.0 if cand.get("output_policy") == "non_unique_or_property_based" or ref.get("output_policy") == "non_unique_or_property_based" else 0.0,
        1.0 if cand.get("output_policy") == "exact_or_sample_io" or ref.get("output_policy") == "exact_or_sample_io" else 0.0,
        1.0 if cand.get("output_policy") == "no_tests" and ref.get("output_policy") == "no_tests" else 0.0,
    ]
    # Candidate/reference split consistency, length relation.
    ccode = canonical_code_for_diff(cand)
    rcode = canonical_code_for_diff(ref)
    feats += [
        norm_log(abs(len(ccode) - len(rcode)), 10),
        clamp(len(ccode) / max(1, len(rcode), len(ccode))),
    ]
    return pad(feats, EVIDENCE_FEAT_DIM)


def dimension_features(name: str) -> List[float]:
    idx = DIMENSION_NODE_MAP[name]
    feats = one_hot(idx, 2)
    if name == "Correctness Verification":
        feats += [1.0, 0.0, 1.0, 1.0]
    else:
        feats += [0.0, 1.0, 1.0, 1.0]
    return pad(feats, DIMENSION_FEAT_DIM)


# =============================================================================
# Graph builder
# =============================================================================

def build_pair_graph(pair: Dict[str, Any], idx: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cand = pair["candidate_row"]
    ref = pair["reference_row"]
    graph_id = pair["pair_graph_id"]
    split = split_by_pair(cand, ref)

    ccode = canonical_code_for_diff(cand)
    rcode = canonical_code_for_diff(ref)
    tests = safe_tests(cand) or safe_tests(ref)

    spec_x = torch.tensor([spec_features(pair)], dtype=torch.float32)
    cand_x = torch.tensor([code_features(cand)], dtype=torch.float32)
    ref_x = torch.tensor([code_features(ref)], dtype=torch.float32)
    diff_x = torch.tensor([diff_features(ccode, rcode)], dtype=torch.float32)
    sem_x = torch.tensor([semantic_delta_features(ccode, rcode)], dtype=torch.float32)
    if tests:
        test_x = torch.tensor([test_features(t, i) for i, t in enumerate(tests[:MAX_TEST_NODES])], dtype=torch.float32)
    else:
        test_x = torch.empty((0, TEST_FEAT_DIM), dtype=torch.float32)
    evidence_x = torch.tensor([evidence_features(pair)], dtype=torch.float32)
    dimension_names = ["Correctness Verification", "Robustness Validation"]
    dimension_x = torch.tensor([dimension_features(n) for n in dimension_names], dtype=torch.float32)

    edge_indices: Dict[Tuple[str, str, str], torch.Tensor] = {}

    # spec-code/reference
    edge_indices[("spec", "specifies", "candidate_code")] = edge_index([0], [0])
    edge_indices[("candidate_code", "implements", "spec")] = edge_index([0], [0])
    edge_indices[("spec", "specifies_reference", "reference_code")] = edge_index([0], [0])
    edge_indices[("reference_code", "reference_for", "spec")] = edge_index([0], [0])

    # contrast edges
    edge_indices[("candidate_code", "contrasts_with", "reference_code")] = edge_index([0], [0])
    edge_indices[("reference_code", "contrasts_with", "candidate_code")] = edge_index([0], [0])

    # diff / semantic delta
    edge_indices[("candidate_code", "has_diff", "diff_hunk")] = edge_index([0], [0])
    edge_indices[("reference_code", "has_diff", "diff_hunk")] = edge_index([0], [0])
    edge_indices[("diff_hunk", "induces", "semantic_delta")] = edge_index([0], [0])
    edge_indices[("semantic_delta", "summarizes", "diff_hunk")] = edge_index([0], [0])

    # tests
    if tests:
        t_ids = list(range(len(tests[:MAX_TEST_NODES])))
        edge_indices[("spec", "has_test", "test")] = edge_index([0] * len(t_ids), t_ids)
        edge_indices[("test", "tests_candidate", "candidate_code")] = edge_index(t_ids, [0] * len(t_ids))
        edge_indices[("test", "tests_reference", "reference_code")] = edge_index(t_ids, [0] * len(t_ids))
        edge_indices[("candidate_code", "tested_by", "test")] = edge_index([0] * len(t_ids), t_ids)
    else:
        edge_indices[("spec", "has_test", "test")] = edge_index([], [])
        edge_indices[("test", "tests_candidate", "candidate_code")] = edge_index([], [])
        edge_indices[("test", "tests_reference", "reference_code")] = edge_index([], [])
        edge_indices[("candidate_code", "tested_by", "test")] = edge_index([], [])

    # evidence / dimensions
    edge_indices[("candidate_code", "has_evidence", "evidence")] = edge_index([0], [0])
    edge_indices[("reference_code", "has_evidence", "evidence")] = edge_index([0], [0])
    edge_indices[("diff_hunk", "has_evidence", "evidence")] = edge_index([0], [0])
    edge_indices[("semantic_delta", "evidence_for", "dimension")] = edge_index([0, 0], [0, 1])
    edge_indices[("evidence", "evidence_for", "dimension")] = edge_index([0, 0], [0, 1])
    edge_indices[("dimension", "constrains", "candidate_code")] = edge_index([0, 1], [0, 0])

    correctness_label = CORRECTNESS_MAP.get(str(cand.get("correctness_band", "low")), 0)
    robustness_label = ROBUSTNESS_MAP.get(str(cand.get("robustness_band", "mid")), 1)

    graph = {
        "graph_id": graph_id,
        "sample_id": str(cand.get("sample_id", "")),
        "reference_sample_id": str(ref.get("sample_id", "")),
        "problem_id": str(cand.get("problem_id", ref.get("problem_id", ""))),
        "pair_id": str(cand.get("pair_id", ref.get("pair_id", ""))),
        "pair_source": pair.get("pair_source", "unknown"),
        "split": split,
        "node_features": {
            "spec": spec_x,
            "candidate_code": cand_x,
            "reference_code": ref_x,
            "diff_hunk": diff_x,
            "semantic_delta": sem_x,
            "test": test_x,
            "evidence": evidence_x,
            "dimension": dimension_x,
        },
        "edge_index": edge_indices,
        "labels": {
            "correctness_label": torch.tensor(correctness_label, dtype=torch.long),
            "robustness_label": torch.tensor(robustness_label, dtype=torch.long),
            "correctness_band": str(cand.get("correctness_band", "")),
            "robustness_band": str(cand.get("robustness_band", "")),
            "failure_type": str(cand.get("failure_type", "")),
            "evidence_level": str(cand.get("evidence_level", "")),
            "verdict": str(cand.get("verdict", "")),
        },
        "metadata": {
            "candidate_role": pair.get("candidate_role", ""),
            "reference_role": pair.get("reference_role", ""),
            "candidate_dataset": str(cand.get("dataset", "")),
            "reference_dataset": str(ref.get("dataset", "")),
            "candidate_task_style": str(cand.get("task_style", "")),
            "reference_task_style": str(ref.get("task_style", "")),
            "candidate_language": str(cand.get("language", "")),
            "reference_language": str(ref.get("language", "")),
            "output_policy": str(cand.get("output_policy", ref.get("output_policy", ""))),
            "source_file": str(cand.get("source_file", "")),
            "reference_source_file": str(ref.get("source_file", "")),
            "num_tests": len(tests),
            "dimension_names": dimension_names,
            "question_preview": trunc(cand.get("question", ref.get("question", "")), 500),
            "candidate_code_preview": trunc(ccode, 500),
            "reference_code_preview": trunc(rcode, 500),
        },
    }

    ld = line_diff_stats(ccode, rcode)
    td = token_diff_stats(ccode, rcode)
    sd = semantic_delta_stats(ccode, rcode)

    audit = {
        "graph_id": graph_id,
        "sample_id": str(cand.get("sample_id", "")),
        "reference_sample_id": str(ref.get("sample_id", "")),
        "problem_id": str(cand.get("problem_id", ref.get("problem_id", ""))),
        "pair_id": str(cand.get("pair_id", ref.get("pair_id", ""))),
        "split": split,
        "pair_source": pair.get("pair_source", "unknown"),
        "candidate_role": pair.get("candidate_role", ""),
        "reference_role": pair.get("reference_role", ""),
        "candidate_dataset": str(cand.get("dataset", "")),
        "reference_dataset": str(ref.get("dataset", "")),
        "correctness_band": str(cand.get("correctness_band", "")),
        "robustness_band": str(cand.get("robustness_band", "")),
        "failure_type": str(cand.get("failure_type", "")),
        "evidence_level": str(cand.get("evidence_level", "")),
        "candidate_task_style": str(cand.get("task_style", "")),
        "candidate_language": str(cand.get("language", "")),
        "output_policy": str(cand.get("output_policy", "")),
        "num_tests": len(tests),
        "candidate_code_chars": len(ccode),
        "reference_code_chars": len(rcode),
        "line_ratio": ld["line_ratio"],
        "tok_ratio": td["tok_ratio"],
        "line_added": ld["line_added"],
        "line_removed": ld["line_removed"],
        "line_replaced": ld["line_replaced"],
        "tok_added": td["tok_added"],
        "tok_removed": td["tok_removed"],
        "tok_replaced": td["tok_replaced"],
        "boundary_op_changed": sd.get("boundary_op_changed", 0.0),
        "equality_op_changed": sd.get("equality_op_changed", 0.0),
        "return_zero_added": sd.get("return_zero_added", 0.0),
        "sort_changed": sd.get("sort_changed", 0.0),
        "num_node_types": len(graph["node_features"]),
        "num_edge_types": len(edge_indices),
        "num_edges_total": int(sum(e.shape[1] for e in edge_indices.values())),
    }

    pair_manifest = {
        "graph_id": graph_id,
        "pair_source": pair.get("pair_source", "unknown"),
        "split": split,
        "candidate": {
            "sample_id": str(cand.get("sample_id", "")),
            "dataset": str(cand.get("dataset", "")),
            "role": pair.get("candidate_role", ""),
            "correctness_band": str(cand.get("correctness_band", "")),
            "robustness_band": str(cand.get("robustness_band", "")),
            "failure_type": str(cand.get("failure_type", "")),
            "code_preview": trunc(ccode, 800),
        },
        "reference": {
            "sample_id": str(ref.get("sample_id", "")),
            "dataset": str(ref.get("dataset", "")),
            "role": pair.get("reference_role", ""),
            "correctness_band": str(ref.get("correctness_band", "")),
            "robustness_band": str(ref.get("robustness_band", "")),
            "failure_type": str(ref.get("failure_type", "")),
            "code_preview": trunc(rcode, 800),
        },
        "diff_audit": {k: v for k, v in audit.items() if k in [
            "line_ratio", "tok_ratio", "line_added", "line_removed", "line_replaced",
            "tok_added", "tok_removed", "tok_replaced", "boundary_op_changed",
            "equality_op_changed", "return_zero_added", "sort_changed"
        ]},
    }

    return graph, audit, pair_manifest


# =============================================================================
# Summary / IO
# =============================================================================

def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def write_audit_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def tensor_shape_dict(graph: Dict[str, Any]) -> Dict[str, Any]:
    return {k: list(v.shape) for k, v in graph["node_features"].items()}


def graph_edge_shape_dict(graph: Dict[str, Any]) -> Dict[str, Any]:
    return {"|".join(k): list(v.shape) for k, v in graph["edge_index"].items()}


def summarize(audits: List[Dict[str, Any]], pair_diag: Dict[str, Any], manifest_path: Path) -> Dict[str, Any]:
    def c(key: str) -> Dict[str, int]:
        return dict(Counter(str(a.get(key, "")) for a in audits))

    node_stats = {}
    for key in [
        "num_tests", "candidate_code_chars", "reference_code_chars", "line_ratio",
        "tok_ratio", "line_added", "line_removed", "line_replaced", "tok_added",
        "tok_removed", "tok_replaced", "num_edges_total"
    ]:
        vals = [float(a.get(key, 0.0)) for a in audits]
        node_stats[key] = {
            "min": min(vals) if vals else 0,
            "mean": statistics.mean(vals) if vals else 0,
            "median": statistics.median(vals) if vals else 0,
            "max": max(vals) if vals else 0,
        }

    group_to_splits = defaultdict(set)
    for a in audits:
        # Use pair source + problem id to test leakage.
        group = f"{a.get('pair_source','')}::{a.get('problem_id','')}"
        group_to_splits[group].add(a.get("split", ""))
    leaking = {g: sorted(list(s)) for g, s in group_to_splits.items() if len(s) > 1}

    summary = {
        "ok": True,
        "manifest_path": str(manifest_path),
        "out_dir": str(OUT_DIR),
        "num_graphs": len(audits),
        "split_counts": c("split"),
        "pair_source_counts": c("pair_source"),
        "candidate_role_counts": c("candidate_role"),
        "candidate_dataset_counts": c("candidate_dataset"),
        "reference_dataset_counts": c("reference_dataset"),
        "correctness_band_counts": c("correctness_band"),
        "robustness_band_counts": c("robustness_band"),
        "failure_type_top30": dict(Counter(str(a.get("failure_type", "")) for a in audits).most_common(30)),
        "task_style_counts": c("candidate_task_style"),
        "language_counts": c("candidate_language"),
        "output_policy_counts": c("output_policy"),
        "semantic_delta_counts": {
            "boundary_op_changed": sum(1 for a in audits if float(a.get("boundary_op_changed", 0.0)) > 0),
            "equality_op_changed": sum(1 for a in audits if float(a.get("equality_op_changed", 0.0)) > 0),
            "return_zero_added": sum(1 for a in audits if float(a.get("return_zero_added", 0.0)) > 0),
            "sort_changed": sum(1 for a in audits if float(a.get("sort_changed", 0.0)) > 0),
        },
        "diff_stats": node_stats,
        "split_leakage_check": {
            "strict": STRICT_SPLIT_LEAKAGE_CHECK,
            "num_groups": len(group_to_splits),
            "num_leaking_groups": len(leaking),
            "sample_leaking_groups": dict(list(leaking.items())[:20]),
            "passed": len(leaking) == 0,
        },
        "pair_construction": pair_diag,
        "feature_dims": {
            "spec": SPEC_FEAT_DIM,
            "candidate_code": CODE_FEAT_DIM,
            "reference_code": CODE_FEAT_DIM,
            "diff_hunk": DIFF_FEAT_DIM,
            "semantic_delta": SEM_DELTA_FEAT_DIM,
            "test": TEST_FEAT_DIM,
            "evidence": EVIDENCE_FEAT_DIM,
            "dimension": DIMENSION_FEAT_DIM,
        },
        "interpretation": [
            "This is Pair-Contrast Eval-WRSG for Step 5A.",
            "The graph explicitly contains candidate code, reference/counterpart code, diff hunk and semantic delta nodes.",
            "This targets Step 4B false-high errors on APPS mutants and CodeContests incorrect solutions.",
            "CodeCriticBench is still not used.",
            "Next step: train Step 5A Pair-Contrast Code Evaluation Head and compare false_high/recall_low against Step 4B.",
        ],
    }

    if STRICT_SPLIT_LEAKAGE_CHECK and leaking:
        summary["ok"] = False
    return summary


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    set_seed(SEED)
    manifest_path = choose_manifest()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("STEP 5A: Build Pair-Contrast Eval-WRSG graphs")
    print("=" * 100)
    print(f"MANIFEST_PATH = {manifest_path}")
    print(f"OUT_DIR       = {OUT_DIR}")
    print(f"LIMIT_PAIRS   = {LIMIT_PAIRS}")
    print(f"BIDIRECTIONAL_PAIRS = {BIDIRECTIONAL_PAIRS}")
    print("=" * 100)

    rows = list(iter_manifest(manifest_path))
    print(f"[load] rows={len(rows)}")

    pairs, pair_diag = build_pairs(rows)
    print(f"[pairs] total={len(pairs)} source_counts={pair_diag.get('pair_source_counts')}")

    graphs: List[Dict[str, Any]] = []
    audits: List[Dict[str, Any]] = []
    pair_manifest_rows: List[Dict[str, Any]] = []

    for idx, pair in enumerate(pairs):
        try:
            g, a, pm = build_pair_graph(pair, idx)
            graphs.append(g)
            audits.append(a)
            pair_manifest_rows.append(pm)
        except Exception as e:
            print(f"[warn] failed pair idx={idx} graph_id={pair.get('pair_graph_id')}: {repr(e)}")

        if (idx + 1) % 1000 == 0:
            print(f"[progress] pairs={idx+1} graphs={len(graphs)}")

    if not graphs:
        raise RuntimeError("No pair-contrast graphs were built. Check pair construction diagnostics.")

    graphs_by_split = defaultdict(list)
    for g in graphs:
        graphs_by_split[g["split"]].append(g)

    # Save graph files.
    all_path = OUT_DIR / "pair_contrast_graphs_all.pt"
    train_path = OUT_DIR / "pair_contrast_graphs_train.pt"
    val_path = OUT_DIR / "pair_contrast_graphs_val.pt"
    test_path = OUT_DIR / "pair_contrast_graphs_test.pt"

    torch.save(graphs, all_path)
    torch.save(graphs_by_split.get("train", []), train_path)
    torch.save(graphs_by_split.get("val", []), val_path)
    torch.save(graphs_by_split.get("test", []), test_path)

    # Save manifests/audits.
    audit_csv = OUT_DIR / "pair_contrast_graph_audit.csv"
    graph_manifest = OUT_DIR / "pair_contrast_graph_manifest.jsonl"
    pair_manifest = OUT_DIR / "pair_contrast_pair_manifest.jsonl"
    summary_path = OUT_DIR / "pair_contrast_graph_summary.json"
    label_map_path = OUT_DIR / "pair_contrast_label_map.json"

    write_audit_csv(audit_csv, audits)
    write_jsonl(graph_manifest, audits)
    write_jsonl(pair_manifest, pair_manifest_rows)

    summary = summarize(audits, pair_diag, manifest_path)

    summary["outputs"] = {
        "all_pt": str(all_path),
        "train_pt": str(train_path),
        "val_pt": str(val_path),
        "test_pt": str(test_path),
        "audit_csv": str(audit_csv),
        "graph_manifest": str(graph_manifest),
        "pair_manifest": str(pair_manifest),
        "summary_json": str(summary_path),
        "label_map_json": str(label_map_path),
    }

    summary["first_graph_shapes"] = {
        "node_features": tensor_shape_dict(graphs[0]),
        "edge_index": graph_edge_shape_dict(graphs[0]),
        "labels": {
            "correctness_label": int(graphs[0]["labels"]["correctness_label"]),
            "robustness_label": int(graphs[0]["labels"]["robustness_label"]),
            "correctness_band": graphs[0]["labels"]["correctness_band"],
            "robustness_band": graphs[0]["labels"]["robustness_band"],
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    label_map = {
        "correctness_map": CORRECTNESS_MAP,
        "robustness_map": ROBUSTNESS_MAP,
        "band_name": BAND_NAME,
        "task_style_map": TASK_STYLE_MAP,
        "lang_map": LANG_MAP,
        "output_policy_map": OUTPUT_POLICY_MAP,
        "pair_source_map": PAIR_SOURCE_MAP,
        "dimension_node_map": DIMENSION_NODE_MAP,
        "node_feature_dims": {
            "spec": SPEC_FEAT_DIM,
            "candidate_code": CODE_FEAT_DIM,
            "reference_code": CODE_FEAT_DIM,
            "diff_hunk": DIFF_FEAT_DIM,
            "semantic_delta": SEM_DELTA_FEAT_DIM,
            "test": TEST_FEAT_DIM,
            "evidence": EVIDENCE_FEAT_DIM,
            "dimension": DIMENSION_FEAT_DIM,
        },
    }
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    readme = f"""# Pair-Contrast Eval-WRSG v7

Input manifest:
`{manifest_path}`

Output graphs:
- `{all_path}`
- `{train_path}`
- `{val_path}`
- `{test_path}`

Schema:
- Node types: spec, candidate_code, reference_code, diff_hunk, semantic_delta, test, evidence, dimension
- Pair sources: apps_mutant_vs_reference, fixeval_buggy_fixed, code_contests_incorrect_correct
- Labels are attached to candidate_code target.

Purpose:
- Address Step 4B false-high errors by explicitly representing candidate/reference contrast.
- This graph still does not use CodeCriticBench.
- Next step: train Pair-Contrast Code Evaluation Head and compare:
  - false_high
  - recall_low
  - APPS mutant accuracy
  - CodeContests wrong-answer accuracy

Summary:
```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```
"""
    (OUT_DIR / "README_pair_contrast_eval_wrsg_v7.md").write_text(readme, encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("=" * 100)
    print("DONE")
    print(f"all graphs : {all_path}")
    print(f"train      : {train_path}")
    print(f"val        : {val_path}")
    print(f"test       : {test_path}")
    print(f"summary    : {summary_path}")
    print("=" * 100)

    if not summary["ok"]:
        print("[WARNING] Summary ok=false. Check leakage before training.")


if __name__ == "__main__":
    main()
