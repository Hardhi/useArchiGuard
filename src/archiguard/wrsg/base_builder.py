from __future__ import annotations

import torch

"""
Public base WRSG construction compatible with the historical ArchiGuard
Step-5A Pair-Contrast Eval-WRSG builder.

The feature functions below are extracted from the hash-certified historical
implementation. The public build_base_graph() API returns model-bearing base
graph tensors only. Training targets, correctness labels, failure annotations,
and dataset reporting metadata are intentionally excluded from this API.
"""


import ast


import difflib


import json


import math


import os


import re


from collections import Counter, defaultdict


from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


MAX_TEST_NODES = int(os.environ.get("MAX_TEST_NODES", "10"))


MAX_CODE_CHARS = int(os.environ.get("MAX_CODE_CHARS", "24000"))


MAX_SPEC_CHARS = int(os.environ.get("MAX_SPEC_CHARS", "20000"))


SPEC_FEAT_DIM = 32


CODE_FEAT_DIM = 64


DIFF_FEAT_DIM = 48


SEM_DELTA_FEAT_DIM = 48


TEST_FEAT_DIM = 24


EVIDENCE_FEAT_DIM = 24


DIMENSION_FEAT_DIM = 16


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


def row_code(row: Dict[str, Any]) -> str:
    return trunc(row.get("candidate_code", ""), MAX_CODE_CHARS)


def row_question(row: Dict[str, Any]) -> str:
    return trunc(row.get("question", ""), MAX_SPEC_CHARS)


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

# ======================================================================================
# Public model-bearing base graph API
# ======================================================================================

BASE_NODE_TYPES = (
    "spec",
    "candidate_code",
    "reference_code",
    "diff_hunk",
    "semantic_delta",
    "test",
    "evidence",
    "dimension",
)


BASE_FORWARD_EDGE_TYPES = (
    ("spec", "specifies", "candidate_code"),
    ("candidate_code", "implements", "spec"),
    ("spec", "specifies_reference", "reference_code"),
    ("reference_code", "reference_for", "spec"),

    ("candidate_code", "contrasts_with", "reference_code"),
    ("reference_code", "contrasts_with", "candidate_code"),

    ("candidate_code", "has_diff", "diff_hunk"),
    ("reference_code", "has_diff", "diff_hunk"),
    ("diff_hunk", "induces", "semantic_delta"),
    ("semantic_delta", "summarizes", "diff_hunk"),

    ("spec", "has_test", "test"),
    ("test", "tests_candidate", "candidate_code"),
    ("test", "tests_reference", "reference_code"),
    ("candidate_code", "tested_by", "test"),

    ("candidate_code", "has_evidence", "evidence"),
    ("reference_code", "has_evidence", "evidence"),
    ("diff_hunk", "has_evidence", "evidence"),
    ("semantic_delta", "evidence_for", "dimension"),
    ("evidence", "evidence_for", "dimension"),
    ("dimension", "constrains", "candidate_code"),
)


def build_base_graph(pair):
    """
    Construct the eight-node-type Step-5A base WRSG.

    Required pair fields:
        candidate_row
        reference_row
        pair_source

    candidate_row/reference_row follow the recovered Step-2/Step-5A row
    contract. No training target is inserted into the returned graph.
    """

    if not isinstance(pair, dict):
        raise TypeError("pair must be a dict")

    if "candidate_row" not in pair:
        raise KeyError("pair['candidate_row'] is required")

    if "reference_row" not in pair:
        raise KeyError("pair['reference_row'] is required")

    cand = pair["candidate_row"]
    ref = pair["reference_row"]

    if not isinstance(cand, dict):
        raise TypeError("candidate_row must be a dict")

    if not isinstance(ref, dict):
        raise TypeError("reference_row must be a dict")

    ccode = canonical_code_for_diff(cand)
    rcode = canonical_code_for_diff(ref)

    tests = (
        safe_tests(cand)
        or
        safe_tests(ref)
    )

    spec_x = torch.tensor(
        [spec_features(pair)],
        dtype=torch.float32,
    )

    cand_x = torch.tensor(
        [code_features(cand)],
        dtype=torch.float32,
    )

    ref_x = torch.tensor(
        [code_features(ref)],
        dtype=torch.float32,
    )

    diff_x = torch.tensor(
        [diff_features(ccode, rcode)],
        dtype=torch.float32,
    )

    sem_x = torch.tensor(
        [semantic_delta_features(ccode, rcode)],
        dtype=torch.float32,
    )

    if tests:

        test_x = torch.tensor(
            [
                test_features(t, i)
                for i, t
                in enumerate(
                    tests[:MAX_TEST_NODES]
                )
            ],
            dtype=torch.float32,
        )

    else:

        test_x = torch.empty(
            (0, TEST_FEAT_DIM),
            dtype=torch.float32,
        )

    evidence_x = torch.tensor(
        [evidence_features(pair)],
        dtype=torch.float32,
    )

    dimension_names = [
        "Correctness Verification",
        "Robustness Validation",
    ]

    dimension_x = torch.tensor(
        [
            dimension_features(name)
            for name
            in dimension_names
        ],
        dtype=torch.float32,
    )


    edges = {}

    # Specification / program relations.
    edges[
        ("spec", "specifies", "candidate_code")
    ] = edge_index([0], [0])

    edges[
        ("candidate_code", "implements", "spec")
    ] = edge_index([0], [0])

    edges[
        ("spec", "specifies_reference", "reference_code")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "reference_for", "spec")
    ] = edge_index([0], [0])


    # Candidate/reference contrast.
    edges[
        ("candidate_code", "contrasts_with", "reference_code")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "contrasts_with", "candidate_code")
    ] = edge_index([0], [0])


    # Difference / semantic delta.
    edges[
        ("candidate_code", "has_diff", "diff_hunk")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "has_diff", "diff_hunk")
    ] = edge_index([0], [0])

    edges[
        ("diff_hunk", "induces", "semantic_delta")
    ] = edge_index([0], [0])

    edges[
        ("semantic_delta", "summarizes", "diff_hunk")
    ] = edge_index([0], [0])


    # Tests.
    if tests:

        t_ids = list(
            range(
                len(
                    tests[:MAX_TEST_NODES]
                )
            )
        )

        edges[
            ("spec", "has_test", "test")
        ] = edge_index(
            [0] * len(t_ids),
            t_ids,
        )

        edges[
            ("test", "tests_candidate", "candidate_code")
        ] = edge_index(
            t_ids,
            [0] * len(t_ids),
        )

        edges[
            ("test", "tests_reference", "reference_code")
        ] = edge_index(
            t_ids,
            [0] * len(t_ids),
        )

        edges[
            ("candidate_code", "tested_by", "test")
        ] = edge_index(
            [0] * len(t_ids),
            t_ids,
        )

    else:

        edges[
            ("spec", "has_test", "test")
        ] = edge_index([], [])

        edges[
            ("test", "tests_candidate", "candidate_code")
        ] = edge_index([], [])

        edges[
            ("test", "tests_reference", "reference_code")
        ] = edge_index([], [])

        edges[
            ("candidate_code", "tested_by", "test")
        ] = edge_index([], [])


    # Evidence / evaluation dimensions.
    edges[
        ("candidate_code", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("diff_hunk", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("semantic_delta", "evidence_for", "dimension")
    ] = edge_index(
        [0, 0],
        [0, 1],
    )

    edges[
        ("evidence", "evidence_for", "dimension")
    ] = edge_index(
        [0, 0],
        [0, 1],
    )

    edges[
        ("dimension", "constrains", "candidate_code")
    ] = edge_index(
        [0, 1],
        [0, 0],
    )


    node_features = {
        "spec": spec_x,
        "candidate_code": cand_x,
        "reference_code": ref_x,
        "diff_hunk": diff_x,
        "semantic_delta": sem_x,
        "test": test_x,
        "evidence": evidence_x,
        "dimension": dimension_x,
    }


    return {
        "node_features": node_features,
        "edge_index": edges,
    }


__all__ = [
    "BASE_NODE_TYPES",
    "BASE_FORWARD_EDGE_TYPES",
    "build_base_graph",
]
