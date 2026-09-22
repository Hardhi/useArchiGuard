from __future__ import annotations

"""
Clean public fine-grained WRSG augmentation.

The feature construction and graph augmentation logic is extracted from the
SHA256-certified historical Step5H implementation. Dataset orchestration,
server paths, caching, training, and command-line modes are intentionally
excluded.
"""

import hashlib
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch


RUN_VERSION = "step5h_finegrained_full_optimization"
FG_VERSION = 1

# Public construction uses the historical default manifest-all behavior.
TARGET_MODE = "manifest_all"
PRESERVE_ORIGINAL_GRAPH = True

MAX_STMTS_PER_SIDE = 48
MAX_TOKENS_PER_SIDE = 96
MAX_VARS_PER_SIDE = 48
MAX_DIFF_TOKENS = 64
MAX_CONTROL_NODES = 12
MAX_CODE_CHARS = 50000
MAX_EDGES_PER_REL = 4096

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|"
    r"\d+\.\d+|\d+|==|!=|<=|>=|"
    r"\+\+|--|&&|\|\||<<|>>|//|"
    r"[+\-*/%<>=!&|^~?:;,.()\[\]{}]"
)

KEYWORDS = set(
    "if else elif for while do switch case return break continue "
    "try catch except finally class struct public private protected "
    "static void int long double float char bool boolean String "
    "vector array list dict set map unordered_map def lambda import "
    "from new delete throw true false True False None null".split()
)

CONTROL_KINDS = [
    "if",
    "loop",
    "return",
    "io",
    "assign",
    "compare",
    "arith",
    "index",
    "call",
    "sort",
    "minmax",
    "exception",
]

OPERATORS = set(
    "+ - * / % < > = ! & | ^ ~ ? : ; , . ( ) [ ] { } "
    "== != <= >= ++ -- && || << >>".split()
)

COMPARE_OPS = {"==", "!=", "<=", ">=", "<", ">"}
ARITH_OPS = {"+", "-", "*", "/", "%"}
ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%="}
BRACKETS = {"(", ")", "[", "]", "{", "}"}

IO_TOKENS = {
    "input",
    "print",
    "scanf",
    "printf",
    "cin",
    "cout",
    "Scanner",
    "System",
    "println",
    "readLine",
    "sys",
    "stdin",
    "stdout",
}

SORT_TOKENS = {
    "sort",
    "sorted",
    "Collections",
    "Arrays",
}

MINMAX_TOKENS = {
    "min",
    "max",
    "Math",
}

def sha1_text(s: str) -> str:
    return hashlib.sha1(
        s.encode(
            "utf-8",
            errors="ignore",
        )
    ).hexdigest()


def stable_hash_int(s: str, mod: int) -> int:
    return int(sha1_text(s)[:8], 16) % max(1, mod)


def log1p_clip(x: float, scale: float = 10.0) -> float:
    try:
        return min(1.0, math.log1p(max(0.0, float(x))) / scale)
    except Exception:
        return 0.0


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or str(x).strip() == "": return default
        return int(float(str(x)))
    except Exception:
        return default


def get_meta(g: Dict[str, Any]) -> Dict[str, Any]:
    md = g.get("metadata", g.get("meta", {}))
    return md if isinstance(md, dict) else {}


def get_sample_id(g: Dict[str, Any], split: str = "", idx: int = -1) -> str:
    md = get_meta(g)
    for k in ["sample_id", "id", "case_id"]:
        if k in g and str(g.get(k, "")).strip(): return str(g[k]).strip()
        if k in md and str(md.get(k, "")).strip(): return str(md[k]).strip()
    return f"{split}_{idx}"


def graph_is_target(sid: str) -> bool:
    if TARGET_MODE in {"manifest_all", "all_graphs"}: return True
    if TARGET_MODE == "codecontests": return sid.startswith("code_contests::") or sid.startswith("codecontests::")
    raise ValueError("TARGET_MODE must be manifest_all/codecontests/all_graphs")


def strip_comments(line: str) -> str:
    return re.sub(r"#.*$", "", re.sub(r"//.*$", "", line)).strip()


def tokenize(code: str) -> List[str]:
    return TOKEN_RE.findall(code or "")


def code_lines(code: str) -> List[str]:
    return [s[:500] for s in (strip_comments(x) for x in (code or "").splitlines()) if s]


def token_kind(tok: str) -> str:
    if tok in OPERATORS: return "operator"
    if re.fullmatch(r"\d+(\.\d+)?", tok): return "number"
    if tok in KEYWORDS: return "keyword"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok): return "identifier"
    return "other"


def is_var_token(tok: str) -> bool:
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok) is not None and tok not in KEYWORDS and tok not in IO_TOKENS and tok not in SORT_TOKENS


def control_counts(tokens: List[str]) -> Counter:
    tset, c = set(tokens), Counter()
    if {"if", "elif", "switch", "case"} & tset: c["if"] += 1
    if {"for", "while", "do"} & tset: c["loop"] += 1
    if "return" in tset: c["return"] += 1
    if tset & IO_TOKENS: c["io"] += 1
    if any(x in tokens for x in ASSIGN_OPS): c["assign"] += 1
    if any(x in tokens for x in COMPARE_OPS): c["compare"] += 1
    if any(x in tokens for x in ARITH_OPS): c["arith"] += 1
    if "[" in tokens or "]" in tokens: c["index"] += 1
    if "(" in tokens and ")" in tokens: c["call"] += 1
    if tset & SORT_TOKENS: c["sort"] += 1
    if tset & MINMAX_TOKENS: c["minmax"] += 1
    if {"try", "catch", "except"} & tset: c["exception"] += 1
    return c


def hash_bow(tokens: List[str], buckets: int = 12) -> List[float]:
    vec = [0.0] * buckets
    for tok in tokens: vec[stable_hash_int(tok, buckets)] += 1.0
    denom = max(1.0, math.sqrt(len(tokens)))
    return [min(1.0, v / denom) for v in vec]


def pad_vec(v: List[float], dim: int) -> List[float]:
    return (v[:dim] if len(v) >= dim else v + [0.0] * (dim - len(v)))


def lang_flags(lang: str) -> List[float]:
    l = lang.lower()
    return [float(l in {"python", "py", "python3", "3"}), float(l in {"cpp", "c++", "cxx", "2"}), float(l in {"java", "4"})]


def stmt_feature(line: str, idx: int, n: int, lang: str) -> List[float]:
    toks, tset = tokenize(line), set(tokenize(line))
    cc = control_counts(toks)
    feat = [log1p_clip(len(line), 8.0), log1p_clip(len(toks), 5.0), float(idx) / max(1, n - 1), float(line.startswith((" ", "\t"))), float({"if", "elif", "switch", "case"} & tset != set()), float({"for", "while", "do"} & tset != set()), float("return" in tset), float(bool(tset & IO_TOKENS)), float(any(x in toks for x in ASSIGN_OPS)), float(any(x in toks for x in COMPARE_OPS)), float(any(x in toks for x in ARITH_OPS)), float("[" in toks or "]" in toks), float("(" in toks and ")" in toks), float(bool(tset & SORT_TOKENS)), float(bool(tset & MINMAX_TOKENS)), float(bool({"try", "catch", "except"} & tset))]
    feat += lang_flags(lang) + [float(cc.get(k, 0) > 0) for k in CONTROL_KINDS] + hash_bow(toks, 16)
    return pad_vec(feat, 48)


def token_feature(tok: str, count: int, pos: int, total: int, lang: str) -> List[float]:
    kind = token_kind(tok)
    feat = [log1p_clip(len(tok), 5.0), log1p_clip(count, 3.0), float(pos) / max(1, total - 1), float(kind == "identifier"), float(kind == "keyword"), float(kind == "operator"), float(kind == "number"), float(tok in COMPARE_OPS), float(tok in ARITH_OPS), float(tok in ASSIGN_OPS), float(tok in BRACKETS), float(tok in IO_TOKENS), float(tok in SORT_TOKENS), float(tok in MINMAX_TOKENS), float(tok in {"if", "elif", "switch", "case"}), float(tok in {"for", "while", "do"}), float(tok == "return")] + lang_flags(lang)
    h = [0.0] * 12; h[stable_hash_int(tok, 12)] = 1.0
    return pad_vec(feat + h, 32)


def var_feature(name: str, count: int, first_pos: int, total: int, lang: str) -> List[float]:
    feat = [log1p_clip(len(name), 5.0), log1p_clip(count, 3.0), float(first_pos) / max(1, total - 1), float("_" in name), float(any(ch.isdigit() for ch in name)), float(name.lower() in {"i", "j", "k", "n", "m", "x", "y", "z", "ans", "res", "cnt", "sum"})] + lang_flags(lang)
    h = [0.0] * 15; h[stable_hash_int(name, 15)] = 1.0
    return pad_vec(feat + h, 24)


def diff_feature(tok: str, c_count: int, r_count: int) -> List[float]:
    delta = c_count - r_count; kind = token_kind(tok)
    feat = [log1p_clip(c_count, 3.0), log1p_clip(r_count, 3.0), log1p_clip(abs(delta), 3.0), float(delta > 0), float(delta < 0), float(kind == "identifier"), float(kind == "keyword"), float(kind == "operator"), float(kind == "number"), float(tok in COMPARE_OPS), float(tok in ARITH_OPS), float(tok in ASSIGN_OPS), float(tok in IO_TOKENS), float(tok in SORT_TOKENS), float(tok in MINMAX_TOKENS)]
    h = [0.0] * 17; h[stable_hash_int(tok, 17)] = 1.0
    return pad_vec(feat + h, 32)


def control_feature(kind: str, c_count: int, r_count: int) -> List[float]:
    feat = [log1p_clip(c_count, 3.0), log1p_clip(r_count, 3.0), log1p_clip(abs(c_count - r_count), 3.0), float(c_count > r_count), float(c_count < r_count)]
    one = [0.0] * len(CONTROL_KINDS)
    if kind in CONTROL_KINDS: one[CONTROL_KINDS.index(kind)] = 1.0
    return pad_vec(feat + one, 24)


def tensor2(rows: List[List[float]], dim: int) -> torch.Tensor:
    return torch.zeros(0, dim, dtype=torch.float32) if not rows else torch.tensor([pad_vec([float(x) for x in r], dim) for r in rows], dtype=torch.float32)


def edge_tensor(edges: List[Tuple[int, int]]) -> Optional[torch.Tensor]:
    if not edges: return None
    return torch.tensor(edges[:MAX_EDGES_PER_REL], dtype=torch.long).t().contiguous()


def add_edge(ei: Dict[Any, Any], et: Tuple[str, str, str], edges: List[Tuple[int, int]]) -> None:
    t = edge_tensor(edges)
    if t is None: return
    if et in ei:
        old = ei[et] if torch.is_tensor(ei[et]) else torch.tensor(ei[et], dtype=torch.long)
        if old.numel() == 0: ei[et] = t
        elif old.dim() == 2 and old.shape[0] == 2: ei[et] = torch.cat([old.long(), t], dim=1)
        elif old.dim() == 2 and old.shape[1] == 2: ei[et] = torch.cat([old.t().long(), t], dim=1)
        else: ei[et] = t
    else:
        ei[et] = t


def unique_limited(counter: Counter, max_n: int) -> List[str]:
    return [x for x, _ in counter.most_common(max_n)]


def build_side(code: str, lang: str) -> Dict[str, Any]:
    lines = code_lines(code)[:MAX_STMTS_PER_SIDE]
    all_tokens = tokenize("\n".join(lines))
    tok_counter = Counter(all_tokens)
    token_nodes = unique_limited(tok_counter, MAX_TOKENS_PER_SIDE)
    token_to_idx = {t: i for i, t in enumerate(token_nodes)}
    vars_all = [t for t in all_tokens if is_var_token(t)]
    var_counter = Counter(vars_all)
    var_nodes = unique_limited(var_counter, MAX_VARS_PER_SIDE)
    var_to_idx = {v: i for i, v in enumerate(var_nodes)}
    first_token_pos, first_var_pos = {}, {}
    for pos, tok in enumerate(all_tokens): first_token_pos.setdefault(tok, pos)
    for pos, var in enumerate(vars_all): first_var_pos.setdefault(var, pos)
    stmt_features, stmt_tokens, stmt_vars, stmt_controls = [], [], [], []
    for i, line in enumerate(lines):
        toks = tokenize(line)
        stmt_tokens.append(toks)
        stmt_vars.append([t for t in toks if is_var_token(t)])
        stmt_controls.append(control_counts(toks))
        stmt_features.append(stmt_feature(line, i, len(lines), lang))
    token_features = [token_feature(tok, tok_counter[tok], first_token_pos.get(tok, 0), max(1, len(all_tokens)), lang) for tok in token_nodes]
    var_features = [var_feature(var, var_counter[var], first_var_pos.get(var, 0), max(1, len(vars_all)), lang) for var in var_nodes]
    control_total = Counter()
    for c in stmt_controls: control_total.update(c)
    return {"stmt_features": stmt_features, "token_features": token_features, "var_features": var_features, "stmt_tokens": stmt_tokens, "stmt_vars": stmt_vars, "stmt_controls": stmt_controls, "token_counter": tok_counter, "token_to_idx": token_to_idx, "var_to_idx": var_to_idx, "control_total": control_total}


def augment_one_graph(g: Dict[str, Any], rec: Optional[Dict[str, Any]], split: str, idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    out = dict(g) if PRESERVE_ORIGINAL_GRAPH else {}
    out["node_features"] = dict(g.get("node_features", {}))
    out["edge_index"] = dict(g.get("edge_index", {}))
    md = dict(get_meta(g)); out["metadata"] = md
    sid = get_sample_id(g, split, idx)
    hit = rec is not None and graph_is_target(sid)
    audit = {"split": split, "idx": idx, "sample_id": sid, "manifest_hit": bool(rec is not None), "targeted": bool(hit), "fg_present": 0, "candidate_stmts": 0, "reference_stmts": 0, "candidate_tokens": 0, "reference_tokens": 0, "candidate_vars": 0, "reference_vars": 0, "diff_tokens": 0, "control_nodes": 0}
    fg_dims = {"fg_candidate_stmt": 48, "fg_reference_stmt": 48, "fg_candidate_token": 32, "fg_reference_token": 32, "fg_candidate_var": 24, "fg_reference_var": 24, "fg_diff_token": 32, "fg_control": 24}
    for nt, dim in fg_dims.items():
        out["node_features"].setdefault(nt, torch.zeros(0, dim, dtype=torch.float32))
    if not hit:
        md["step5h_finegrained"] = {"source": RUN_VERSION, "version": FG_VERSION, "present": 0, "reason": "no_exact_manifest_hit_or_not_targeted", "no_label_used": True}
        return out, audit
    cand_code = str(rec.get("candidate_code", "") or "")[:MAX_CODE_CHARS]
    ref_code = str(rec.get("reference_code", "") or "")[:MAX_CODE_CHARS] or str(md.get("reference_code_preview", "") or "")[:MAX_CODE_CHARS]
    lang = str(rec.get("language", md.get("candidate_language", "")) or "")
    cand, ref = build_side(cand_code, lang), build_side(ref_code, lang)
    c_counter, r_counter = cand["token_counter"], ref["token_counter"]
    diff_counter = Counter({tok: abs(c_counter.get(tok, 0) - r_counter.get(tok, 0)) for tok in set(c_counter) | set(r_counter) if abs(c_counter.get(tok, 0) - r_counter.get(tok, 0)) > 0})
    diff_tokens = unique_limited(diff_counter, MAX_DIFF_TOKENS)
    diff_to_idx = {t: i for i, t in enumerate(diff_tokens)}
    c_ctrl, r_ctrl = cand["control_total"], ref["control_total"]
    ctrl_kinds = [k for k in CONTROL_KINDS if c_ctrl.get(k, 0) or r_ctrl.get(k, 0)][:MAX_CONTROL_NODES]
    ctrl_to_idx = {k: i for i, k in enumerate(ctrl_kinds)}
    nf = out["node_features"]
    nf["fg_candidate_stmt"] = tensor2(cand["stmt_features"], 48); nf["fg_reference_stmt"] = tensor2(ref["stmt_features"], 48)
    nf["fg_candidate_token"] = tensor2(cand["token_features"], 32); nf["fg_reference_token"] = tensor2(ref["token_features"], 32)
    nf["fg_candidate_var"] = tensor2(cand["var_features"], 24); nf["fg_reference_var"] = tensor2(ref["var_features"], 24)
    nf["fg_diff_token"] = tensor2([diff_feature(tok, c_counter.get(tok, 0), r_counter.get(tok, 0)) for tok in diff_tokens], 32)
    nf["fg_control"] = tensor2([control_feature(k, c_ctrl.get(k, 0), r_ctrl.get(k, 0)) for k in ctrl_kinds], 24)
    ei = out["edge_index"]
    add_edge(ei, ("candidate_code", "fg_has_stmt", "fg_candidate_stmt"), [(0, i) for i in range(len(cand["stmt_features"]))])
    add_edge(ei, ("reference_code", "fg_has_stmt", "fg_reference_stmt"), [(0, i) for i in range(len(ref["stmt_features"]))])
    add_edge(ei, ("fg_candidate_stmt", "fg_next_stmt", "fg_candidate_stmt"), [(i, i + 1) for i in range(max(0, len(cand["stmt_features"]) - 1))])
    add_edge(ei, ("fg_reference_stmt", "fg_next_stmt", "fg_reference_stmt"), [(i, i + 1) for i in range(max(0, len(ref["stmt_features"]) - 1))])
    c_stmt_tok_edges, c_stmt_var_edges = [], []
    for si, toks in enumerate(cand["stmt_tokens"]):
        for tok in toks:
            if tok in cand["token_to_idx"]: c_stmt_tok_edges.append((si, cand["token_to_idx"][tok]))
            if tok in cand["var_to_idx"]: c_stmt_var_edges.append((si, cand["var_to_idx"][tok]))
    add_edge(ei, ("fg_candidate_stmt", "fg_uses_token", "fg_candidate_token"), c_stmt_tok_edges)
    add_edge(ei, ("fg_candidate_stmt", "fg_uses_var", "fg_candidate_var"), c_stmt_var_edges)
    r_stmt_tok_edges, r_stmt_var_edges = [], []
    for si, toks in enumerate(ref["stmt_tokens"]):
        for tok in toks:
            if tok in ref["token_to_idx"]: r_stmt_tok_edges.append((si, ref["token_to_idx"][tok]))
            if tok in ref["var_to_idx"]: r_stmt_var_edges.append((si, ref["var_to_idx"][tok]))
    add_edge(ei, ("fg_reference_stmt", "fg_uses_token", "fg_reference_token"), r_stmt_tok_edges)
    add_edge(ei, ("fg_reference_stmt", "fg_uses_var", "fg_reference_var"), r_stmt_var_edges)
    add_edge(ei, ("fg_candidate_token", "fg_matches_diff", "fg_diff_token"), [(cand["token_to_idx"][tok], diff_to_idx[tok]) for tok in diff_tokens if tok in cand["token_to_idx"]])
    add_edge(ei, ("fg_reference_token", "fg_matches_diff", "fg_diff_token"), [(ref["token_to_idx"][tok], diff_to_idx[tok]) for tok in diff_tokens if tok in ref["token_to_idx"]])
    add_edge(ei, ("fg_diff_token", "fg_refines_delta", "semantic_delta"), [(i, 0) for i in range(len(diff_tokens))])
    add_edge(ei, ("candidate_code", "fg_has_control", "fg_control"), [(0, i) for i in range(len(ctrl_kinds))])
    add_edge(ei, ("reference_code", "fg_has_control", "fg_control"), [(0, i) for i in range(len(ctrl_kinds))])
    add_edge(ei, ("fg_control", "fg_controls_candidate_stmt", "fg_candidate_stmt"), [(ctrl_to_idx[k], si) for si, cc in enumerate(cand["stmt_controls"]) for k in cc if k in ctrl_to_idx])
    add_edge(ei, ("fg_control", "fg_controls_reference_stmt", "fg_reference_stmt"), [(ctrl_to_idx[k], si) for si, cc in enumerate(ref["stmt_controls"]) for k in cc if k in ctrl_to_idx])
    rp = md.get("step5d_runtime_patch", {})
    if isinstance(rp, dict) and safe_int(rp.get("present", 0)) == 1 and len(cand["stmt_features"]) > 0:
        add_edge(ei, ("runtime_patch", "fg_contextualizes_stmt", "fg_candidate_stmt"), [(0, i) for i in range(len(cand["stmt_features"]))])
    audit.update({"fg_present": 1, "candidate_stmts": len(cand["stmt_features"]), "reference_stmts": len(ref["stmt_features"]), "candidate_tokens": len(cand["token_features"]), "reference_tokens": len(ref["token_features"]), "candidate_vars": len(cand["var_features"]), "reference_vars": len(ref["var_features"]), "diff_tokens": len(diff_tokens), "control_nodes": len(ctrl_kinds)})
    md["step5h_finegrained"] = {"source": RUN_VERSION, "version": FG_VERSION, "present": 1, "target_mode": TARGET_MODE, "language": lang, **{k: audit[k] for k in ["candidate_stmts", "reference_stmts", "candidate_tokens", "reference_tokens", "candidate_vars", "reference_vars", "diff_tokens", "control_nodes"]}, "no_label_used": True, "failure_type_used": False, "candidate_role_used_as_feature": False, "dataset_used_as_feature": False, "sample_id_used_only_for_exact_lookup": True}
    return out, audit

def augment_finegrained_graph(
    graph: Dict[str, Any],
    candidate_code: str,
    reference_code: str,
    language: str,
    *,
    split: str = "public",
    index: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply the historical fine-grained construction to one public graph."""

    record = {
        "candidate_code": str(candidate_code or ""),
        "reference_code": str(reference_code or ""),
        "language": str(language or ""),
    }

    return augment_one_graph(
        graph,
        record,
        split,
        index,
    )


__all__ = [
    "augment_finegrained_graph",
]
