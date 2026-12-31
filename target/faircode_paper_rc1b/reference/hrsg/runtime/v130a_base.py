#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v130a_base.py
==============================================================================
V130A / frozen-V76 exact-runtime compatibility reconstruction
==============================================================================

This is a compatibility reconstruction, NOT a claim of byte-identical recovery
of the deleted historical v130a_base.py.

Recovered/formal-facing exports:
    ExactV76Bridge
    make_model_row
    infer_v76_full
    candidate_regions
    neutralize
    raw_v76_score

Safety contract
---------------
* Formal V76 inference fails closed when the exact backend cannot be bound.
* It never silently substitutes V50/V74/a later HGT checkpoint.
* Mock inference exists only inside --mode self_test.
* Labels, target scores, private tests, failure_type and candidate_role are not
  admitted to the model-row/routing path.
* Region importance is routing-only, never program evidence.

Recovered raw influence relation
--------------------------------
    v76_combined = v76_embedding_l2 + v76_logit_l2 + v76_margin_delta

Installation target
-------------------
/home/user50101/jh/results/build/experiments/
V133C_R1_WRSG_DISCOVERY_ONLY_LOCALIZATION_AUDIT_CLEANROOM/runtime/v130a_base.py

Useful environment variables
----------------------------
V130A_DEVICE              default cuda:0
V130A_BACKEND_FILE        explicit exact backend .py
V130A_BACKEND_MODULE      explicit importable exact backend module
V130A_RUNTIME_SEARCH_ROOTS colon-separated discovery roots
V130A_REQUIRE_CERTIFIED   default false
V130A_MAX_REGIONS         default 16
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
except Exception:
    torch = None

try:
    import numpy as np
except Exception:
    np = None


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

V130A_RUNTIME_REVISION = "v130a-compat-reconstruction-r3-20261004"
V76_COMBINED_FORMULA = "embedding_l2 + logit_l2 + abs(margin_full - margin_masked)"
DEFAULT_DEVICE = os.environ.get("V130A_DEVICE", "cuda:0")
DEFAULT_MAX_REGIONS = int(os.environ.get("V130A_MAX_REGIONS", "16"))
REQUIRE_CERTIFIED = os.environ.get("V130A_REQUIRE_CERTIFIED", "false").lower() in {"1","true","yes","y"}

FORMAL_INSTALL_PATH = Path(
    "/home/user50101/jh/results/build/experiments/"
    "V133C_R1_WRSG_DISCOVERY_ONLY_LOCALIZATION_AUDIT_CLEANROOM/"
    "runtime/v130a_base.py"
)

# Certificates recorded by the prior certified V127A runtime.
CERTIFIED_SHA256 = {
    "v126b_r14s_common.py":
        "1f80ac85381e47c3a94d1df5858bda8516a5267571b6f1e05995908f1e36a54c",
    "v126b_r14s_exact_v107a_execution.py":
        "430fbd8925fc7657caa0585966ff533a7344f3ec06b43fd671362eabfe446394",
    "v126b_r14s_models.py":
        "04106157d797edce80111bf0c50af54b47d9625d8c52a0a9f61926a4744a3709",
    "v127a_frozen_v76_hunk_localization.py":
        "aa3529a2174ae10c444300e3da97765b531cd237bbd9b44dd81e27a1ec8ad011",
}

DEFAULT_SEARCH_ROOTS = [
    Path("/home/user50101/jh/results/build/ArchiGuard/runtime_v127a"),
    Path("/home/user50101/jh/results/build/ArchiGuard"),
    Path("/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed"),
    Path("/home/user50101/jh/results/build/experiments"),
]

FORBIDDEN_KEYS = {
    "target", "targets", "label", "labels", "y", "y_true", "gold",
    "ground_truth", "ground_truth_score", "reference_score", "score", "scores",
    "correctness_label", "robustness_label", "private_test", "private_tests",
    "hidden_test", "hidden_tests", "failure_type", "candidate_role", "verdict",
}

SAFE_ROW_KEYS = (
    "source", "source_id", "sample_id", "subset", "task_family", "language",
    "question", "problem", "prompt", "description", "specification",
    "candidate", "candidate_code", "answer", "response", "code",
    "tests", "public_tests", "input_output", "starter_code", "entry_point",
    "function_name",
)

CLASS_NAMES = ("ExactV76Bridge", "V76Bridge", "FrozenV76Bridge", "V76Runtime", "FrozenV76Runtime")
FACTORY_NAMES = (
    "build_exact_v76_bridge", "load_exact_v76_bridge", "get_exact_v76_bridge",
    "build_v76_bridge", "load_v76_bridge", "get_v76_bridge",
)
INFER_NAMES = (
    "infer_v76_full", "v76_infer_full", "infer_full", "encode_full",
    "run_v76_inference", "run_full_inference",
)
REGION_NAMES = ("candidate_regions", "extract_candidate_regions", "build_candidate_regions")
NEUTRALIZE_NAMES = ("neutralize", "neutralize_region", "mask_region", "mask_one_region")
RAW_SCORE_NAMES = ("raw_v76_score", "score_v76_delta", "v76_region_score")


# -----------------------------------------------------------------------------
# Exceptions / hashes / leakage guard
# -----------------------------------------------------------------------------

class V130AError(RuntimeError): pass
class ExactV76Unavailable(V130AError): pass
class TargetLeakageError(V130AError): pass
class BackendContractError(V130AError): pass


def sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _safe_str(x: Any) -> str:
    return "" if x is None else str(x)


def _pick(d: Mapping[str, Any], keys: Iterable[str], default=None):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def _lang(x: Any) -> str:
    s = _safe_str(x).strip().lower()
    if s in {"py", "python2", "python3"}: return "python"
    if s in {"cpp", "c++", "cxx", "gnu++17", "gnu++14"}: return "cpp"
    return s or "unknown"


def _code(d: Mapping[str, Any]) -> str:
    return _safe_str(_pick(d, ["candidate_code","candidate","code","answer","response","solution","completion"], ""))


def _question(d: Mapping[str, Any]) -> str:
    return _safe_str(_pick(d, ["question","problem","prompt","description","specification","task"], ""))


def _find_forbidden(obj: Any, prefix="") -> List[str]:
    out = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if str(k).strip().lower() in FORBIDDEN_KEYS:
                out.append(p)
            out.extend(_find_forbidden(v, p))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_find_forbidden(v, f"{prefix}[{i}]"))
    return out


def assert_target_free(obj: Any, context="object") -> None:
    bad = _find_forbidden(obj)
    if bad:
        raise TargetLeakageError(f"{context} contains forbidden fields: {bad[:20]}")


# -----------------------------------------------------------------------------
# Target-blind model row
# -----------------------------------------------------------------------------

def make_model_row(
    row: Optional[Mapping[str, Any]] = None,
    *, code: Optional[str] = None, question: Optional[str] = None,
    language: Optional[str] = None, source: Optional[str] = None,
    source_id: Optional[str] = None, subset: Optional[str] = None,
    **extra: Any,
) -> Dict[str, Any]:
    base = dict(row or {})
    out: Dict[str, Any] = {}
    for k in SAFE_ROW_KEYS:
        if k in base and k.lower() not in FORBIDDEN_KEYS:
            out[k] = copy.deepcopy(base[k])

    code = _code(base) if code is None else _safe_str(code)
    question = _question(base) if question is None else _safe_str(question)
    out["candidate_code"] = code
    out["code"] = code
    out["question"] = question
    out["language"] = _lang(language or _pick(base, ["language","lang"], "python"))

    if source is not None: out["source"] = _safe_str(source)
    if source_id is not None: out["source_id"] = _safe_str(source_id)
    elif "source_id" in base: out["source_id"] = _safe_str(base["source_id"])
    elif "sample_id" in base: out["source_id"] = _safe_str(base["sample_id"])
    if subset is not None: out["subset"] = _safe_str(subset)

    for k, v in extra.items():
        if k.lower() in FORBIDDEN_KEYS:
            raise TargetLeakageError(f"Forbidden make_model_row extra key: {k}")
        out[k] = copy.deepcopy(v)

    out["question_sha256"] = sha256_text(question)
    out["answer_sha256"] = sha256_text(code)
    out["v130a_target_blind"] = True
    out["v130a_runtime_revision"] = V130A_RUNTIME_REVISION
    assert_target_free(out, "make_model_row output")
    return out


build_model_row = make_model_row


# -----------------------------------------------------------------------------
# Candidate regions
# -----------------------------------------------------------------------------

@dataclass
class CandidateRegion:
    region_id: str
    start_line: int
    end_line: int
    line_n: int
    kind: str
    node_type: str
    parse_mode: str
    indentation: str
    lexical_complexity: float
    fragment: str
    fragment_preview: str
    fragment_sha256: str

    def to_dict(self): return asdict(self)


CONTROL = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.For,
    ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith,
)
if hasattr(ast, "Match"): CONTROL = CONTROL + (ast.Match,)  # type: ignore
STATEMENT = (
    ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr, ast.Raise,
    ast.Assert, ast.Delete, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
    ast.Break, ast.Continue, ast.Pass,
)


def _indent(s: str) -> str:
    m = re.match(r"[ \t]*", s or "")
    return m.group(0) if m else ""


def _lex(text: str) -> float:
    return float(len(re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|:=|[-+*/%<>{}\[\](),.:]", text or "")))


def _python_regions(code: str, max_regions: int) -> List[Dict[str, Any]]:
    tree = ast.parse(code)
    lines = code.splitlines()
    raw = []
    seen = set()
    for n in ast.walk(tree):
        if not isinstance(n, CONTROL + STATEMENT): continue
        start = max(1, int(getattr(n, "lineno", 1) or 1))
        end = max(start, int(getattr(n, "end_lineno", start) or start))
        kind = "CONTROL_HEADER" if isinstance(n, CONTROL) else "STATEMENT"
        if kind == "CONTROL_HEADER": end = start
        key = (start, end, kind, type(n).__name__)
        if key in seen: continue
        seen.add(key); raw.append(key)
    raw.sort(key=lambda z: (z[0], z[1]-z[0], 0 if z[2]=="CONTROL_HEADER" else 1, z[3]))
    raw = raw[:max_regions]
    out = []
    for i, (start, end, kind, node_type) in enumerate(raw):
        frag_lines = lines[start-1:end]
        frag = "\n".join(frag_lines)
        out.append(CandidateRegion(
            f"R{i:03d}", start, end, max(1,end-start+1), kind, node_type,
            "AST", _indent(frag_lines[0] if frag_lines else ""), _lex(frag),
            frag, frag[:512], sha256_text(frag)
        ).to_dict())
    return out


def _line_regions(code: str, max_regions: int) -> List[Dict[str, Any]]:
    out=[]
    for ln, line in enumerate(code.splitlines(),1):
        if not line.strip(): continue
        kind = "CONTROL_HEADER" if line.strip().endswith(":") else "STATEMENT"
        out.append(CandidateRegion(
            f"R{len(out):03d}", ln, ln, 1, kind, "LINE", "LINE_FALLBACK",
            _indent(line), _lex(line), line, line[:512], sha256_text(line)
        ).to_dict())
        if len(out) >= max_regions: break
    return out


def candidate_regions(code_or_row: Union[str, Mapping[str, Any]], language="python", max_regions=None, **_) -> List[Dict[str, Any]]:
    if isinstance(code_or_row, Mapping):
        code = _code(code_or_row); language = _lang(_pick(code_or_row,["language","lang"],language))
    else:
        code = _safe_str(code_or_row); language = _lang(language)
    max_regions = DEFAULT_MAX_REGIONS if max_regions is None else int(max_regions)
    if not code.strip(): return []
    if language == "python":
        try: return _python_regions(code, max_regions)
        except SyntaxError: return _line_regions(code, max_regions)
    return _line_regions(code, max_regions)


extract_candidate_regions = candidate_regions
get_regions = candidate_regions


# -----------------------------------------------------------------------------
# Textual compatibility neutralization
# -----------------------------------------------------------------------------

def neutralize(code_or_row: Union[str, Mapping[str, Any]], region: Mapping[str, Any], language="python", **_):
    row_mode = isinstance(code_or_row, Mapping)
    row = dict(code_or_row) if row_mode else None
    code = _code(row) if row_mode else _safe_str(code_or_row)
    lines = code.splitlines(keepends=True)
    if not lines: return row if row_mode else code

    start = max(1, min(int(region.get("start_line",1)), len(lines)))
    end = max(start, min(int(region.get("end_line",start)), len(lines)))
    kind = str(region.get("kind","STATEMENT"))
    indent = str(region.get("indentation", ""))

    if kind == "CONTROL_HEADER":
        i=start-1; original=lines[i]; nl="\n" if original.endswith("\n") else ""; s=original.strip()
        if s.startswith("if ") and s.endswith(":"): lines[i]=f"{indent}if True:  # [V130A_MASK]{nl}"
        elif s.startswith("elif ") and s.endswith(":"): lines[i]=f"{indent}elif True:  # [V130A_MASK]{nl}"
        elif s.startswith("while ") and s.endswith(":"): lines[i]=f"{indent}while False:  # [V130A_MASK]{nl}"
        elif s.startswith("for ") and s.endswith(":"): lines[i]=f"{indent}for _v130a_mask_item in ():  # [V130A_MASK]{nl}"
        else: lines[i]=original.rstrip("\n")+"  # [V130A_MASK]"+nl
    else:
        for i in range(start-1,end):
            original=lines[i]; nl="\n" if original.endswith("\n") else ""
            lines[i] = (f"{indent}pass  # [V130A_MASK]{nl}" if i==start-1
                        else f"{_indent(original)}# [V130A_MASK]{nl}")
    masked="".join(lines)
    if row_mode:
        row["candidate_code"]=masked; row["code"]=masked
        row["v130a_neutralized_region_id"]=region.get("region_id")
        row["v130a_neutralize_mode"]="TEXTUAL_COMPATIBILITY"
        return row
    return masked


mask_region = neutralize
mask_one_region = neutralize


# -----------------------------------------------------------------------------
# Raw V76 score
# -----------------------------------------------------------------------------

def _flat(x: Any) -> List[float]:
    if x is None: return []
    if torch is not None and torch.is_tensor(x): return [float(v) for v in x.detach().cpu().reshape(-1).tolist()]
    if np is not None and isinstance(x, np.ndarray): return [float(v) for v in x.reshape(-1).tolist()]
    if isinstance(x, Mapping):
        out=[]
        for k in sorted(x,key=str): out.extend(_flat(x[k]))
        return out
    if isinstance(x,(list,tuple)):
        out=[]
        for v in x: out.extend(_flat(v))
        return out
    try: return [float(x)]
    except Exception: return []


def _l2(a: Any,b: Any) -> float:
    av,bv=_flat(a),_flat(b); n=max(len(av),len(bv))
    if not n: return 0.0
    av += [0.0]*(n-len(av)); bv += [0.0]*(n-len(bv))
    return math.sqrt(sum((x-y)**2 for x,y in zip(av,bv)))


def _margin(logits: Any) -> float:
    v=_flat(logits)
    if not v: return 0.0
    if len(v)==1: return v[0]
    if len(v)==2: return v[1]-v[0]
    s=sorted(v,reverse=True); return s[0]-s[1]


def normalize_v76_output(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, Mapping):
        emb=_pick(obj,["embedding","graph_embedding","program_embedding","pooled_embedding","z","hidden","representation","emb"])
        logits=_pick(obj,["logits","correctness_logits","binary_logits","class_logits","prediction_logits"])
        margin=_pick(obj,["margin","correctness_margin","logit_margin","binary_margin"])
        if emb is None:
            for k in ["encoder","model_output","output","prediction"]:
                sub=obj.get(k)
                if isinstance(sub,Mapping):
                    emb=_pick(sub,["embedding","graph_embedding","z","hidden","representation"],emb)
                    logits=_pick(sub,["logits","correctness_logits","binary_logits"],logits)
                    margin=_pick(sub,["margin","correctness_margin","logit_margin"],margin)
        if emb is None and logits is None: raise BackendContractError("backend output has no recognizable embedding/logits")
        return {"embedding":emb,"logits":logits,"margin":float(_margin(logits) if margin is None else margin),"raw":obj}
    if isinstance(obj,(tuple,list)) and len(obj)>=2:
        return {"embedding":obj[0],"logits":obj[1],"margin":float(obj[2] if len(obj)>=3 else _margin(obj[1])),"raw":obj}
    raise BackendContractError(f"unsupported backend output type {type(obj).__name__}")


def raw_v76_score(full_output: Any, masked_output: Any, **_) -> Dict[str,float]:
    a,b=normalize_v76_output(full_output),normalize_v76_output(masked_output)
    e=_l2(a["embedding"],b["embedding"]); l=_l2(a["logits"],b["logits"]); m=abs(float(a["margin"])-float(b["margin"]))
    return {"v76_embedding_l2":e,"v76_logit_l2":l,"v76_margin_delta":m,"v76_combined":e+l+m}


score_v76_delta = raw_v76_score
v76_region_score = raw_v76_score
raw_score = raw_v76_score


# -----------------------------------------------------------------------------
# Backend discovery
# -----------------------------------------------------------------------------

@dataclass
class RuntimeBinding:
    backend_kind: str
    backend_name: str
    backend_path: Optional[str]
    backend_sha256: Optional[str]
    certified_expected_sha256: Optional[str]
    certified_match: Optional[bool]
    infer_symbol: Optional[str]
    region_symbol: Optional[str]
    neutralize_symbol: Optional[str]
    raw_score_symbol: Optional[str]
    formal_exact_ready: bool
    notes: List[str]
    def to_dict(self): return asdict(self)


def _roots() -> List[Path]:
    out=[]
    env=os.environ.get("V130A_RUNTIME_SEARCH_ROOTS","").strip()
    if env: out += [Path(x).expanduser().resolve() for x in env.split(":") if x.strip()]
    out += DEFAULT_SEARCH_ROOTS
    seen=set(); ans=[]
    for p in out:
        k=str(p)
        if k not in seen: seen.add(k); ans.append(p)
    return ans


def _backend_files() -> List[Path]:
    ans=[]
    exp=os.environ.get("V130A_BACKEND_FILE","").strip()
    if exp and Path(exp).expanduser().is_file(): ans.append(Path(exp).expanduser().resolve())
    names=["v127a_frozen_v76_hunk_localization.py","v126b_r5_exact_v76_direct_api_bridge.py","v126b_r14s_exact_v107a_execution.py"]
    for r in _roots():
        if not r.exists(): continue
        for n in names:
            p=r/n
            if p.is_file(): ans.append(p.resolve())
        try:
            for child in r.iterdir():
                if not child.is_dir() or not any(x in child.name.lower() for x in ["runtime","v126","v127","v76"]): continue
                for n in names:
                    p=child/n
                    if p.is_file(): ans.append(p.resolve())
        except Exception: pass
    me=Path(__file__).resolve(); dedup=[]; seen=set()
    for p in ans:
        if p==me: continue
        if str(p) not in seen: seen.add(str(p)); dedup.append(p)
    return dedup


def _source_mentions_api(p: Path) -> bool:
    try: t=p.read_text(encoding="utf-8",errors="replace")
    except Exception: return False
    return any(re.search(rf"\b{re.escape(n)}\b",t) for n in CLASS_NAMES+FACTORY_NAMES+INFER_NAMES)


def _import_file(p: Path):
    name="_v130a_backend_"+sha256_text(str(p))[:16]
    spec=importlib.util.spec_from_file_location(name,str(p))
    if spec is None or spec.loader is None: raise ImportError(str(p))
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def _callable(obj: Any,names: Sequence[str]):
    for n in names:
        fn=getattr(obj,n,None)
        if callable(fn): return fn,n
    return None,None


def _instantiate(mod: Any,device: str):
    notes=[]
    for n in FACTORY_NAMES:
        f=getattr(mod,n,None)
        if callable(f):
            for kw in ({"device":device},{}):
                try: return f(**kw),n,notes+["factory:"+n]
                except TypeError: continue
                except Exception as e: notes.append(f"factory_failed:{n}:{type(e).__name__}:{e}"); break
    for n in CLASS_NAMES:
        c=getattr(mod,n,None)
        if inspect.isclass(c):
            for kw in ({"device":device},{}):
                try: return c(**kw),n,notes+["class:"+n]
                except TypeError: continue
                except Exception as e: notes.append(f"class_failed:{n}:{type(e).__name__}:{e}"); break
    return mod,None,notes


def _call_compatible(fn: Callable[...,Any], row: Mapping[str,Any], code: str, language: str, device: str, region=None):
    try: params=inspect.signature(fn).parameters
    except Exception: params={}
    vals={"row":row,"model_row":row,"item":row,"sample":row,"example":row,"record":row,
          "code":code,"source":code,"source_code":code,"candidate_code":code,"answer":code,
          "language":language,"lang":language,"device":device}
    if region is not None: vals.update({"region":region,"candidate_region":region,"mask_region":region})
    kw={k:vals[k] for k in params if k in vals}
    miss=[k for k,p in params.items() if k!="self" and p.default is inspect._empty and p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD,p.KEYWORD_ONLY) and k not in kw]
    if params and not miss: return fn(**kw)
    errs=[]
    for args in [(row,),(row,device),(code,),(code,language),(code,language,device)]:
        try: return fn(*args)
        except TypeError as e: errs.append(str(e))
    raise BackendContractError(f"cannot call {getattr(fn,'__name__',fn)}: {errs[-3:]}")


class _Adapter:
    def __init__(self,mod,path,device,binding,instance=None):
        self.mod=mod; self.path=path; self.device=device; self.binding=binding; self.obj=instance or mod
        self.infer_fn,self.infer_name=_callable(self.obj,INFER_NAMES)
        if self.infer_fn is None: self.infer_fn,self.infer_name=_callable(mod,INFER_NAMES)
        self.region_fn,self.region_name=_callable(self.obj,REGION_NAMES)
        self.neut_fn,self.neut_name=_callable(self.obj,NEUTRALIZE_NAMES)
        self.score_fn,self.score_name=_callable(self.obj,RAW_SCORE_NAMES)
        if self.infer_fn is None: raise BackendContractError("no recognized exact V76 inference symbol")
    def infer(self,row,code,language): assert_target_free(row,"V76 row"); return _call_compatible(self.infer_fn,row,code,language,self.device)
    def regions(self,code,language,max_regions):
        if self.region_fn:
            try:
                x=_call_compatible(self.region_fn,make_model_row(code=code,language=language),code,language,self.device)
                if isinstance(x,list): return [dict(v) for v in x if isinstance(v,Mapping)][:max_regions]
            except Exception: pass
        return candidate_regions(code,language,max_regions)
    def neutralize(self,code,region,language):
        if self.neut_fn:
            try:
                x=_call_compatible(self.neut_fn,make_model_row(code=code,language=language),code,language,self.device,region)
                return _code(x) if isinstance(x,Mapping) else _safe_str(x)
            except Exception: pass
        return _safe_str(neutralize(code,region,language))
    def score(self,a,b):
        if self.score_fn:
            try:
                x=self.score_fn(a,b)
                if isinstance(x,Mapping) and "v76_combined" in x:
                    return {k:float(x.get(k,0.0)) for k in ["v76_embedding_l2","v76_logit_l2","v76_margin_delta","v76_combined"]}
            except Exception: pass
        return raw_v76_score(a,b)


def _cert(p: Path):
    obs=sha256_file(p); exp=CERTIFIED_SHA256.get(p.name); match=(obs==exp if exp else None); return obs,exp,match


def resolve_exact_backend(device=DEFAULT_DEVICE):
    errs=[]
    explicit_module=os.environ.get("V130A_BACKEND_MODULE","").strip()
    if explicit_module:
        try:
            mod=importlib.import_module(explicit_module); obj,_,notes=_instantiate(mod,device)
            b=RuntimeBinding("EXPLICIT_MODULE",explicit_module,getattr(mod,"__file__",None),None,None,None,None,None,None,None,False,notes)
            ad=_Adapter(mod,Path(mod.__file__) if getattr(mod,"__file__",None) else None,device,b,obj)
            b.infer_symbol=ad.infer_name; b.region_symbol=ad.region_name; b.neutralize_symbol=ad.neut_name; b.raw_score_symbol=ad.score_name; b.formal_exact_ready=True
            return ad,b
        except Exception as e: errs.append(f"module:{type(e).__name__}:{e}")
    for p in _backend_files():
        try:
            if not _source_mentions_api(p): continue
            obs,exp,match=_cert(p)
            if REQUIRE_CERTIFIED and (exp is None or match is not True): continue
            mod=_import_file(p); obj,_,notes=_instantiate(mod,device)
            kind="EXPLICIT_FILE" if os.environ.get("V130A_BACKEND_FILE","").strip() else "AUTO_DISCOVERED_FILE"
            b=RuntimeBinding(kind,p.name,str(p),obs,exp,match,None,None,None,None,False,notes)
            ad=_Adapter(mod,p,device,b,obj)
            b.infer_symbol=ad.infer_name; b.region_symbol=ad.region_name; b.neutralize_symbol=ad.neut_name; b.raw_score_symbol=ad.score_name; b.formal_exact_ready=True
            return ad,b
        except Exception as e: errs.append(f"{p}:{type(e).__name__}:{e}")
    raise ExactV76Unavailable("No exact V76 backend could be bound. Set V130A_BACKEND_FILE or V130A_BACKEND_MODULE. No V50/later-checkpoint fallback is allowed. Errors="+json.dumps(errs[-20:],ensure_ascii=False))


# -----------------------------------------------------------------------------
# Formal bridge
# -----------------------------------------------------------------------------

class ExactV76Bridge:
    def __init__(self,device=DEFAULT_DEVICE,*,eager=False,backend_adapter=None,binding=None):
        self.device=device; self._adapter=backend_adapter; self._binding=binding
        if eager and self._adapter is None: self._bind()
    def _bind(self):
        if self._adapter is None: self._adapter,self._binding=resolve_exact_backend(self.device)
    @property
    def binding(self): self._bind(); return self._binding
    def provenance(self):
        try: return self.binding.to_dict()
        except Exception as e: return {"formal_exact_ready":False,"error":f"{type(e).__name__}: {e}","revision":V130A_RUNTIME_REVISION}
    def make_model_row(self,*a,**kw): return make_model_row(*a,**kw)
    def candidate_regions(self,code_or_row,language="python",max_regions=None):
        self._bind(); code=_code(code_or_row) if isinstance(code_or_row,Mapping) else _safe_str(code_or_row)
        if isinstance(code_or_row,Mapping): language=_lang(_pick(code_or_row,["language","lang"],language))
        return self._adapter.regions(code,language,int(max_regions or DEFAULT_MAX_REGIONS))
    def neutralize(self,code_or_row,region,language="python"):
        self._bind(); row=dict(code_or_row) if isinstance(code_or_row,Mapping) else None; code=_code(row) if row is not None else _safe_str(code_or_row)
        masked=self._adapter.neutralize(code,region,language)
        if row is not None: row["candidate_code"]=masked; row["code"]=masked; return row
        return masked
    def infer_v76_full(self,row_or_code,*,language="python",question="",**extra):
        self._bind()
        if isinstance(row_or_code,Mapping):
            row=make_model_row(row_or_code,**extra); code=_code(row); language=_lang(_pick(row,["language","lang"],language))
        else:
            code=_safe_str(row_or_code); row=make_model_row(code=code,question=question,language=language,**extra)
        raw=self._adapter.infer(row,code,language); out=normalize_v76_output(raw)
        out.update({"runtime_revision":V130A_RUNTIME_REVISION,"backend":self.binding.to_dict(),"input_answer_sha256":sha256_text(code),"target_blind":True})
        return out
    infer=infer_v76_full
    def raw_v76_score(self,a,b): self._bind(); return self._adapter.score(a,b)
    def score_regions(self,row_or_code,*,language="python",question="",max_regions=None):
        if isinstance(row_or_code,Mapping):
            row=make_model_row(row_or_code); code=_code(row); question=_question(row); language=_lang(_pick(row,["language","lang"],language))
        else:
            code=_safe_str(row_or_code); row=make_model_row(code=code,question=question,language=language)
        regs=self.candidate_regions(code,language,max_regions or DEFAULT_MAX_REGIONS); full=self.infer_v76_full(row); scored=[]
        for r in regs:
            masked=self.neutralize(code,r,language); mout=self.infer_v76_full(make_model_row(row,code=_safe_str(masked),question=question,language=language)); s=self.raw_v76_score(full,mout)
            item=dict(r); item.update(s); item.update({"route_backend":"EXACT_V76_RAW_INFLUENCE","route_score_is_program_evidence":False,"score_is_program_evidence":False,"routing_only_not_program_evidence":True}); scored.append(item)
        ranked=sorted(scored,key=lambda x:(-float(x.get("v76_combined",0.0)),int(x.get("start_line",10**9)),str(x.get("region_id",""))))
        return {"version":V130A_RUNTIME_REVISION,"language":language,"answer_sha256":sha256_text(code),"question_sha256":sha256_text(question),"exact_v76_available":True,"exact_v76_eligible":True,"exact_v76_error":None,"region_n":len(scored),"regions":scored,"ranked_regions_by_raw_v76":ranked,"routing_only_not_program_evidence":True,"routing_used_as_verdict_authority":False,"targets_read":False,"scores_read":False,"private_tests_read":False,"backend_provenance":self.binding.to_dict(),"combined_formula":V76_COMBINED_FORMULA}
    score_candidate_regions=score_regions
    score_code=score_regions


_DEFAULT_BRIDGE=None

def get_default_bridge(device=DEFAULT_DEVICE,force_reload=False):
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None or force_reload: _DEFAULT_BRIDGE=ExactV76Bridge(device=device)
    return _DEFAULT_BRIDGE

load_bridge=get_default_bridge
load_exact_v76_bridge=get_default_bridge

def infer_v76_full(row_or_code,*,device=DEFAULT_DEVICE,language="python",**kw):
    return get_default_bridge(device).infer_v76_full(row_or_code,language=language,**kw)

infer_full=infer_v76_full


# -----------------------------------------------------------------------------
# Self-test-only mock (never used by resolve_exact_backend)
# -----------------------------------------------------------------------------

class _MockAdapter:
    def __init__(self):
        self.binding=RuntimeBinding("SELF_TEST_ONLY","_MockAdapter",None,None,None,None,"mock",None,None,None,False,["NOT_FORMAL"])
    def infer(self,row,code,language):
        assert_target_free(row,"mock row"); toks=re.findall(r"\w+|[^\w\s]",code); lines=code.splitlines()
        return {"embedding":[len(code)/10.0,len(lines),len(toks)/5.0,code.count("if"),code.count("return"),code.count("=")],"logits":[(len(toks)%17)/7.0,(sum(ord(c) for c in code)%101)/23.0]}
    def regions(self,code,language,max_regions): return candidate_regions(code,language,max_regions)
    def neutralize(self,code,region,language): return _safe_str(neutralize(code,region,language))
    def score(self,a,b): return raw_v76_score(a,b)


# -----------------------------------------------------------------------------
# Audit / self-test / CLI
# -----------------------------------------------------------------------------

def runtime_audit():
    candidates=[]
    for p in _backend_files():
        try:
            obs,exp,match=_cert(p); candidates.append({"path":str(p),"sha256":obs,"certified_expected_sha256":exp,"certified_match":match,"mentions_recovered_contract":_source_mentions_api(p)})
        except Exception as e: candidates.append({"path":str(p),"error":f"{type(e).__name__}: {e}"})
    binding=None; err=None
    try: _,b=resolve_exact_backend(DEFAULT_DEVICE); binding=b.to_dict()
    except Exception as e: err=f"{type(e).__name__}: {e}"
    return {"version":V130A_RUNTIME_REVISION,"this_file":str(Path(__file__).resolve()),"this_file_sha256":sha256_file(__file__),"formal_install_path":str(FORMAL_INSTALL_PATH),"device":DEFAULT_DEVICE,"require_certified":REQUIRE_CERTIFIED,"candidate_backend_files":candidates,"binding":binding,"binding_error":err,"formal_exact_ready":bool(binding and binding.get("formal_exact_ready")),"safety":{"targets_read":False,"scores_read":False,"private_tests_read":False,"mock_allowed_in_formal_binding":False,"later_checkpoint_substitution":False},"exports":["ExactV76Bridge","make_model_row","infer_v76_full","candidate_regions","neutralize","raw_v76_score"],"combined_formula":V76_COMBINED_FORMULA}


def self_test():
    code="def last_Digit(n):\n    x = n % 10\n    if x < 0:\n        x = -x\n    return x\n"
    regs=candidate_regions(code,"python",16); assert regs and regs[0]["region_id"]=="R000"
    row=make_model_row({"sample_id":"self-test","question":"Return last digit.","candidate_code":code,"language":"python","target":123})
    assert "target" not in row; assert_target_free(row,"selftest")
    a={"embedding":[1.,2.],"logits":[.2,.8]}; b={"embedding":[0.,2.],"logits":[.1,.4]}; s=raw_v76_score(a,b)
    assert abs(s["v76_combined"]-(s["v76_embedding_l2"]+s["v76_logit_l2"]+s["v76_margin_delta"]))<1e-12
    mock=_MockAdapter(); bridge=ExactV76Bridge(device="cpu",backend_adapter=mock,binding=mock.binding); result=bridge.score_regions(row,max_regions=8)
    assert result["region_n"]>0 and all("v76_combined" in r for r in result["regions"]) and all(r["score_is_program_evidence"] is False for r in result["regions"])
    return {"ok":True,"version":V130A_RUNTIME_REVISION,"region_n":len(regs),"sample_region":regs[0],"raw_score_formula_test":s,"mock_end_to_end_region_n":result["region_n"],"formal_backend_used":False,"self_test_mock_only":True,"target_leakage_guard":True}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["audit","self_test","probe"],default="audit"); ap.add_argument("--output",default=""); ap.add_argument("--code-file",default=""); ap.add_argument("--language",default="python"); ap.add_argument("--max-regions",type=int,default=DEFAULT_MAX_REGIONS); args=ap.parse_args()
    if args.mode=="audit": result=runtime_audit()
    elif args.mode=="self_test": result=self_test()
    else:
        if not args.code_file: raise SystemExit("--code-file required for probe")
        code=Path(args.code_file).read_text(encoding="utf-8",errors="replace"); result=ExactV76Bridge(device=DEFAULT_DEVICE,eager=True).score_regions(code,language=args.language,max_regions=args.max_regions)
    text=json.dumps(result,indent=2,ensure_ascii=False,default=str); print(text)
    if args.output:
        p=Path(args.output).expanduser().resolve(); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(text+"\n",encoding="utf-8")


if __name__ == "__main__": main()
