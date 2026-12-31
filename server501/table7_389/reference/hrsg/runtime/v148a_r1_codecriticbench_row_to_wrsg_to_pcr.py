#!/usr/bin/env python3
from __future__ import annotations

import argparse, ast, collections, hashlib, importlib.util, json, math, os, re, statistics, traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(os.environ.get("V148A_R1_ROOT", "/home/user50101/jh/results/build/experiments/V148A_R1_CODECRITICBENCH_ROW_TO_WRSG_TO_PCR_CLEANROOM")).expanduser().resolve()
DATASET = Path(os.environ.get("V148A_R1_DATASET_PATH", "/home/user50101/jh/results/dataset/CodeCriticBench.jsonl")).expanduser().resolve()
EXPECTED_SHA = os.environ.get("V148A_R1_EXPECTED_DATASET_SHA256", "6213d916ffca1282a7a2d7dcdecb15535b09a76217bf7beb9944117123759843")
EXPECTED_N = int(os.environ.get("V148A_R1_EXPECTED_DATASET_N", "4299"))
V133C_ROOT = Path(os.environ.get("V148A_R1_V133C_ROOT", "/home/user50101/jh/results/build/experiments/V133C_R1_WRSG_DISCOVERY_ONLY_LOCALIZATION_AUDIT_CLEANROOM")).expanduser().resolve()
V130_RUNTIME = Path(os.environ.get("V148A_R1_V130_RUNTIME", str(V133C_ROOT / "runtime" / "v130a_base.py"))).expanduser().resolve()
BACKEND = os.environ.get("V148A_R1_BACKEND", "exact_v76").lower().strip()
DEVICE = os.environ.get("V148A_R1_DEVICE", "cuda:0")
PILOT_N = int(os.environ.get("V148A_R1_PILOT_N", "100"))
MAX_REGIONS = int(os.environ.get("V148A_R1_MAX_REGIONS", "16"))
PCR_TOP_K = int(os.environ.get("V148A_R1_PCR_TOP_K", "3"))
LIMIT = int(os.environ.get("V148A_R1_LIMIT", "0"))
RESUME = os.environ.get("V148A_R1_RESUME", "1") == "1"
RESET = os.environ.get("V148A_R1_RESET", "0") == "1"
ALLOW_FALLBACK = os.environ.get("V148A_R1_ALLOW_STRUCTURAL_FALLBACK", "1") == "1"
FULL_EXACT = os.environ.get("V148A_R1_FULL_EXACT_V76", "0") == "1"
REVISION = "v148a-r1-codecriticbench-row-to-answer-specific-wrsg-to-pcr-20260803"
WRSG_REVISION = "v148a-r1-answer-specific-structural-wrsg-v1"
ROUTER_REVISION = "v148a-r1-exact-v76-plus-frozen-obligation-routing-v1"
PCR_REVISION = "v148a-r1-version-bound-obligation-pcr-v1"
NEUTRAL = ("source", "subset", "question", "answer", "public_test", "difficulty")
FORBIDDEN = ("correctness", "checklists", "checklist_dimensions", "checklist_scores", "score", "private_test")
SUPPORTED_V76 = {"python", "cpp", "java"}
OBLIGATIONS = {
    "O_FUNC": {"dimension": "Correctness Verification", "query": "correctness computation condition comparison return loop call value semantics algorithm", "kinds": {"RETURN","CONDITION","LOOP","ASSIGNMENT","CALL","FUNCTION"}},
    "O_BOUNDARY": {"dimension": "Robustness Validation", "query": "robustness boundary empty null none exception guard index range input validation malformed edge case", "kinds": {"CONDITION","LOOP","EXCEPTION","ASSERT","INPUT","INDEX"}},
    "O_OUTPUT": {"dimension": "Output Format Compliance", "query": "output return print format order type serialization interface whitespace delimiter", "kinds": {"RETURN","OUTPUT","CALL","FORMAT"}},
}

PREP, WDIR, PDIR, ADIR, OUT = ROOT/"preparation", ROOT/"wrsg", ROOT/"pcr", ROOT/"audit", ROOT/"output"
SELF_TEST=OUT/"self_test.json"; DATA_AUDIT=PREP/"dataset_schema_audit.json"; NEUTRAL_ROWS=PREP/"neutral_rows_no_target.jsonl"; NEUTRAL_FREEZE=PREP/"neutral_rows_freeze.json"
ARTIFACTS=PREP/"code_artifacts_no_target.jsonl"; EXTRACTION_AUDIT=PREP/"code_extraction_audit.json"; STRUCTURAL=WDIR/"structural_wrsg_no_target.jsonl"; STRUCTURAL_ERRORS=WDIR/"structural_wrsg_errors.jsonl"; STRUCTURAL_FREEZE=WDIR/"structural_wrsg_freeze.json"
PILOT_MANIFEST=PREP/"pilot_manifest_no_target.jsonl"; PILOT_FREEZE=PREP/"pilot_manifest_freeze.json"; PILOT_ROUTING=WDIR/"pilot_answer_specific_wrsg_routing_no_target.jsonl"; PILOT_ROUTING_ERRORS=WDIR/"pilot_wrsg_routing_errors.jsonl"; PILOT_ROUTING_FREEZE=WDIR/"pilot_wrsg_routing_freeze.json"
PILOT_PCR=PDIR/"pilot_version_bound_pcr_no_target.jsonl"; PILOT_PCR_FREEZE=PDIR/"pilot_pcr_freeze.json"; PILOT_AUDIT=ADIR/"pilot_end_to_end_audit.json"; FULL_AUTH=ADIR/"full_wrsg_authorization.json"
FULL_ROUTING=WDIR/"full_answer_specific_wrsg_routing_no_target.jsonl"; FULL_ROUTING_ERRORS=WDIR/"full_wrsg_routing_errors.jsonl"; FULL_ROUTING_FREEZE=WDIR/"full_wrsg_routing_freeze.json"; FULL_PCR=PDIR/"full_version_bound_pcr_no_target.jsonl"; FULL_PCR_FREEZE=PDIR/"full_pcr_freeze.json"; FINAL=OUT/"final_report.json"; READ_AUDIT=OUT/"read_access_audit.json"


def ensure(p: Path): p.mkdir(parents=True, exist_ok=True)
def hr(t: str): print("="*120, flush=True); print(t, flush=True); print("="*120, flush=True)
def canonical(v: Any)->str: return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),default=str)
def sha_text(v: Any)->str: return hashlib.sha256(str(v).encode("utf-8",errors="ignore")).hexdigest()
def sha_file(p: Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def object_hash(v: Any)->str: return sha_text(canonical(v))
def atomic_json(p: Path,v: Any):
    ensure(p.parent); q=p.with_name(p.name+f".tmp.{os.getpid()}"); q.write_text(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True,default=str),encoding="utf-8"); os.replace(q,p)
def atomic_jsonl(p: Path, rows: Iterable[Mapping[str,Any]]):
    ensure(p.parent); q=p.with_name(p.name+f".tmp.{os.getpid()}")
    with q.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(dict(r),ensure_ascii=False,sort_keys=True,default=str)+"\n")
    os.replace(q,p)
def append_jsonl(p: Path,r: Mapping[str,Any]):
    ensure(p.parent)
    with p.open("a",encoding="utf-8") as f: f.write(json.dumps(dict(r),ensure_ascii=False,sort_keys=True,default=str)+"\n"); f.flush(); os.fsync(f.fileno())
def iter_jsonl(p: Path)->Iterator[Dict[str,Any]]:
    with p.open("r",encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                x=json.loads(line)
                if not isinstance(x,dict): raise TypeError(f"Expected object at {p}:{n}")
                yield x
def ratio(a:float,b:float)->float: return a/b if b else 0.0
def minmax(xs:Sequence[float])->List[float]:
    fs=[float(x) for x in xs if math.isfinite(float(x))]
    if not fs:return [0.0]*len(xs)
    lo,hi=min(fs),max(fs)
    if hi<=lo:return [1.0 if math.isfinite(float(x)) else 0.0 for x in xs]
    return [(float(x)-lo)/(hi-lo) if math.isfinite(float(x)) else 0.0 for x in xs]
def stable_score(*parts:Any)->float: return int(sha_text("::".join(map(str,parts)))[:16],16)/float(16**16)

# Strict top-level projection: forbidden values are skipped syntactically.
DEC=json.JSONDecoder()
def ws(s:str,i:int)->int:
    while i<len(s) and s[i] in " \t\r\n": i+=1
    return i
def skip_string(s:str,i:int)->int:
    i+=1
    while i<len(s):
        if s[i]=="\\": i+=2; continue
        if s[i]=='"': return i+1
        i+=1
    raise ValueError("unterminated string")
def skip_value(s:str,i:int)->int:
    i=ws(s,i); c=s[i]
    if c=='"': return skip_string(s,i)
    if c in "[{":
        op,cl=c,("}" if c=="{" else "]"); depth=0; ins=False; esc=False
        while i<len(s):
            c=s[i]
            if ins:
                if esc: esc=False
                elif c=="\\": esc=True
                elif c=='"': ins=False
            else:
                if c=='"': ins=True
                elif c==op: depth+=1
                elif c==cl:
                    depth-=1
                    if depth==0:return i+1
            i+=1
        raise ValueError("unterminated container")
    while i<len(s) and s[i] not in ",}": i+=1
    return i
def project_line(line:str)->Tuple[Dict[str,Any],List[str]]:
    s=line.strip(); i=ws(s,0)
    if not s or s[i]!="{": raise ValueError("top-level object required")
    i+=1; out={}; keys=[]
    while True:
        i=ws(s,i)
        if s[i]=="}": return out,keys
        key,j=DEC.raw_decode(s,i); keys.append(key); i=ws(s,j)
        if s[i] != ":": raise ValueError("colon required")
        i=ws(s,i+1)
        if key in NEUTRAL: out[key],i=DEC.raw_decode(s,i)
        else: i=skip_value(s,i)
        i=ws(s,i)
        if s[i]==",": i+=1; continue
        if s[i]=="}": return out,keys
        raise ValueError("comma or end required")

def write_read(stage:str,n:int=0):
    a={"version":"V148A_R1_READ_ACCESS_AUDIT_V1","revision":REVISION,"stages":{},"allowed_fields":list(NEUTRAL),"forbidden_fields":list(FORBIDDEN),**{f"{k}_deserialized":False for k in FORBIDDEN},"target_values_used_for_selection":False,"target_values_used_for_routing":False,"target_values_used_for_pcr":False}
    if READ_AUDIT.is_file():
        old=json.loads(READ_AUDIT.read_text(encoding="utf-8")); a.update(old)
    stages=dict(a.get("stages",{})); stages[stage]={"dataset_line_n":n,"neutral_fields":list(NEUTRAL),"forbidden_values_deserialized":[]}; a["stages"]=stages; atomic_json(READ_AUDIT,a); return a

FENCE=re.compile(r"```([A-Za-z0-9_+\-#.]*)[ \t]*\n(.*?)```",re.S)
ALIASES={"py":"python","python3":"python","c++":"cpp","cplusplus":"cpp","cc":"cpp","cxx":"cpp","js":"javascript","ts":"typescript","cs":"csharp","c#":"csharp","sh":"bash","shell":"bash"}
def norm_lang(x:str)->str:
    x=str(x or "").strip().lower(); return ALIASES.get(x,x)
def likeness(s:str)->float:
    ls=[x for x in str(s).splitlines() if x.strip()]
    if not ls:return 0.0
    pat=re.compile(r"\b(def|class|function|public|private|static|if|for|while|return|throw|try|except|catch|import|from|using)\b|#include|[{};]|(?<![=!<>])=(?!=)")
    return sum(bool(pat.search(x)) for x in ls)/len(ls)
def detect_language(code:str,decl:str="",source:str="")->str:
    d=norm_lang(decl)
    if d and d not in {"text","plaintext"}:return d
    t=str(code); low=t.lower()
    if source in {"mbpp","codeforce","live-code-bench","debug"}:return "python"
    if "#include" in t or "std::" in t:return "cpp"
    if re.search(r"\b(public|private|protected)\s+(static\s+)?(class|void|int|String|boolean)\b",t):return "java"
    if "using system" in low:return "csharp"
    if "<?php" in low:return "php"
    if "console.log" in t or re.search(r"\b(function|const|let|var)\b",t):return "javascript"
    if re.search(r"^\s*(def|class)\s+\w+",t,re.M):return "python"
    if re.search(r"^\s*(echo|awk|sed|grep)\b",t,re.M):return "bash"
    return "unknown"
def extract_code(answer:str,source:str)->Dict[str,Any]:
    answer=str(answer)
    if source!="stackoverflow": code=answer.strip(); lang=detect_language(code,source=source); mode="DIRECT_ANSWER"
    else:
        cand=[]
        for idx,(tag,block) in enumerate(FENCE.findall(answer)):
            code0=block.strip(); lang0=detect_language(code0,tag,source); lk=likeness(code0); ln=len(code0.splitlines())
            if lk>=.15 and ln: cand.append((idx,lang0,code0,lk,ln))
        if cand:
            weights=collections.Counter()
            for _,lang0,_,lk,ln in cand:weights[lang0]+=ln*max(.1,lk)
            lang=max(weights,key=lambda x:(weights[x],x)); code="\n\n".join(c for _,l,c,_,_ in cand if l==lang); mode="FENCED_PRIMARY_LANGUAGE"
        else:
            blocks=[]; cur=[]
            for line in answer.splitlines():
                if line.startswith("    ") or line.startswith("\t"): cur.append(line[4:] if line.startswith("    ") else line.lstrip("\t"))
                else:
                    if len(cur)>=2: blocks.append("\n".join(cur))
                    cur=[]
            if len(cur)>=2:blocks.append("\n".join(cur))
            blocks=[b for b in blocks if likeness(b)>=.15]
            if blocks: code=max(blocks,key=lambda b:(likeness(b),len(b))); lang=detect_language(code,source=source); mode="INDENTED_BLOCK"
            else:
                ls=[x for x in answer.splitlines() if likeness(x)>=.5]; code="\n".join(ls); lang=detect_language(code,source=source); mode="CODELIKE_LINES" if code else "NO_EXTRACTABLE_CODE"
    return {"code":code,"language":lang,"extraction_mode":mode,"answer_sha256":sha_text(answer),"code_artifact_sha256":sha_text(code),"answer_line_n":len(answer.splitlines()),"code_line_n":len(code.splitlines()) if code else 0,"code_nonempty":bool(code.strip()),"code_likeness":likeness(code)}

def tokens(s:str)->List[str]:return [x.lower() for x in re.findall(r"[A-Za-z_]\w*|\d+",str(s))]
def overlap(a:str,b:str)->float:
    x,y=set(tokens(a)),set(tokens(b)); return len(x&y)/math.sqrt(len(x)*len(y)) if x and y else 0.0
def complexity(s:str)->float:return float(len(re.findall(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|[-+*/%<>{}()[\].,:;]",str(s))))
def kind(line:str,node_type:str="")->str:
    x=str(line).strip().lower()
    if node_type=="Return" or x.startswith("return"):return "RETURN"
    if node_type in {"If","Compare","Match"} or x.startswith(("if ","elif ","switch ")):return "CONDITION"
    if node_type in {"For","AsyncFor","While"} or x.startswith(("for ","while ")):return "LOOP"
    if node_type in {"Try","Raise"} or x.startswith(("try:","except ","catch ","throw ","raise ")):return "EXCEPTION"
    if node_type=="Assert" or x.startswith("assert "):return "ASSERT"
    if re.search(r"\b(input|readline|scanner|cin\s*>>)\b",x):return "INPUT"
    if re.search(r"\b(print|printf|cout\s*<<|console\.log)\b",x):return "OUTPUT"
    if node_type in {"Assign","AnnAssign","AugAssign"} or re.search(r"(?<![=!<>])=(?!=)",x):return "ASSIGNMENT"
    if node_type in {"FunctionDef","AsyncFunctionDef"}:return "FUNCTION"
    if node_type=="Call" or re.search(r"\b[A-Za-z_]\w*\s*\(",x):return "CALL"
    if "[" in x and "]" in x:return "INDEX"
    return "STATEMENT"
def fragment(lines:Sequence[str],a:int,b:int)->str:return "\n".join(lines[max(1,a)-1:min(len(lines),max(a,b))])

def structural_wrsg(code:str,source_id:str,language:str)->Dict[str,Any]:
    lines=code.splitlines(); nodes=[]; edges=[]; regions=[]
    def node(tp,name,a,b,frag,attrs=None):
        nid=f"N{len(nodes):05d}"; nodes.append({"node_id":nid,"node_type":tp,"name":name,"start_line":a,"end_line":b,"fragment":frag,"attributes":dict(attrs or {})}); return nid
    file_id=node("file","module",1,max(1,len(lines)),code,{"language":language}); owner=file_id; prev=None; vars={}
    ast_mode=False; tree=None
    if language=="python":
        try: tree=ast.parse(code); ast_mode=True
        except Exception: pass
    if ast_mode:
        parent={}
        for p in ast.walk(tree):
            for c in ast.iter_child_nodes(p):parent[c]=p
        scope_nodes={id(tree):file_id}
        for n in ast.walk(tree):
            if not hasattr(n,"lineno"):continue
            a=int(n.lineno); b=int(getattr(n,"end_lineno",a) or a); frag=fragment(lines,a,b); tp=type(n).__name__
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                nid=node("function",n.name,a,b,frag,{"async":isinstance(n,ast.AsyncFunctionDef)}); edges.append({"source":file_id,"relation":"contains","target":nid,"attributes":{}}); scope_nodes[id(n)]=nid
            elif isinstance(n,ast.ClassDef):
                nid=node("class",n.name,a,b,frag); edges.append({"source":file_id,"relation":"contains","target":nid,"attributes":{}}); scope_nodes[id(n)]=nid
            elif isinstance(n,ast.Name):
                name=n.id
                if name not in vars:vars[name]=node("variable",name,a,a,frag); edges.append({"source":file_id,"relation":"contains","target":vars[name],"attributes":{}})
                rel="writes" if isinstance(n.ctx,ast.Store) else "reads"; edges.append({"source":file_id,"relation":rel,"target":vars[name],"attributes":{"line":a}})
            if isinstance(n,(ast.If,ast.For,ast.AsyncFor,ast.While,ast.Try,ast.With,ast.AsyncWith,ast.Return,ast.Raise,ast.Assert,ast.Match,ast.Call,ast.Assign,ast.AnnAssign,ast.AugAssign)):
                k=kind(frag,tp); rid=f"R{len(regions):03d}"; regions.append({"region_id":rid,"start_line":a,"end_line":b,"line_n":b-a+1,"node_type":tp,"kind":k,"fragment":frag,"lexical_complexity":complexity(frag)})
                lid=node("logic_spec",k,a,b,frag,{"kind":k}); edges.append({"source":lid,"relation":"anchored_at","target":file_id,"attributes":{}})
                if prev is not None:edges.append({"source":prev,"relation":"flows_to","target":lid,"attributes":{}})
                prev=lid
                if isinstance(n,ast.Call):
                    nm=n.func.id if isinstance(n.func,ast.Name) else (n.func.attr if isinstance(n.func,ast.Attribute) else "<dynamic>"); cid=node("function",nm,a,b,frag,{"external_or_dynamic":True}); edges.append({"source":file_id,"relation":"calls","target":cid,"attributes":{"line":a}})
    else:
        for ln,line in enumerate(lines,1):
            if not line.strip():continue
            fm=re.search(r"(?:def|function|[\w<>\[\],?]+)\s+([A-Za-z_]\w*)\s*\(",line)
            if fm: owner=node("function",fm.group(1),ln,ln,line); edges.append({"source":file_id,"relation":"contains","target":owner,"attributes":{}})
            cm=re.search(r"\b(class|interface|struct)\s+([A-Za-z_]\w*)",line)
            if cm: owner=node("class",cm.group(2),ln,ln,line); edges.append({"source":file_id,"relation":"contains","target":owner,"attributes":{}})
            for name in re.findall(r"\b([A-Za-z_]\w*)\s*(?:=|\+=|-=|\*=|/=)",line):
                if name not in vars:vars[name]=node("variable",name,ln,ln,line); edges.append({"source":owner,"relation":"contains","target":vars[name],"attributes":{}})
                edges.append({"source":owner,"relation":"writes","target":vars[name],"attributes":{"line":ln}})
            k=kind(line)
            if k!="STATEMENT":
                rid=f"R{len(regions):03d}"; regions.append({"region_id":rid,"start_line":ln,"end_line":ln,"line_n":1,"node_type":"Line","kind":k,"fragment":line,"lexical_complexity":complexity(line)})
                lid=node("logic_spec",k,ln,ln,line,{"kind":k}); edges.append({"source":lid,"relation":"anchored_at","target":owner,"attributes":{}})
                if prev is not None:edges.append({"source":prev,"relation":"flows_to","target":lid,"attributes":{}})
                prev=lid
    if not regions:
        for ln,line in enumerate(lines[:MAX_REGIONS],1):
            if line.strip():regions.append({"region_id":f"R{len(regions):03d}","start_line":ln,"end_line":ln,"line_n":1,"node_type":"Line","kind":kind(line),"fragment":line,"lexical_complexity":complexity(line)})
    regions=regions[:MAX_REGIONS]; nc=collections.Counter(n["node_type"] for n in nodes); ec=collections.Counter(e["relation"] for e in edges)
    out={"version":"V148A_R1_STRUCTURAL_WRSG_ROW_V1","wrsg_revision":WRSG_REVISION,"source_id":source_id,"artifact_sha256":sha_text(code),"language":language,"parse_mode":"PYTHON_AST" if ast_mode else "GENERIC_STRUCTURAL","nodes":nodes,"edges":edges,"regions":regions,"node_counts":dict(nc),"edge_counts":dict(ec),"node_n":len(nodes),"edge_n":len(edges),"region_n":len(regions),"routing_only_not_program_evidence":True,"wrsg_score_is_verdict_authority":False,"targets_read":False}; out["graph_sha256"]=object_hash(out); return out

def import_v130():
    if not V130_RUNTIME.is_file():raise FileNotFoundError(V130_RUNTIME)
    os.environ.update({"V130A_ROOT":str(V133C_ROOT),"V130A_OUTPUT_DIR":str(OUT),"V130A_LINEAGE_DIR":str(V133C_ROOT/"frozen_upstream"),"V130A_DATASET_PATH":str(DATASET),"V130A_DEVICE":DEVICE,"V130A_MAX_REGIONS":str(MAX_REGIONS),"V130A_RESUME":"1" if RESUME else "0","V130A_RESET":"1" if RESET else "0"})
    spec=importlib.util.spec_from_file_location("v148a_v130",V130_RUNTIME)
    if spec is None or spec.loader is None:raise RuntimeError("cannot import v130a_base")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name in ("make_model_row","infer_v76_full","neutralize","raw_v76_score","candidate_regions"):
        if not hasattr(m,name):raise RuntimeError(f"v130a_base missing {name}")
    m.ExactV76Bridge=getattr(getattr(m,"Models",None),"ExactV76Bridge",None)
    if m.ExactV76Bridge is None:raise RuntimeError("ExactV76Bridge unavailable")
    return m

def exact_route(base,bridge,art):
    old=getattr(base,"MAX_REGIONS",None)
    if old is not None:base.MAX_REGIONS=MAX_REGIONS
    try: rec=base.candidate_regions(art["code"])
    finally:
        if old is not None:base.MAX_REGIONS=old
    regs=[dict(x) for x in rec.get("regions",[])[:MAX_REGIONS]]
    if not regs:raise RuntimeError("NO_EXACT_REGIONS")
    baseline=base.infer_v76_full(bridge,base.make_model_row(art["source_id"]+"::base",art["code"],art["question"],art["public_test"]))
    for r in regs:
        try:
            masked=base.infer_v76_full(bridge,base.make_model_row(art["source_id"]+"::"+str(r["region_id"]),base.neutralize(art["code"],r),art["question"],art["public_test"])); s=base.raw_v76_score(baseline,masked)
            r.update({"v76_embedding_l2":float(s["embedding_l2"]),"v76_logit_l2":float(s["logit_l2"]),"v76_margin_delta":float(s["margin_delta"]),"v76_combined":float(s["combined"])})
        except Exception as e:r["v76_combined"]=float("-inf"); r["v76_region_error"]=repr(e)
    if not any(math.isfinite(float(r.get("v76_combined",float("-inf")))) for r in regs):raise RuntimeError("NO_FINITE_V76_SCORE")
    return regs,str(rec.get("parse_mode","UNKNOWN"))

def obligation_routes(source_id:str,question:str,regions:Sequence[Mapping[str,Any]],exact:bool)->Dict[str,Any]:
    vn=minmax([float(r.get("v76_combined",float("-inf"))) for r in regions]); out={}
    for oid,cfg in OBLIGATIONS.items():
        ranked=[]
        for i,r0 in enumerate(regions):
            r=dict(r0); lex=overlap(question+" "+cfg["query"],r.get("fragment","")); prior=1.0 if r.get("kind") in cfg["kinds"] else .25; span=min(1.0,math.log1p(float(r.get("line_n",1)))/math.log1p(20))
            if exact:score=.55*vn[i]+.30*lex+.10*prior+.05*span; backend="EXACT_V76_PLUS_FROZEN_OBLIGATION_ROUTING"
            else:score=.60*lex+.25*prior+.10*span+.05*stable_score(source_id,oid,r.get("region_id"),ROUTER_REVISION); backend="TARGET_FREE_STRUCTURAL_FALLBACK"
            r.update({"obligation_id":oid,"dimension":cfg["dimension"],"route_score":float(score),"route_backend":backend,"route_score_is_program_evidence":False}); ranked.append(r)
        ranked.sort(key=lambda r:(-float(r["route_score"]),str(r["region_id"])))
        out[oid]={"obligation_id":oid,"dimension":cfg["dimension"],"route_backend":ranked[0]["route_backend"] if ranked else "NO_ROUTE","ranked_regions":ranked,"top_region_ids":[str(r["region_id"]) for r in ranked[:PCR_TOP_K]],"routing_only_not_program_evidence":True}
    return out

def self_test():
    hr("V148A-R1 SELF TEST"); sample={"source":"mbpp","subset":"mbpp","question":"Return one.","answer":"def f(x):\n    if x:\n        return 1\n    return 0\n","public_test":{"input":["assert f(1)==1"],"output":None,"is_assert":True},"difficulty":"Easy","correctness":"SECRET","private_test":{"input":["SECRET"]}}
    selected,keys=project_line(json.dumps(sample)); ext=extract_code(selected["answer"],selected["source"]); graph=structural_wrsg(ext["code"],"mbpp-0000",ext["language"]); routes=obligation_routes("mbpp-0000",selected["question"],graph["regions"],False)
    checks={"neutral_projection":set(selected)==set(NEUTRAL),"targets_not_projected":not any(k in selected for k in FORBIDDEN),"forbidden_keys_seen":all(k in keys for k in ("correctness","private_test")),"code_extracted":ext["code_nonempty"],"wrsg_nonempty":graph["node_n"]>0 and graph["region_n"]>0,"three_routes":set(routes)==set(OBLIGATIONS),"wrsg_not_evidence":graph["routing_only_not_program_evidence"] and not graph["wrsg_score_is_verdict_authority"]}
    report={"status":"V148A_R1_SELF_TEST_PASSED" if all(checks.values()) else "V148A_R1_SELF_TEST_FAILED","checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(SELF_TEST,report); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("self-test failed")
    return report

def scan_dataset():
    hr("V148A-R1 STRICT TARGET-BLIND DATASET SCAN")
    if not DATASET.is_file():raise FileNotFoundError(DATASET)
    rows=[]; invalid=[]; occ=collections.Counter(); sources=collections.Counter(); subsets=collections.Counter(); difficulties=collections.Counter(); keys_seen=collections.Counter()
    with DATASET.open("r",encoding="utf-8",errors="strict") as f:
        for row_index,line in enumerate(f):
            if not line.strip():continue
            try:
                x,keys=project_line(line); [keys_seen.update([k]) for k in keys]
                missing=[k for k in NEUTRAL if k not in x]
                if missing:raise ValueError(f"missing {missing}")
                source=str(x["source"]); sid=f"{source}-{occ[source]:04d}"; occ[source]+=1; q=str(x["question"]); a=str(x["answer"])
                r={"version":"V148A_R1_NEUTRAL_ROW_V1","source_id":sid,"row_index":row_index,"source":source,"subset":str(x["subset"]),"difficulty":str(x["difficulty"]),"question":q,"answer":a,"public_test":x["public_test"],"question_sha256":sha_text(q),"answer_sha256":sha_text(a),"targets_read":False}; r["neutral_row_sha256"]=object_hash(r); rows.append(r); sources[source]+=1; subsets[r["subset"]]+=1; difficulties[r["difficulty"]]+=1
            except Exception as e:invalid.append({"row_index":row_index,"error":repr(e)})
    atomic_jsonl(NEUTRAL_ROWS,rows); checks={"sha_exact":sha_file(DATASET)==EXPECTED_SHA,"row_n_exact":len(rows)==EXPECTED_N,"invalid_zero":not invalid,"source_counts_exact":dict(sources)=={"stackoverflow":1100,"mbpp":800,"codeforce":800,"live-code-bench":800,"debug":799},"neutral_fields_present":all(keys_seen[k]==EXPECTED_N for k in NEUTRAL),"forbidden_values_not_deserialized":True,"ids_unique":len({r["source_id"] for r in rows})==len(rows)}
    report={"status":"V148A_R1_DATASET_SCAN_PASSED" if all(checks.values()) else "V148A_R1_DATASET_SCAN_FAILED","row_n":len(rows),"dataset_sha256":sha_file(DATASET),"source_counts":dict(sources),"subset_counts":dict(subsets),"difficulty_counts":dict(difficulties),"key_presence":{k:keys_seen[k] for k in (*NEUTRAL,*FORBIDDEN)},"invalid":invalid,"neutral_rows_sha256":sha_file(NEUTRAL_ROWS),"checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(DATA_AUDIT,report); atomic_json(NEUTRAL_FREEZE,{"status":"V148A_R1_NEUTRAL_ROWS_FROZEN","row_n":len(rows),"sha256":sha_file(NEUTRAL_ROWS),"targets_read":False}); write_read("scan_dataset",len(rows)); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("dataset scan failed")
    return report

def extract_artifacts():
    hr("V148A-R1 EXTRACT ANSWER-SPECIFIC CODE ARTIFACTS")
    if not NEUTRAL_FREEZE.is_file():scan_dataset()
    out=[]; langs=collections.Counter(); modes=collections.Counter()
    for r in iter_jsonl(NEUTRAL_ROWS):
        e=extract_code(r["answer"],r["source"]); x={k:r[k] for k in ("source_id","row_index","source","subset","difficulty","question","question_sha256","public_test","answer_sha256")}; x.update(e); x.update({"version":"V148A_R1_CODE_ARTIFACT_V1","artifact_version_bound":True,"targets_read":False}); x["artifact_manifest_sha256"]=object_hash(x); out.append(x); langs[x["language"]]+=1; modes[(x["source"],x["extraction_mode"])]+=1
    atomic_jsonl(ARTIFACTS,out); non=sum(x["code_nonempty"] for x in out); coverage=ratio(non,len(out)); checks={"row_n_exact":len(out)==EXPECTED_N,"coverage_ge_097":coverage>=.97,"codegen_nonempty":all(x["code_nonempty"] for x in out if x["source"]!="stackoverflow"),"hashes_exact":all(sha_text(x["code"])==x["code_artifact_sha256"] for x in out),"targets_closed":True}
    report={"status":"V148A_R1_CODE_EXTRACTION_PASSED" if all(checks.values()) else "V148A_R1_CODE_EXTRACTION_FAILED","row_n":len(out),"code_nonempty_n":non,"code_extraction_coverage":coverage,"language_counts":dict(langs),"source_mode_counts":{f"{s}:{m}":n for (s,m),n in modes.items()},"artifacts_sha256":sha_file(ARTIFACTS),"checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(EXTRACTION_AUDIT,report); write_read("extract_code"); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("code extraction failed")
    return report

def build_wrsg():
    hr("V148A-R1 BUILD ANSWER-SPECIFIC STRUCTURAL WRSG")
    if not EXTRACTION_AUDIT.is_file():extract_artifacts()
    arts=list(iter_jsonl(ARTIFACTS)); arts=arts[:LIMIT] if LIMIT>0 else arts; graphs=[]; errors=[]; modes=collections.Counter(); edge_types=collections.Counter()
    for i,a in enumerate(arts,1):
        try:
            g=structural_wrsg(a["code"],a["source_id"],a["language"]); g.update({"source":a["source"],"subset":a["subset"],"row_index":a["row_index"],"question_sha256":a["question_sha256"],"answer_sha256":a["answer_sha256"],"artifact_hash_matches":g["artifact_sha256"]==a["code_artifact_sha256"]}); g["graph_sha256"]=object_hash(g); graphs.append(g); modes[g["parse_mode"]]+=1; edge_types.update(g["edge_counts"])
        except Exception as e:errors.append({"source_id":a["source_id"],"error":repr(e),"traceback":traceback.format_exc()[:4000]})
        if i%250==0 or i==len(arts):print(f"wrsg={i}/{len(arts)}",flush=True)
    atomic_jsonl(STRUCTURAL,graphs); atomic_jsonl(STRUCTURAL_ERRORS,errors); coverage=ratio(sum(g["node_n"]>0 and g["region_n"]>0 for g in graphs),len(arts)); checks={"accounted":len(graphs)+len(errors)==len(arts),"coverage_ge_097":coverage>=.97,"version_binding":all(g["artifact_hash_matches"] for g in graphs),"routing_only":all(g["routing_only_not_program_evidence"] and not g["wrsg_score_is_verdict_authority"] for g in graphs),"flow_and_anchor_edges":{ "flows_to","anchored_at"}.issubset(set(edge_types)),"targets_closed":True}
    report={"status":"V148A_R1_STRUCTURAL_WRSG_FROZEN" if all(checks.values()) else "V148A_R1_STRUCTURAL_WRSG_FAILED","requested_n":len(arts),"graph_n":len(graphs),"error_n":len(errors),"structural_wrsg_coverage":coverage,"parse_mode_counts":dict(modes),"edge_type_totals":dict(edge_types),"sha256":sha_file(STRUCTURAL),"checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(STRUCTURAL_FREEZE,report); write_read("build_wrsg"); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("WRSG build failed")
    return report

def freeze_pilot():
    hr("V148A-R1 FREEZE TARGET-BLIND PILOT")
    if not STRUCTURAL_FREEZE.is_file():build_wrsg()
    arts=list(iter_jsonl(ARTIFACTS)); graphs={g["source_id"]:g for g in iter_jsonl(STRUCTURAL)}; eligible=[a for a in arts if a["code_nonempty"] and a["source_id"] in graphs and graphs[a["source_id"]]["region_n"]>0]; groups=collections.defaultdict(list)
    for a in eligible:groups[a["source"]].append(a)
    sources=sorted(groups); base=PILOT_N//len(sources); rem=PILOT_N%len(sources); selected=[]
    for j,s in enumerate(sources):selected += sorted(groups[s],key=lambda a:(sha_text("v148a-pilot::"+a["source_id"]+"::"+a["code_artifact_sha256"]),a["source_id"]))[:base+(1 if j<rem else 0)]
    rows=[]
    for pos,a in enumerate(selected[:PILOT_N]):rows.append({"version":"V148A_R1_PILOT_ROW_V1","pilot_position":pos,"source_id":a["source_id"],"row_index":a["row_index"],"source":a["source"],"subset":a["subset"],"language":a["language"],"answer_sha256":a["answer_sha256"],"artifact_sha256":a["code_artifact_sha256"],"structural_graph_sha256":graphs[a["source_id"]]["graph_sha256"],"selected_by":"SOURCE_BALANCED_STABLE_SHA256","targets_read":False})
    atomic_jsonl(PILOT_MANIFEST,rows); counts=collections.Counter(r["source"] for r in rows); checks={"pilot_n_exact":len(rows)==PILOT_N,"ids_unique":len({r["source_id"] for r in rows})==len(rows),"all_sources":set(counts)=={"stackoverflow","mbpp","codeforce","live-code-bench","debug"},"targets_closed":True}; report={"status":"V148A_R1_PILOT_FROZEN" if all(checks.values()) else "V148A_R1_PILOT_FAILED","pilot_n":len(rows),"source_counts":dict(counts),"language_counts":dict(collections.Counter(r["language"] for r in rows)),"sha256":sha_file(PILOT_MANIFEST),"checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(PILOT_FREEZE,report); write_read("freeze_pilot"); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("pilot freeze failed")
    return report

def route(pilot:bool):
    title="PILOT" if pilot else "FULL"; hr(f"V148A-R1 RUN {title} ANSWER-SPECIFIC WRSG ROUTING")
    if pilot and not PILOT_FREEZE.is_file():freeze_pilot()
    if not pilot and not FULL_AUTH.is_file():raise RuntimeError("full routing not authorized")
    arts={a["source_id"]:a for a in iter_jsonl(ARTIFACTS)}; ids=[r["source_id"] for r in iter_jsonl(PILOT_MANIFEST)] if pilot else sorted(arts,key=lambda x:arts[x]["row_index"]); rows=[arts[i] for i in ids]; graphs={g["source_id"]:g for g in iter_jsonl(STRUCTURAL)}
    op,ep,fp=(PILOT_ROUTING,PILOT_ROUTING_ERRORS,PILOT_ROUTING_FREEZE) if pilot else (FULL_ROUTING,FULL_ROUTING_ERRORS,FULL_ROUTING_FREEZE)
    if RESET:
        for p in (op,ep,fp):p.unlink(missing_ok=True)
    done={r["source_id"] for r in iter_jsonl(op)} if RESUME and op.is_file() else set(); base=bridge=None; runtime_error=None; exact_requested=BACKEND=="exact_v76" and (pilot or FULL_EXACT)
    if exact_requested:
        try:base=import_v130(); bridge=base.ExactV76Bridge()
        except Exception as e:
            runtime_error=repr(e)
            if not ALLOW_FALLBACK:raise
    counters=collections.Counter()
    for i,a in enumerate(rows,1):
        if a["source_id"] in done:counters["resumed"]+=1;continue
        eligible=exact_requested and a["language"] in SUPPORTED_V76; exact=False; err=None
        try:
            structural_regions=[dict(x) for x in graphs[a["source_id"]]["regions"]]
            if not a["code_nonempty"] or not structural_regions:
                out={"version":"V148A_R1_WRSG_ROUTING_ROW_V1","source_id":a["source_id"],"row_index":a["row_index"],"source":a["source"],"subset":a["subset"],"language":a["language"],"question_sha256":a["question_sha256"],"answer_sha256":a["answer_sha256"],"artifact_sha256":a["code_artifact_sha256"],"structural_graph_sha256":graphs[a["source_id"]]["graph_sha256"],"wrsg_revision":WRSG_REVISION,"router_revision":ROUTER_REVISION,"routing_status":"UNROUTABLE_NO_CODE_ARTIFACT","exact_v76_requested":exact_requested,"exact_v76_eligible":False,"exact_v76_available":False,"exact_v76_error":None,"exact_parse_mode":None,"region_n":0,"regions":[],"obligation_routes":{},"routing_only_not_program_evidence":True,"routing_used_as_verdict_authority":False,"targets_read":False}; out["routing_sha256"]=object_hash(out); append_jsonl(op,out);counters["unroutable_no_code"]+=1;counters["written"]+=1;continue
            if eligible and base is not None:
                try:regs,parse=exact_route(base,bridge,a); exact=True;counters["exact_success"]+=1
                except Exception as e:
                    err=repr(e);counters["exact_error"]+=1
                    if not ALLOW_FALLBACK:raise
                    regs=structural_regions;parse=None;counters["fallback_after_error"]+=1
            else:regs=structural_regions;parse=None;counters["fallback"]+=1
            routes=obligation_routes(a["source_id"],a["question"],regs,exact); out={"version":"V148A_R1_WRSG_ROUTING_ROW_V1","source_id":a["source_id"],"row_index":a["row_index"],"source":a["source"],"subset":a["subset"],"language":a["language"],"question_sha256":a["question_sha256"],"answer_sha256":a["answer_sha256"],"artifact_sha256":a["code_artifact_sha256"],"structural_graph_sha256":graphs[a["source_id"]]["graph_sha256"],"wrsg_revision":WRSG_REVISION,"router_revision":ROUTER_REVISION,"routing_status":"ROUTED","exact_v76_requested":exact_requested,"exact_v76_eligible":eligible,"exact_v76_available":exact,"exact_v76_error":err,"exact_parse_mode":parse,"region_n":len(regs),"regions":regs,"obligation_routes":routes,"routing_only_not_program_evidence":True,"routing_used_as_verdict_authority":False,"targets_read":False}; out["routing_sha256"]=object_hash(out); append_jsonl(op,out);counters["written"]+=1
        except Exception as e:append_jsonl(ep,{"source_id":a["source_id"],"error":repr(e),"traceback":traceback.format_exc()[:6000],"targets_read":False});counters["error"]+=1
        if i%25==0 or i==len(rows):print(f"{title.lower()}={i}/{len(rows)} {dict(counters)}",flush=True)
    outputs=list(iter_jsonl(op)) if op.is_file() else []; errors=list(iter_jsonl(ep)) if ep.is_file() else []; coverage=ratio(len(outputs),len(rows)); en=sum(r["exact_v76_eligible"] for r in outputs); sn=sum(r["exact_v76_available"] for r in outputs); sr=ratio(sn,en); routable=[r for r in outputs if r.get("routing_status")=="ROUTED"]; unroutable=[r for r in outputs if r.get("routing_status")=="UNROUTABLE_NO_CODE_ARTIFACT"]; checks={"accounted":{r["source_id"] for r in outputs}|{r["source_id"] for r in errors}==set(ids),"coverage_ge_gate":coverage>=(.95 if pilot else .97),"routing_status_complete":len(routable)+len(unroutable)==len(outputs),"three_routes_for_routable":all(set(r["obligation_routes"])==set(OBLIGATIONS) and all(r["obligation_routes"][o]["ranked_regions"] for o in OBLIGATIONS) for r in routable),"unroutable_has_no_fake_route":all(not r["obligation_routes"] and r["region_n"]==0 for r in unroutable),"exact_runtime_ready":base is not None if exact_requested else True,"supported_v76_success_ge_090":sr>=.90 if exact_requested and en else True,"fallback_explicit":all(r["exact_v76_available"] or all(x["route_backend"]=="TARGET_FREE_STRUCTURAL_FALLBACK" for x in r["obligation_routes"].values()) for r in routable),"routing_not_evidence":all(r["routing_only_not_program_evidence"] and not r["routing_used_as_verdict_authority"] for r in outputs),"targets_closed":True}
    report={"status":f"V148A_R1_{title}_WRSG_ROUTING_FROZEN" if all(checks.values()) else f"V148A_R1_{title}_WRSG_ROUTING_FAILED","requested_n":len(rows),"output_n":len(outputs),"routable_n":len(routable),"unroutable_no_code_n":len(unroutable),"error_n":len(errors),"routing_coverage":coverage,"exact_runtime":str(V130_RUNTIME),"exact_runtime_error":runtime_error,"exact_v76_eligible_n":en,"exact_v76_success_n":sn,"exact_v76_success_rate":sr,"backend_counts":dict(collections.Counter(next(iter(r["obligation_routes"].values()))["route_backend"] for r in routable)),"counters":dict(counters),"sha256":sha_file(op) if op.is_file() else None,"checks":checks,"all_passed":all(checks.values()),"targets_read":False}; atomic_json(fp,report); write_read("pilot_routing" if pilot else "full_routing"); print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError(f"{title} routing failed")
    return report

def pcr(pilot:bool):
    title="PILOT" if pilot else "FULL"; hr(f"V148A-R1 BUILD {title} VERSION-BOUND PCR"); rp,rf,op,of=(PILOT_ROUTING,PILOT_ROUTING_FREEZE,PILOT_PCR,PILOT_PCR_FREEZE) if pilot else (FULL_ROUTING,FULL_ROUTING_FREEZE,FULL_PCR,FULL_PCR_FREEZE)
    if not rf.is_file():route(pilot)
    arts={a["source_id"]:a for a in iter_jsonl(ARTIFACTS)}; rows=[]
    for r in iter_jsonl(rp):
        a=arts[r["source_id"]]; routes=[]
        if r.get("routing_status")=="ROUTED":
            for oid in ("O_FUNC","O_BOUNDARY","O_OUTPUT"):
                x=r["obligation_routes"][oid]; regs=[{"region_id":q["region_id"],"start_line":q["start_line"],"end_line":q["end_line"],"node_type":q.get("node_type"),"kind":q.get("kind"),"fragment":q.get("fragment"),"route_score":q["route_score"],"score_is_program_evidence":False} for q in x["ranked_regions"][:PCR_TOP_K]]; routes.append({"route_id":a["source_id"]+"::"+oid,"obligation_id":oid,"dimension":OBLIGATIONS[oid]["dimension"],"source_id":a["source_id"],"artifact_sha256":a["code_artifact_sha256"],"language":a["language"],"route_backend":x["route_backend"],"regions":regs,"pcr_only_candidate_discovery":True,"routing_used_as_program_evidence":False,"routing_used_as_verdict_authority":False})
            pcr_status="ROUTED"
        else:pcr_status="UNROUTABLE_NO_CODE_ARTIFACT"
        row={"version":"V148A_R1_PCR_ROW_V1","pcr_revision":PCR_REVISION,"source_id":a["source_id"],"row_index":a["row_index"],"source":a["source"],"subset":a["subset"],"artifact_sha256":a["code_artifact_sha256"],"answer_sha256":a["answer_sha256"],"question_sha256":a["question_sha256"],"language":a["language"],"pcr_status":pcr_status,"routes":routes,"route_n":len(routes),"regions_version_bound":all(x["artifact_sha256"]==a["code_artifact_sha256"] for x in routes),"targets_read":False};row["pcr_sha256"]=object_hash(row);rows.append(row)
    atomic_jsonl(op,rows); routable=[r for r in rows if r["pcr_status"]=="ROUTED"]; unroutable=[r for r in rows if r["pcr_status"]=="UNROUTABLE_NO_CODE_ARTIFACT"]; checks={"row_n_matches_routing":len(rows)==sum(1 for _ in iter_jsonl(rp)),"three_routes_for_routable":all(r["route_n"]==3 and {x["obligation_id"] for x in r["routes"]}==set(OBLIGATIONS) for r in routable),"zero_fake_routes_for_unroutable":all(r["route_n"]==0 and not r["routes"] for r in unroutable),"version_binding":all(r["regions_version_bound"] for r in rows),"routes_nonempty":all(x["regions"] for r in routable for x in r["routes"]),"routing_not_evidence":all(not x["routing_used_as_program_evidence"] and not x["routing_used_as_verdict_authority"] for r in routable for x in r["routes"]),"targets_closed":True}; report={"status":f"V148A_R1_{title}_PCR_FROZEN" if all(checks.values()) else f"V148A_R1_{title}_PCR_FAILED","row_n":len(rows),"routable_n":len(routable),"unroutable_no_code_n":len(unroutable),"route_n":sum(r["route_n"] for r in rows),"backend_counts":dict(collections.Counter(x["route_backend"] for r in routable for x in r["routes"])),"sha256":sha_file(op),"checks":checks,"all_passed":all(checks.values()),"targets_read":False};atomic_json(of,report);write_read("pilot_pcr" if pilot else "full_pcr");print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError(f"{title} PCR failed")
    return report

def audit_pilot():
    hr("V148A-R1 AUDIT ROW-TO-WRSG-TO-PCR PILOT")
    for p in (DATA_AUDIT,EXTRACTION_AUDIT,STRUCTURAL_FREEZE,PILOT_FREEZE,PILOT_ROUTING_FREEZE,PILOT_PCR_FREEZE,READ_AUDIT):
        if not p.is_file():raise FileNotFoundError(p)
    ds=json.loads(DATA_AUDIT.read_text());ex=json.loads(EXTRACTION_AUDIT.read_text());sg=json.loads(STRUCTURAL_FREEZE.read_text());pm=json.loads(PILOT_FREEZE.read_text());rr=json.loads(PILOT_ROUTING_FREEZE.read_text());pp=json.loads(PILOT_PCR_FREEZE.read_text());ra=json.loads(READ_AUDIT.read_text()); ids={r["source_id"] for r in iter_jsonl(PILOT_MANIFEST)}; rid={r["source_id"] for r in iter_jsonl(PILOT_ROUTING)}; pid={r["source_id"] for r in iter_jsonl(PILOT_PCR)}
    checks={"dataset_passed":ds["all_passed"],"extraction_passed":ex["all_passed"],"structural_passed":sg["all_passed"],"pilot_frozen":pm["all_passed"],"routing_passed":rr["all_passed"],"pcr_passed":pp["all_passed"],"row_to_wrsg_to_pcr_complete":ids==rid==pid,"forbidden_never_deserialized":all(ra.get(f"{k}_deserialized") is False for k in FORBIDDEN),"targets_not_used":all(ra.get(k) is False for k in ("target_values_used_for_selection","target_values_used_for_routing","target_values_used_for_pcr"))}
    report={"status":"V148A_R1_PILOT_END_TO_END_PASSED" if all(checks.values()) else "V148A_R1_PILOT_END_TO_END_FAILED","classification":"CODECRITICBENCH_ROW_TO_ANSWER_SPECIFIC_WRSG_TO_VERSION_BOUND_PCR","dataset_row_n":ds["row_n"],"pilot_n":pm["pilot_n"],"code_extraction_coverage":ex["code_extraction_coverage"],"structural_wrsg_coverage":sg["structural_wrsg_coverage"],"pilot_routing_coverage":rr["routing_coverage"],"exact_v76_success_rate":rr["exact_v76_success_rate"],"pcr_route_n":pp["route_n"],"checks":checks,"all_passed":all(checks.values()),"authorization":{"run_full_4299_wrsg_and_pcr":all(checks.values()),"run_adaptive_agent_debate":False,"open_targets":False},"next_stage":"V148B integrates frozen per-row PCR with unchanged Expert→A→conditional B→C→D→E protocol.","targets_read":False};atomic_json(PILOT_AUDIT,report);print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("pilot audit failed")
    return report

def authorize_full():
    hr("V148A-R1 AUTHORIZE FULL 4,299-ROW WRSG/PCR")
    if not PILOT_AUDIT.is_file():audit_pilot()
    a=json.loads(PILOT_AUDIT.read_text()); checks={"pilot_passed":a["all_passed"],"full_authorized":a["authorization"]["run_full_4299_wrsg_and_pcr"],"agents_not_authorized_yet":not a["authorization"]["run_adaptive_agent_debate"],"targets_closed":True}; report={"status":"V148A_R1_FULL_WRSG_PCR_AUTHORIZED" if all(checks.values()) else "V148A_R1_FULL_WRSG_PCR_NOT_AUTHORIZED","dataset_row_n":EXPECTED_N,"full_exact_v76":FULL_EXACT,"fallback":ALLOW_FALLBACK,"checks":checks,"all_passed":all(checks.values()),"targets_read":False};atomic_json(FULL_AUTH,report);print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("full not authorized")
    return report

def final_report():
    hr("V148A-R1 FINAL REPORT")
    for p in (FULL_ROUTING_FREEZE,FULL_PCR_FREEZE,READ_AUDIT):
        if not p.is_file():raise FileNotFoundError(p)
    r=json.loads(FULL_ROUTING_FREEZE.read_text()); p=json.loads(FULL_PCR_FREEZE.read_text()); a=json.loads(READ_AUDIT.read_text()); checks={"routing_passed":r["all_passed"],"pcr_passed":p["all_passed"],"row_n_exact":r["requested_n"]==EXPECTED_N and p["row_n"]==EXPECTED_N,"route_n_matches_routable":p["route_n"]==3*p["routable_n"],"unroutable_counts_match":r["unroutable_no_code_n"]==p["unroutable_no_code_n"],"targets_closed":all(a.get(f"{k}_deserialized") is False for k in FORBIDDEN)}; report={"status":"V148A_R1_COMPLETE" if all(checks.values()) else "V148A_R1_INCOMPLETE","revision":REVISION,"dataset_sha256":EXPECTED_SHA,"dataset_row_n":EXPECTED_N,"full_routing":r,"full_pcr":p,"checks":checks,"all_passed":all(checks.values()),"authorization":{"next_v148b_adaptive_debate_integration":all(checks.values()),"open_targets":False,"run_final_vr_vb_scoring":False},"targets_read":False};atomic_json(FINAL,report);print(json.dumps(report,indent=2));
    if not report["all_passed"]:raise RuntimeError("final report failed")
    return report

def pilot_all():self_test();scan_dataset();extract_artifacts();build_wrsg();freeze_pilot();route(True);pcr(True);audit_pilot()
def full_all():authorize_full();route(False);pcr(False);final_report()
def main():
    for p in (PREP,WDIR,PDIR,ADIR,OUT,ROOT/"state",ROOT/"logs"):ensure(p)
    modes={"self_test":self_test,"scan_dataset":scan_dataset,"extract_code":extract_artifacts,"build_wrsg":build_wrsg,"freeze_pilot":freeze_pilot,"run_pilot_routing":lambda:route(True),"build_pilot_pcr":lambda:pcr(True),"audit_pilot":audit_pilot,"authorize_full":authorize_full,"run_full_routing":lambda:route(False),"build_full_pcr":lambda:pcr(False),"final_report":final_report,"pilot_all":pilot_all,"full_all":full_all}
    ap=argparse.ArgumentParser();ap.add_argument("--mode",required=True,choices=tuple(modes));args=ap.parse_args();modes[args.mode]()
if __name__=="__main__":main()
