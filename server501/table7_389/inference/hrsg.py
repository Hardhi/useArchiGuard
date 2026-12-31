"""CPU adapter: load only pinned project sources, never import a submitted program."""
import hashlib, sys, ast, types, os
from pathlib import Path
from reference.hrsg.hrsg_paper333 import rank333 as rank
BASE=Path(__file__).resolve().parents[1]/'reference/hrsg/runtime'
PINS={
    "trainer": "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8",
    "builder": "8afa90b3e9b068cf5916bc12d61914d84d3b348e86b7cf4d3c331c3bb41cae80",
    "v100a": "736a29c434c4e817371651695a5e8b3a7b90bfde20d1c6aaac7b2ea907d666aa",
    "v101a": "73ffe88ecb8ddd5562b244acd59374dda9e92b61c6fb20c9c1d3ec6e9a544b73",
    "e1": "2ef14342a98cd5904ec05074bdc05323a06f5d1f92dbf08b5984c1685ebea96d",
    "routing": "1ae4562c655ccf6a39ca8d0fca1bfd58a144af89d1e232611fa2cbf18cbf8102",
    "masking": "85b07adb9659d45d276c4f9eb39844e0a6d3cc2bb6b4d4c62470e121046e015c",
    "common": "97d6ff080a71093afd0c74659ec19ce15829b9cef9f1ea9389efccfc22f630f1",
    "ablator": "b0b3e02b6eacf6d1a05c9ab046aa34d42f6e111ad2ea4ff3bd6417bc91a061e7"
}
checkpoint='e84596cb7245b5b1c1d8c33c28d6b824116026829ffd9d7acb9f90c7cef74a21'
state='29709d341b3b16d82161d74bca20c8022dd3deec83add2870c0cc5a29d263b36'
def require(test,msg):
    if not test:raise ValueError(msg)
def paths():
    files={hashlib.sha256(p.read_bytes()).hexdigest():p for p in BASE.glob('*.py')}
    return {k:files[h] for k,h in PINS.items()}
def module(name,p):
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PINS[name], 'source mismatch')
    tree=ast.parse(raw,filename=str(p))
    if name=='builder':
        require(ast.dump(tree.body[-1])==ast.dump(ast.parse('main()').body[0]),'builder entry point changed')
        tree.body.pop()
    mod=types.ModuleType('strict_hgt_'+name)
    mod.__file__=str(p)
    sys.modules[mod.__name__]=mod
    exec(compile(tree,str(p),'exec',dont_inherit=True),mod.__dict__)
    return mod


def resources():
    mods={k:module(k,p) for k,p in paths().items()}
    u=types.SimpleNamespace(**mods)
    require(u.routing.PCR_TOP_K==3 and len(u.routing.OBLIGATIONS)==3,'routing environment')
    t=u.trainer
    require(t.HIDDEN_DIM==128 and t.HGT_LAYERS==t.MLP_LAYERS==2 and t.DROPOUT==0.20 and
            t.ADD_REVERSE_EDGES and t.ADD_SELF_LOOPS_AS_SELF_LINEAR and t.DROP_PATCH_PRESENCE and
            t.DROP_SUSPICIOUS_NODE_KEYS, 'trainer environment')
    u.profile_feature_names=u.builder.resolve_profile_feature_names(t)
    require(u.profile_feature_names==list(t.STEP5SC_PROFILE_FEATURE_NAMES) and len(u.profile_feature_names)==48, 'profile')
    return u


def payload(u,code,question,language,public):
    import torch
    fixed=dict(problem_text=question,candidate_code=code,reference_code='',language=language,
        public_tests=u.e1.graph_tests(u.e1.public_contract(public)),time_limit=None,memory_limit=None)
    c=u.builder.canonical_model_input(fixed)
    require(u.builder.validate_model_input(c)['valid'] and c['reference_code']=='' and
            c['language'] in ('python','cpp','java') and c['candidate_code'].strip(), 'canonical input')
    graph=u.builder.build_graph_from_model_input(c,u.profile_feature_names)
    raw=u.v100a.exact_prepare_graph(u.trainer,graph,u.graph_spec,'full','profile')
    result=u.e1.isolate(raw,torch)
    require(set(result)=={'node_features','edge_index','numeric_features'}, 'unexpected model input')
    u.e1.assert_isolated(result,torch)
    return result


def rankviews(r,scores):
    views={}
    for kind,regions in scores.items():
        ptr={v['region_id']:[v['start_line'],v['end_line']] for v in regions}
        assert len(ptr)==len(regions)
        ops=rank.operations(r['code'])
        by=sorted(regions,key=lambda x:(-x['route_score'],x['region_id']))
        if kind=='lexical':
            views[kind]=[[ptr[v['region_id']] for v in by[:3]] for q in r['checks']]
        else:views[kind]=[[ptr[v['region']] for v in rank.order(by,ops,q)[:3]] for q in r['checks']]
    return views

def load(path):
    import torch
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==checkpoint
    torch.set_num_threads(1)
    torch.manual_seed(42)
    u=resources()
    x=torch.load(path,map_location='cpu',weights_only=True)
    assert (x['seed'],x['epoch'])==(42,9)
    u.graph_spec=u.v100a.rehydrate_graph_spec(x['graph_spec'])
    u.model=u.trainer.HGTClassifier(u.graph_spec)
    u.model.load_state_dict(x['model_state'],strict=True)
    u.model.eval().requires_grad_(False)
    assert u.v101a.state_dict_sha256(u.model.state_dict())==state
    return u

def route(u, code, question, checks, pid, language):
    import torch
    assert len(checks)==10
    def forward(text):
        g=payload(u,text,question,language,dict(input=[],output=[],is_assert=False))
        with torch.inference_mode():v=u.model([g])
        e,l=v['embedding'],v['binary_logits']
        assert tuple(e.shape)==(1,128) and tuple(l.shape)==(1,2)
        assert torch.isfinite(e).all() and torch.isfinite(l).all()
        return e,l,float(l[0,1]-l[0,0])
    if language is None:return [[] for _ in checks]
    full=forward(code)
    regions=u.routing.structural_wrsg(code,pid,language)['regions']
    for r in regions:
        line=code.splitlines()[r['start_line']-1]
        r['indentation']=line[:len(line)-len(line.lstrip())]
        y=forward(u.masking.neutralize(code,r,language=language))
        r['v76_combined']=sum(float(torch.linalg.vector_norm(full[j]-y[j])) for j in (0,1))+abs(full[2]-y[2])
    ranked=u.routing.obligation_routes(pid,question,regions,True)['O_BOUNDARY']['ranked_regions']
    return rankviews(dict(code=code,checks=checks),dict(full=ranked))['full']
