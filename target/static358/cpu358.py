"""R358 isolated CPU-only Table 5+6 blind candidate inference; offline checks before separate analysis."""
import sys,os,fcntl,hashlib,json,math,time,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent
S=B/'quarantine_binding_shared_src_01'
assert __debug__ and str(D)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/static358'
assert D.owner()=='jh' and os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['PYTHONHASHSEED']=='42'
os.umask(0o077)
os.nice(8)
lock=(D/'cpu.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not list(D.rglob('STOP*')) and shutil.disk_usage(D).free>8*2**30
def sha(p):
    assert p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest()
def put(f,a):
    print(json.dumps(a,separators=(',',':'),allow_nan=False),file=f,flush=True)
    os.fsync(f.fileno())
def save(p,a):
    with p.open('x') as f:put(f,a)
pin='4c7fac7fac4be547001a0c2c42c41708fb2565c96ba198ad3f8eefeb27118fea'
checkpoint='e84596cb7245b5b1c1d8c33c28d6b824116026829ffd9d7acb9f90c7cef74a21'
state='29709d341b3b16d82161d74bca20c8022dd3deec83add2870c0cc5a29d263b36'
assert sha(S/'strict_routes.py')=='58ad747ebc9158d0cd427055663df2a612071698ceeab27f6fe774630a4314d3'
assert sha(S/'strict_chain.py')=='5f28b0ab4b7f07ef6189dd755a9ea37980c659127bcc18991a24001ae8353f43'
assert sha(D/'inputs358.jsonl')==pin
sys.path.insert(0,str(S))
import strict_routes as rt
assert sha(B/'hrsg_paper333/rank333.py')=='da709a9bf6bb768169e25f6a9f07e4990f320cc9b39c3bf15f59b5c652275f60'
sys.path.insert(0,str(B/'hrsg_paper333'))
import rank333 as rank
rank.test()
data=[json.loads(line,object_pairs_hook=rt.unique) for line in (D/'inputs358.jsonl').open()]
assert len(data)==len({r['source_id'] for r in data})==1770 and sum(len(r['regions']) for r in data)==17137
for row in data:
    assert row['language']=='python' and 'public_test' not in row
    row['public_test']=dict(input=[],output=[],is_assert=False)
    if 'table6' in row:assert set(row['obligations'])=={'O_BOUNDARY','O_OUTPUT','O_FUNC'}
    assert hashlib.sha256(row['code'].encode()).hexdigest()==row['code_artifact_sha256']
    assert len(row['regions'])==len({r['region_id'] for r in row['regions']})
    for r in row['regions']:
        assert '\n'.join(row['code'].splitlines()[r['start_line']-1:r['end_line']])==r['code']
tr=rt.read(B/'quarantine_training_binding_01/training.json','966ea56fcb407426d7d3f322defc76628643f34081cb7f7eda9a7b2ab73fe0e0')
assert not tr['ccb_targets_read'] and not tr['codehacks_included'] and tr['checkpoint_sha256']==checkpoint
ck=Path('/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/hrsg_quarantine_model_01/v76_train/hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2/seed_42/best_model.pt')
assert sha(ck)==checkpoint
reads=rt.model_file_guard(ck)
os.environ['V148A_R1_ROOT']=str(D/'runtime')
import torch
torch.set_num_threads(1)
torch.manual_seed(42)
assert not torch.cuda.is_available()
plan=dict(version=358,protocol='Tables 5+6 blind R98 adaptation. Empty tests. Unique extracted programs and original 17137 candidates, original lexical/spec, matched removal retains R333 AST, original no-encoder also recorded. No score or label access.',
 input_sha=pin,model=checkpoint,state=state,code=[sha(D/'cpu358.py'),sha(B/'hrsg_paper333/rank333.py')],sources=rt.src_pins(),
 case_count=1770,max_forwards=18907,seed=42,device='cpu',torch=str(torch.__version__),targets_read=False,
 execution=0,llm_calls=0,statistics='Routing inputs only. No claims about scores. No new execution. Not RQ2.')
P=digest(plan)
out=D/'frozen'
mode=sys.argv[1]

def project6(r,values):
    low=min(values);high=max(values)
    scores=[1.0 if high==low else (z-low)/(high-low) for z in values]
    ops=rank.operations(r['code']);arms={}
    for kind,g in r['obligations'].items():
        orig=r['historical'][kind];q=g['dimension']+' '+kind
        def ordered(flag):
            rr=[]
            for region,value in zip(r['regions'],scores,strict=True):
                name=region['region_id'];weights,tie=g['features'][name]
                score=sum([.4*value if flag else 0.]+weights)
                rr.append({k:region[k] for k in ('region_id','start_line','end_line')}|dict(route_score=score,tie=tie))
            rr.sort(key=lambda z:(-z['route_score'],-z['tie'],z['region_id']))
            return rr
        a,b=ordered(True),ordered(False)
        assert [x['region_id'] for x in b[:3]]==orig['without']
        arms[kind]=dict(lexical=orig['lexical'],historical_without=orig['without'],
             full=[s['region'] for s in rank.order(a,ops,q)[:3]],
             matched_without=[s['region'] for s in rank.order(b,ops,q)[:3]])
    return arms
def project(r,values,base):
    out={}
    if 'table6' in r:out['six']=project6(r,values)
    if 'table5' in r:
        assert len(base)==len(values) and {x['region_id'] for x in base}=={x['region_id'] for x in r['regions']}
        orig=sorted(base,key=lambda x:(-x['route_score'],x['region_id']))
        out['five']=[x['region'] for x in rank.order(orig,rank.operations(r['code']),r['query'])]
    else: assert not base
    return out
def validate(a,r):
    assert a['pid']==r['source_id'] and a['code']==r['code_artifact_sha256']
    assert len(a['scores'])==len(r['regions']) and all(math.isfinite(x) for x in a['scores'])
    assert a['rows']==project(r,a['scores'],a['base'])
    assert a['calls']==1+len(a['scores']) and a['seal']==digest([P,a['pid'],a['scores'],a['base'],a['rows']])
def audit():
    assert not reads and json.loads((out/'plan.json').read_bytes())==plan
    with (out/'ledger.jsonl').open() as f:
        count=0
        for i,r in enumerate(data):
            z=json.loads(next(f));a=json.loads(next(f))
            assert z==dict(index=i,pid=r['source_id'],state='intent',start=count)
            validate(a,r);count+=a['calls']
        assert not f.read()
    assert count==18907
    return dict(ledger=sha(out/'ledger.jsonl'),protocol=P,programs=len(data),forwards=count,targets_read=False,llm=0,executions=0)
if mode=='verify':
    assert sys.argv[2]==P and (out/'complete.json').is_file()
    report=audit()
    assert report==json.loads((out/'complete.json').read_bytes())
    save(out/'receipt.json',dict(complete=sha(out/'complete.json'),protocol=P))
    print('VERIFIED',P,sha(out/'receipt.json'),report);sys.exit()
assert mode in ('check','run') and not os.path.lexists(out)
u=rt.resources()
trained=torch.load(ck,map_location='cpu',weights_only=True)
assert reads==[ck] and trained['seed']==42 and trained['epoch']==tr['selected_checkpoint']['epoch']==9
u.graph_spec=u.v100a.rehydrate_graph_spec(trained['graph_spec'])
u.model=u.trainer.HGTClassifier(u.graph_spec)
u.model.load_state_dict(trained['model_state'],strict=True)
u.model.eval().requires_grad_(False)
assert u.v101a.state_dict_sha256(u.model.state_dict())==state
def masks(row):
    for x in row['regions']:
        r={k:v for k,v in x.items() if k!='code'}
        first=x['code'].splitlines()[0]
        r.update(indentation=first[:len(first)-len(first.lstrip())],line_n=r['end_line']-r['start_line']+1,fragment_preview=x['code'][:512])
        masked=u.masking.neutralize(row['code'],r,language=row['language'])
        assert masked!=row['code'] and isinstance(masked,str) and masked.strip()
        yield r,masked
if mode=='check':
    assert sum(1 for r in data for _ in masks(r))==17137
    for r in data:
        if 'table6' in r:project6(r,[1.]*len(r['regions']))
    rt.payload(u,'def f(x):\n return x+1','Add one.','python',data[0]['public_test'])
    print('CHECK',P,'zero forwards',len(data));sys.exit()
assert sys.argv[2]==P
def forward(r,code):
    g=rt.payload(u,code,r['question'],r['language'],r['public_test'])
    with torch.inference_mode():y=u.model([g])
    e,l=y['embedding'],y['binary_logits']
    assert tuple(e.shape)==(1,128) and tuple(l.shape)==(1,2) and torch.isfinite(e).all() and torch.isfinite(l).all()
    return e,l,float(l[0,1]-l[0,0])

out.mkdir(mode=0o700)
save(out/'plan.json',plan)
save(out/'admission.json',dict(pid=os.getpid(),protocol=P,start=time.time()))
n=0
start=time.time()
with (out/'ledger.jsonl').open('x') as f:
    for i,r in enumerate(data):
        assert not list(D.rglob('STOP*')) and shutil.disk_usage(D).free>8*2**30
        key=r['source_id']
        put(f,dict(index=i,pid=key,state='intent',start=n))
        full=forward(r,r['code'])
        regs=[]
        for region,code in masks(r):
            y=forward(r,code)
            region['v76_combined']=sum(float(torch.linalg.vector_norm(full[j]-y[j])) for j in (0,1))+abs(full[2]-y[2])
            regs.append(region)
        scores=[x['v76_combined'] for x in regs]
        base=[]
        if 'table5' in r:
            ranking=u.routing.obligation_routes(key,r['question'],regs,True)['O_BOUNDARY']['ranked_regions']
            base=[{k:x[k] for k in ('region_id','route_score','start_line','end_line')} for x in ranking]
        rows=project(r,scores,base)
        a=dict(pid=key,code=r['code_artifact_sha256'],scores=scores,base=base,rows=rows,calls=1+len(regs),seal=digest([P,key,scores,base,rows]))
        validate(a,r);put(f,a);n+=a['calls']
        if i%50==0:print('ROWS',i+1,'forwards',n,'seconds',round(time.time()-start,1))
assert n==18907
save(out/'complete.json',dict(ledger=sha(out/'ledger.jsonl'),protocol=P,programs=len(data),forwards=n,targets_read=False,llm=0,executions=0))
print('SEALED',P,n)
