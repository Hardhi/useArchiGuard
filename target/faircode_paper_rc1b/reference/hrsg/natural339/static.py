"""R336. Same R333 weights, graph inference, masks, and reranker. No pair or oracle data."""

import ast
import sys,os,fcntl,hashlib,json,math,time,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent
S=B/'quarantine_binding_shared_src_01'
assert __debug__ and str(D)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/natural339'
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

checkpoint='e84596cb7245b5b1c1d8c33c28d6b824116026829ffd9d7acb9f90c7cef74a21'
state='29709d341b3b16d82161d74bca20c8022dd3deec83add2870c0cc5a29d263b36'
assert sha(S/'strict_routes.py')=='58ad747ebc9158d0cd427055663df2a612071698ceeab27f6fe774630a4314d3'
assert sha(S/'strict_chain.py')=='5f28b0ab4b7f07ef6189dd755a9ea37980c659127bcc18991a24001ae8353f43'

assert sha(B/'hrsg_paper333/rank333.py')=='da709a9bf6bb768169e25f6a9f07e4990f320cc9b39c3bf15f59b5c652275f60'
assert sha(B/'hrsg_paper333/frozen/receipt.json')=='7d6389493180f6a7055abac2bfc258a295f32ceb3c8723d25e1cb2427b64bc6c'
sys.path.insert(0,str(B/'hrsg_paper333'))
sys.path.insert(0,str(S))
import strict_routes as rt
import rank333 as rank
rank.test()

assert sha(D/'blind.py')=='776a654b73a2ee0e47b2b6cd1e7427a38958e09b2dad109df3295e0be0658975'
import blind
data=blind.records()
pin=blind.x.key(blind.x.dump(data))
assert pin=='0a98c7cca218693c414ae26e2709d2fe50f51b4c5d1ce33cbb360c34ea72ac92'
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

plan=dict(version=339,source=pin,model=checkpoint,state=state,code=sha(D/'static.py'),loader=sha(D/'blind.py'),rank=sha(B/'hrsg_paper333/rank333.py'),sources=rt.src_pins(),programs=3200,routed=3058,max_forwards=40116,seed=42,torch=str(torch.__version__),targets_read=False,execution=0,llm_calls=0,query='No public tests. Original R333 graph/masking and checklist sort. Attribution separate from routing. No status, target, reference or execution data in inputs. Top 3, matched lexical and no encoder on exact same regions.')
P=digest(plan)
out=D/'frozen'
mode=sys.argv[1]
def masks(r):
    if r['language'] is None:
        assert r['split']=='fallback'
        return
    code=r['code']
    for region in u.routing.structural_wrsg(code,r['pid'],r['language'])['regions']:
        line=code.splitlines()[region['start_line']-1]
        region['indentation']=line[:len(line)-len(line.lstrip())]
        masked=u.masking.neutralize(code,region,language=r['language'])
        assert isinstance(masked,str) and masked.strip()
        yield region,masked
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
def validate(r,a):
    assert a['pid']==r['pid'] and a['index']==r['index']
    s=a['scores']
    assert set(s)=={'full','no_encoder','lexical'} and a['views']==rankviews(r,s)
    assert a['seal']==digest([P,r['pid'],s,a['views']])
    same=None
    for values in s.values():
        ids=[(v['start_line'],v['end_line'],v['region_id']) for v in values]
        assert all(1<=l<=h<=len(r['code'].splitlines()) for l,h,_ in ids)
        assert all(math.isfinite(v['route_score']) for v in values)
        assert same is None or same==set(ids)
        same=set(ids)
    assert bool(same)==(r['language'] is not None) and a['calls']==(len(same)+1 if same else 0)
def audit():
    assert not reads and json.loads((out/'plan.json').read_bytes())==plan
    total=0;counts={}
    with (out/'ledger.jsonl').open() as f:
        for r in data:
            assert json.loads(next(f))==dict(index=r['index'],pid=r['pid'],state='intent',start=total)
            a=json.loads(next(f));validate(r,a)
            total+=a['calls'];counts[r['split']]=counts.get(r['split'],0)+1
        assert not f.read()
    assert total==40116 and counts==dict(evaluation=2511,development=547,fallback=142)
    return dict(ledger=sha(out/'ledger.jsonl'),protocol=P,programs=len(data),forwards=total,splits=counts,targets_read=False,llm=0,executions=0)
if mode=='verify':
    assert sys.argv[2]==P and not list(out.rglob('STOP*'))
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

def forward(r,code):
    g=rt.payload(u,code,r['question'],r['language'],r['public_test'])
    with torch.inference_mode():y=u.model([g])
    e,l=y['embedding'],y['binary_logits']
    assert tuple(e.shape)==(1,128) and tuple(l.shape)==(1,2) and torch.isfinite(e).all() and torch.isfinite(l).all()
    return e,l,float(l[0,1]-l[0,0])


def scoring(r,regs,encoder):
    v=u.routing.obligation_routes(r['pid'],r['question'],regs,encoder)['O_BOUNDARY']['ranked_regions']
    return [{k:x[k] for k in ('region_id','route_score','start_line','end_line')} for x in v]
def lexical(r,k):
    import re
    text='\n'.join(r['code'].splitlines()[k['start_line']-1:k['end_line']])
    def words(x):return set(re.findall('[a-z0-9]+',x.lower()))
    a,b=words(r['question']),words(text)
    return len(a&b)/max(1,len(a|b))
if mode=='check':
    counts=[sum(1 for _ in masks(r)) for r in data]
    print('MASKS',sum(counts),counts.count(0))
    assert counts.count(0)==142 and sum(counts)==37058
    rt.payload(u,'def f(x):\n return x+1','Add one.','python',data[0]['public_test'])
    print('CHECK',P,'zero forwards',len(data));sys.exit()
assert sys.argv[2]==P
out.mkdir(mode=0o700)
save(out/'plan.json',plan)
save(out/'admission.json',dict(protocol=P,pid=os.getpid(),when=time.time()))
n=0;start=time.time()
with (out/'ledger.jsonl').open('x') as f:
    for i,r in enumerate(data):
        assert not list(D.rglob('STOP*')) and shutil.disk_usage(D).free>8*2**30
        put(f,dict(index=i,pid=r['pid'],state='intent',start=n))
        scores={k:[] for k in ('full','no_encoder','lexical')}
        regs=[]
        if r['language']:
            full=forward(r,r['code'])
            for region,code in masks(r):
                y=forward(r,code)
                region['v76_combined']=sum(float(torch.linalg.vector_norm(full[j]-y[j])) for j in (0,1))+abs(full[2]-y[2])
                regs.append(region)
            scores['full']=scoring(r,regs,True)
            scores['no_encoder']=scoring(r,regs,False)
            scores['lexical']=[dict(k,route_score=lexical(r,k)) for k in scores['full']]
        views=rankviews(r,scores);c=(len(regs)+1 if regs else 0)
        a=dict(index=i,pid=r['pid'],scores=scores,views=views,calls=c,seal=digest([P,r['pid'],scores,views]))
        validate(r,a);put(f,a);n+=c
        assert n<=40116
        if i%50==0:print('ROWS',i+1,'forwards',n,'seconds',round(time.time()-start,1))
assert n==40116
save(out/'complete.json',dict(ledger=sha(out/'ledger.jsonl'),protocol=P,programs=len(data),forwards=n,splits=dict(development=547,evaluation=2511,fallback=142),targets_read=False,llm=0,executions=0))
print('COMPLETE',P,n)
