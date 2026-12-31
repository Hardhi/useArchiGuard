"""Same failures, controls, seed and original prompt; replace presentation only."""
from card364 import *
assert __debug__ and controls341() and checks350() and tests() and controls()
mode=sys.argv[1];gpu=GPU[0];o=N/'score364'
assert mode in ('plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('enhanced364/score364.lock');safety()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
rows=cohort();t=tok_load()
expected=read(W/'review340.plan.json')
assert dig(expected)=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe'
code=pins()
assert all(code.get(n)==h for n,h in expected['code'].items() if n!='natural339/run340.py')
assert inventory('review347',R347)['protocol']=='4134d1b7f6a7bdbbe4980e8a25aa9ecf0808732d6c1fd160d41349b8e917d8c8'
assert inventory('score350',R350)['protocol']=='b8d171421ef68c7fb1a975751bbe0c2c97a5b8e5ddf3701d36aed4298ed97bd2'
src=list(map(json.loads,(W/'review347/predictions.jsonl').read_bytes().splitlines()))
archive=read(W/'score350/outputs.json')
def cachekey(a):return (a['pid'],a['seed'],a['encoded'],a['limit'])
oldby={cachekey(a):a for a in archive}
assert len(oldby)==len(archive)==150
requests=[];index=[];shown=Counter()
prev=iter(read(W/'score350/views.json'))
for r,z in zip(rows,src,strict=True):
    assert r['pid']==z['pid'] and r['group']==z['group'] and bool(r['fn'])==('arms' in z)
    if not r['fn']:continue
    v=next(prev);assert v['pid']==r['pid'] and v['group']==r['group']
    h=z['arms']['full'];seed=42+r['tag']['index']
    ref=evidence(r,h,t)[0];f=v['views']['full']
    assert f==dict(ref[1],ptr=f['ptr'])
    assert cachekey(archive[f['ptr']])==(r['pid'],seed,dig(enc(t,ref[0])),2048)
    msg,meta=transfer(r,h,t,ref);ids=enc(t,msg)
    assert len(ids)+2048<=8192
    tag=dict(ordinal=len(requests),pid=r['pid'],seed=seed,encoded=dig(ids),input_tokens=len(ids),limit=2048)
    requests.append((msg,seed,tag));shown[meta['mode']]+=1
    index.append(dict(pid=r['pid'],group=r['group'],old=f['ptr'],zero=v['views']['zero']['ptr'],**meta))
assert next(prev,None) is None and len(index)==109 and shown['empty']==99
fresh=[a for _,_,a in requests if cachekey(a) not in oldby]
assert 0<len(fresh)<=10
total=sum(a['input_tokens'] for a in fresh)
plan=dict(study=364,archive=R350,parent=R347,logical=109,question_units=44,
    purpose='Blind dev only. Same verified packets. Diagnostic response is not accuracy or an official R98 score.',
    code=code,versions=versions(),device=gpu,peak=22000*2**20,model=PINS,data=RECEIPT,
    views=dig(index),schedule=dig([a for _,_,a in requests]),max_calls=len(fresh),
    max_generated=len(fresh)*2048,max_input_tokens=total,executions=0,
    primary='R364 vs R350 full, unchanged and absent included. Same-item decrease/equal/increase, off-target changes, missing and clipping for strict and block parsers. No adoption on lower rating alone.')
P=dig(plan);planfile=N/'score364.plan.json'
if mode=='plan':
    assert not planfile.exists()
    save(planfile,plan);print('PLAN',P,len(requests),len(fresh),shown);sys.exit()
assert P==sys.argv[2] and read(planfile)==plan
def drive(m=None):
    j=Journal(o,dict(plan,gpu=gpu),t,m);pred=[]
    for msg,seed,tag in requests:
        safety()
        if cachekey(tag) in oldby:
            a=oldby[cachekey(tag)]
            assert a['input_tokens']==tag['input_tokens']
            pred.append(dict(a,ordinal=tag['ordinal'],reuse350=a['ordinal'],blocks=diagnostic(a['generated'],a['cut'])))
            continue
        if m is not None:
            safety();cool(gpu);perf(gpu)
        before=j.totals['length_limited']
        y=j.ask([tag['pid'],tag['ordinal']],msg,2048,seed)
        cut=j.totals['length_limited']!=before
        pred.append(dict(tag,generated=y,cut=cut,blocks=diagnostic(y,cut),diagnostic_items=explicit(y,cut),explicit_total=None if cut else extract(y)))
    cost=j.finish()
    assert cost['calls']==len(fresh) and cost['input_tokens']==total
    if m is not None:
        save(o/'outputs.json',pred);save(o/'views.json',index)
    else:
        assert read(o/'outputs.json')==pred and read(o/'views.json')==index
    return cost
def summary(cost):
    safety()
    assert code==pins() and read(o/'protocol.json')==plan and read(o/'admission.json')['protocol']==P
    assert read(o/'memory.json')['peak']<plan['peak']
    return dict(protocol=P,cost=cost,rows=109,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','outputs.json','views.json')})
if mode=='verify':
    assert not (o/'receipt.json').exists()
    report=summary(drive());assert report==read(o/'complete.json')
    save(o/'receipt.json',dict(complete=sha(o/'complete.json'),protocol=P))
    print('VERIFIED',sha(o/'receipt.json'),report['cost']);sys.exit()
import torch
a=ready(gpu);device=guard(gpu);ready(gpu);safety()
o.mkdir(mode=0o700)
try:
    save(o/'protocol.json',plan);save(o/'admission.json',dict(pid=os.getpid(),protocol=P,resource=a,start=time.time()))
    m=model_load();cost=drive(m)
    save(o/'memory.json',dict(perf(gpu),end=time.time()))
    save(o/'complete.json',summary(cost))
    print('COMPLETE',sha(o/'complete.json'),cost)
except BaseException as exc:
    if not (o/'STOP.json').exists():save(o/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
    raise
