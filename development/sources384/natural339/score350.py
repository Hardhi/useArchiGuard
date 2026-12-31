"""Frozen, blind score transfer only. Not static RQ2, no reference file."""
from cards350 import *
from stats340 import data340
assert __debug__ and controls341() and checks350() and tests()
mode=sys.argv[1];gpu=GPU[0];o=W/'score350'
assert mode in ('pre','plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('natural339/score350.lock');closed()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
rows=cohort();t=tok_load()
expected=read(W/'review340.plan.json')
assert dig(expected)=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe'
code=pins()
assert all(code.get(n)==h for n,h in expected['code'].items() if n!='natural339/run340.py')
if mode=='pre':
    counts=Counter()
    for r in rows:
        if r['fn']:
            z=dict(pid=r['pid'],group=r['group'],arms=dict(full=[],batch=[],no_history=[],no_hrsg=[]))
            assert all(q==r['prompt'] and not m['shown'] for q,m in views(r,z,t).values())
            counts['checked']+=1
    assert counts['checked']==109
    print('PRE',counts,dig(code),atom.control());sys.exit()
receipt=sys.argv[2]
proof=inventory('review347',receipt)
assert proof['protocol']=='4134d1b7f6a7bdbbe4980e8a25aa9ecf0808732d6c1fd160d41349b8e917d8c8' and read(W/'stats347.json')['receipt']==receipt
src=list(map(json.loads,(W/'review347/predictions.jsonl').read_bytes().splitlines()))
old,_,_=data340(R)
for z,v in zip(src,old,strict=True):
    assert z['pid']==v['pid'] and z['group']==v['group']
    if 'arms' in v:z['arms']['batch']=v['arms']['batch']
cacheid='3cc957079a08a3e73d2e70e8644084c44f0634eb0ec5189245d9f8dfaa045bf2'
inventory('score341',cacheid)
archive=read(W/'score341/outputs.json')
def cachekey(a):return (a['pid'],a['seed'],a['encoded'],a['limit'])
oldby={cachekey(a):a for a in archive}
assert len(oldby)==len(archive)==118
assert read(W/'review340/protocol.json')==expected
requests=[];index=[];shown=Counter();total=0
for r,z in zip(rows,src,strict=True):
    assert r['pid']==z['pid'] and r['group']==z['group'] and bool(r['fn'])==('arms' in z)
    if not r['fn']:continue
    refs={};seed=42+r['tag']['index'];mapping={}
    for name,(msg,meta) in views(r,z,t).items():
        ids=enc(t,msg);key=dig([ids,seed])
        assert len(ids)+2048<=8192
        if key not in refs:
            refs[key]=len(requests)
            requests.append((msg,seed,dict(ordinal=len(requests),pid=r['pid'],seed=seed,encoded=dig(ids),input_tokens=len(ids),limit=2048)))
            total+=len(ids)
        mapping[name]=dict(ptr=refs[key],**meta)
        shown[name]+=int(bool(meta['shown']))
    index.append(dict(pid=r['pid'],group=r['group'],views=mapping))
assert 109<=len(requests)<=981 and len(index)==109
fresh=[a for _,_,a in requests if cachekey(a) not in oldby]
assert len(fresh)<=872 and all(cachekey(requests[v['views']['zero']['ptr']][2]) in oldby for v in index)
total=sum(a['input_tokens'] for a in fresh)
plan=dict(study=350,archive=cacheid,logical=981,unique=len(requests),purpose='Execution-enhanced score response, 109/44 development ONLY. 438 outside oracle. NO grade access; not static RQ2 or Table 8 official.',
    conditions=list(ARMS),question_units=44,parent=receipt,code=code,versions=versions(),device=gpu,peak=22000*2**20,
    model=PINS,data=RECEIPT,views=dig(index),schedule=dig([a for _,_,a in requests]),
    max_calls=len(fresh),max_generated=len(fresh)*2048,max_input_tokens=total,executions=0,
    protocol='Unchanged blind official prompt as suffix; shared95.prefixed; whole attributed facts only; 42+official index; model default sampling; no A-J or cap; no repeated scoring. Reuse only same encoded prompt and seed. Strict visible items for transfer diagnostic, not accuracy.',
    primary='All same-program paired diagnostics only. Strict single-line plus secondary explicit 10-section parser. Full vs unscoped same witnesses, full vs unpaired same failures. Report target decrease/no-change/increase, high-score persistence, off-item changes and missing item outputs; no claims about improvements without ground truth.')
P=dig(plan);planfile=W/'score350.plan.json'
if mode=='plan':
    assert not planfile.exists()
    save(planfile,plan);print('PLAN',P,len(requests),len(fresh),shown);sys.exit()
assert P==sys.argv[3] and read(planfile)==plan
def drive(m=None):
    j=Journal(o,dict(plan,gpu=gpu),t,m);pred=[]
    for msg,seed,tag in requests:
        assert not (W/'CANCEL').exists()
        if cachekey(tag) in oldby:
            a=oldby[cachekey(tag)]
            assert a['input_tokens']==tag['input_tokens']
            pred.append(dict(a,ordinal=tag['ordinal'],reuse341=a['ordinal'],blocks=diagnostic(a['generated'],a['cut'])))
            continue
        if m is not None:
            closed();cool(gpu);perf(gpu)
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
    closed()
    assert code==pins() and read(o/'protocol.json')==plan and read(o/'admission.json')['protocol']==P
    assert read(o/'memory.json')['peak']<plan['peak']
    return dict(protocol=P,cost=cost,rows=109,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','outputs.json','views.json')})
if mode=='verify':
    assert not (o/'receipt.json').exists()
    report=summary(drive());assert report==read(o/'complete.json')
    save(o/'receipt.json',dict(complete=sha(o/'complete.json'),protocol=P))
    print('VERIFIED',sha(o/'receipt.json'),report['cost']);sys.exit()
import torch
a=ready(gpu);device=guard(gpu);ready(gpu);closed()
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
