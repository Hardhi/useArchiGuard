"""R340 blind natural development, no reference labels, no score inference."""
from method340 import *
from types import SimpleNamespace
mode=sys.argv[1];gpu=GPU[0];o=W/'review340'
assert mode in ('plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('natural339/review340.lock');closed()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
t=tok_load();rows=cohort();language=typed.Language(t)
for r in rows:
    if not r['fn']:continue
    assert all(r['focus'][i] for i in r['cv'])
    assert dig(enc(t,r['prompt']))==r['tag']['encoded']
    assert len(enc(t,stable(dump(facts(r)))))<3300
code=pins()
assert {n:h for n,h in code.items() if n not in ['natural339/run340.py','natural339/method340.py']}==read(W/'deps340.json')
plan=dict(protocol=340,purpose='Natural blind active development ONLY; no R98 labels or scoring. 547 retained, 109 eligible/44 clusters, no whitelist transfer.',
    hypotheses='At fixed 5-query ceiling: contrast minus coverage on any reproducible failure; contrast minus first on any reproducible item-linked failure. Whole question sign flip + Holm 2. Batch single: one plan, no feedback. Prefix is not a separately prompted one-round arm.',
    controller='Two independent sandboxed replicas per unique legal test, strict atom142 and named triggers; cache after commit. No penalty on unknowns. No retry.',
    arms=['batch','coverage','contrast'],data=RECEIPT,rows=547,routes=sha(W/'blind_dev.json'),prior='ae443eddcd406e811fce1944dee0f0619c24bed2de20a26aafa80a6c2e9c3a0f',
    worker=worker,known=known,model=PINS,versions=versions(),code=code,device=gpu,seed=42,capacity=CAP[0],peak=22000*2**20,
    max_calls=109*12,max_probes=109*15,max_processes=109*30,max_input_tokens=109*12*8128,max_generated=109*(128+256+640))
P=dig(plan);planfile=W/'review340.plan.json'
if mode=='plan':
    assert not planfile.exists()
    print('READY',ready(gpu),atom.control())
    save(planfile,plan);print('PLAN',P);sys.exit()
assert read(planfile)==plan and P==sys.argv[2]
def drive(m=None):
    live=m is not None
    logf=(o/'ledger.jsonl').open('x' if live else 'r')
    pred=(o/'predictions.jsonl').open('x' if live else 'r')
    cost=Counter()
    proc=ex.Proc(SimpleNamespace(j=SimpleNamespace(f=logf,live=live),cost=cost,parts=[o]),plan['max_processes'])
    active=0
    for i,r in enumerate(rows):
        if not r['fn']:
            record=dict(pid=r['pid'],group=r['group'],skip='no_contract' if r['active'] else 'not_active')
        else:
            if live:
                closed()
                if active%4==0:print('ACTIVE',active,dict(cost),'processes',proc.count,perf(gpu))
            active+=1
            def ask(role,q,n,constrained=False,anchor=None,single=False):
                ids=enc(t,q);seq=None
                assert len(ids)+n<=8192 and cost['calls']<plan['max_calls'] and cost['input_tokens']+len(ids)<=plan['max_input_tokens']
                assert cost['generated']+n<=plan['max_generated']
                tag=dict(pid=r['pid'],index=i,role=role,ordinal=cost['calls'],limit=n,encoded=dig(ids),input_tokens=len(ids))
                if constrained:seq=language.grammar(r['fn'],anchor,single)
                if live:
                    if cost['calls']%4==0:cool(gpu);perf(gpu)
                    assert not list(W.rglob('STOP*'))
                    log(logf,dict(tag,status='intent'))
                    with torch.inference_mode():
                        torch.manual_seed(42);x=torch.tensor([ids],device='cuda')
                        y=m.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=n,pad_token_id=128009,
                            do_sample=False,temperature=1.,top_p=1.,
                            prefix_allowed_tokens_fn=(lambda i,z:seq(tuple(z[len(ids):].tolist()))) if seq else None)[0,len(ids):].tolist()
                    log(logf,dict(tag,status='done',output=y))
                else:
                    assert json.loads(next(logf))==dict(tag,status='intent')
                    z=json.loads(next(logf));y=z.pop('output')
                    assert z==dict(tag,status='done')
                assert 0<len(y)<=n and not set(y[:-1]).intersection((128001,128009))
                if seq:
                    for k,v in enumerate(y):assert v in seq(tuple(y[:k]))
                cut=y[-1] not in [128001,128009]
                assert not cut or len(y)==n
                cost.update(calls=1,input_tokens=len(ids),generated=len(y),clipped=int(cut),lead_cut=int(cut and role=='lead'))
                return t.decode(y,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip() if not cut else ('NO HYPOTHESIS: LENGTH' if role=='lead' else '')
            record=pipeline(r,ask,proc)
            cost['probes']+=sum(a.get('input') is not None for h in record['arms'].values() for a in h)
            assert cost['probes']<=plan['max_probes']
        if live:log(pred,record)
        else:assert json.loads(next(pred))==record
    cost['processes']=proc.finish()
    if not live:assert not pred.read() and not logf.read()
    logf.close();pred.close()
    assert active==109 and cost['processes']<=plan['max_processes'] and cost['processes']%2==0
    return dict(cost)
def summary(cost):
    closed()
    assert code==pins() and read(o/'protocol.json')==plan and read(o/'admission.json')['protocol']==P
    assert ex.box.identity()==worker and read(o/'memory.json')['peak']<plan['peak']
    return dict(protocol=P,cost=cost,rows=547,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','predictions.jsonl','verified.jsonl')})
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
