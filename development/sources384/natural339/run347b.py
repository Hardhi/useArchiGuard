"""R345-347 blind natural development, no reference labels, no score inference."""
from method347b import *
from types import SimpleNamespace
mode=sys.argv[1];gpu=GPU[0];o=W/'review347'
assert mode in ('plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('natural339/review347.lock');closed()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
t=tok_load();rows=cohort();language=Unique(t);prior,cache=open_prior(rows)
assert tests()
first={r['pid']:r['encoded'] for r in map(json.loads,(W/'review340/ledger.jsonl').read_bytes().splitlines()) if r['status']=='intent' and r['role']=='contrast1'}
assert len(first)==109
for r in rows:r['first_sha']=first.get(r['pid'])
for r in rows:
    if not r['fn']:continue
    assert all(r['focus'][i] for i in r['cv'])
    assert dig(enc(t,r['prompt']))==r['tag']['encoded']
    assert len(enc(t,stable(dump(facts(r)))))<3300
code=pins()
base=read(W/'review340.plan.json');assert dig(base)=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe'
assert all(code[n]==h for n,h in base['code'].items() if n!='natural339/run340.py')
plan=dict(protocol=347,parent=R,purpose='Natural blind active development ONLY; no R98 labels or scoring. 547 retained, 109 eligible/44 clusters, no whitelist transfer.',
    hypotheses='Development only; Holm 4 two-sided question sign flips on any replicated failure: hide_lead vs R340 first (same prompt except Lead), full vs R340 batch single, full vs no_history, full vs no_hrsg. First trigger vs old first descriptive bundled. One,three,five are prefixes, not matched actual costs.',
    controller='R348 application after attested replica pair only; R349 single-field control. Keep all unknowns. No status-only score. Stop on paired evidence for every CV or reviewer STOP. No history still blocks identical inputs and same global stop rule. No-HRSG removes all ranked intervals in both Lead and Reviewer.',
    controller_receipt='3cfb7cf1e25af45306440d172eb885399146ed8759e94ebbd7d3d2636ce7cae8',
    reuse='Any identical execution key already committed in R340 or receipt-verified R344. No additional observations exposed. No model retry.',
    arms=['hide_lead','lead_first','full','no_history','no_hrsg'],data=RECEIPT,rows=547,routes=sha(W/'blind_dev.json'),prior='ae443eddcd406e811fce1944dee0f0619c24bed2de20a26aafa80a6c2e9c3a0f',
    worker=worker,known=known,model=PINS,versions=versions(),code=code,device=gpu,seed=42,capacity=CAP[0],peak=22000*2**20,
    max_calls=109*17,max_probes=109*15,max_processes=109*30,max_input_tokens=109*17*8128,max_generated=109*(15*64+256))
P=dig(plan);planfile=W/'review347.plan.json'
if mode=='plan':
    assert not planfile.exists()
    import random
    rng=random.Random(42);c=Counter()
    for r in rows:
        if not r['fn']:continue
        f=r['fn'];p=prior[r['pid']]
        for h in p['arms'].values():
            for a in h:
                if a.get('input') is None:continue
                ts=language.raw_tokens(f,a['input']);orig=language.grammar(f,None)
                for i,tok in enumerate(ts+(128009,)):assert tok in orig(ts[:i])
                c['canonical']+=1
        def stub(role,q,n,mask):
            assert len(enc(t,q))+n<=8192
            if mask is None:return 'hypothesis'
            ts=()
            for i in range(n):
                opts=mask(ts)
                if not ts:opts=[a for a in opts if a!=language.enc('STOP')[0]] or opts
                tok=rng.choice(opts)
                if tok==128009:break
                ts+=tok,
            else:raise AssertionError(role)
            return t.decode(ts,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
        class Mock:
            def run(self,r,x,commit):
                c['generated']+=1
                return dict(state='PASS',actual='',expected='',lines=[],key=dig(x))
        rec=experiment(r,stub,Mock(),p,language)
        for h in rec['arms'].values():
            for a in h:assert a['status'] in ('raw','edit','stop')
    print('PREFLIGHT',dict(c),atom.control())
    save(planfile,plan);print('PLAN',P);sys.exit()
assert read(planfile)==plan and P==sys.argv[2]
def open344():
    d=W/'review344';receipt=sha(d/'receipt.json')
    assert read(W/'stats344.json')['receipt']==receipt and (W/'follow344.log').read_text().strip().splitlines()[-1].endswith(' '+receipt)
    assert inventory('review344',receipt)['protocol']=='47db6445dbda05becb4c90d1da9fa2e9e0c8ce34b726396249bca7258f98c592'
    for z,r in zip(map(json.loads,(d/'predictions.jsonl').read_bytes().splitlines()),rows,strict=True):
        assert z['pid']==r['pid'] and z['group']==r['group']
        for h in z.get('arms',{}).values():
            for a in h:
                if not a.get('event',{}).get('key'):continue
                v=a['event'];pkt,y=ex.box.compile_probe(r,a['input'])
                assert v['key']==dig([pkt,y]) and v['expected']==y
                e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
                assert cache.setdefault(v['key'],e)==e
    return receipt
keys340=set(cache);parent344=open344()
class Reuse347(Reuse):
    def run(self,r,x,commit):
        e=super().run(r,x,commit)
        if e.get('prior') and e['key'] not in keys340:e=dict(e,prior=parent344)
        return e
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
                assert not (W/'CANCEL').exists()
                closed()
                if active%4==0:print('ACTIVE',active,dict(cost),'processes',proc.count,perf(gpu))
            active+=1
            def ask(role,q,n,constrained):
                ids=enc(t,q);seq=None
                assert len(ids)+n<=8192 and cost['calls']<plan['max_calls'] and cost['input_tokens']+len(ids)<=plan['max_input_tokens']
                assert cost['generated']+n<=plan['max_generated']
                tag=dict(pid=r['pid'],index=i,role=role,ordinal=cost['calls'],limit=n,encoded=dig(ids),input_tokens=len(ids))
                seq=constrained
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
            record=experiment(r,ask,Reuse347(proc,cache),prior[r['pid']],language)
            cost['probes']+=sum(a.get('input') is not None for label,h in record['arms'].items() if label!='lead_first' for a in (h[1:] if label=='no_history' else h))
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
    return dict(protocol=P,parent344=parent344,cost=cost,rows=547,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','predictions.jsonl','verified.jsonl')})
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
