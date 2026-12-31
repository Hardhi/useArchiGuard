"""Natural development only. No training, reference file or scoring."""
from method381 import *
import trace374 as trace
from stats366 import checked,P366
from stats368 import P368
from types import SimpleNamespace
mode=sys.argv[1];gpu=GPU[0];o=N/'review381'
assert mode in ('plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('enhanced364/review381.lock');safety()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
t=tok_load();rows=cohort();language=Unique(t);prior,cache=open_prior(rows)
assert tests()
assert sha(N/'receipt.json')=='96e919c8b8fd4c5ddd23fd009a7ebcf354f06202591ebf02494c34f0a5789653'
assert read(N/'receipt.json')['complete']==sha(N/'complete.json')
assert sha(N/'dev.json')==read(N/'complete.json')['files']['dev.json']
assert dig(read(N/'routes365.plan.json'))==read(N/'receipt.json')['protocol']
assert inventory('review347',R347)['protocol']=='4134d1b7f6a7bdbbe4980e8a25aa9ecf0808732d6c1fd160d41349b8e917d8c8'
reuse={};prior347={}
for r,b,z in zip(rows,read(N/'dev.json'),map(json.loads,(W/'review347/predictions.jsonl').read_bytes().splitlines()),strict=True):
    assert z['pid']==r['pid'] and r['group']==b['group']==z['group']
    assert b['index']==r['tag']['index'] and b['prompt']==r['tag']['prompt_sha256']
    assert dig(r['checks'])==b['checks'] and hashlib.sha256(r['answer'].encode()).hexdigest()==b['code']
    if not r['fn']:continue
    old=masked(r,True);r['focus']=b['routes']['full']
    assert all(r['focus'][i] for i in r['cv']) and dig(enc(t,r['prompt']))==r['tag']['encoded']
    prior347[r['pid']]=z
    reuse[r['pid']]=z if old==masked(r,True) else None
assert len(reuse)==109
same=sum(v is not None for v in reuse.values())
code=pins()
base=read(W/'review340.plan.json');assert dig(base)=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe'
assert all(code[n]==h for n,h in base['code'].items() if n!='natural339/run340.py')
R366=checked('review366',P366)
assert R366=='225c49d333ba03f5523f35f16e7075a8c32dddc7ee581af89e9839256b9caafd'
R368=checked('review368',P368)
assert R368=='664e76220e0d0792c278447c318901786a202ab1d79d055d3917c7b05e8351b8'
folder=N/'routes371'
assert sha(folder/'receipt.json')=='e78c8af9c65c9eb557ce76d3324c544b822a74ecb4bfc44c4e5b3d25beae3ce0'
assert read(folder/'receipt.json')['complete']==sha(folder/'complete.json')
assert sha(folder/'dev.json')==read(folder/'complete.json')['files']['dev.json']
assert dig(read(N/'routes371.plan.json'))==read(folder/'receipt.json')['protocol']
trace.archive();pool=trace.calls()
P375='428a79f6d3fba2cf89dadad926c12ffb8c3cd1f8c2efcd02446800350fa61873'
R375=trace.checked('review375',P375)
assert R375=='63042d6af9fe8fde3a0bbfb8cb8d644d24bf65541afa6969cbc7405a10771a35'
parent_by_pid={z['pid']:z for z in trace.src(N/'review372')}
_,raw=salvage380.gather()
assert len(raw)==41
eligible=sum(bool(salvage(v)) for v in raw.values())
assert 0<eligible<=41
plan=dict(protocol=381,repairable=eligible,cache375=R375,parent=trace.R372,routes=sha(folder/'dev.json'),router=sha(folder/'receipt.json'),
    purpose='Blind development. Recover intact sentences from the original truncated Lead vs R372 deep on identical routes and adaptive Reviewer policy. No extra Lead retry. All contracts retained.',
    primary='Exploratory four endpoint family: nonempty propagated Lead, detected, attributed, paired. Two-sided exact problem-cluster sign flip and 10000 cluster bootstrap seed42, Holm. No accuracy claim.',
    worker=worker,known=known,model=PINS,versions=versions(),code=code,device=gpu,seed=42,capacity=CAP[0],peak=22000*2**20,
    arms=['deep'],rows=547,eligible=109,groups=44,data=RECEIPT,stop='R372 selective; at most 5 reviewers, stop on all paired or explicit STOP',
    max_calls=eligible*5,max_probes=eligible*5,max_processes=2*eligible*5,max_input_tokens=eligible*5*8128,max_generated=eligible*5*64)
P=dig(plan);planfile=N/'review381.plan.json'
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
keys344=set(cache)
for r in rows:
    if not r['fn']:continue
    for h in prior347[r['pid']]['arms'].values():
        for a in h:
            v=a.get('event',{})
            if not v.get('key'):continue
            pkt,y=ex.box.compile_probe(r,a['input'])
            assert v['key']==dig([pkt,y]) and v['expected']==y
            e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
            assert cache.setdefault(v['key'],e)==e
keys347=set(cache)
for z,r in zip(map(json.loads,(N/'review366/predictions.jsonl').read_bytes().splitlines()),rows,strict=True):
    assert z['pid']==r['pid'] and z['group']==r['group']
    if not r['fn']:continue
    reuse[r['pid']]=z
    assert len(z['arms']['deep'])==2 and z['arms']['deep'][1]['status']=='stop'
    for a in z['arms']['route']:
        v=a.get('event',{})
        if not v.get('key'):continue
        pkt,y=ex.box.compile_probe(r,a['input'])
        assert v['key']==dig([pkt,y]) and v['expected']==y
        e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
        assert cache.setdefault(v['key'],e)==e
keys366=set(cache);history={};changed=0
for r,b,z,prev in zip(rows,read(folder/'dev.json'),map(json.loads,(N/'review368/predictions.jsonl').read_bytes().splitlines()),read(W/'blind_dev.json'),strict=True):
    assert z['pid']==r['pid'] and z['group']==r['group']==b['group']
    assert b['index']==r['tag']['index'] and b['prompt']==r['tag']['prompt_sha256']
    assert dig(r['checks'])==b['checks'] and hashlib.sha256(r['answer'].encode()).hexdigest()==b['code']
    if not r['fn']:continue
    pid=r['pid'];old=masked(r,True);r['focus']=b['routes']['full']
    assert z['arms']['route']==reuse[pid]['arms']['route']
    if old==masked(r,True):history[pid]=z
    else:
        changed+=1;reuse[pid]=None
        if masked(dict(r,focus=prev['focus']),True)==masked(r,True):
            a=prior347[pid]
            reuse[pid]=dict(hypothesis=a['hypotheses']['full'],arms=dict(route=a['arms']['full']))
    for a in z['arms']['deep']:
        v=a.get('event',{})
        if not v.get('key'):continue
        pkt,y=ex.box.compile_probe(r,a['input'])
        assert v['key']==dig([pkt,y]) and v['expected']==y
        e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
        assert cache.setdefault(v['key'],e)==e
assert changed==37
keys368=set(cache)
for r,z in zip(rows,trace.src(N/'review372'),strict=True):
    assert r['pid']==z['pid'] and r['group']==z['group']
    for h in z.get('arms',{}).values():
        for a in h:
            v=a.get('event',{})
            if not v.get('key'):continue
            pkt,y=ex.box.compile_probe(r,a['input'])
            assert v['key']==dig([pkt,y]) and v['expected']==y
            e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
            assert cache.setdefault(v['key'],e)==e
keys372=set(cache)
for r,z in zip(rows,trace.src(N/'review375'),strict=True):
    assert r['pid']==z['pid'] and r['group']==z['group']
    for h in z.get('arms',{}).values():
        for a in h:
            v=a.get('event',{})
            if not v.get('key'):continue
            pkt,y=ex.box.compile_probe(r,a['input'])
            assert v['key']==dig([pkt,y]) and v['expected']==y
            e={k:w for k,w in v.items() if k!='prior'};e['reused']=False
            assert cache.setdefault(v['key'],e)==e
it=iter(map(json.loads,(N/'review375/ledger.jsonl').read_bytes().splitlines()))
for a in it:
    b=next(it);y=b.pop('output');assert b==dict(a,status='done')
    pool.setdefault((a['pid'],a['role'],a['encoded'],a['limit']),('review375',y))
class Reuse347(Reuse):
    def run(self,r,x,commit):
        e=super().run(r,x,commit)
        if e.get('prior') and e['key'] not in keys340:e=dict(e,prior=parent344 if e['key'] in keys344 else R347 if e['key'] in keys347 else R366 if e['key'] in keys366 else R368 if e["key"] in keys368 else trace.R372 if e['key'] in keys372 else R375)
        return e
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
            if mask is None:return 'hypothesis','complete'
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
        rec=experiment(r,stub,Mock(),language,parent_by_pid[r['pid']],raw.get(r['pid']))
        for h in rec['arms'].values():
            for a in h:assert a['status'] in ('raw','edit','stop')
    print('PREFLIGHT',dict(c),atom.control())
    save(planfile,plan);print('PLAN',P,'eligible',109,'cap',plan['max_calls']);sys.exit()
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
                assert not (W/'CANCEL').exists()
                safety()
                if active%4==0:print('ACTIVE',active,dict(cost),'processes',proc.count,perf(gpu))
            active+=1
            def ask(role,q,n,constrained):
                ids=enc(t,q);seq=None
                assert len(ids)+n<=8192 and cost['calls']<plan['max_calls'] and cost['input_tokens']+len(ids)<=plan['max_input_tokens']
                assert cost['generated']+n<=plan['max_generated']
                tag=dict(pid=r['pid'],index=i,role=role,ordinal=cost['calls'],limit=n,encoded=dig(ids),input_tokens=len(ids))
                seq=constrained
                reuse_key=(r['pid'],role,dig(ids),n)
                if reuse_key in pool and role.startswith(('full','deep')):
                    _,y=pool[reuse_key];cost['model_cache']+=1
                elif live:
                    safety();cool(gpu);perf(gpu)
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
                if reuse_key not in pool:cost.update(calls=1,input_tokens=len(ids),generated=len(y),clipped=int(cut),lead_cut=int(cut and role.startswith('hypothesis')))
                txt=t.decode(y,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
                assert role!='hypothesis_short'
                return '' if cut else txt
            record=experiment(r,ask,Reuse347(proc,cache),language,parent_by_pid[r['pid']],raw.get(r['pid']))
            if not record['replay']:cost['probes']+=sum(a.get('input') is not None for a in record['arms']['deep'])
            assert cost['probes']<=plan['max_probes']
        if live:log(pred,record)
        else:assert json.loads(next(pred))==record
    if not live and (o/'verified.jsonl').stat().st_size==0:proc.stream()
    cost['processes']=proc.finish()
    if live and not (o/'verified.jsonl').exists():
        assert not cost['processes']
        (o/'verified.jsonl').touch(exist_ok=False)
    if not live:assert not pred.read() and not logf.read()
    logf.close();pred.close()
    assert active==109 and cost['processes']<=plan['max_processes'] and cost['processes']%2==0
    return dict(cost)
def summary(cost):
    safety()
    assert code==pins() and read(o/'protocol.json')==plan and read(o/'admission.json')['protocol']==P
    assert ex.box.identity()==worker and read(o/'memory.json')['peak']<plan['peak']
    return dict(protocol=P,parent344=parent344,cost=cost,rows=547,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','predictions.jsonl','verified.jsonl')})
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
