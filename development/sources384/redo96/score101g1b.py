"""E5/7: score locked R100 evidence views in blind development only, with no new executions."""
from runner96 import *
from cards101 import render,VIEWS
from shared95 import prefixed
from score94 import extract
from watch96 import inspect_run
from contract99 import eligible
from exec100 import safe_prefix
from policy100 import link
def source(receipt):
    root=ROOT/'loop100g1b'
    assert sha(root/'receipt.json')==receipt and not list(root.rglob('STOP.json'))
    plan=read(ROOT/'loop100g1b.plan.json')
    assert plan['gpu']==GPU[1] and plan['data']==RECEIPT and plan['max_calls']==2398
    assert plan['arms']==['Full','NoGraph','NoFeedback','Self']
    assert all(sha(D/n)==v for n,v in plan['code'].items())
    c=verify(root,dig(plan))
    assert all(not Path('/proc',str(read(f)['pid'])).exists() for f in root.glob('part_*/admission.json'))
    assert c['cost']['calls']==chain(root,dig(plan))[2]<=2398
    assert c['cost']['processes']==safe_prefix(root)<=4360
    return read(root/'predictions.json')
def drive(rows,bank,j,t):
    frozen=source(spec['parent'])
    use=[r for r in rows if r['active'] and eligible(r)]
    assert len(frozen)==len(use)==109 and {r['pid'] for r in use}==set(frozen)
    counts=defaultdict(Counter);plan=[];out={};n=0;maxlen=0
    for r in use:
        pid=r['pid'];tag=r['tag'];seed=42+tag['index']
        assert dig(enc(t,r['prompt']))==tag['encoded']
        arms=frozen[pid]['arms'];assert set(arms)==set(VIEWS[:4])
        for h in arms.values():
            assert 1<=len(h)<=5
            for i,a in enumerate(h,1):
                assert a['round']==i and a['item']-1 in r['cv']
                assert link(r['checks'][a['item']-1],a['event']['state'])==a['link']
        views=render(r,arms,t,prefixed)
        assert views['NoEvidence'][0]==r['prompt']
        assert views['Full'][1].get('key')==views['NoAttribution'][1].get('key')
        memo={};results={};out[pid]=results
        for v in VIEWS:
            q,meta=views[v];ids=enc(t,q);key=dig([seed,ids])
            assert len(ids)+2048<=8192 and tag['input_tokens']+meta['added']==len(ids)
            maxlen=max(maxlen,len(ids));owner=memo.setdefault(key,v)
            n+=int(owner==v)
            plan.append([pid,v,seed,key,meta,owner])
            if j is None:continue
            if owner==v:
                text=j.ask([pid,v,'final'],q,2048,seed)
                record=dict(raw=text,limited=j.limited,strict=None if j.limited else extract(text))
            else:
                record={k:results[owner][k] for k in ('raw','limited','strict')}
            results[v]=dict(**record,origin=owner,encoded_seed=key,meta=meta)
            counts[v].update(n=1,calls=int(owner==v),limited=int(record['limited']),
                       strict=int(record['strict'] is not None),**{meta['form']:1})
    assert 109<=n<=763 and len(plan)==763
    if j is None:return dict(design=dig(plan),calls=n,max_input=maxlen)
    assert j.cost['calls']==n
    return out,dict(counts)

if __name__=='__main__':
    if sys.argv[1]=='watch':
        inspect_run('score101g1b',sys.argv[2],None);sys.exit()
    assert sys.argv[1]=='verify' or thermal(GPU[1])[1]
    assert shutil.disk_usage(ROOT).free>MINFREE+256*1024**2
    # Explicitly supply the independently verified and returned R100 receipt SHA for all modes.
    assert len(sys.argv)==(3 if sys.argv[1]=='plan' else 5 if sys.argv[1]=='resume' or sys.argv[1]=='seal' else 4)
    spec=dict(parent=sys.argv[-1],arms=list(VIEWS),max_calls=763,max_generated=763*2048,
       sampling='batch one, model default, 42+official index; one actual call per distinct encoded input and seed within a program',
       scope_detail='All 109 R100 blind developer rows, no formal rating or reference. Each counterfactual view selects at most one complete event, otherwise the original full prompt. FirstOnly is a prefix not another model.',
       endpoints='Strict explicit coverage, position audit and paired directional sensitivity conditional on parseability. Not an accuracy comparison. Full vs NoAttribution retains the same selected event; only item_refuted is removed. No score cap.')
    dispatch96('score101g1b',1,spec,drive,['shared95.py','score94.py']+['redo96/'+k+'.py' for k in
        ['cards101','interface99','contract99','domains99','guard99','secure99','worker99','exec100','policy100','review96','watch96']]+['review91.py'])
