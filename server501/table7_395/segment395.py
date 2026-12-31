"""Manual Table 7 supplement. The frozen driver independently verifies all rows on CPU."""
from prefix395 import *

def answer(tok,n,y,totals):
    if n:
        assert len(y)==n and all(math.isfinite(v) for v in y)
        return sorted(range(n),key=lambda j:-y[j])
    assert 0<len(y)<=80 and all(type(v)==int and 0<=v<128256 for v in y)
    assert not set(y[:-1]) & {128001,128009}
    cut=y[-1] not in (128001,128009)
    assert not cut or len(y)==80
    totals.update(generated=len(y),clipped=int(cut))
    return '[abstain]' if cut else tok.decode(y,skip_special_tokens=True).strip()

def restore(tok,prefix):
    cache={}; totals=Counter()
    with (W/'blind/calls.jsonl').open('rb') as f:
        for row in f:
            a=json.loads(row); b=json.loads(next(f)); y=b.pop('output')
            assert a.pop('status')=='intent' and b.pop('status')=='done' and a==b
            assert a['ordinal']==len(cache) and a['index']<N and a['prompt'] not in cache
            cache[a['prompt']]=answer(tok,a['choices'],y,totals)
            totals.update(calls=1,input_tokens=a['input']);totals[a['role']]+=1
    cost=Counter(prefix['cost'])
    assert len(cache)==END==cost['calls'] and cost['probe']==N
    assert totals==Counter({k:v for k,v in cost.items() if k not in ('lookups','probe','reuse')})
    return cache,cost

def live(stage,p,tok,model,allrows,bank,probe,keys,cache,cost,dest):
    import torch
    ids1=[tok.encode(str(n),add_special_tokens=False) for n in range(1,111)]
    assert all(len(q)==1 for q in ids1)
    numerals=[q[0] for q in ids1]
    assert len(set(numerals))==110
    if stage=='blind':
        assert keys is None and len(cache)==END and len(allrows)==1296
        start=N; rows=allrows[N:]
    else:
        assert stage=='oracle' and keys and not cache and not cost
        labels={v['ids']['bug']:v['labels'] for v in keys.values()}
        rows=[r for r in allrows if r['pid'] in labels]
        assert len(rows)==432
        start=0
    def ask(role,q,n):
        ids=enc(tok,q);key=dig([ids,n]);maxnew=0 if n else 80
        assert len(ids)+maxnew<=8192 and 0<=n<=110
        if key in cache:
            cost['reuse']+=1
            return cache[key]
        limit=p['max_calls' if stage=='blind' else 'oracle_calls']
        assert cost['calls']<limit and cost['generated']+maxnew<=p['max_generated']
        z=dict(ordinal=cost['calls'],index=i,role=role,prompt=key,input=len(ids),choices=n)
        if cost['calls']%8==0:
            gates(False);cool(gpu);perf(gpu)
        gates(False)
        log(ledger,dict(z,status='intent'))
        with torch.inference_mode():
            x=torch.tensor([ids],device='cuda')
            if n:
                y=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,numerals[:n]].float().tolist()
            else:
                torch.manual_seed(42)
                y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=80,pad_token_id=128009,do_sample=False,temperature=1.,top_p=1.)[0,len(ids):].tolist()
        log(ledger,dict(z,status='done',output=y))
        cost.update(calls=1,input_tokens=len(ids));cost[role]+=1
        cache[key]=answer(tok,n,y,cost)
        return cache[key]
    with (dest/'calls.jsonl').open('x') as ledger, (dest/'predictions.jsonl').open('x') as pred:
        for i,r in enumerate(rows,start):
            gates(i%10==0)
            pid=r['pid'];rec=bank[pid]
            if stage=='blind':
                def get(j):
                    cost['lookups']+=1
                    assert cost['lookups']<=p['max_test_lookups']
                    return rec[j]
                z=rv.first_stage(r,get,ask)
                cost['probe']+=1
                assert cost['probe']<=p['max_probes']
                z['probe']=rv.probe(r,rec[probe[pid]],z['rules'],ask)
            else:
                j=probe[pid];assert rv.verifiable(rec[j])
                b=[a+1 for a,v in enumerate(labels[pid][j]) if v]
                z=dict(pid=pid,binding=b,scores=rv.score(r,[dict(**rv.card(rec[j]),applies_to=b)],ask))
            log(pred,z)
            if (i+1)%5==0 or i+1==start+len(rows):
                print('ROWS',stage,i+1,'closed',cost['calls'],'time',int(time.time()))
    return dict(cost)
