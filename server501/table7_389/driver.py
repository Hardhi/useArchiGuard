from controls import *
import time
def stream(rows,bank,probe,keys,stage,model,folder,tok,plan):
    live=model is not None
    ledger=(folder/'calls.jsonl').open('x' if live else 'r')
    res=(folder/'predictions.jsonl').open('x' if live else 'r')
    cache={};stats=Counter();cpu=time.time()
    def ask(role,q,n):
        ids=enc(tok,q);key=dig([ids,n]);maxnew=0 if n else 80
        assert len(ids)+maxnew<=8192 and 0<=n<=110
        if key in cache:
            stats['reuse']+=1;return cache[key]
        limit=plan['max_calls' if stage=='blind' else 'oracle_calls']
        assert stats['calls']<limit and stats['generated']+maxnew<=plan['max_generated']
        z=dict(ordinal=stats['calls'],index=i,role=role,prompt=key,input=len(ids),choices=n)
        if live:
            if stats['calls']%8==0:
                safe();cool(gpu);perf(gpu)
            assert not (W/'CANCEL').exists() and not (W/'STOP').exists()
            log(ledger,dict(z,status='intent'))
            import torch
            with torch.inference_mode():
                x=torch.tensor([ids],device='cuda')
                if n:
                    y=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,numerals[:n]].float().tolist()
                else:
                    torch.manual_seed(42)
                    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=80,pad_token_id=128009,do_sample=False,temperature=1.,top_p=1.)[0,len(ids):].tolist()
            log(ledger,dict(z,status='done',output=y))
        else:
            assert json.loads(next(ledger))==dict(z,status='intent')
            entry=json.loads(next(ledger));y=entry.pop('output')
            assert entry==dict(z,status='done')
        stats.update(calls=1,input_tokens=len(ids));stats[role]+=1
        if n:
            assert len(y)==n and all(math.isfinite(a) for a in y)
            ans=sorted(range(n),key=lambda i:-y[i])
        else:
            assert 0<len(y)<=80 and not set(y[:-1])&{128001,128009} and all(type(a)==int and 0<=a<128256 for a in y)
            cut=y[-1] not in (128001,128009)
            assert not cut or len(y)==80
            stats.update(generated=len(y),clipped=int(cut))
            ans='[abstain]' if cut else tok.decode(y,skip_special_tokens=True).strip()
        cache[key]=ans;return ans
    if keys:
        labels={k['ids']['bug']:k['labels'] for k in keys.values()}
        rows=[r for r in rows if r['pid'] in labels]
        assert len(rows)==432
    for i,r in enumerate(rows):
        if live:
            safe(i%10==0)
            if i%5==0:print('ROWS',stage,i,'calls',stats['calls'],'input',stats['input_tokens'],'generated',stats['generated'],'seconds',round(time.time()-cpu,2),perf(gpu))
        pid=r['pid'];rec=bank[pid]
        if stage=='blind':
            def get(j):
                stats['lookups']+=1;assert stats['lookups']<=plan['max_test_lookups']
                return rec[j]
            z=rv.first_stage(r,get,ask)
            stats['probe']+=1;assert stats['probe']<=plan['max_probes']
            z['probe']=rv.probe(r,rec[probe[pid]],z['rules'],ask)
        else:
            j=probe[pid];assert rv.verifiable(rec[j])
            b=[n+1 for n,v in enumerate(labels[pid][j]) if v]
            z=dict(pid=pid,binding=b,scores=rv.score(r,[dict(**rv.card(rec[j]),applies_to=b)],ask))
        if live:log(res,z)
        else:assert json.loads(next(res))==z
    if not live:assert not ledger.read() and not res.read()
    res.close();ledger.close()
    return dict(stats)
def check(rows,bank,probe):
    # Mechanical interface tests only. Do not inspect model responses or criteria labels.
    count=Counter()
    def fake(role,q,n):
        count[role]+=1
        if not n:return 'hypothesis'
        return list(range(n))
    for r in rows:
        k=r['pid'];domain=r['domain']
        assert len(set(domain))==len(domain) and 0<=probe[k]<len(domain)
        assert all(rv.near(x,x)==False for x in domain)
        a=rv.first_stage(r,bank[k].__getitem__,fake)
        assert set(a['paths'])==set(rv.ARMS)
        z=rv.probe(r,bank[k][probe[k]],a['rules'],fake)
        assert set(z)=={'All','Lexical','Rotated','LLM','Controller'}
    assert rv.near('[[1, 2]]','[[1, 2, 3]]') and not rv.near('[[1, 2]]','[[2, 1]]')
    print('INTERFACE_OK',len(rows))
if __name__=='__main__':
    mode=sys.argv[1];stage=sys.argv[2];live=mode=='run'
    assert stage in ('blind','oracle') and mode in ('run','check','verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']==(gpu if live else '-1')
    hold=lock('table7_389/driver.lock')
    if mode=='check':
        prerequisites();rows,bank,probe=corpus();check(rows,bank,probe);sys.exit()
    plan=protocol();P=dig(plan)
    assert sys.argv[3]==P and read(W/'frozen.json')==plan
    rows,bank,probe=corpus();folder=W/stage
    keys=oracle_keys(P) if stage=='oracle' else None
    tok=tok_load()
    nums=[tok.encode(str(n),add_special_tokens=False) for n in range(1,111)]
    assert all(len(s)==1 for s in nums) and len(set(s[0] for s in nums))==110
    numerals=[s[0] for s in nums]
    if live:
        assert not os.path.lexists(folder)
        import torch
        ready(gpu);lease=guard(gpu);r=ready(gpu);safe(True)
        folder.mkdir(mode=0o700)
        save(folder/'admission.json',dict(protocol=P,stage=stage,resource=r,pid=os.getpid(),time=time.time(),parent=sha(W/'blind/receipt.json') if keys else None))
        model=model_load()
    else:
        assert not (folder/'receipt.json').exists()
        model=None
    stats=stream(rows,bank,probe,keys,stage,model,folder,tok,plan)
    if live:save(folder/'memory.json',dict(perf(gpu),end=time.time()))
    assert read(folder/'memory.json')['peak']<plan['peak']
    assert read(folder/'admission.json')['protocol']==P and protocol()==plan
    summary=dict(protocol=P,cost=stats,rows=432 if keys else 1296,files={k:sha(folder/k) for k in ['predictions.jsonl','calls.jsonl','admission.json','memory.json']})
    if live:save(folder/'complete.json',summary);print('COMPLETE',stage,stats)
    else:
        assert read(folder/'complete.json')==summary
        save(folder/'receipt.json',dict(protocol=P,complete=sha(folder/'complete.json')))
        print('VERIFIED',stage,sha(folder/'receipt.json'),stats)
