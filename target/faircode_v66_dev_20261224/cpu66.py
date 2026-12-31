"""Precompute a common sealed outcome cache; test selection cannot see unopened outcomes."""
from pool66 import *
from pool65 import fp
import box66
CPU=D66/'pool01'
def plan(bundle):
    p.test()
    records,_,_,_,meta=bundle
    jobs=[(cid,t) for cid,(r,_) in b.rows.items() for t in extra(r)]
    assert 0<len(jobs)<=4000 and len({(cid,fp(t)) for cid,t in jobs})==len(jobs)
    spec=dict(source=codepins('box66.py pool66.py cpu66.py common66.py recipes66.py'),old=POOLPIN,v65=pins65,base=meta,
        target_access=False,stage='development_supplement',model_limit=0,process_limit=2*len(jobs),
        timeout=4,jobs=digest(jobs),worker=sha(PREV/'worker.py'),per_arm_views=5)
    return jobs,spec

def audit(bundle,jobs,spec):
    b.check_pairs(CPU,2*len(jobs))
    assert read(CPU/'protocol.json')==spec
    events=iter(entries(CPU/'ledger.jsonl'))
    pool={cid:[] for cid in bundle[0]}
    for n,(cid,t) in enumerate(jobs):
        pair=[]
        for k in (0,1):
            start,end=next(events),next(events)
            assert start['key']==digest([cid,t,k]) and end['ordinal']==2*n+k+1
            pair.append(end['result'])
        state=box66.validate_pair(bundle[0][cid],t,pair)
        pool[cid].append(dict(test=t,state=state,pair=pair))
    assert next(events,None) is None
    return pool

def verified(bundle):
    jobs,spec=plan(bundle)
    c=verify(CPU,spec)
    pool=audit(bundle,jobs,spec)
    assert pool==read(CPU/'outcomes.json') and c['processes']==spec['process_limit']
    return pool

def execute(bundle,jobs,spec):
    CPU.mkdir(mode=0o700)
    save(CPU/'protocol.json',spec)
    try:
        with (CPU/'ledger.jsonl').open('x') as f:
            for n,(cid,t) in enumerate(jobs):
                for k in (0,1):
                    start=dict(ordinal=2*n+k+1,key=digest([cid,t,k]))
                    assert start['ordinal']<=spec['process_limit']
                    log(f,dict(**start,status='intent'))
                    v=box66.once(bundle[0][cid],t)
                    log(f,dict(**start,status='done',result=v))
                if n%100==0:print(n+1,len(jobs),flush=True)
        assert plan(bundle)[1]==spec
        cache=audit(bundle,jobs,spec)
        save(CPU/'outcomes.json',cache)
        counts={}
        for kind,keys in [('dev',set(b.rows)),('cf',set(cache)-set(b.rows))]:
            cs=[v for cid in keys for v in cache[cid]]
            counts[kind]=dict(eligible=sum(bool(cache[c]) for c in keys),checks=len(cs),
                states=Counter(v['state'] for v in cs),sources=Counter(v['test']['source'] for v in cs),
                failures=sum(any(x['state'] in ('OUTPUT_MISMATCH','EXCEPTION') for x in cache[c]) for c in keys),
                confirmed=sum(t['worker_confirmed'] for v in cs for t in v['pair']))
        seal(CPU,'protocol.json outcomes.json ledger.jsonl',processes=len(jobs)*2,counts=counts)
        print(verify(CPU,spec),flush=True)
    except BaseException as e:
        save(CPU/'STOP.json',dict(error=type(e).__name__))
        raise

if __name__=='__main__':
    bundle,orig=base()
    jobs,spec=plan(bundle)
    print(digest(spec),len(jobs),Counter(t['source'] for _,t in jobs),flush=True)
    print('eligible',sum(bool(orig[c] or extra(r)) for c,(r,_) in b.rows.items()),'wide',sum(len(orig[c])+len(extra(r))>5 for c,(r,_) in b.rows.items()),flush=True)
    assert all(not safety(b.rows[c][0]['code'],'stdin' if t['mode']=='stdin' else 'assert') and fp(t) not in {fp(v['test']) for v in orig[c]} for c,t in jobs)
    if sys.argv[1]=='run':
        assert sys.argv[2]==digest(spec)
        execute(bundle,jobs,spec)
    if sys.argv[1]=='verify':verified(bundle)
