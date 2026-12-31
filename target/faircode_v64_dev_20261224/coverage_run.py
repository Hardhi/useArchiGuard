from base64dev import *
import probe,isolated
from controller import evidence

out=D/'coverage01'
files='base64dev.py probe.py isolated.py worker.py coverage_run.py'
def proposal():
    return {cid:probe.catalog(r) for cid,(r,_) in rows.items()}

def audit(plan,records):
    assert len(records)==len(rows) and [rec['cid'] for rec in records]==list(rows)
    counts=Counter()
    for rec in records:
        cid=rec['cid'];row=rows[cid][0];tests=plan[cid]
        assert rec['fact']==row['fact_package_sha256'] and len(tests)<=5 and len(tests)==len(rec['checks'])
        for t,c in zip(tests,rec['checks']):
            assert t==c['test'] and isolated.validate_pair(row,t,c['pair'])==c['state']
            assert c['scope']=={item_id(row,i):probe.scope(row,i,t,c['state']) for i in row['items']}
            counts[c['state']]+=1
    return counts

def run(plan):
    n=sum(map(len,plan.values()))
    assert n<=535*5
    out.mkdir(mode=0o700)
    spec=dict(parent=sha256(p/'complete.json'),source=sources(files),step='coverage',stage='development',targets_read=False,
              plan=digest(plan),programs=547,model_limit=0,sandbox_limit=2*n,limit_per_program=5,timeout=4,
              policy='fixed v63 traces; statement examples, declared assertions and explicit edge probes only; no private labels or tests')
    save(out/'protocol.json',spec)
    calls=0;cnt=Counter()
    try:
        with (out/'ledger.jsonl').open('x') as book,(out/'results.jsonl').open('x') as output:
            for step,(cid,ts) in enumerate(plan.items(),1):
                r=rows[cid][0];checks=[]
                for t in ts:
                    pair=[]
                    for rep in (1,2):
                        calls+=1
                        assert calls<=spec['sandbox_limit']
                        tag=dict(ordinal=calls,key=digest([cid,t,rep]),cid=cid,test=t['test_ref'],rep=rep)
                        log(book,dict(**tag,status='intent'))
                        v=isolated.once(r,t)
                        log(book,dict(**tag,status='done',result=v))
                        pair.append(v)
                    state=isolated.validate_pair(r,t,pair)
                    cnt[state]+=1
                    checks.append(dict(test=t,state=state,pair=pair,scope={item_id(r,i):probe.scope(r,i,t,state) for i in r['items']}))
                log(output,dict(cid=cid,checks=checks,fact=r['fact_package_sha256']))
                if step%100==0:print(step,calls,cnt,flush=True)
        check_pairs(out,calls)
        records=list(entries(out/'results.jsonl'))
        assert calls==2*n and audit(plan,records)==cnt and sources(files)==spec['source']
        completed=[e['result'] for e in entries(out/'ledger.jsonl') if e['status']=='done']
        assert completed==[v for rec in records for c in rec['checks'] for v in c['pair']]
        seal(out,'protocol.json ledger.jsonl results.jsonl',calls=calls,states=cnt,confirmed=sum(x['worker_confirmed'] for x in completed))
        print(verify(out))
    except BaseException as exc:
        save(out/'STOP.json',dict(error=type(exc).__name__,calls=calls))
        raise

if __name__=='__main__':
    plan=proposal()
    if sys.argv[1]=='check':
        assert not (D/'coverage01').exists()
        assert all(0<=len(v)<=5 for v in plan.values())
        print('plan',digest(plan),sum(map(len,plan.values())),Counter(rows[k][0]['source'] for k,v in plan.items() if v),Counter(t['source'] for v in plan.values() for t in v))
        for cid in ('program_00553','program_02052','program_00086','program_02172','program_00835'):
            print(cid,[(t['source'],str(t['input'])[:52],t['expected']) for t in plan[cid]][:4])
    elif sys.argv[1]=='run':
        assert sys.argv[2]==digest(plan)
        run(plan)
