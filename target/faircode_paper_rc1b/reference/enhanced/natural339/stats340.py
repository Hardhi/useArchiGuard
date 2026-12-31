"""Before any analysis, verify the independent receipt and the entire inventory."""
from collections import defaultdict,Counter
from pathlib import Path
import hashlib,json,math,random,sys,os
W=Path(__file__).resolve().parent
os.umask(0o077)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(folder,receipt):
    d=W/folder
    assert __debug__ and sha(d/'receipt.json')==receipt and not list(d.rglob('STOP*'))
    stamp=read(d/'receipt.json')
    assert sha(d/'complete.json')==stamp['complete']
    c=read(d/'complete.json')
    assert c['protocol']==stamp['protocol'] and not c['targets_read']
    assert all(sha(d/n)==h for n,h in c['files'].items())
    return c
def data340(receipt):
    d=W/'review340';c=inventory('review340',receipt)
    assert c['protocol']=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe' and c['rows']==547
    rows=list(map(json.loads,(d/'predictions.jsonl').read_bytes().splitlines()))
    assert len(rows)==len({r['pid'] for r in rows})==547
    eligible=[r for r in rows if 'arms' in r]
    assert len(eligible)==109 and len({r['group'] for r in eligible})==44
    return rows,eligible,c
def test(obs):
    by=defaultdict(list)
    for k,x in obs:by[k].append(x)
    agg=[(sum(ls),len(ls)) for ls in by.values()]
    val=sum(a for a,b in agg);n=sum(b for a,b in agg)
    counts=Counter({0:1})
    for a,_ in agg:
        d=Counter()
        for v,m in counts.items():d[v+a]+=m;d[v-a]+=m
        counts=d
    p=sum(m for v,m in counts.items() if abs(v)>=abs(val))/(2**len(agg))
    rng=random.Random(42)
    def rep():
        z=rng.choices(agg,k=len(agg))
        return sum(t for t,_ in z)/sum(n for _,n in z)
    boot=sorted(rep() for _ in range(10000))
    return dict(n=n,clusters=len(agg),positive=sum(x>0 for k,x in obs),negative=sum(x<0 for k,x in obs),
                effect=val/n,ci95=[boot[249],boot[9749]],p=p)
def write(p,x):
    if p.exists():assert read(p)==x
    else:
        with p.open('x',encoding='utf8') as out:
            json.dump(x,out,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
            out.flush();os.fsync(out.fileno())
def analyze(receipt):
    rows,active,c=data340(receipt);tot=defaultdict(Counter);dif=defaultdict(list);paired=[]
    for r in active:
        hist=r['arms'];o={}
        for arm,h in dict(hist,first=hist['contrast'][:1]).items():
            bad=[a for a in h if a['state'] in ['EXCEPTION','OUTPUT_MISMATCH']]
            linked=[a for a in bad if a['links']];passed=[a for a in h if a['state']=='PASS']
            q=Counter(a['state'] for a in h)
            q.update(programs=1,attempts=len(h),legal=sum(bool(a.get('input')) for a in h),
                exec_reused=sum(a.get('event',{}).get('reused',False) for a in h),at_least_one_valid=int(bool(bad or passed)),
                failure=int(bool(bad)),linked=int(bool(linked)),unlinked=int(bool(bad) and not linked),pass_control=int(bool(linked and passed)),
                paired_edit=int(any(a.get('anchor')==b['input'] and a['status']=='edit' for a in linked for b in passed)),
                edit=sum(a['status']=='edit' for a in h),raw=sum(a['status']=='raw' for a in h),linked_events=len(linked))
            if bad:q['first_fail_'+str(bad[0]['round'])]+=1
            if linked:q['first_link_'+str(linked[0]['round'])]+=1
            tot[arm].update(q);o[arm]=dict(q)
        dif['failure_vs_coverage'].append((r['group'],o['contrast']['failure']-o['coverage']['failure']))
        dif['linked_vs_first'].append((r['group'],o['contrast']['linked']-o['first']['linked']))
        paired.append(dict(pid=r['pid'],group=r['group'],counts=o))
    tests={k:test(obs) for k,obs in dif.items()}
    a,b=sorted(tests.values(),key=lambda z:z['p'])
    a['holm']=min(1,2*a['p']);b['holm']=max(a['holm'],b['p'])
    report=dict(receipt=receipt,scope='109 eligible only, no grade labels, exact cluster sign flips and 10000 cluster bootstrap',cost=c['cost'],
        skipped=Counter(x['skip'] for x in rows if 'skip' in x),tests=tests,arms=tot,source=sha(Path(__file__)))
    write(W/'paired340.json',paired);write(W/'stats340.json',report)
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':analyze(sys.argv[1])
