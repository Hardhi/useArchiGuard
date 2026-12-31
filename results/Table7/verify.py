"""Offline audit of published Table 7 rows. NumPy only. No model or hidden pairing key."""
import json, hashlib, math
from collections import Counter
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/name).read_bytes())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def lines(f):
    with (D/f).open("rb") as stream:
        yield from map(json.loads,stream)
def test(rows,t,i):
    a,b,m=t['left'],t['right'],t['outcome']
    x=np.array([r[a][m]-r[b][m] for r in rows],dtype=np.float64)
    assert t['n']==len(x)==432 and abs(t['mean']-x.mean())<1e-12
    n=int(np.count_nonzero(x));k=int(sum(x>0))
    assert t['positive']==k and t['negative']==n-k
    rng=np.random.default_rng(392+i)
    boot=[];extreme=0
    for j in range(100):
        boot.extend(rng.choice(x,size=(100,len(x)),replace=True).mean(axis=1))
        sign=rng.choice([-1,1],size=(100,len(x)))
        extreme+=int(np.sum(abs((x*sign).sum(axis=1))>=abs(x.sum())-1e-10))
    exact=min(1,2*sum(math.comb(n,j) for j in range(min(k,n-k)+1))/2**n)
    p=exact if m=='rank' else (1+extreme)/10001
    assert math.isclose(t['p'],p,rel_tol=1e-10,abs_tol=1e-14)
    assert np.allclose(t['ci95'],np.quantile(boot,[.025,.975]),rtol=1e-10,atol=1e-12)
    return p

assert __debug__
end=read('final.json')
assert sha(D/'final.json')=='3b8ea0d5ea99b6a0969358eda2ce96ee937046650add16bbef2b86b224f98c2c'
assert sha(D/'inventory.json')==end['inventory']
inv=read('inventory.json')
assert len(inv)==end['files']
for name,h in inv.items():
    if name.startswith('table7_395/'):
        f=D/name.split('/',1)[1]
        if f.suffix=='.py':f=D.parents[1]/'server501'/name
        if f.name=='start.json':continue  # original host metadata, not part of this export
        assert sha(f)==h,name
for name in ['blind','oracle','analysis']:
    rec=read(name+'/receipt.json')
    assert rec['protocol']==end['protocol'] and rec['supplement']==end['supplement']
    if name!='analysis':
        assert sha(D/name/'complete.json')==rec['complete']
        rec=read(name+'/complete.json')
    assert all(sha(D/name/k)==h for k,h in rec['files'].items())
for name in ['calls.jsonl','predictions.jsonl']:
    full=(D/'blind'/name).read_bytes()
    tail=(D/'blind/tail'/name).read_bytes()
    assert full.endswith(tail) and hashlib.sha256(full[:-len(tail)]).hexdigest()==read('prefix.json')['inputs']['blind/'+name]
dist=Counter()
for stage in ('blind','oracle'):
    log=lines(stage+'/calls.jsonl');n=0
    for a in log:
        b=next(log);outputs=b.pop('output')
        assert a.pop('status')=='intent' and b.pop('status')=='done' and a==b and a['ordinal']==n
        n+=1
        if a['role']=='grade':
            assert len(outputs)==10==a['choices']
            dist[1+max(range(10),key=outputs.__getitem__)]+=1
    assert n==read(stage+'/complete.json')['cost']['calls']
print('Uncached grade choices:',dict(dist))
rows=read('analysis/paired.json'); report=read('analysis/results.json')
assert len(rows)==len({r['task'] for r in rows})==432
blind={p['pid']:p for p in lines('blind/predictions.jsonl')}
oracle={p['pid']:p for p in lines('oracle/predictions.jsonl')}
assert len(blind)==1296 and len(oracle)==432 and oracle.keys()<=blind.keys()
for m in ['All','LLM','Lexical','Controller','Rotated','Oracle']:
    f1=[];spill=[];exact=0;full=0
    for pid,o in oracle.items():
        r=blind[pid];truth=set(o['binding'])
        z=o if m=='Oracle' else r['probe'][m]
        guess=set(z['binding']);full+=len(guess)==4
        f1.append(2*len(truth&guess)/(len(truth)+len(guess)))
        exact+=truth==guess
        diff={i for i,(x,y) in enumerate(zip(r['direct'],z['scores']),1) if x[-1]!=y[-1]}
        spill.append(len(diff-truth)/(4-len(truth)))
    s=report['all'][m]
    assert abs(np.mean(f1)-s['macro_f1'])<1e-12 and abs(np.mean(spill)-s['mean_spill'])<1e-12
    assert s['exact']==exact
    print(m,'macro F1',round(np.mean(f1),6),'exact',exact,'assigned all',full)
for m in ('FAIR','Coverage','NoHistory','Single','Direct'):
    for k in ('detect','rank','reverse','tie','queries','paired'):
        assert sum(r[m][k] for r in rows)==report['all'][m][k]
    print(m,'detected but tied',sum(r[m]['detect']*r[m]['tie'] for r in rows))
tests=report['tests']
assert len(tests)==6
ps=[test(rows,t,i) for i,t in enumerate(tests)]
for j,t in enumerate(tests):
    q=min(1,max(p*(6-i) for i,p in enumerate(sorted(ps)) if p<=ps[j]))
    assert abs(q-t['holm'])<1e-12
    print(t['left'],t['right'],t['outcome'],t['mean'],'Holm',q)
print('Verified published Table 7 outputs; not a new model run.')
