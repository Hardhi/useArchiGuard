"""Label-free library. No reference reader. For an independently gated future join only."""
from collections import defaultdict,Counter
from math import isfinite
from random import Random
def errors(y,p):
    a=abs(p-y)
    return a*a,a,int(a>=4)
def paired(rows,reps=10000):
    # Same verified inputs and prediction protocol, paired once per program, resample entire problems.
    groups=defaultdict(list);seen=set();totals=Counter()
    for key,group,y,old,new in rows:
        if key in seen or not key or not group:raise ValueError('duplicate or absent unit')
        if not all(type(v) in (float,int) and isfinite(v) for v in (y,old,new)):raise ValueError('missing or malformed')
        seen.add(key)
        a,b=errors(y,old),errors(y,new)
        for i,(x,z) in enumerate(zip(a,b)):
            totals['old',i]+=x;totals['new',i]+=z
        groups[group].append([z-x for x,z in zip(a,b)])
    n=len(seen);g=len(groups)
    if g<2:raise ValueError('too few clusters')
    out={}
    for i,k in enumerate(('MSE','MAE','SER')):
        pool=[(sum(t[i] for t in groups[key]),len(groups[key])) for key in sorted(groups)]
        obs=sum(a for a,b in pool);boot=[];extreme=0;rand=Random(42)
        for _ in range(reps):
            sample=rand.choices(pool,k=g)
            boot.append(sum(a for a,b in sample)/sum(b for a,b in sample))
            extreme+=abs(sum(a*(1 if rand.getrandbits(1) else -1) for a,b in pool))>=abs(obs)-1e-10
        boot.sort()
        out[k]=dict(before=totals['old',i]/n,after=totals['new',i]/n,change=obs/n,
                    p=(1+extreme)/(reps+1),ci95=[boot[int(.025*reps)-1],boot[int(.975*reps)-1]])
    return dict(n=n,groups=g,metrics=out)
if __name__=='__main__':
    # Synthetic only. Never accepts reference paths or opens datasets.
    assert errors(1,5)==(16,4,1) and errors(1,4)[2]==0
    units=[('a','g1',2,6,2),('b','g1',6,2,6),('c','g2',4,4,4)]
    a=paired(units);b=paired([(k,g,y,t,s) for k,g,y,s,t in units])
    for k,v in a['metrics'].items():
        assert v['change']==-b['metrics'][k]['change'] and v['p']==b['metrics'][k]['p']==1
    assert a['metrics']['MSE']['change']==-32/3 and a['metrics']['SER']['change']==-2/3
    for bad in [units+units,units[:2],units+[('x','g3',1,1,None)]]:
        try:paired(bad)
        except ValueError:continue
        raise AssertionError()
    print('Synthetic checks passed: cluster pairing, reversal, threshold, nulls and duplicates. No targets read.')
