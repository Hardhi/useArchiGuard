"""Two-sided paired randomization, two-sided exact for binary pairs; Holm within frozen family."""
import numpy as np,math
from collections import defaultdict
def pair(metric,left,right,keys,unit,a,b):
    units=defaultdict(float)
    for k,x,y in zip(keys,a,b,strict=True):units[unit(k)]+=float(x)-float(y)
    z=np.array([v for k,v in sorted(units.items()) if abs(v)>1e-12])
    n=len(z);t=abs(z.sum())
    if not n or (abs(z)==1).all():
        m=int((n-t)/2)
        p=min(1,2*sum(math.comb(n,j) for j in range(m+1))/2**n)
        how='exact'
    else:
        rng=np.random.default_rng(742);ex=0
        for _ in range(200):
            signs=rng.integers(0,2,(500,n),dtype=np.int8)*2-1
            ex+=int((np.abs(np.einsum('ij,j->i',signs,z))>=t-1e-9).sum())
        p=(1+ex)/100001;how='MC100000'
    return dict(metric=metric,left=left,right=right,items=len(keys),units=len(units),nonzeros=n,
                positive=int((z>0).sum()),negative=int((z<0).sum()),x=float(np.mean(a)),y=float(np.mean(b)),
                delta=float(z.sum()/len(keys)),p=p,method=how)
def holm(tests):
    last=0
    for i,t in enumerate(sorted(tests,key=lambda t:t['p'])):
        last=min(1,max(last,t['p']*(len(tests)-i)))
        t['holm']=last
    return tests
