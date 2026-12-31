"""Paired endpoint library. No file/network/data access. Only call with independently sealed, aligned records."""
from math import isfinite
from numbers import Real
import numpy as np

T5 = ('NO_ROUTING','CODEBERT_K1','CODEBERT_K5','LLAMA3_K1','LLAMA3_K5','HRSG_K1','HRSG_K5')
T6 = ('lexical','full','matched_without')
TESTS = [('five',t,T5[0]) for t in T5[1:]] + [('six','full',t) for t in (T6[0],T6[2])]
N = 10000

def holm(ps):
    out=[None]*len(ps)
    floor=0.
    for k,i in enumerate(sorted(range(len(ps)),key=lambda i:1 if ps[i] is None else ps[i])):
        if ps[i] is None:continue
        floor=max(floor,min(1.,(len(ps)-k)*ps[i]))
        out[i]=floor
    return out

def errors(y,s):
    # Official zero, fallback and out-of-range parser results are not missing.
    a=abs(float(y)-float(s))
    return [a*a,a,float(a>=4)]

def valid(x):
    return isinstance(x,Real) and not isinstance(x,bool) and isfinite(x)

def compare(ids,groups,ref,new,old):
    tab={}; count=dict(planned=len(ids),no_reference=0,no_new=0,no_old=0,paired=0)
    if len(set(ids))!=len(ids):raise ValueError("duplicates")
    for i in sorted(ids):
        vals=ref.get(i),new.get(i),old.get(i)
        if any(v is not None and not valid(v) for v in vals):raise ValueError("invalid")
        for name,v in zip(('no_reference','no_new','no_old'),vals):
            count[name]+=int(v is None)
        if None in vals:continue
        if not groups[i]:raise ValueError("no group")
        y,a,b=vals
        row=tab.setdefault(groups[i],np.zeros(7))
        row += [1,*errors(y,a),*errors(y,b)]
        count['paired']+=1
    count['clusters']=g=len(tab)
    out=dict(count=count,primary_p=None)
    n=count['paired']
    if not n:return out
    t=np.array([tab[key] for key in sorted(tab)])
    x,z=t[:,1:4],t[:,4:7]
    delta=x-z
    obs=delta.sum(axis=0)
    out.update(new=(x.sum(axis=0)/n).tolist(),old=(z.sum(axis=0)/n).tolist(),delta=(obs/n).tolist())
    if g<2:return out
    boot,flip=[np.random.default_rng(child) for child in np.random.SeedSequence(42).spawn(2)]
    stats=[];extreme=0
    for pos in range(0,N,128):
        shape=(min(128,N-pos),g)
        idx=boot.integers(g,size=shape)
        stats.append(delta[idx].sum(axis=1)/t[idx,0].sum(axis=1)[:,None])
        signed=(2*flip.integers(2,size=shape)-1)@delta[:,0]
        extreme+=int((abs(signed)>=abs(obs[0])-1e-10).sum())
    out.update(primary_p=(1+extreme)/(N+1),ci95=np.quantile(np.vstack(stats),[.025,.975],axis=0).T.tolist())
    return out

def family(mask,ref,pred):
    out=[]
    for table,a,b in TESTS:
        pool=mask[table]
        result=compare(list(pool),pool,ref,pred[table][a],pred[table][b])
        out.append(dict(table=table,candidate=a,baseline=b,**result))
    for r,p in zip(out,holm([r['primary_p'] for r in out])):r['p_holm']=p
    return out
