"""Paired development-only summary; all rows with equal weight, dependence by question."""
from collections import defaultdict, Counter
from random import Random

B=10000
def paired(rows):
    # rows: (question, {endpoint:(first_binary,second_binary)}). Effect=first minus second.
    assert rows
    keys=sorted(rows[0][1]);clusters=sorted({g for g,_ in rows})
    assert all(set(v)==set(keys) for g,v in rows)
    results={}
    for k in keys:
        data=defaultdict(lambda:[0,0])
        totals=Counter({'00':0,'01':0,'10':0,'11':0})
        for g,v in rows:
            a,b=v[k];assert a in (0,1) and b in (0,1)
            totals[str(int(a))+str(int(b))]+=1
            data[g][0]+=a-b;data[g][1]+=1
        effect=totals['10']-totals['01']
        v=[data[g] for g in clusters];n=len(v)
        rng=Random(42);s=Random(742)
        boot=[];exceed=0
        for _ in range(B):
            d=m=0
            for i in range(n):
                z,t=v[rng.randrange(n)]
                d+=z;m+=t
            boot.append(d/m)
            null=sum(z if s.getrandbits(1) else -z for z,_ in v)
            exceed+=abs(null)>=abs(effect)
        boot.sort()
        results[k]=dict(n=len(rows),clusters=n,paired=dict(totals),nonzero_clusters=sum(z!=0 for z,_ in v),
            first=totals['11']+totals['10'],second=totals['11']+totals['01'],
            delta=effect/len(rows),bootstrap95=[boot[249],boot[9749]],signflip=(exceed+1)/(B+1))
    q=0
    for i,k in enumerate(sorted(keys,key=lambda k:results[k]['signflip'])):
        q=max(q,min(1,(len(keys)-i)*results[k]['signflip']))
        results[k]['holm']=q
    return results

def endpoints108(p):
    h=p['arms']
    def ok(a):return a['status']=='ok'
    def reached(arm):
        return p['common'] is not None and any(p['common'] in (a['arcs'] or []) for a in h[arm])
    def valid(arm):
        return any('key' in a['event'] for a in h[arm])
    return dict(flat_vs_typed=(ok(h['FlatOld'][0]),ok(p['typed'])),
           tied_vs_old_common=(reached('FlatTied'),reached('FlatOld')),
           prompt_vs_tied_common=(reached('Full'),reached('FlatTied')),
           repair_vs_no_valid=(valid('Full'),valid('NoRepair')))

def test():
    z=paired([('x',dict(u=(1,0),v=(0,1))),('x',dict(u=(0,1),v=(0,0))),
              ('y',dict(u=(0,0),v=(0,1)))])
    assert z['u']['signflip']==1 and z['u']['nonzero_clusters']==0 and z['v']['delta']==-2/3
    a=dict(status='ok',arcs=[[2,4]],event=dict(key='test'))
    b=dict(status='cut',arcs=None,event={})
    p=dict(common=[2,4],typed=b,arms={'FlatOld':[b],'FlatTied':[a],'Full':[b,a],'NoRepair':[b]})
    assert endpoints108(p)==dict(flat_vs_typed=(False,False),tied_vs_old_common=(True,False),
        prompt_vs_tied_common=(True,True),repair_vs_no_valid=(True,False))
    return True
