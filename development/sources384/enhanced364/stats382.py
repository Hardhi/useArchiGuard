from stats372 import *
import parse377
from cards369 import official
def analyze(p):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    safety();assert parse377.selftest() and official.UP==parse377.UPSTREAM
    plan=read(N/'score382.plan.json')
    assert dig(plan)==p and plan['lead']==sha(N/'review381/receipt.json')
    receipt=checked('score382',p)
    d=N/'score382';data=read(d/'outputs.json');views=read(d/'views.json')
    assert len(views)==109 and dig(views)==plan['views']
    counts=defaultdict(Counter);pairs=defaultdict(Counter);deltas=defaultdict(list)
    for row in views:
        v=row['views'];g=row['group']
        for name,z in v.items():
            u=data[z['ptr']];c=counts[name];co,kind=parse377.coarse(u['generated'])
            assert u['pid']==row['pid'] and u['limit']==2048
            c.update(n=1,exposed=int(bool(z['bound'])),shown=len(z['shown']),omitted=z['omitted'],controls=len(z['controls']),
                limited=int(u['cut']),missing_explicit=int(u['explicit_total'] is None),coarse=co,off_range=int(not 1<=co<=10))
            c[kind]+=1
            if name!='paired':assert not z['controls']
            if not z['bound']:assert z['ptr']==v['zero']['ptr']
        for left,right in [('paired','hidden'),('hidden','scope'),('scope','integrated'),('paired','integrated'),('zero','integrated')]:
            name=left+'->'+right;c=pairs[name]
            a,b=v[left],v[right];u,w=data[a['ptr']],data[b['ptr']]
            assert u['seed']==w['seed']
            if left=='paired' and right=='hidden':
                assert a['bound']==b['bound'] and a['shown']==b['shown']
                if not a['controls']:
                    assert a['ptr']==b['ptr']
                    continue
            x,y=[parse377.coarse(i['generated'])[0] for i in (u,w)]
            deltas[name].append((g,y-x))
            c['n']+=1;c['changed_request']+=a['ptr']!=b['ptr']
            c['exposed_union']+=bool(a['bound'] or b['bound'])
            if a['ptr']==b['ptr']:continue
            c['coarse_'+('up' if y>x else 'down' if y<x else 'same')]+=1
            for fld in ['blocks','diagnostic_items']:
                for i,(lo,hi) in enumerate(zip(u[fld],w[fld],strict=True),1):
                    scope='target' if i in a['bound'] or i in b['bound'] else 'other'
                    cat='missing' if None in (lo,hi) else 'up' if hi>lo else 'down' if hi<lo else 'same'
                    c[fld+'_'+scope+'_'+cat]+=1
                    c[fld+'_'+scope+'_ten']+=hi==10
    result=dict(receipt=receipt,counts=counts,pairs=pairs,code=sha(Path(__file__)),parser=sha(N/'parse377.py'),targets_read=False,
        coarse_shifts_only={k:test(obs) for k,obs in deltas.items()},note='Not MSE, MAE, SER or correctness. Raw responses only. All contrasts are exploratory.')
    out=N/'stats382.json'
    if out.exists():assert read(out)==result
    else:save(out,result)
    print(dump(result))
if __name__=='__main__':analyze(sys.argv[1])
