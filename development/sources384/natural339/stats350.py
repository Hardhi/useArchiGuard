"""Fixed-pair response diagnostics, no reference labels or accuracy claims."""
from stats341 import movement
from stats340 import *
def stats(receipt):
    p=W/'score350'
    c=inventory('score350',receipt);plan=read(p/'protocol.json')
    assert plan['study']==350 and plan['parent']==sha(W/'review347/receipt.json')
    index=read(p/'views.json');outputs=read(p/'outputs.json')
    assert len(index)==109 and len(outputs)==plan['unique'] and plan['logical']==981
    assert sum('reuse341' not in x for x in outputs)==plan['max_calls']==c['cost']['calls']
    total=defaultdict(Counter);paired=[]
    for r in index:
        v=r['views'];full=v['full']
        assert full['bound']==v['unscoped']['bound']==v['unpaired']['bound']
        assert full['shown']==v['unscoped']['shown']==v['unpaired']['shown']
        assert full['controls']==v['unscoped']['controls'] and not v['unpaired']['controls']
        def get(k):
            a=outputs[v[k]['ptr']]
            assert a['pid']==r['pid'] and a['ordinal']==v[k]['ptr']
            return a
        data={}
        for name in v:
            if not v[name]['shown']:assert get(name)==get('zero')
            if name=='zero':continue
            base='full' if name in ('unpaired','unscoped') else 'zero'
            l,rgt=(name,base) if base=='full' else (base,name)
            x,y=get(l),get(rgt)
            assert x['seed']==y['seed']
            z=Counter(n=1,exposed=int(bool(v[name]['shown'])),differ=int(x!=y),cut=int(x['cut'] or y['cut']),
                      shown=len(v[name]['shown']),omitted=v[name]['omitted'],controls=len(v[name]['controls']))
            if x!=y:
                for field,abbr in [('diagnostic_items','strict'),('blocks','section')]:
                    for i,(a,b) in enumerate(zip(x[field],y[field],strict=True),1):
                        movement(z,abbr+('_target' if i in v[name]['bound'] else '_other'),a,b)
                movement(z,'total',x['explicit_total'],y['explicit_total'])
            total[name].update(z);data[name]=dict(z)
        paired.append(dict(pid=r['pid'],group=r['group'],changes=data))
    report=dict(receipt=receipt,source=sha(Path(__file__)),totals=dict(total),unique=len(outputs),cost=c['cost'],
        scope='No GT. From zero to named view, except unscoped/unpaired to full. Changed prompts only for response; report all denominators. Other items not necessarily unrelated.')
    write(W/'paired350.json',paired);write(W/'stats350.json',report)
    print('STATS',receipt,c['cost'])
if __name__=='__main__':stats(sys.argv[1])
