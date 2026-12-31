"""Post-primary descriptive checks. No new sampling, model calls or label access."""
from families import *
from collections import Counter
from review2 import contrast
import math
d=HERE/'g2_test'
assert sha(d/'receipt.json')=='1243003fa0a4327c09d470e5bf29f180d8a441f51242cb9653be717c613bdefc'
assert sha(d/'complete.json')==read(d/'receipt.json')['complete'] and all(sha(d/n)==h for n,h in read(d/'complete.json')['files'].items())
assert sha(HERE/'corpus/receipt.json')=='6b79c714513dfc9bc61e8128c0de95c70830b778c3c80a68709b50b62f3df297' and sha(HERE/'corpus/complete.json')==read(HERE/'corpus/receipt.json')['complete'] and sha(HERE/'corpus/private_pairs.json')==read(HERE/'corpus/complete.json')['files']['private_pairs.json']
records={a['pid']:a for a in map(json.loads,(d/'predictions.jsonl').read_text().splitlines())}
keys=[z for z in read(HERE/'corpus/private_pairs.json') if z['split']=='test']
by={(z['cluster'],z['variant']):records[z['pid']] for z in keys}
out=[];total=Counter();cost=Counter();freq=Counter()
for z in keys:
    k=z['cluster'];j=z['target'];r=records[z['pid']]
    for arm,h in r['history'].items():
        cost[arm]+=sum('input' in t for t in h)
        if z['variant']!='fault':assert not any(t['status']=='fail' for t in h)
    if z['variant']!='fault':continue
    b=by[k,'base'];scores=lambda t,a:[q['score'] for q in t['scores'][a]]
    changes={a:int(scores(b,a)[1-j]!=scores(r,a)[1-j]) for a in r['scores']}
    shift={a:scores(r,a)[1-j]-scores(r,'direct')[1-j] for a in r['scores']}
    wins={a:int(scores(b,a)[j]>scores(r,a)[j]) for a in r['scores']}
    t={};total.update(scope_avoids=int(changes['no_scope']>changes['full']),scope_adds=int(changes['no_scope']<changes['full']),
        unlinked_shift_full=int(shift['full']!=0),unlinked_shift_no_scope=int(shift['no_scope']!=0),full_loses_direct=int(wins['full']<wins['direct']),
        first_lost=int(wins['first']>wins['full']),first_gained=int(wins['first']<wins['full']))
    for arm,h in r['history'].items():
        bad=[a for a in h if a['status']=='fail'];good=[a for a in h if a['status']=='pass']
        match=any(contrast(a['input'],v['input']) for a in bad for v in good)
        t[arm]=dict(trigger=min((a['round'] for a in bad),default=None),one_edit=match)
        if match:total[arm+'_one_edit']+=1
        if arm=='full':
            freq[str(t[arm]['trigger'])]+=1
            if not bad:print('miss',k,[a.get('input') for a in h])
    out.append(dict(cluster=k,changes=changes,shift=shift,wins=wins,path=t))
p,n=total['scope_avoids'],total['scope_adds']
pval=min(1.,2*sum(math.comb(p+n,k) for k in range(min(p,n)+1))/(2**(p+n)))
doc=dict(exploratory=True,queries=cost,by_round=freq,summary=total,scope_exact_unadjusted=pval,rows=out)
print(dump({k:v for k,v in doc.items() if k!='rows'}))
dst=HERE/'secondary338.json'
if dst.exists():assert read(dst)==doc
else:save(dst,doc)
