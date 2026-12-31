"""One preregistered lead comparison. 547 retained; only the 109 contracts are observable."""
from scope376 import *
def main(p):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    archive()
    receipt=checked('review381',p)
    assert p==dig(read(N/'review381.plan.json')) and read(N/'review381.plan.json')['parent']==R372
    assert read(N/'scope376.json')['code']==sha(N/'scope376.py')
    assert negatives()==read(N/'scope376.json')['tests']
    assert audit(loaded())['counts']==read(N/'scope376.json')['counts']
    rows=[];obs=defaultdict(list);total=defaultdict(Counter);effects=Counter()
    for r,a,b in zip(cohort(),src(N/'review372'),src(N/'review381'),strict=True):
        assert r['pid']==a['pid']==b['pid'] and r['group']==a['group']==b['group']
        if not r['fn']:
            assert a==b and 'arms' not in b
            continue
        if a['hypothesis']:
            assert b['replay'] and b['hypothesis']==a['hypothesis'] and b['arms']['deep']==a['arms']['deep']
        rows.append((r,b));old,new=[dict(facts366(r,z['arms']['deep']),nonempty=int(bool(z['hypothesis']))) for z in (a,b)]
        for k in ['nonempty','detected','attributed','paired']:obs[k].append((r['group'],new[k]-old[k]))
        total['before'].update(old);total['after'].update(new)
        effects[b['lead_status']]+=1
        effects['first_input_changed']+=a['arms']['deep'][0]['input']!=b['arms']['deep'][0]['input']
        effects['restored']+=not a['hypothesis'] and bool(b['hypothesis'])
        effects['lost']+=bool(a['hypothesis']) and not b['hypothesis']
        q=b['hypothesis'].casefold()
        effects['when_expect_but']+=all(k in q for k in ('when','expect','but'))
    assert len(rows)==109
    result={k:test(v) for k,v in obs.items()}
    high=0.
    for i,v in enumerate(sorted(result.values(),key=lambda z:z['p'])):
        high=max(high,min(1.,v['p']*(4-i)));v['holm']=high
    data=dict(receipt=receipt,source=sha(Path(__file__)),baseline=R372,totals=total,lead=effects,comparisons=result,
        extended=audit(rows),targets_read=False,retained=547)
    path=N/'stats381.json'
    if path.exists():assert read(path)==data
    else:save(path,data)
    print(dump(dict(data,extended={k:v for k,v in data['extended'].items() if k!='units'})))
if __name__=='__main__':main(sys.argv[1])
