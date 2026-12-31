"""Sealed blind development only. Family frozen in review366.plan.json."""
from card364 import *
from stats340 import test
from collections import defaultdict
def checked(name,p):
    d=N/name
    assert __debug__ and not d.is_symlink() and not list(d.rglob('STOP*'))
    assert sha(d/'complete.json')==read(d/'receipt.json')['complete']
    assert read(d/'receipt.json')['protocol']==p==dig(read(d/'protocol.json'))
    c=read(d/'complete.json')
    assert c['protocol']==p and not c['targets_read'] and all(sha(d/k)==v for k,v in c['files'].items())
    return sha(d/'receipt.json')
P368='52d8b069065d3017b802d8d013dba7df187fd7c3d3c0aa9ca41df1c1948545ef'
def facts366(r,h):
    assert 1<=len(h)<=5
    accepted=attested(h)
    scoped=[a for a in accepted if decide(r,a)]
    assert all(decide(r,a)==a['scope'] for a in accepted)
    failures=[a for a in accepted if a['state'] in FAILS]
    paired=[a for a in scoped if control(a,accepted)]
    keys=[a['event']['key'] for a in accepted]
    assert len(set(keys))==len(keys)
    return dict(detected=int(bool(failures)),attributed=int(bool(scoped)),paired=int(bool(paired)),
        unbound_only=int(bool(failures and not scoped)),after_first=int(bool(failures and failures[0]['round']>1)),
        reviewed=len(h),valid=len(accepted),stop=sum(a['status']=='stop' for a in h),
        invalid=sum(a['state'] not in typed.edit.VALID and a['status']!='stop' for a in h),
        single=sum(bool(a.get('edit_options') and a.get('input') is not None) for a in h),unknown=sum(a['state']=='UNKNOWN' for a in h),
        pass_to_fail=sum(a['state'] in FAILS and a.get('source_round') and h[a['source_round']-1]['state']=='PASS' or 0 for a in h),
        fail_to_pass=sum(a['state']=='PASS' and a.get('source_round') and h[a['source_round']-1]['state'] in FAILS or 0 for a in h))
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1';safety()
    receipt=checked('review368',P368)
    inventory('review347',R347)
    src=lambda d:list(map(json.loads,(d/'predictions.jsonl').read_bytes().splitlines()))
    groups=[];total=defaultdict(Counter);changed=Counter()
    for r,a,b in zip(cohort(),src(W/'review347'),src(N/'review368'),strict=True):
        assert a['pid']==r['pid']==b['pid'] and a['group']==r['group']==b['group']
        if not r['fn']:
            assert 'arms' not in a and 'arms' not in b
            continue
        h=dict(original=a['arms']['full'],**b['arms'])
        assert h['route'][0]==h['deep'][0]
        assert len(h['deep'])>=2
        data={k:facts366(r,v) for k,v in h.items()}
        for k,m in data.items():total[k].update(m)
        changed['turn2_stop']+=h['deep'][1]['status']=='stop'
        changed['empty_lead']+=not b['hypothesis']
        changed['first_input_change']+=h['route'][0]['input']!=h['original'][0]['input']
        groups.append((r['group'],data))
    assert len(groups)==109 and len(set(x for x,_ in groups))==44
    comparisons={}
    for left,right in [('deep','route')]:
        for endpoint in ('paired','detected'):
            comparisons[left+'-'+right+'_'+endpoint]=test([(g,t[left][endpoint]-t[right][endpoint]) for g,t in groups])
    high=0.
    for i,z in enumerate(sorted(comparisons.values(),key=lambda a:a['p'])):
        high=max(high,min(1.,(2-i)*z['p']));z['holm']=high
    result=dict(receipt=receipt,code=sha(Path(__file__)),retained=547,active=109,groups=44,
        total=dict(total),routing=dict(changed),comparisons=comparisons,targets_read=False)
    path=N/'stats368.json'
    if path.exists():assert read(path)==result
    else:save(path,result)
    print(dump(result))
if __name__=='__main__':main()
