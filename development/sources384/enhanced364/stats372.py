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
P372='2749a2849867baeb72e90c4be4a3518453c57073b5e6889c49d3e2fa8ebb3ed9'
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
    receipt=checked('review372',P372)
    assert checked('review366','bafd4ef48ca6446fbe6d29a2ab0c42339d5a0840d4c07fabbd09b2ac470d9f76')=='225c49d333ba03f5523f35f16e7075a8c32dddc7ee581af89e9839256b9caafd'
    inventory('review347',R347)
    src=lambda d:list(map(json.loads,(d/'predictions.jsonl').read_bytes().splitlines()))
    groups=[];total=defaultdict(Counter);changed=Counter()
    for r,a,b in zip(cohort(),src(N/'review366'),src(N/'review372'),strict=True):
        assert a['pid']==r['pid']==b['pid'] and a['group']==r['group']==b['group']
        if not r['fn']:
            assert 'arms' not in a and 'arms' not in b
            continue
        h=dict(original=a['arms']['route'],**b['arms'])
        assert h['route'][0]==h['deep'][0]
        assert h['route'][:b['shared']]==h['deep'][:b['shared']]
        changed['forked']+=b['shared']<len(h['route'])
        changed['lead_missing']+=not b['hypothesis']
        data={k:facts366(r,v) for k,v in h.items()}
        for k,m in data.items():total[k].update(m)
        changed['visible_change']+=not b['replay_route']
        changed['first_input_change']+=h['route'][0]['input']!=h['original'][0]['input']
        groups.append((r['group'],data))
    assert len(groups)==109 and len(set(x for x,_ in groups))==44
    comparisons={}
    for left,right in [('route','original'),('deep','route')]:
        for endpoint in ('paired','detected'):
            comparisons[left+'-'+right+'_'+endpoint]=test([(g,t[left][endpoint]-t[right][endpoint]) for g,t in groups])
    high=0.
    for i,z in enumerate(sorted(comparisons.values(),key=lambda a:a['p'])):
        high=max(high,min(1.,(4-i)*z['p']));z['holm']=high
    result=dict(receipt=receipt,code=sha(Path(__file__)),retained=547,active=109,groups=44,
        total=dict(total),routing=dict(changed),comparisons=comparisons,targets_read=False)
    path=N/'stats372.json'
    if path.exists():assert read(path)==result
    else:save(path,result)
    print(dump(result))
if __name__=='__main__':main()
