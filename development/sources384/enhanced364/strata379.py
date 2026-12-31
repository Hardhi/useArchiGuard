"""Whole-trajectory stratification. No mixing model outputs, no extra inference."""
from scope376 import *
P375='428a79f6d3fba2cf89dadad926c12ffb8c3cd1f8c2efcd02446800350fa61873'
def report():
    archive();s=checked('review375',P375)
    assert s=='63042d6af9fe8fde3a0bbfb8cb8d644d24bf65541afa6969cbc7405a10771a35'
    after={r['pid']:r for r in src(N/'review375')}
    stat=defaultdict(Counter);examples=[]
    for r,b in loaded():
        z=after[r['pid']];assert z['group']==r['group']
        stratum='restored' if not b['hypothesis'] else 'rewritten'
        c=stat[stratum];c['n']+=1
        paths=[a['arms']['deep'] for a in (b,z)]
        old,new=[facts366(r,h) for h in paths]
        q=z['hypothesis'];c['words_over_24']+=len(q.split())>24
        c['format_proxy']+=all(word in q.lower() for word in ('when','expect','but'))
        c['first_changed']+=paths[0][0]['input']!=paths[1][0]['input']
        c['first_state_changed']+=paths[0][0]['state']!=paths[1][0]['state']
        for tag,m,h in zip(('old','new'),(old,new),paths):
            for key in ('detected','attributed','after_first','paired'):c[tag+'_'+key]+=m[key]
            c[tag+'_extended']+=int(bool(freeze(r,h)))
        if old['detected']!=new['detected']:
            c['gained' if new['detected'] else 'lost']+=1
            samples=[[a.get('flat') for a in h] for h in paths]
            print(stratum,r['fn'],old['detected'],samples,q[:185])
            examples.append(dict(pid=r['pid'],stratum=stratum,old=old['detected'],test_intersection=len(set(samples[0])&set(samples[1]))))
    result=dict(receipt=s,code=sha(Path(__file__)),strata=stat,changes=examples,targets_read=False)
    print(dump(stat));save(N/'strata379.json',result)
if __name__=='__main__':report()
