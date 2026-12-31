from stats340 import *
from scope348 import decide,control,F
def analyze(receipt):
    proof=inventory('review347',receipt)
    assert proof['protocol']=='4134d1b7f6a7bdbbe4980e8a25aa9ecf0808732d6c1fd160d41349b8e917d8c8'
    assert proof['parent344']==sha(W/'review344/receipt.json')
    src,_,_=data340('776c8ce80d687c2312b0d1b602ca6a4cbe400c938a541cb915771cd04c3552b0')
    dev=W.parent/'blind01/dev.json'
    assert sha(dev)=='daaf7f2dcd4bbeb1905c22e4da559e6007a465a9ba6b59e8d42e28b022f43157'
    tot=defaultdict(Counter);obs=defaultdict(list);paired=[]
    lines=map(json.loads,(W/'review347/predictions.jsonl').read_bytes().splitlines())
    for z,r,old in zip(lines,sorted(read(dev),key=lambda x:x['tag']['index']),src,strict=True):
        assert z['pid']==r['pid']==old['pid'] and z['group']==r['group']==old['group']
        if 'arms' not in z:assert z==old;continue
        h=z['arms'];assert h['full'][0]==h['no_history'][0]
        measures={}
        for k,a in dict(h,batch=old['arms']['batch'],first=h['full'][:1],three=h['full'][:3]).items():
            assert 1<=len(a)<=5
            bad=[v for v in a if v['state'] in F]
            linked=[v for v in bad if decide(r,v)]
            val=dict(n=1,steps=len(a),failed=int(bool(bad)),late=int(bool(bad) and bad[0]['round']>1),
                     bound=int(bool(linked)),late_bound=int(bool(linked) and linked[0]['round']>1),
                     one_edit=int(any(control(v,a) for v in linked)),stop=int(a[-1]['status']=='stop'),
                     new_property=sum(bool(v.get('new_features')) for v in a[1:]),
                     valid=sum(v['state'] in F|{'PASS'} for v in a),unknown=sum(v['state']=='UNKNOWN' for v in a))
            tot[k].update(val);measures[k]=val
        paired.append(dict(pid=z['pid'],group=z['group'],metrics=measures))
        for k,b in [('hide_lead','lead_first'),('full','batch'),('full','no_history'),('full','no_hrsg')]:
            obs[k+'_vs_'+b].append((z['group'],measures[k]['failed']-measures[b]['failed']))
    tests={k:test(v) for k,v in obs.items()}
    assert len(paired)==109 and all(v['clusters']==44 for v in tests.values())
    q=0
    for i,t in enumerate(sorted(tests.values(),key=lambda x:x['p'])):
        q=t['holm']=max(q,min(1,(4-i)*t['p']))
    write(W/'paired347.json',paired)
    report=dict(receipt=receipt,cost=proof['cost'],source=sha(Path(__file__)),totals=dict(tot),tests=tests,scope='blind dev only; input properties do not prove new faults; prefixes descriptive')
    write(W/'stats347.json',report)
    print(report)
if __name__=='__main__':analyze(sys.argv[1])
