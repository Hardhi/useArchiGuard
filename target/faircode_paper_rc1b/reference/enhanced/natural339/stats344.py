"""Fixed first turn, no previous score comparison, exact whole-question flips."""
from stats340 import *
def stats(receipt):
    src,active,c=data340('776c8ce80d687c2312b0d1b602ca6a4cbe400c938a541cb915771cd04c3552b0')
    proof=inventory('review344',receipt)
    assert proof['rows']==547
    conf=read(W/'review344/protocol.json')
    assert conf['parent']=='776c8ce80d687c2312b0d1b602ca6a4cbe400c938a541cb915771cd04c3552b0' and conf['protocol']==344
    paired=defaultdict(list);tot=defaultdict(Counter)
    new=list(map(json.loads,(W/'review344/predictions.jsonl').read_bytes().splitlines()))
    for row,z in zip(src,new,strict=True):
        assert row['pid']==z['pid'] and row['group']==z['group']
        if 'arms' not in row:
            assert row==z;continue
        start=row['arms']['contrast'];diff={}
        for label,seq in dict(old=start,**z['arms']).items():
            assert len(seq)<=5 and seq[0]==start[0]
            bad=[a for a in seq if a['state'] in ('EXCEPTION','OUTPUT_MISMATCH')]
            linked=[a for a in bad if a['links']]
            good=[a for a in seq if a['state']=='PASS']
            if label!='old':assert all(a['status']!='duplicate' for a in seq)
            diff[label]=int(bool(bad))
            tot[label].update(programs=1,attempts=len(seq),late_actions=len(seq)-1,late_valid=sum(a['state'] in ('PASS','EXCEPTION','OUTPUT_MISMATCH') for a in seq[1:]),
                failed=diff[label],late_new=int(bool(bad) and bad[0]['round']>1),bound=int(bool(linked)),any_control=int(bool(linked and good)),
                edit=sum(a['status']=='edit' for a in seq),raw=sum(a['status']=='raw' for a in seq),
                both_outcomes=int(bool(bad and good)),duplicate=sum(a['status']=='duplicate' for a in seq),stop=int(seq[-1]['status']=='stop'))
        for left,right in (('paired','unique'),('unique','old')):
            paired[left+'_minus_'+right].append((row['group'],diff[left]-diff[right]))
    tests={k:test(obs) for k,obs in paired.items()}
    a,b=sorted(tests.values(),key=lambda t:t['p'])
    a['holm']=min(1,2*a['p']);b['holm']=max(a['holm'],b['p'])
    assert all(t['n']==109 and t['clusters']==44 for t in tests.values())
    report=dict(tests=tests,totals=tot,receipt=receipt,cost=proof['cost'],source=sha(Path(__file__)),scope='Adaptive joint development only; 109 eligible programs, repeated use of dev, not confirmatory.')
    write(W/'stats344.json',report)
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':stats(sys.argv[1])
