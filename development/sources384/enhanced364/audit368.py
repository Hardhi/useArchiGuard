"""Inspect losses after both arms have closed; no dependence on formal data."""
from collections import Counter
from compare364 import root,sha,read,json
def audit(name,seal):
    folder=root/name
    assert sha(folder/'receipt.json')==seal
    assert sha(folder/'complete.json')==read(folder/'receipt.json')['complete']
    c=read(folder/'complete.json')
    assert not c['targets_read'] and all(sha(folder/k)==v for k,v in c['files'].items())
    return list(map(json.loads,(folder/'predictions.jsonl').read_bytes().splitlines()))
def first(h):
    return next((i for i,a in enumerate(h,1) if a['state'] in ('EXCEPTION','OUTPUT_MISMATCH')),0)
if __name__=='__main__':
    rows=audit('review368','664e76220e0d0792c278447c318901786a202ab1d79d055d3917c7b05e8351b8')
    counts=Counter();lead=Counter();missed=Counter()
    for row in rows:
        if 'arms' not in row:continue
        a,b=row['arms']['route'],row['arms']['deep']
        assert a[0]==b[0]
        i,j=first(a),first(b)
        counts[bool(i),bool(j)]+=1
        for k,h in [('route',a),('deep',b)]:
            cat='lead' if row['hypothesis'] else 'empty'
            lead[cat,k,'total']+=1;lead[cat,k,'hit']+=bool(first(h))
            lead[cat,k,'scope']+=any(v['scope'] for v in h)
        if i and not j:
            missed['first_hit_round'+str(i)]+=1
            missed['diverged_at_turn2']+=a[1]['input']!=b[1]['input']
            missed['scope_lost']+=any(v['scope'] for v in a)
            missed['aligned_turn_was_constrained']+=bool(len(b)>=i and b[i-1].get('edit_options'))
    print('paired',counts,'missed',missed,'lead',lead)
