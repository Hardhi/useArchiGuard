"""Export ONLY references to the sealed Table 3 ledger. No model or labels."""
from pathlib import Path
import json,sys
from inference.ledger import sha,read,save
from faircode.r98 import dig,PH

def project(root, mask):
    assert not list(root.rglob('STOP*'))
    assert sha(mask)=='81e8e0c1fff2795d53d024944e5ea0c91c6717f628fc099a1bf563cffc907499'
    meta={r['index']:r for r in read(mask) if r['eight']}
    spec=read(root/'protocol.json')
    assert spec['membership']==sha(mask) and spec['scope']=='table3' and spec['r98']==PH
    complete=read(root/'complete.json')
    assert read(root/'receipt.json')==dict(protocol=dig(spec),complete=sha(root/'complete.json'))
    assert complete['protocol']==dig(spec)
    for n in ('views','events'):assert sha(root/(n+'.jsonl'))==complete[n]
    records=[]
    with (root/'views.jsonl').open() as f:
        for i,row in enumerate(map(json.loads,f)):
            assert row['index']==i
            r=row['results']
            assert ('T8/0' in r)==('T8/1' in r)==(i in meta)
            if i not in meta:continue
            records.append(dict(index=i,group=meta[i]['group'],panelB=meta[i]['panel_b'],
                refs={n:r[k]['ref'] for n,k in [('0','T8/0'),('1','T8/1'),('5','T3')]},
                turns=sum(k.startswith('T3/review') for k in r)))
    assert i==3199 and len(records)==3054 and sum(r['panelB'] for r in records)==1323
    return dict(parent=sha(root/'receipt.json'),records=records)
if __name__=='__main__':
    parent,mask,dest=map(Path,sys.argv[1:])
    save(dest,project(parent,mask))
