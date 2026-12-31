"""Compact factual, local counterexample card. Same witness/control selection as R350."""
from card364 import *
from stats368 import checked,P368
import r98 as official
assert Path(official.__file__).resolve()==N/'r98.py' and sha(N/'r98.py')=='ac2dc9e35ea38465c773446d8a69316e927166896d4cce1b7a6b30241d3a1a7b'
def compact(r,h,t,ref):
    q,meta=ref
    if not meta['shown']:return q,dict(meta,mode='empty')
    parsed=parse(section(r['prompt'],'Evaluation Problems'))
    selected=[];seen=set();passes=[]
    for a in h:
        if a.get('event',{}).get('key') not in meta['shown']:continue
        ids=sorted(map(int,decide(r,a)))
        assert ids and a in attested(h)
        seen.update(ids)
        packet=dict(refutes_printed_item=[parsed['numbers'][i-1] for i in ids],reproduced_failure=sample(a))
        b=control(a,h)
        if b and b['event']['key'] in meta['controls']:
            packet['contrast_only']=sample(b);passes.append(b['event']['key'])
        selected.append(packet)
    assert sorted(seen)==meta['bound'] and passes==meta['controls'] and len(selected)==len(meta['shown'])
    note=('Test results. A contrast is not evidence of general correctness. '
          'The repeated failure contradicts the specified item only.\n'+stable(dump(selected)))
    msg,v=prefixed(t,r['tag'],r['prompt'],[note])
    if any(v['clipped']) or note not in msg:return q,dict(meta,mode='original_whole')
    assert msg.endswith(r['prompt']) and len(enc(t,msg))==r['tag']['input_tokens']+v['added']<=8192-2048
    return msg,dict(meta,mode='compact',added=v['added'])

def variants(r,h,t):
    original=evidence(r,h,t)[0]
    reduced=compact(r,h,t,original)
    for k in ('bound','shown','controls','omitted'):assert original[1][k]==reduced[1][k]
    return original,reduced
