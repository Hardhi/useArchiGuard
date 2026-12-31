"""Verified witnesses only. Contrast inputs are kept in the audit log, not the scorer context."""
from cards369 import *
import scope376 as scope
def render(r,h,t):
    original,_,hidden=evidence(r,h,t)
    assert not hidden[1]['controls'] and hidden[1]['shown']==original[1]['shown']
    parsed=parse(section(r['prompt'],'Evaluation Problems'))
    proofs=scope.freeze(r,h)
    # Legacy R350 unpaired prefix can be reused exactly if the evidence and displayed numbering agree.
    oldids={a['event']['key']:sorted(map(int,cs)) for a,cs,b in proofs}
    if (all(k in oldids for k in hidden[1]['shown']) and
        all(oldids.get(a['event']['key'],[])==sorted(map(int,a['scope'])) for a in attested(h)) and
        all(parsed['numbers'][j-1]==j for j in hidden[1]['bound'])):
        return hidden[0],dict(hidden[1],mode='failure_only')
    payload=[];seen=set();keys=[]
    ref=r['prompt'];msg=ref;added=0
    for a,cs,_ in proofs:
        ids=sorted(map(int,cs))
        if not set(ids)-seen:continue
        kinds=sorted(set(v[0] for v in cs.values()))
        lines=sorted(set(v[1] for v in cs.values() if v[1]))
        record=dict(printed_item=[parsed['numbers'][i-1] for i in ids],**sample(a))
        if lines:record['observed_lines']=lines
        if 'universal_only' in kinds:record['scope']='all-inputs claim only; not the example'
        elif 'decrement_contrast' in kinds:record['scope']='matches omitting the per-step decrease; cause not proven'
        elif lines:record['scope']='runtime failure at a related operation; no claim about a fix'
        note=('Replicated counterexamples. Assess the affected requirement in each listed item using the observed result. '
            'Do not infer a cause, a penalty on other items, or general correctness from other inputs.\n'+stable(dump(payload+[record])))
        q,meta=prefixed(t,r['tag'],ref,[note])
        if any(meta['clipped']) or note not in q:continue
        msg=q;added=meta['added'];payload.append(record);seen.update(ids);keys.append(a['event']['key'])
    return msg,dict(shown=keys,controls=[],bound=sorted(seen),omitted=len(proofs)-len(payload),added=added,mode='verified_only')

def trial(r,h,t):
    msg,v=render(r,h,t)
    stripped=[a for a in h if a['state']!='PASS']
    q,w=render(r,stripped,t)
    assert msg==q and v==w and not v['controls']
    assert msg.endswith(r['prompt']) and len(enc(t,msg))==r['tag']['input_tokens']+v['added']
    return msg,v
