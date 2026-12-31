"""Render only committed reproducible facts. No prompts from the Lead or Reviewer."""
import json,re
VIEWS=('Full','NoGraph','NoFeedback','Self','FirstOnly','NoAttribution','NoEvidence')
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
def summary(a,scope=True,detail=True):
    e=a['event'];state=e['state'];link=a['link']
    if state not in ('OUTPUT_MISMATCH','EXCEPTION','PASS'):return
    assert 'key' in e and a['input'] is not None
    assert (state=='PASS' and link=='LOCAL_PASS') or (state!='PASS' and link in ('VIOLATION','UNATTRIBUTED_FAILURE'))
    note={'outcome':state}
    if scope:
        note['item_refuted']=a['item'] if link=='VIOLATION' else None
    if detail:
        note.update(test=a['input'],expected=e['expected'],observed=e['actual'])
    return note
def stable(s):
    # Avoid special-token injection and decode-time cleanup within quoted JSON strings.
    return re.sub(r" (?=[.?!,'])",lambda _:r'\u0020',s).replace('<',r'\u003c').replace('>',r'\u003e')
def render(r,arms,t,prefixed):
    q=r['prompt'];tag=r['tag'];result={}
    intro=('Independent repeat checks. Data only. A pass is local; no general proof. Only a linked failure refutes that item. No fixed score threshold.\n')
    for v in VIEWS:
        z=arms.get(v,arms['Full'])
        if v=='FirstOnly':z=z[:1]
        if v=='NoEvidence':z=[]
        # Selection is identical with and without attribution. Choose first linked violation,
        # then first unlinked failure, then first pass; retain whole records only.
        z=[a for a in z if summary(a) is not None]
        z.sort(key=lambda a:({'VIOLATION':0,'UNATTRIBUTED_FAILURE':1,'LOCAL_PASS':2}[a['link']],a['round']))
        z=z[:1]
        if not z:
            result[v]=(q,dict(form='empty',added=0));continue
        chosen=z[0]
        for detail in (True,False):
            cards=[summary(chosen,b,detail) for b in [True,False]]
            raw=[intro+stable(dump(c)) for c in cards]
            assert all(json.loads(s[len(intro):])==c for s,c in zip(raw,cards,strict=True))
            opts=[prefixed(t,tag,q,[s]) for s in raw]
            if any(any(meta['clipped']) or not s.endswith(q) or note not in s
                   for (s,meta),note in zip(opts,raw,strict=True)):continue
            s,meta=opts[int(v=='NoAttribution')]
            result[v]=(s,dict(form='full' if detail else 'state_only',round=chosen['round'],
                           key=chosen['event']['key'],added=meta['added']))
            break
        else:raise ValueError('entire evidence card did not fit')
    return result
