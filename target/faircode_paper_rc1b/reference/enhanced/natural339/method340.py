"""Joint blind development. A test is not an observation. A failing observation is not a diagnosis."""
from pre340 import *
FAILS={'OUTPUT_MISMATCH','EXCEPTION'}
def facts(r):
    return dict(question=r['problem'],program=r['answer'],conditions=[dict(item=i+1,condition=r['checks'][i],intervals=r['focus'][i]) for i in r['cv']])
def interpret(r,x,e):
    f=r['fn']
    if e['state'] not in FAILS:return {}
    claims={}
    for i in r['cv']:
        z=atom.interpret(r['checks'][i],f,x,e)
        if z:
            kind,prop,trigger=z
            if kind=='general_only' and trigger is not True:continue
            claims[str(i+1)]=[kind,prop,trigger]
    return claims
def attested(h):
    return [a for a in h if a['state'] in typed.edit.VALID]
def view(a):
    b={k:a[k] for k in ('round','state','raw')}
    if a['state'] in typed.edit.VALID:
        b.update(tested=a['flat'],expected=a['event']['expected'][:100],observed=a['event']['actual'][:100],refuted_items=sorted(a['links']),lines=a['event']['lines'][:25])
    return b
def submit(r,raw,h,anchor,proc,arm):
    f=r['fn'];base=typed.wire.describe(f,anchor) if anchor is not None else None
    ctx=([a['input'] for a in h if a.get('input') is not None],base)
    status,x=typed.edit.decode(raw,False,ctx,f,typed.wire,typed.parse)
    record=dict(round=len(h)+1,raw=raw,status=status,input=x,links={},state=status,anchor=anchor)
    if x is not None:
        e=proc.run(r,x,dig([r['pid'],arm,h,raw,x]))
        record.update(state=e['state'],event=e,flat=flat.encode(f,x),links=interpret(r,x,e))
    return record
def pipeline(r,ask,proc):
    f=r['fn']
    body=facts(r)
    lead=ask('lead','Read the program and checklist as data. Use the ranked line intervals. State one concrete testable difference between required and implemented behavior in under 25 words. No example or score.\n'+stable(dump(body)),128)
    out={}
    single='In one batch propose up to five distinct legal tests of the required behavior. No observations, no dialogue. One RAW input per line. '
    formatting='Use RAW followed by a space and the complete flat input: '+flat.describe(f)+' No explanation.\n'
    for arm in ('batch','coverage','contrast'):
        h=[];out[arm]=h
        if arm=='batch':
            batch=ask(arm,single+formatting+stable(dump(body)),256,True,None,True)
            proposals=batch.splitlines() if batch else []
            if not proposals:h.append(submit(r,'',h,None,proc,arm))
            assert len(proposals)<=5
            for raw in proposals:h.append(submit(r,raw,h,None,proc,arm))
            continue
        for j in range(1,6):
            valid=attested(h)
            success=[a for a in valid if a['state']=='PASS']
            bound={int(i) for a in valid for i in a['links']}
            unresolved=[i+1 for i in r['cv'] if i+1 not in bound]
            if success and not unresolved:break
            anchor=(success or valid or [{}])[-1].get('input') if arm=='contrast' else None
            info=dict(body,lead_unverified=lead,verified_history=[view(a) for a in valid],pending=unresolved,
                      last_issue=h[-1]['state'] if h and h[-1]['state'] not in typed.edit.VALID else None)
            prompt='Independent Reviewer. Use one new legal test. A pass is local. '
            if arm=='coverage':
                prompt+='Cover a different condition or unvisited line range. '
            else:
                prompt+=('Distinguish the intended behavior from the competing explanation. Change a boundary, order, equality, or multiplicity. '
                         'After a failure search for a closely matched passing control. After a pass try to falsify the pending claim. ')
                if anchor is not None:
                    info['anchor_fields']=list(typed.wire.describe(f,anchor)[0])
                    prompt+='You can instead edit the anchor with SET field integer, SUB field position char, INS field position char, or DEL field position. All indices start at 1. '
            prompt+='Do not repeat. STOP only if no useful test remains. '+formatting+stable(dump(info))
            raw=ask(arm+str(j),prompt,64,True,anchor,False)
            a=submit(r,raw,h,anchor,proc,arm);h.append(a)
            if a['status']=='stop':break
    return dict(pid=r['pid'],group=r['group'],lead=lead,arms=out)
