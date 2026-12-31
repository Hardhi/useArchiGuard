"""Paired blind-dev response to identical observations. Never used for official scoring."""
from method347b import *
from cards341 import explicit,sample,allowance,controls341
ARMS=('zero','first','three','full','batch','no_history','no_hrsg','unpaired','unscoped')
def diagnostic(s,cut):
    # Secondary diagnostic; all 10 numbered sections required in order.
    missing=[None]*10
    if cut:return missing
    t=s.replace('**','')
    heads=list(re.finditer(r'(?m)^[ \t]*(10|[1-9])[.)][ \t]+',t))
    if [int(m[1]) for m in heads]!=list(range(1,11)):return missing
    scores=[]
    for i,m in enumerate(heads):
        block=t[m.end():heads[i+1].start() if i<9 else len(t)]
        hit=re.findall(r'(?im)(?<!comprehensive )\bscore[ \t]*:[ \t]*(10|[1-9])(?:[ \t]*/[ \t]*10)?[ \t]*[.]?[ \t]*$',block)
        scores.append(int(hit[0]) if len(hit)==1 else None)
    return scores
def checks350():
    t='\n'.join('%s. question\nAnswer. Score: 8/10'%(i+1) for i in range(10))
    assert diagnostic(t,False)==[8]*10 and diagnostic(t,True)==[None]*10
    for a in ['8/100','8.5','11','N/A','8\nScore: 8']:
        assert diagnostic(t.replace('8/10',a),False)==[None]*10
    assert diagnostic(t.replace('2. question','3. question'),False)==[None]*10
    return True
intro350=('Only these repeated observations are facts. Where item numbers are given, contradictions concern only those items. A local pass is not a proof. Assess each item separately. No score rule.\n')
def evidence(r,h,t):
    q=r['prompt'];tag=r['tag']
    blank=(q,dict(shown=[],bound=[],controls=[],omitted=0,added=0))
    candidates=[]
    for a in h:
        links=decide(r,a)
        if not links:continue
        pkt,y=ex.box.compile_probe(r,a['input'])
        assert a['event']['key']==dig([pkt,y]) and a['event']['expected']==y and interpret(r,a['input'],a['event'])==a['links']
        candidates.append((a,sorted(map(int,links)),control(a,h)))
    def pack(selected,scoped,paired):
        if not selected:return (q,dict(blank[1],omitted=len(candidates)))
        meta=dict(shown=[],controls=[],bound=[],omitted=len(candidates)-len(selected))
        payload=[]
        for a,links,b in selected:
            obj=dict(refuted=links if scoped else [],**sample(a))
            meta['shown'].append(a['event']['key']);meta['bound']+=links
            if paired and b:
                obj['local_pass']=sample(b)
                meta['controls'].append(b['event']['key'])
            payload.append(obj)
        meta['bound']=sorted(set(meta['bound']))
        note=intro350+stable(dump(payload))
        msg,v=prefixed(t,tag,q,[note])
        if any(v['clipped']) or note not in msg:return
        assert msg.endswith(q) and len(enc(t,msg))==tag['input_tokens']+v['added']<=tag['input_tokens']+allowance(tag)
        return msg,dict(meta,added=v['added'])
    # Freeze a common support: first witness per new item. Add controls only if both views fit.
    selected=[];bound=set()
    for e in candidates:
        if set(e[1])-bound and all(pack(selected+[e],s,False) for s in (True,False)):
            selected.append(e);bound.update(e[1])
    paired=all(pack(selected,s,True) for s in (True,False))
    full,unscoped,unpaired=pack(selected,True,paired),pack(selected,False,paired),pack(selected,True,False)
    assert full[1]==dict(unscoped[1],added=full[1]['added'])
    assert full[1]['shown']==unpaired[1]['shown']
    return full,unscoped,unpaired
def views(r,z,t):
    assert z['pid']==r['pid'] and r['group']==z['group'] and dig(enc(t,r['prompt']))==r['tag']['encoded']
    hist=z['arms'];h=hist['full']
    out={name:evidence(r,a,t)[0] for name,a in [('zero',[]),('first',h[:1]),('three',h[:3])]}
    main,without,plain=evidence(r,h,t)
    out['full']=main
    for k in ('batch','no_history','no_hrsg'):out[k]=evidence(r,hist[k],t)[0]
    out.update(unpaired=plain,unscoped=without)
    assert tuple(out)==ARMS
    return out
