"""Single route function; it knows neither table, split nor outcome."""
from v148a_r1_codecriticbench_row_to_wrsg_to_pcr import structural_wrsg, obligation_routes
import rank333 as rank
def family(text):
    cues=rank.conditions(text)
    if cues & {'boundary','tie'}:return 'O_BOUNDARY'
    if 'output' in cues:return 'O_OUTPUT'
    return 'O_FUNC'
def local_order(seq,ops,q):
    # Prefer specific evidence-bearing operations, not a whole function containing a matching child.
    # Generic requirements without explicit behavior keep the original influence ordering.
    terms=rank.conditions(q)
    if not terms:return [v['region_id'] for v in seq]
    def key(v):
        lo,hi=v['start_line'],v['end_line']
        direct=ops.get(lo,set()) & terms
        inside=set().union(*(ops.get(i,set()) for i in range(lo,hi+1))) & terms
        return (-len(direct),-len(inside),-v['route_score'],hi-lo,v['region_id'])
    return [v['region_id'] for v in sorted(seq,key=key)]
def route(r,stored):
    out={k:[] for k in ('full','matched_without','lexical')}
    assert len(r['checks'])==10
    if not r['language']:
        assert not any(stored.values())
        return {k:[[] for _ in range(10)] for k in out}
    regs=structural_wrsg(r['code'],r['pid'],r['language'])['regions']
    bare=obligation_routes(r['pid'],r['question'],regs,True)
    def keyed(rows):
        z={v['region_id']:v for v in rows}
        assert len(rows)==len(z)==len(regs)>0
        return z
    orig=keyed(stored['full']);ptr={}
    # R339 boundary scores already contain the normalized V76 term.
    # Subtract the label-free terms exactly once. Do not minmax twice.
    delta={}
    for z in bare['O_BOUNDARY']['ranked_regions']:
        k=z['region_id'];item=orig[k]
        ptr[k]=[z['start_line'],z['end_line']]
        assert ptr[k]==[item['start_line'],item['end_line']]
        d=item['route_score']-z['route_score']
        assert -1e-12<=d<=.55+1e-12
        delta[k]=round(d,13)
        assert abs(delta[k]+z['route_score']-item['route_score'])<1e-12
    assert max(delta.values())==.55 and min(delta.values()) in (0.,.55)
    ops=rank.operations(r['code'])
    for q in r['checks']:
        rows=bare[family(q)]['ranked_regions']
        for name in out:
            if name=='lexical':
                seq=sorted(stored['lexical'],key=lambda a:(-a['route_score'],a['region_id']))
                ids=[v['region_id'] for v in seq[:3]]
            else:
                seq=[dict(v,route_score=v['route_score']+(delta[v['region_id']] if name=='full' else 0.)) for v in rows]
                seq.sort(key=lambda a:(-a['route_score'],a['region_id']))
                ids=local_order(seq,ops,q)[:3]
            out[name].append([ptr[k] for k in ids])
    return out
