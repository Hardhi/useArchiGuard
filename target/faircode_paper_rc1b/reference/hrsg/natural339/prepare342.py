"""Historical Table 6 cohort and candidate keys only. No labels, no historical grades."""
from pathlib import Path
import hashlib,json,sys
w=Path(__file__).resolve().parent
root=Path(sys.argv[1])/'data'
def key(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def load(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return json.loads(b) if p.suffix=='.json' else list(map(json.loads,b.splitlines()))
ids=load(root/'e2e/sampling.json','fe632aa907d3c2d71433a5c7a2321a99987bd23b7e79d06fdc4243a93ad4e90a')['selected_base_sample_ids']
rows=load(next(root.glob('initial/experiments/V148W*/preparation/paired_four_dimension_scoring_inputs_no_target.jsonl')),'97406ccbf3b1d0d8468675200bb23758b428e4c97fe686b88f7200caf9413c3d')
regions=load(next(root.glob('initial/experiments/V148B*/routing/full_materialized_routing_no_target.jsonl')),'7542b64530bcb16781f6f4451cccd12dc73f658a8dd3b7752c95699d2ba1b55e')
a={r['base_sample_id']:r for r in rows};b={r['source_id']:r for r in regions}
assert set(a)==set(b)==set(ids) and len(a)==len(rows)==len(regions)==len(ids)==800
out=[]
for sid in ids:
    r=a[sid];q=b[sid]
    assert r['variant']=='VR' and r['source']==q['source'] and r['row_index']==q['row_index'] and key(r['answer'])==q['answer_sha256']
    assert r['artifact_sha256']==q['artifact_sha256'] and not q['targets_read'] and q['upstream_exact_v76_available']
    routes={};bounds={z['region_id']:[z['start_line'],z['end_line']] for z in q['regions']}
    assert len(bounds)==len(q['regions'])
    for k,route in q['obligation_routes'].items():
        rr=route['ranked_regions'];assert set(bounds)=={z['region_id'] for z in rr} and len(rr)==len(bounds)
        def score(z,name):
            f=z['feature_breakdown'];wt=f['effective_weights']
            if name=='lexical':return f['spec_overlap']
            assert name=='without'
            return wt['spec']*f['spec_overlap']+wt['kind']*f['semantic_kind_prior']+wt['cue']*f['obligation_cue']+wt['span']*f['span_prior']
        routes[k]={n:[z['region_id'] for z in sorted(rr,key=lambda z:(-score(z,n),-z['route_tie_break'],z['region_id']))[:3]] for n in ('lexical','without')}
    assert set(routes)=={'O_FUNC','O_BOUNDARY','O_OUTPUT'}
    items=[[t['item_index'],t['dimension'],' '.join(t['checklist'].split())] for t in r['target_items']]
    out.append(dict(sid=sid,source=r['source'],row=r['row_index'],question=' '.join(r['question'].split()),answer=key(r['answer']),items=items,bounds=bounds,old_views=routes))
assert sum(len(t['items']) for t in out)==1559 and sum(len(t['bounds']) for t in out)==8625
p=w/'paper342.json'
if p.exists():assert json.loads(p.read_bytes())==out
else:
    with p.open('x',encoding='utf8') as dst:json.dump(out,dst,ensure_ascii=False,separators=(',',':'),sort_keys=True)
print('PAPER',len(out),hashlib.sha256(p.read_bytes()).hexdigest())
