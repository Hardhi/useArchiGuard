"""Paper Table 6: project exact historical spans on matching extracted code. No targets."""
from pathlib import Path
import sys,json,hashlib
w=Path(__file__).resolve().parent
p=Path(sys.argv[1])/'data/initial/experiments'
def key(x):return hashlib.sha256(x.encode()).hexdigest()
def rows(g,h):
    f,=p.glob(g);b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==h
    return list(map(json.loads,b.splitlines()))
a={r['source_id']:r for r in rows('V148A*/preparation/code_artifacts_no_target.jsonl','eb7a73e9aa2c5a373e8badc645e3c4864fbdc6b5608eb78638689b91df7944ce')}
b={r['source_id']:r for r in rows('V148B*/routing/full_materialized_routing_no_target.jsonl','7542b64530bcb16781f6f4451cccd12dc73f658a8dd3b7752c95699d2ba1b55e')}
items=w.parent/'natural339/paper342.json'
assert hashlib.sha256(items.read_bytes()).hexdigest()=='79fa66aacea78607046bd3c27344e8c4bacbf15065929b388ba318aa7f50f04d'
v=json.loads(items.read_bytes());out=[]
for z in v:
    sid=z['sid'];t=a[sid];s=b[sid]
    assert not t['targets_read'] and not s['targets_read']
    assert z['answer']==t['answer_sha256']==s['answer_sha256'] and z['row']==t['row_index']==s['row_index']
    assert key(t['code'])==t['code_artifact_sha256']==s['artifact_sha256']
    assert z['source']==t['source']==s['source'] and ' '.join(t['question'].split())==z['question']
    regs=[]
    for q in s['regions']:
        row={k:q[k] for k in ('region_id','start_line','end_line','kind','node_type')}
        assert z['bounds'][q['region_id']]==[q['start_line'],q['end_line']]
        assert q['fragment']=='\n'.join(t['code'].splitlines()[q['start_line']-1:q['end_line']])
        assert key(q['fragment'])==q['fragment_sha256'] and q['fragment_hash_verified']
        regs.append(dict(row,code=q['fragment']))
    old={}
    for k,g in s['obligation_routes'].items():
        features={}
        for q in g['ranked_regions']:
            f=q['feature_breakdown'];e=f['effective_weights']
            assert e=={'cue':.1,'kind':.2,'span':.05,'spec':.25,'v76':.4}
            rest=[e['spec']*f['spec_overlap'],e['kind']*f['semantic_kind_prior'],e['cue']*f['obligation_cue'],e['span']*f['span_prior']]
            assert abs(q['route_score']-sum([.4*f['v76_influence']]+rest))<1e-12
            features[q['region_id']]=[rest,q['route_tie_break']]
        old[k]=dict(dimension=g['dimension'],features=features)
    out.append(dict({k:t[k] for k in ('source_id','question','code','language','public_test','code_artifact_sha256')},
        regions=regs,obligations=old,historical=z['old_views'],items=z['items']))
assert len(out)==len(b)==800 and sum(len(t['regions']) for t in out)==8625 and sum(len(t['items']) for t in out)==1559
f=w/'inputs343.jsonl'
raw=b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode() for x in out)
if f.exists():assert f.read_bytes()==raw
else:
    with f.open('xb') as g:g.write(raw)
print('OK',hashlib.sha256(raw).hexdigest())
