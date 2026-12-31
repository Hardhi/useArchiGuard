"""Separate offline comparison of frozen non-scoring localization ranks with the historical Table 4 oracle."""
from pathlib import Path
import sys,hashlib,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from paired import pair,holm
import numpy as np
def checked(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,p
    return b
def records(p,h):
    rows=[json.loads(b) for b in checked(Path(sys.argv[1])/'experiments/rq3_routing/data'/p,h).splitlines()]
    m={r['source_id']:r for r in rows}
    assert len(rows)==len(m)==1314
    return m
out=D/'frozen'
receipt=json.loads(checked(out/'receipt.json','7d6389493180f6a7055abac2bfc258a295f32ceb3c8723d25e1cb2427b64bc6c'))
complete=json.loads(checked(out/'complete.json',receipt['complete']))
assert complete['protocol']==receipt['protocol']=='d188d15b361f2e1949415cc39c56646ed8539b930e794ef236ffc818c4feb70d'
lines=checked(out/'ledger.jsonl',complete['ledger']).splitlines()
ranks=[json.loads(b) for b in lines[1::2]]
new={r['pid']:[x['region'] for x in r['rows']] for r in ranks}
assert len(ranks)==len(new)==1314
cases=records('initial/routing_cases.jsonl','c3a530fa34c2a9dbdf9bfd6d4edbce816a2e193955d7da6fc1791376f4e24a9f')
cb=records('downstream/codebert_rankings_no_target.jsonl','c092aa7bfbdbe1a7f13c5f474571b04d8c52ed36c00b5f089de81a84285ba4c9')
ll=records('routing/v150j_llama3/output/llama3_8b_router_per_case_metrics.jsonl','a8c41fcee5d898d232a6cf30206cdde9c69017bd5671a61eef61c47d6bedb286')
assert set(new)==set(cases)==set(cb)==set(ll)
keys=sorted(cases)
def measure(ranks):
    a=[]
    for k in keys:
        pool={v['region_id'] for v in cases[k]['regions']}
        oracle=set(cases[k]['oracle_regions'])
        assert oracle==set(ll[k]['oracle_regions']) and oracle and oracle<=pool
        order=ranks[k]
        assert len(order)==len(set(order)) and set(order)==pool,(k,len(order),len(pool))
        a.append(min(i for i,v in enumerate(order,1) if v in oracle))
    a=np.array(a)
    return {**{'Hit@'+str(j):(a<=j).astype(int) for j in [1,3,5,10]},'MRR':1/a}
data={'R333':measure(new),'CodeBERT':measure({k:r['ranking'] for k,r in cb.items()}),
      'Llama-3':measure({k:r['ranking'] for k,r in ll.items()}),'paperHRSG':measure({k:r['hrsg_ranking'] for k,r in cases.items()})}
means={m:{k:float(x.mean()) for k,x in v.items()} for m,v in data.items()}
for m,vs in [('CodeBERT',[.3265,.8371,.9429,.9947,.58566876954434]),('Llama-3',[.5571,.8044,.9125,.9848,.7051]),('paperHRSG',[.3691,.9566,.9901,1,.6584])]:
    assert np.allclose(list(means[m].values()),vs,atol=.00005001,rtol=0)
tests=holm([pair(k,'R333',m,keys,lambda t:t,x,data[m][k]) for m in ['CodeBERT','Llama-3'] for k,x in data['R333'].items()])
result=dict(protocol=receipt['protocol'],cases=len(keys),metrics=means,tests=tests)
print(json.dumps(result,allow_nan=False))
b=json.dumps(result,indent=2,allow_nan=False).encode()
path=D/'table4_stats.json'
if not path.exists():
    with path.open('xb') as f:f.write(b)
assert path.read_bytes()==b
