"""Local artifact-57B3 whitelist projection. No HRSG ranks, observation labels or scorer outputs in the exported input."""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
from itertools import chain

D=Path(__file__).resolve().parent
root=Path(sys.argv[1])/'experiments/rq3_routing/data'
def sha(b):return hashlib.sha256(b).hexdigest()
def records(name,h):
    b=(root/name).read_bytes()
    assert sha(b)==h
    return map(json.loads,b.splitlines())
def unique(rows,field):
    out={}
    for x in rows:
        key=x[field];assert key not in out
        out[key]=x
    return out
def select(r,names):return {k:r[k] for k in names.split()}
def export():
    cases=unique(records('initial/routing_cases.jsonl','c3a530fa34c2a9dbdf9bfd6d4edbce816a2e193955d7da6fc1791376f4e24a9f'),'source_id')
    artifacts=unique(records('initial/experiments/V148A_R1_CODECRITICBENCH_ROW_TO_HRSG_TO_PCR_CLEANROOM/preparation/code_artifacts_no_target.jsonl','eb7a73e9aa2c5a373e8badc645e3c4864fbdc6b5608eb78638689b91df7944ce'),'source_id')
    assert len(cases)==1314 and len(artifacts)==4299
    out=[];count=Counter()
    for name,raw in cases.items():
        a=artifacts[name]
        c=select(raw,'source_id dimension obligation_id query')
        assert c['query']=='Robustness Validation O_BOUNDARY' and c['obligation_id']=='O_BOUNDARY'
        assert a['targets_read'] is False and sha(a['code'].encode())==a['code_artifact_sha256']
        c.update(select(a,'code language question public_test code_artifact_sha256'))
        c['regions']=[select(x,'region_id kind node_type start_line end_line code') for x in raw['regions']]
        assert len(unique(c['regions'],'region_id')) in range(1,17)
        for x in c['regions']:
            assert 1<=x['start_line']<=x['end_line']<=len(a['code'].splitlines())
            assert '\n'.join(a['code'].splitlines()[x['start_line']-1:x['end_line']])==x['code']
        out.append(c);count[a['language']]+=1
    assert sum(len(c['regions']) for c in out)==11566
    data=b''.join((json.dumps(c,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode() for c in out)
    path=D/'inputs333.jsonl'
    if path.exists():assert path.read_bytes()==data
    else:
        with path.open('xb') as f:f.write(data)
    print(len(out),count,len(data),sha(data))
if __name__=='__main__':export()
