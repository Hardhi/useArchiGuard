"""Post-freeze sensitivity on repeated questions. No new retrieval or inference."""
import sys,io,contextlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from collections import Counter
import numpy as np,json
with contextlib.redirect_stdout(io.StringIO()):
    from results333 import data,keys,receipt,checked
from paired import pair,holm
q={r['source_id']:' '.join(r['question'].split()) for r in map(json.loads,checked(D/'inputs333.jsonl','23e7578141f4526ba1fd3feb1c51b3794553161a2a9ead60f25f554647e736ae').splitlines())}
assert set(q)==set(keys) and len(set(q.values()))==690 and all(q.values())
tests=holm([pair(k,'R333',m,keys,q.__getitem__,x,data[m][k]) for m in ['CodeBERT','Llama-3'] for k,x in data['R333'].items()])
qid={v:i for i,v in enumerate(sorted(set(q.values())))}
idx=np.array([qid[q[k]] for k in keys]);counts=np.bincount(idx)
diff=np.column_stack([np.bincount(idx,weights=data[t['left']][t['metric']]-data[t['right']][t['metric']]) for t in tests])
rng=np.random.default_rng(42)
boot=[]
for _ in range(100):
    sample=rng.integers(0,len(counts),(100,len(counts)))
    boot.append(diff[sample].sum(1)/counts[sample].sum(1)[:,None])
for t,ci in zip(tests,np.quantile(np.concatenate(boot),[.025,.975],axis=0).T,strict=True):
    t['ci95_cluster_10000']=ci.tolist()
    print(t['metric'],t['right'],*[round(x,6) for x in (t['delta'],t['p'],t['holm'],*ci)])
b=json.dumps(dict(sensitivity='post hoc: normalized question clusters, kept all programs',protocol=receipt['protocol'],tests=tests),indent=2,allow_nan=False).encode()
path=D/'table4_question.json'
if not path.exists():
    with path.open('xb') as f:f.write(b)
assert path.read_bytes()==b
