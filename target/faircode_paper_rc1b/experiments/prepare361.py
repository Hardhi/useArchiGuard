"""Extract only the paper cohort identifiers and masks, not scores."""
from pathlib import Path
import json,hashlib,sys
from prepare358 import checked,key
root,output=map(Path,sys.argv[1:])
assert __debug__
plans=checked(root/'experiments/rq4_components/data/review_budget/review_plan_no_target.jsonl',
    '3788bfdfb8541112252c985685cc088c0e6ab2c34f36271c86f7cbdab739bb56')
meta=checked(root/'final_results/current/table8/review_budget/review_scored_no_target.jsonl',
    '1db5258cd1ec9415cec580e27bc9df9504a4928752203340bd3526e60583966d')
arms={'REVIEW_OFF','REVIEW_D1','REVIEW_D5'}
assert all(not r['targets_read'] for r in meta)
excluded={r['base_sample_id'] for r in meta if r['scorer_truncated']}
by={(r['base_sample_id'],r['item_index'],r['dimension'],r['condition']) for r in meta}
assert len(by)==len(meta)
data=[]
for p in plans:
    r=p['row']
    if r['task_family']!='CODE_GENERATION':continue
    assert not p['targets_read'] and r['variant']=='VR'
    sid=r['base_sample_id']
    checks=[[x['item_index'],key(''.join(x['checklist'].split()))] for x in r['target_items']]
    assert all((sid,x['item_index'],x['dimension'],a) in by for a in arms for x in r['target_items'])
    data.append(dict(id=key(sid),source=r['source'],question=key(''.join(r['question'].split())),
        answer=key(r['answer']),checks=checks,A=sid not in excluded,
        B=p['pre_review_program_state']=='UNRESOLVED' and p['review_applicable']))
assert len(data)==len({x['id'] for x in data})==3058
assert all(not x['B'] or x['A'] for x in data)
assert [(sum(x[k] for x in data),sum(len(x['checks']) for x in data if x[k])) for k in 'AB']==[(3054,5935),(1323,2514)]
blob=json.dumps(data,sort_keys=True,separators=(',',':')).encode()
with output.open('xb') as f:f.write(blob)
print(hashlib.sha256(blob).hexdigest())
