"""Verify historical Llama-3 scores against the paper's input lineage and reference."""
from pathlib import Path
import sys, hashlib, json
from collections import Counter
root = Path(__file__).resolve().parent
def read(n):
    return json.loads((root/n).read_bytes())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open('rb') as h:
        yield from map(json.loads,h)
pred=root/'predictions_no_target.jsonl'
gold=root.parents[1]/'datasets/CodeCriticBench.jsonl'
prov=read('main_predictions.provenance.json')
ref=read('prediction_freeze.json')
assert __debug__ and sha(pred)==ref['prediction_sha256']==prov['sources'][0]['sha256']
assert sha(gold)==prov['sources'][-1]['sha256']
g=list(rows(gold))
matched={}; seen=set(); err=Counter(); count=Counter()
for x in rows(pred):
    assert x['method']=='LLAMA3' and x['ground_truth_read'] is x['private_tests_read'] is x['targets_read'] is False
    v={'VR':'BN','VB':'BF'}[x['variant']]
    k=x['base_sample_id'],x['dimension'],x['item_index'],v
    assert k not in seen
    seen.add(k)
    if x['task_family']!='CODE_GENERATION':continue
    y=g[x['row_index']]
    assert y['checklist_dimensions'][k[2]]==k[1]
    z=y['checklist_scores'][k[2]]
    matched[k]=x['artifact_sha256'],x['predicted_score'],z
    if v=='BN':
        for b in ('overall',k[1]):
            err[b]+=abs(z-x['predicted_score']);count[b]+=1
assert len(seen)==ref['record_n']==16838 and len(matched)==11886 and count['overall']==5943
assert count['Correctness Verification']==3311 and round(err['overall']/5943,6)==4.048797
assert round(err['Correctness Verification']/3311,6)==4.167019
if len(sys.argv)>1:
    full=Path(sys.argv[1])
    assert sha(full)==prov['output_sha256']
    for x in rows(full):
        if x['method']=='Direct Prompting':
            k=x['base_sample_id'],x['dimension'],x['item_index'],x['presentation']
            assert matched.pop(k)==(x['artifact_sha256'],x['score'],x['reference_score'])
    assert not matched
print('Historical Direct: 16838 unique, 11886 code-generation, BN mMAE', {k:err[k]/count[k] for k in count})
