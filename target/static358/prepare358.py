"""Table 5/6 reconstruction. No reference files or past scores are inputs."""
from pathlib import Path
import hashlib, json, sys
from collections import Counter

def key(s):
    return hashlib.sha256(s.encode()).hexdigest()

def checked(path, sha):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, path.name
    return json.loads(data) if path.suffix == '.json' else list(map(json.loads, data.splitlines()))

def main(project, artifact, output):
    assert __debug__
    root = artifact / 'experiments/rq3_routing/data/downstream'
    rows = checked(root/'v148w_vr_scoring_inputs_no_target.jsonl','c13bceed8fdd69c1ac775b743ab8c79f049c4f3672b8cc42e57683ca2bb4488e')
    arms = checked(root/'router_downstream_arms_no_target.jsonl','c56bab09568b2632031557abb33542e59b07d8eec75f27f904736181c52213fc')
    pool = checked(project/'hrsg_paper333/inputs333.jsonl','23e7578141f4526ba1fd3feb1c51b3794553161a2a9ead60f25f554647e736ae')
    six = checked(project/'paper343/inputs343.jsonl','e281a5dfd813fbc8bbe7da698eff53fe82a1108e3d5abd8ccbfefd4e7c78d059')
    keys = checked(project/'natural339/paper342.json','79fa66aacea78607046bd3c27344e8c4bacbf15065929b388ba318aa7f50f04d')
    info = {r['sid']:r for r in keys}
    by = {r['sample_id']:r for r in arms}
    five = {r['base_sample_id']:r for r in rows}
    assert len(five)==len(pool)==len(by)==len(arms)==len(rows)==1314 and len(info)==len(six)==800
    out = {}
    for r in pool+six:
        sid = r['source_id']
        base = {k:r[k] for k in ('code','question','regions','source_id','code_artifact_sha256','language')}
        assert key(base['code']) == base['code_artifact_sha256']
        v = out.setdefault(sid, dict(base))
        assert all(v[k]==base[k] for k in base)
        if 'query' in r:
            row = five[sid]
            a = by[row['sample_id']]
            assert a['base_sample_id']==sid and row['question']==r['question']
            assert row['target_free'] and row['variant']=='VR' and not row['targets_read'] and not a['targets_read']
            assert row['answer'].count(r['code'])==1 and r['query']=='Robustness Validation O_BOUNDARY'
            items = [[t['item_index'],t['dimension'],' '.join(t['checklist'].split())] for t in row['target_items']]
            v.update(source=row['source'],answer=key(row['answer']),table5=items,query=r['query'])
            regs = {k['region_id']:k for k in r['regions']}
            routes = {}
            for name in ('NO_ROUTING','CODEBERT_K1','CODEBERT_K5','LLAMA3_K1','LLAMA3_K5'):
                z=a['arms'][name]
                ids=z['selected_region_ids']
                assert ids==[k['region_id'] for k in z['routed_regions']]
                assert len(ids)==len(set(ids))==min(len(regs),0 if name=='NO_ROUTING' else int(name[-1]))
                assert all(k in regs for k in ids)
                routes[name]=ids
            v['routes']=routes
        else:
            old=info[sid]
            assert old['items']==r['items'] and old['question']==' '.join(r['question'].split())
            assert v.setdefault('answer',old['answer'])==old['answer']
            assert v.setdefault('source',old['source'])==old['source']
            v.update(table6=r['items'],obligations=r['obligations'],historical=r['historical'])
    assert len(out)==1770 and sum(len(v['regions']) for v in out.values())==17137
    assert [sum(len(v.get(k,[])) for v in out.values()) for k in ('table5','table6')]==[2497,1559]
    blob=b''.join((json.dumps(r,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode() for r in out.values())
    with output.open('xb') as f:
        f.write(blob)
    print(len(out),len(blob),hashlib.sha256(blob).hexdigest())

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
