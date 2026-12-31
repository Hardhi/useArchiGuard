import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def check():
    if not __debug__:raise RuntimeError('Do not use python -O')
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        h,n=line.split('  ',1)
        p=ROOT/n
        assert not p.is_symlink() and sha(p)==h,n
    return sha(ROOT/'SHA256SUMS')
def load(group):
    from faircode import r98,structure,tables
    cfg=read(ROOT/'protocol.json')
    assert cfg['r98']==r98.PH and cfg['evaluator']==r98.UP and r98.selftest()==12 and structure.controls()
    lookup={}
    with (ROOT/'data/questions.jsonl').open(encoding='utf8') as f:
        for line in f:
            tag,q=json.loads(line)
            assert tag['index'] not in lookup and tag['prompt_sha256']==r98.raw(q.encode())
            lookup[tag['index']]=(tag,q)
    rows=[]
    data=read(ROOT/'data'/f'{group}.json')
    for rec in data:
        v=rec['route'] if group=='56' else rec
        t,q=lookup[v['index']]
        assert v['prompt']==t['prompt_sha256']
        if group=='56':
            assert v['split']=='evaluation' and set(v)<={'index','prompt','five','six','split'}
            if 'five' in v:assert set(v['five'])==set(tables.T5)
            if 'six' in v:assert set(v['six'])==set(tables.T6)
        else:
            assert v['paper_a'] is True and set(v)=={'main','index','prompt','paper_a'}
        rows.append((t,q,v))
    idx=[t['index'] for t,q,v in rows]
    assert idx==sorted(set(idx)) and len(rows)==cfg[group]['programs']
    if group=='56':
        assert [sum(k in v for t,q,v in rows) for k in ('five','six')]==[1126,652]
    else:assert len(rows)==3054
    return cfg,rows,data
