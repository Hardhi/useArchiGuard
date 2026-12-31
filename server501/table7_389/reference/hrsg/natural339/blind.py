"""Construct the static route input strictly from the blind official prompt crosswalk."""
from pathlib import Path
import hashlib,sys,json,os,collections
W=Path(__file__).resolve().parent
B=W.parent
A=B/'faircode_cpu99_20261228'
assert __debug__ and W.owner()=='jh' and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert hashlib.sha256((A/'match134.py').read_bytes()).hexdigest()=='ce1a1e9f04032321dd08a927b085316731bc7e8dcca9ea98ff532e9a8ba9c8d8'
sys.path.insert(0,str(A))
import match134 as x
def records():
    d=A/'match134'
    assert x.sha(d/'receipt.json')=='eef75d39273b488d4124d448ca5006dffcd9fd48f165568d0e1a24623c44bea6'
    assert x.read(d/'receipt.json')['complete']==x.sha(d/'complete.json')
    assert x.read(d/'complete.json')['files']['ledger.json']==x.sha(d/'ledger.json')
    assert x.sha(x.src)=='dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0'
    rows=x.read(d/'ledger.json')
    official={t['index']:(t,s,r) for group in x.official().values() for t,s,r in group}
    with x.src.open() as f:
        langs=[(x.key(a['case_id']),a.get('language'),a['submitted_answer_sha256']) for a in map(json.loads,f)]
    data=[]
    for i,v in enumerate(rows):
        tag,s,u=official[i];code=u['answer']
        assert x.key(s)==v['prompt']==tag['prompt_sha256'] and len(u['checks'])==10
        lang=None
        if v['matched']:
            case,lang,sha=langs[v['row']]
            assert case==v['case'] and x.key(code)==sha
        data.append(dict(index=i,pid=v['prompt'],split=v['split'],group=v['group'],language=lang,code=code,question=u['question'],checks=u['checks'],
                         public_test=dict(input=[],output=[],is_assert=False)))
    assert len(data)==len(official)==3200 and len(langs)==3058
    return data
if __name__=='__main__':
    v=records()
    print(len(v),len(set(r['pid'] for r in v)),collections.Counter((r['split'],r['language']) for r in v),x.key(x.dump(v)))
