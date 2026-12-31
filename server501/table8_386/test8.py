"""Mock generation on one blind input. CPU only. Reject duplicate / incomplete replay."""
import os
from types import SimpleNamespace
from unittest.mock import patch
import pre8 as p
import ledger8 as l
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and __debug__
lease=p.hw.lock('table8_386/test.lock')
d=p.W/'fixture'
assert not p.O.exists() and not d.exists()
rows=p.inputs()[0][:1]
tok=p.hw.tok_load()
cfg=dict(max_calls=9,max_input=9*8192,max_output=3*2048+6*128,programs=1,logical=3,
         max_final=3,max_draft=6,peak_limit=22000*2**20,synthetic=True)
d.mkdir(mode=0o700)
def dummy(s):
    ids=tok.encode(s,add_special_tokens=False)+[128009]
    return dict(ids=ids,generated=s,eos=True,elapsed=0.,output_tokens=len(ids))
m=SimpleNamespace(tokenizer=tok,model=SimpleNamespace(before_intent=p.safe))
with patch.object(l.r98,'draft',return_value=dummy('STOP')),patch.object(l.r98,'generate',return_value=dummy('synthetic')):
    result=l.replay(d,tok,rows,cfg,m)
assert result==l.replay(d,tok,rows,cfg)
assert result['cost']['final']==1 and result['cost']['cached']==2
for change in [dict(max_final=0),dict(programs=0),dict(logical=4)]:
    try:l.replay(d,tok,rows,dict(cfg,**change))
    except AssertionError:continue
    raise AssertionError('tamper accepted')
broken=d/'incomplete'
broken.mkdir()
with (broken/'events.jsonl').open('xb') as f:f.write((d/'events.jsonl').read_bytes().splitlines(keepends=True)[0])
(broken/'views.jsonl').touch(exist_ok=False)
try:l.replay(broken,tok,rows,cfg)
except (AssertionError,StopIteration):pass
else:raise AssertionError('accepted incomplete intent')
p.save(d/'test.json',dict(source=p.sha(p.W/'test8.py'),ledger=p.sha(p.W/'ledger8.py'),synthetic=True,real_calls=0,
                          hash=p.dig(result),cases=5))
print('CPU_MOCK_OK',result['cost'],p.sha(d/'test.json'))
