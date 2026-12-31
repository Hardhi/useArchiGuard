"""Standalone CPU-only synthetic fault fixtures; no access to model, GT or real journals."""
from backup393 import W,hw,prefix388 as ext,ledger,sha,Guarded,G,EXPECTED,spec,incident
from audit388 import r98,tables
from unittest.mock import patch
from types import SimpleNamespace
import tempfile,os,json
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
class Counter:
    def __init__(self):self.n=0;self.checks=0
    def before_call(self):self.checks+=1
class Fake:
    def decode(self,seq,**kw):return 'synthetic'
def project(tok,tag,original,row,ask,emit):
    for n in range(7):emit(str(n),str(n),{})
    emit('cached','0',{})
    return {}
def fake(m,msg,req):
    m.model.n+=1
    return dict(ids=[128001],generated='synthetic',elapsed=0.,output_tokens=1,eos=True)
def check(root):
    p=dict(programs=158,logical=158*8,max_calls=1106,max_input=1106,max_output=1106+2048,peak_limit=22000*2**20)
    rows=[(dict(index=i+1,prompt_sha256='synthetic'),'test',{}) for i in range(158)]
    tok=Fake()
    full=root/'full';src=root/'prefix';out=root/'merged'
    for d in (full,src,out):d.mkdir()
    def live():return SimpleNamespace(model=Counter(),tokenizer=tok)
    result=ledger.replay(full,tok,rows,p,live())
    def head(name,n):
        with (full/name).open('rb') as f,(src/name).open('xb') as w:
            for _ in range(n):w.write(next(f))
    head('events.jsonl',2199);head('views.jsonl',157)
    try:ext.extend(src,out,tok,rows,p)
    except ext.Checked as e:witness=e.args[0]
    else:raise AssertionError()
    assert witness['prior_cost']['calls']==1099 and not list(out.iterdir())
    m=live()
    try:ext.extend(src,out,tok,rows,p,m,dict(witness,chain='wrong'))
    except AssertionError:pass
    else:raise AssertionError()
    assert m.model.n==0 and not list(out.iterdir())
    assert ext.extend(src,out,tok,rows,p,m,witness)==result==ledger.replay(out,tok,rows,p)
    assert m.model.n==7==m.model.checks
    assert all(sha(full/n)==sha(out/n) for n in ['events.jsonl','views.jsonl'])
    with (src/'events.jsonl').open('ab') as f:f.write(b'incomplete')
    try:ext.extend(src,out,tok,rows,p)
    except AssertionError:pass
    else:raise AssertionError()
    print('PASS synthetic: same cumulative hashes, exact once, cache, rejection of wrong boundary and partial tail')
if __name__=='__main__':
    with hw.lock('cpu.lock'), tempfile.TemporaryDirectory(dir=W) as tmp, patch.object(tables,'project',project), patch.object(r98,'ids',lambda t,m:[int(m)]), patch.object(r98,'generate',fake):
        check(Path(tmp))
    p=spec(incident())
    assert p['device']==G==hw.GPU[1] and p['boundary']==EXPECTED
    assert p['suffix']['max_calls']+1099<=p['limits']['max_calls']
    assert p['suffix']['logical']+1258==p['limits']['logical']
    dummy=SimpleNamespace(device='cpu')
    def must_not_generate(*args,**kwargs):
        raise ValueError('unexpected dispatch')
    dummy.generate=must_not_generate
    guard=Guarded(dummy)
    try:guard.generate()
    except AssertionError:pass
    else:raise AssertionError('unguarded request')
    guard.n=19380
    try:guard.before_call()
    except AssertionError:pass
    else:raise AssertionError('budget')
    print('PASS replica binding, pre-call and additional budget guards')
