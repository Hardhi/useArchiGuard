"""Offline wiring test: no GPU, weights, transformers, labels or real generation."""
import sys,tempfile,copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from util import check,load
from faircode import r98
import ledger
import run
def main():
    check()
    for g in ['56','8']:
        cfg,rows,_=load(g)
        t,q,v=next(row for row in rows if g=='8' or ('five' in row[2] and 'six' in row[2]))
        t=dict(t,input_tokens=128,encoded=r98.dig([1]*128))
        sample=[(t,q,v)]
        plan=dict(cfg[g],logical=10 if g=='56' else 3,programs=1,peak_limit=cfg['peak_limit'])
        tok=SimpleNamespace(encode=lambda s,**k:list(map(ord,s)),decode=lambda ids,**k:''.join(chr(i) for i in ids if i!=128009))
        m=SimpleNamespace(model=SimpleNamespace(before_intent=lambda:None))
        mock=SimpleNamespace(cuda=SimpleNamespace(max_memory_reserved=lambda:0),manual_seed=lambda n:None)
        def z(s):
            ids=tok.encode(s)+[128009]
            return dict(ids=ids,generated=s,eos=True,elapsed=0.,output_tokens=len(ids))
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,torch=mock), \
             patch.object(r98,'ids',side_effect=lambda _,s:[1]*128 if s==q else [1]*128+[ord(c) for c in s[:min(100,len(s))]]), \
             patch.object(r98,'draft',return_value=z('STOP')),patch.object(r98,'generate',return_value=z('synthetic')):
            d=Path(tmp)
            result=ledger.replay(d,tok,sample,plan,m)
            assert result==ledger.replay(d,tok,sample,plan)
            assert result['cost']['logical']==plan['logical']
            if g=='8':assert result['cost']['final']==1 and result['cost']['cached']==2
            with (d/'events.jsonl').open('ab') as f:f.write(b'{"status":"intent"}\n')
            try:ledger.replay(d,tok,sample,plan)
            except AssertionError:pass
            else:raise AssertionError('failed to reject extra intent')
        print('MOCK_OK',g,len(rows),plan['logical'],'real model calls: 0')
if __name__=='__main__':main()
