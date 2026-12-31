from pathlib import Path
import sys,hashlib,os
W=Path(__file__).resolve().parent
B=W.parent
sys.path[:0]=[str(W),str(B),str(B/'redo96')]
from runner100 import *
import atom142 as atom, exec109 as ex, flat107 as flat, typed340 as typed
from contract99 import eligible
from cards101 import stable
from shared95 import prefixed
from score94 import extract
assert W==B/'natural339' and W.owner()=='user50101' and W.stat().st_mode&0o077==0 and B==D
assert sha(W/'blind_dev.json')=='4d53ee8cb6b4dce1011b254a22e2d7e4e46d5eb4b482dee0ba974886ca44b0b4'
assert sha(B/'cf335/g2_test/receipt.json')=='1243003fa0a4327c09d470e5bf29f180d8a441f51242cb9653be717c613bdefc'
worker={str(B/'redo96/worker109.py'):'391c0371f0bfd1c8c9d98a324fd58c48de0392103e66e01d2229fe016706578a','/usr/bin/bwrap':'f99bf784b864f142683940b140b6444728b99accd1815768dc0b70298c40da38','/usr/bin/python3.8':'2e833afd6114ff314d879486c01ec19d3d94ef6f8c808d193fb329c98c674097'}
assert ex.box.identity()==worker and sha(B/'capacity0/receipt.json')==CAP[0]
verify(B/'capacity0',dig(read(B/'capacity0/protocol.json')))
known={'redo96/formal184/STOP.json':'d5fc73ba93f412a67b310871a8a1bc48567cae0817d21077f6ac44519d3909f4',
'redo96/scan317/part_000/STOP.json':'4dcb6bd75380971d308451afa2b1841d884b7bb574f0aad702027e324f0b2ef1',
'hrsg_paper334/frozen/STOP.json':'4e3b9cdffa418d341781bc633be52d0f4def7cf455925d1f2fd76a73db0402d7'}
def closed():
    assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==known
    assert sha(B/'redo96/scan317/part_000/ledger.jsonl')=='cbbe7a52b3b8bca10f314eaa84519e0c801b614af0abc073a7cc9363e025c2d2'
    assert shutil.disk_usage(W).free>MINFREE+256*1024**2
def cohort():
    rows=sorted(data()[0],key=lambda r:r['tag']['index'])
    for r,b in zip(rows,read(W/'blind_dev.json'),strict=True):
        tag=r['tag']
        h=lambda s:hashlib.sha256(s.encode()).hexdigest()
        assert b['index']==tag['index'] and b['prompt']==tag['prompt_sha256']==h(r['prompt'])
        assert b['group']==r['group'] and h(r['answer'])==b['code'] and b['checks']==dig(r['checks'])
        assert len(b['focus'])==10
        r['focus']=b['focus'];r['fn']=eligible(r) if r['active'] else None
    a=[r for r in rows if r['fn']]
    assert len(a)==109 and len({r['group'] for r in a})==44 and all(r['cv'] for r in a)
    return rows
def pins():
    return {str(f.relative_to(B)):sha(f) for f in sorted(set([B/'redo96/worker109.py']+
        [Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().is_relative_to(B) and str(m.__file__).endswith('.py')]))}
if __name__=='__main__':
    import random
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    closed();rows=cohort();t=tok_load();g=typed.Language(t);rng=random.Random(42)
    print('FILES',dump(pins()))
    print('SCOPE',len(rows),sum(bool(x['fn']) for x in rows),atom.control())
    runs=Counter()
    for f in sorted({r['fn'] for r in rows if r['fn']}):
        x=None
        for j in range(6):
            fn=g.grammar(f,x);tokens=()
            for _ in range(64):
                opt=fn(tokens)
                choice=rng.choice([v for v in opt if not (not tokens and v==g.enc('STOP')[0])])
                if choice==128009:break
                tokens=tokens+(choice,)
            else:raise AssertionError(f)
            raw=t.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            ctx=([],typed.wire.describe(f,x) if x is not None else None)
            kind,x=typed.edit.decode(raw,False,ctx,f,typed.wire,typed.parse)
            assert x is not None,(kind,f,raw)
            runs[kind]+=1
    print('PREFLIGHT',runs,ready(GPU[0]))
