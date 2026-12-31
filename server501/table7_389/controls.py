from source import W,B
import os,sys
sys.path[:0]=[str(B),str(B/'redo96')]
from runner100 import *
import behavior as rv
assert B==D and W==B/'table7_389'
known={'redo96/formal184/STOP.json':'d5fc73ba93f412a67b310871a8a1bc48567cae0817d21077f6ac44519d3909f4',
'redo96/scan317/part_000/STOP.json':'4dcb6bd75380971d308451afa2b1841d884b7bb574f0aad702027e324f0b2ef1',
'hrsg_paper334/frozen/STOP.json':'4e3b9cdffa418d341781bc633be52d0f4def7cf455925d1f2fd76a73db0402d7',
'paper363/dev_blind/STOP.json':'e256d6d7d4ba68eccb1ebd14af1083d5e39f12f7ad41e080363ad6f746a15a23',
'paper501/heldout/STOP.json':'434efb1f77bfef00cd2a0ad5be47d2d03fee5c743e0240321bb6705593b9fe8b',
'table8_386/depth/STOP.json':'2dba81ef5a0d747dd3272d0a5b6983d3ad38795037f08d76434cc345d1337392'}
gpu=GPU[0]
def safe(full=False):
    assert not any(os.path.lexists(p/'CANCEL') for p in (B,W,W/'blind',W/'oracle'))
    assert not list(W.rglob('STOP*')) and shutil.disk_usage(W).free>5*2**30
    if full:assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==known
def prerequisites():
    safe(True)
    ref=read(B/'capacity0/protocol.json')
    assert sha(B/'capacity0/receipt.json')==CAP[0] and ref['versions']==versions() and PINS==ref['model'] and ref['tokens']==8192
    verify(B/'capacity0',dig(ref))
    assert read(B/'capacity0/summary.json')['peak']<22000*2**20
    for k,h in ref['files'].items():assert sha(B/k)==h
    for n in ['tokenizer.json','special_tokens_map.json','tokenizer_config.json','config.json']:assert sha(M/n)==PINS[n]
    assert sha(B/'journal91.py')=='b04286507513d413a8b2977c73189050203d6eba3c1ecb916f6de2593a666147'
    assert sha(B/'redo96/runner100.py')=='4fc47d3bd2698964740a115860f4d49e8ae9aa4a136721fc55f5c3fa3a536f8c'
def corpus():
    c=W/'corpus'
    assert sha(c/'receipt.json')=='8e65a191a9a7d38cc7b09490eb1179c24edbacf5d5cb496e77cf471525ae8fba'
    files=read(c/'receipt.json')['files']
    for f in ('blind.json','lookup.json','challenge.json'):assert sha(c/f)==files[f]
    rows=read(c/'blind.json');bank=read(c/'lookup.json');probe=read(c/'challenge.json')
    a=W/'routes'
    rec=read(a/'receipt.json')
    assert rec['plan']==dig(read(a/'plan.json'))=='d201e5f7950c0734771279b3ee4ba25ace8768de6e46ec689e85fc434f23c431'
    assert rec['ledger']==sha(a/'book.jsonl') and len(rows)==len(bank)==len(probe)==rec['rows']==1296
    with (a/'book.jsonl').open() as f:
        off=0
        for i,r in enumerate(rows):
            k=r['pid'];assert set(r)=={'pid','domain','question','code','checks'}
            assert k==dig([r['code'],r['question'],r['checks']]) and k in bank and k in probe
            assert json.loads(next(f))==dict(intent=k,ordinal=i,start=off)
            v=json.loads(next(f));off=v['end']
            assert v['done']==k and v['ordinal']==i and len(v['focus'])==len(r['checks'])==4
            r['focus']=v['focus']
            assert r['domain']==[z['x'] for z in bank[k]] and 9<=len(set(r['domain']))==len(r['domain'])<=28
            assert all(set(z)=={'expected','actual','lines','failed','x'} for z in bank[k])
        assert not f.read() and off==11008
    return rows,bank,probe
def protocol():
    prerequisites()
    return dict(code={f:sha(W/f) for f in ['behavior.py','plan.json','controls.py','source.py','driver.py','launch.py','stats.py']},
        runtime=versions(),model=PINS,gpu=gpu,known=known,seed=42,source=sha(W/'corpus/receipt.json'),routing=sha(W/'routes/receipt.json'),
        max_calls=1296*180,oracle_calls=432*8,max_tokens=8192,max_generated=1296*80,max_test_lookups=1296*20,max_probes=1296,
        peak=22000*2**20)
def receipt(stage,P):
    a=W/stage;c=read(a/'complete.json')
    assert c['protocol']==P and read(a/'receipt.json')==dict(protocol=P,complete=sha(a/'complete.json'))
    assert all(sha(a/k)==v for k,v in c['files'].items())
    return c
def oracle_keys(P):
    receipt('blind',P)
    f=W/'corpus/sealed.json'
    assert sha(f)==read(W/'corpus/receipt.json')['files'][f.name]
    keys=read(f)
    assert len(keys)==432
    return keys
