"""Read-only independent replay of the terminated Table 7 run. No labels or GPU."""
from pathlib import Path
import os, sys
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'table7_389'))
import driver
from controls import *
assert __debug__ and OUT == B / 'table7_395' and OUT.owner() == B.owner()
assert OUT.stat().st_mode & 0o077 == 0 and not OUT.is_symlink()
P = '3b3eee4d26c2d45b81352db1fe2ef21ac71af741845a802c9f38b68e42c696cf'
N = 1270
END = 38015
EVENTS = {
    'table7_389/STOP.json':'482b88df67c6f63a2dc613d920c11103cc06294059ed881da6763aa2ca6b6d5c',
    't56_backup393/heldout/STOP.json':'2aabbdaff5782224e9003cb2a40202cb0d4114902d40947d54c7c54486d7090b'}
PINS389 = {
    'main.log':'070a57d0c47c62a319fd18274df3f040e99fddbde679dbaa1c7877cd5942de1c',
    'start.json':'fbfa6052dbc4d96764de633d649705d0c7e5ad06716494b346055db41510a217',
    'frozen.json':'2ba67602b48bc57fac88ae8a16906d94e23ce9b60e73c53a2f14cd5457ebbb3e',
    'blind/admission.json':'6de47abb78fce85108e902ffe119831d8bef241e089b1e431f7f3303d69af10f',
    'blind/calls.jsonl':'1af9258fc1d6469e999c32f74ded26016440f8907dc66f0b68fca5778aa242d9',
    'blind/predictions.jsonl':'1de984f42b16988ddac8f88833aa69e079742be0919068df6ff0263ca37fbd16'}
def gates(full=True):
    assert shutil.disk_usage(OUT).free > 5*2**30
    for r in [B, W, W/'blind', W/'oracle', OUT, OUT/'blind', OUT/'oracle', OUT/'analysis']:
        assert not os.path.lexists(r/'CANCEL') and not os.path.lexists(r/'STOP')
    assert not list(OUT.rglob('STOP*')) and not list(OUT.rglob('CANCEL*'))
    if full:
        assert {str(f.relative_to(B)):sha(f) for f in B.rglob('STOP*')} == {**known, **EVENTS}
        assert all(sha(W/k)==h for k,h in PINS389.items())
        assert not any(os.path.lexists(W/k) for k in ['oracle','analysis','final.json','blind/complete.json','blind/receipt.json'])
def config():
    gates()
    p=read(W/'frozen.json')
    assert dig(p)==P==read(W/'start.json')['protocol']==read(W/'blind/admission.json')['protocol']
    assert p['known']==known and p['model']==PINS and p['runtime']==versions() and p['gpu']==gpu==GPU[0]
    assert all(sha(W/k)==h for k,h in p['code'].items())
    assert sha(W/'corpus/receipt.json')==p['source'] and sha(W/'routes/receipt.json')==p['routing']
    cap=B/'capacity0'
    ref=read(cap/'protocol.json')
    assert sha(cap/'receipt.json')==CAP[0] and ref['versions']==versions() and ref['model']==PINS and ref['tokens']==8192
    verify(cap,dig(ref))
    assert read(cap/'summary.json')['peak']<p['peak']
    assert all(sha(B/k)==h for k,h in ref['files'].items())
    assert sha(B/'journal91.py')=='b04286507513d413a8b2977c73189050203d6eba3c1ecb916f6de2593a666147'
    assert sha(B/'redo96/runner100.py')=='4fc47d3bd2698964740a115860f4d49e8ae9aa4a136721fc55f5c3fa3a536f8c'
    for k in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json']:
        assert sha(M/k)==PINS[k]
    return p
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and len(sys.argv)==1
    locks=[lock(k) for k in ['table7_389/chain.lock','table7_389/driver.lock','table7_395/chain.lock']]
    assert not (OUT/'prefix.json').exists()
    p=config()
    rows,bank,probe=corpus()
    print('PREFIX_START',N,END)
    cost=driver.stream(rows[:N],bank,probe,None,'blind',None,W/'blind',tok_load(),p)
    assert cost['calls']==END and cost['probe']==N and cost['input_tokens']==22363227
    assert config()==p
    save(OUT/'prefix.json',dict(protocol=P,rows=N,cost=cost,events=EVENTS,inputs=PINS389,script=sha(Path(__file__))))
    print('PREFIX_OK',N,END,sha(OUT/'prefix.json'))
