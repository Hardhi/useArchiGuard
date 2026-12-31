"""Verified v63 development input; label-free until explicit postfreeze analysis."""
import json,sys,hashlib,collections,os
from pathlib import Path
from collections import Counter,defaultdict
d=Path('/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/controller_faircode_v63_obligation_novelty_20261223')
p=d/'run_development_01'
sys.path.insert(1,str(d))
def sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
assert sha256(p/'protocol.json')=='5995b627fdce94e0284be50d8378e09ae86f5ef7e5950eb71333f133afa98e54'
pr=json.loads((p/'protocol.json').read_bytes())
assert pr['stage']=='development' and all(sha256(d/name)==pin for name,pin in pr['source'].items())
import analyze as a
assert sha256(p/'complete.json')=='8bbc84dd44b793ee8e303ebc92f588d93c551e10525235e27689429480b70d7e'
if not __debug__:raise RuntimeError('assertions required')
_,rows,z,protocol=a.verified('development',pr['receipt'])

import fcntl,time
from checks import digest,strict,CV
from bound import BASE,ROOT,ANALYSIS,CODE,require
from controller import item_id
D=Path(__file__).resolve().parent
os.umask(0o077)
assert D.parent==ROOT and len(rows)==547 and len(z)==547 and pr['upgrade'] is False
assert sum(len(v[0]['items']) for v in rows.values())==1063
def sources(files):
    return {k:sha256(D/k) for k in files.split()}
def save(file,x):
    with file.open('x',encoding='utf-8') as f:
        log(f,x)
def log(f,x):
    print(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True),file=f,flush=True)
    os.fsync(f.fileno())
def read(file):return strict(file.read_bytes())
def seal(out,files,**meta):
    save(out/'complete.json',dict(files={k:sha256(out/k) for k in files.split()},targets_read=False,**meta))
def verify(out):
    c=read(out/'complete.json')
    assert c['targets_read'] is False and not (out/'STOP.json').exists()
    assert all(sha256(out/k)==v for k,v in c['files'].items())
    spec=read(out/'protocol.json')
    assert all(sha256(D/k)==v for k,v in spec['source'].items()) and spec['parent']==sha256(p/'complete.json')
    return c
def acquire(file):
    fp=file.open('rb')
    fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fp
def entries(file):
    with file.open('rb') as stream:
        for line in stream:yield strict(line)
def check_pairs(out,kind):
    calls=0;pending=None
    for entry in entries(out/'ledger.jsonl'):
        if entry['status']=='intent':
            assert not pending and entry['ordinal']==calls+1
            pending=entry
        else:
            assert pending and entry['status']=='done' and entry['ordinal']==pending['ordinal'] and entry['key']==pending['key']
            pending=None;calls+=1
    assert pending is None and calls==kind
