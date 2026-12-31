"""Only sealed development and blinded intervention packets; no label access."""
import sys, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'faircode_v64_dev_20261224'
INV = '08c2d25e218ba7d0e8d0349f7ba3ac7f535aa82fd524f48850adec7005de7034'
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

if not __debug__ or sha(PREV/'inventory.json') != INV:
    raise RuntimeError('assertions or dependency inventory')
pins = json.loads((PREV/'inventory.json').read_bytes())['files']
for f in PREV.glob('*.py'):
    assert sha(f) == pins[f.name]
assert all(sha(PREV/k)==v for k,v in pins.items() if k.endswith('.py'))
sys.path.insert(1,str(PREV))
import base64dev as b
from experiment import dataset
from checks import CV, digest, strict, safety
from controller import item_id, regions
from bound import binding
from collections import Counter, defaultdict
assert HERE.parent==b.ROOT and HERE.name.startswith('faircode_v65_dev_')
save, read, log, seal, entries = b.save,b.read,b.log,b.seal,b.entries

def data():
    rr,rt,contract,h,_=dataset('development')
    assert rr==b.rows and b.pr['routes']==h
    cf,route_cf,contract2,h2,_=dataset('counterfactual')
    assert contract==contract2
    records={cid:r for cid,(r,_) in rr.items()}
    for r,obs in cf.values():
        cid=r['case_id']
        assert records.setdefault(cid,dict(r,source='mbpp'))==dict(r,source='mbpp')
    assert len(records)==603 and len(cf)==168 and len(route_cf)==56 and not set(rr)&set(route_cf)
    rout={**{cid:rt[cid] for cid in rr},**route_cf}
    assert records.keys()==rout.keys()
    assert all(r['split']=='development' and r['language']=='python' for r in records.values())
    meta=dict(v63=sha(b.p/'complete.json'),v64=INV,checkpoint=binding()['checkpoint'],
              routes_dev=h,routes_cf=h2,rubric=b.pr['rubric'],facts=digest(records),cf=digest(cf))
    return records,rout,contract,cf,meta

def source(*files):
    return {f:sha(HERE/f) for f in files}

def verify(folder,spec):
    assert not (folder/'STOP.json').exists()
    receipt=read(folder/'complete.json')
    assert receipt['targets_read'] is False and all(sha(folder/k)==v for k,v in receipt['files'].items())
    assert read(folder/'protocol.json')==spec
    return receipt
