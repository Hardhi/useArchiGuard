"""Blind development projection. Do not export formal routes or reference data."""
from blind import *
import sys
os.umask(0o077)
d=W/'frozen'
assert x.sha(d/'receipt.json')==sys.argv[1] and x.sha(d/'complete.json')==x.read(d/'receipt.json')['complete']
c=x.read(d/'complete.json')
assert c['protocol']=='bd8b7fa2b45f317e814357d6a19df52909dfef34c19866f429f9d7a9f703c4e9' and x.sha(d/'ledger.jsonl')==c['ledger']
out=[]
with (d/'ledger.jsonl').open() as f:
    for r in records():
        a=json.loads(next(f));b=json.loads(next(f))
        assert a['pid']==b['pid']==r['pid'] and r['index']==b['index']
        if r['split']=='development':
            out.append(dict(index=r['index'],prompt=r['pid'],group=r['group'],checks=x.key(x.dump(r['checks'])),code=x.key(r['code']),focus=b['views']['full']))
    assert not f.read()
assert len(out)==547
dest=W/'blind_dev.json'
if sys.argv[2]=='run':x.save(dest,out)
else:assert sys.argv[2]=='verify' and x.read(dest)==out
print('DEV_ONLY',len(out),x.sha(dest))
