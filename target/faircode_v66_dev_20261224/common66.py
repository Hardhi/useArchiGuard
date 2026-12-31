"""v66 | Pin audited v65 dependencies; never import a target accessor here."""
from pathlib import Path
import sys, hashlib
D66=Path(__file__).resolve().parent
V65=D66.parent/'faircode_v65_dev_20261224'
if not __debug__ or not D66.name.startswith('faircode_v66_dev_'):raise RuntimeError('unexpected experiment root')
pins65=dict(inputs65='c478fce95f8e36e86427fe66acbb0d39ce730e22b4b6bf9e60f0129d985c175c',
 engine65='269bdfabf84acc6c78a31a6df3c42562c209d53e2029945921e8f32cd5b6cc0e',
 cpu65='816ff5f532baf5863b5279fb3433173cadf3f4c2eda5f64e9facb3b9f51edd6d',
 pool65='4cf65c261973b8c2fe9beca2c55e657999ed073a82d8d65f93ba3ff26c529c9b',
 box65='a2be2bb24e8586de55af34519a7c62dbf912fb6b35812c8024cc1147c3b10c0d',
 controller65='c7484be1398554e61fa6d8c96c9e524c6e1f0a62b2c21675050ec1834da8cbd3')
for k,h in pins65.items():assert hashlib.sha256((V65/(k+'.py')).read_bytes()).hexdigest()==h
sys.path.insert(1,str(V65))
from engine65 import *
import pool65 as p, controller65 as old, box65
assert b.ROOT==D66.parent and (D66.parent/'faircode_v64_dev_20261224')==PREV
def codepins(files):return {k:sha(D66/k) for k in files.split()}
if __name__=='__main__':
    bundle,pool=base()
    print(bundle[0][next(iter(b.rows))].keys(),bundle[-1])
    print(Counter((r['source'],bool(pool[cid]),any(i['dimension']==CV for i in r['items'])) for cid,(r,_) in b.rows.items()))
    seen=set()
    for cid,(r,_) in b.rows.items():
        if not any(i['dimension']==CV for i in r['items']):continue
        h=digest(r['question'])
        if h in seen:continue
        seen.add(h)
        print(h[:12],r['source'],len(pool[cid]),str(r['question'][:96]).replace(chr(10),' '))
