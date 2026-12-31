"""Read only complete inventories; no benchmark labels."""
import hashlib,json
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(p,receipt):
    assert sha(p/'receipt.json')==receipt
    assert sha(p/'complete.json')==read(p/'receipt.json')['complete']
    c=read(p/'complete.json')
    assert not c['targets_read'] and all(sha(p/k)==v for k,v in c['files'].items())
    return read(p/'outputs.json'),read(p/'views.json')
if __name__=='__main__':
    old,_=checked(root.parent/'natural339/return350/score350','cb396adccc350f46aebe191ffdf47204c89071c7f2ecb704e3eb29684bafd5d7')
    new,v=checked(root/'score364','d835a0bd9101291fead8a259843e36b3959d65276980f288affe2f3e01c595d7')
    print('modes',Counter(x['mode'] for x in v),'clusters',len({x['group'] for x in v if x['bound']}))
    for field in ('blocks','diagnostic_items'):
        for src in ('zero','old'):
            by={'bound':Counter(),'other':Counter()};trans=[]
            for x,b in zip(v,new,strict=True):
                a=old[x[src]]
                assert x['pid']==b['pid']==a['pid'] and a['seed']==b['seed']
                if not x['bound']:
                    assert b['generated']==a['generated']
                    continue
                for j,(u,w) in enumerate(zip(a[field],b[field],strict=True),1):
                    target=j in x['bound'];c=by['bound' if target else 'other']
                    if target:trans.append([u,w])
                    c['missing' if None in (u,w) else 'up' if w>u else 'down' if w<u else 'same']+=1
            print(field,src,by,trans)
