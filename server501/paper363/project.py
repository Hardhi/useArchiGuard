"""Project the signed local routing metadata. No prompts, grades or evaluation rows exported."""
from pathlib import Path
import sys, json, hashlib
W=Path(__file__).resolve().parent
P=W.parent
sys.path.insert(0,str(P/'FAIRCode_v1_rc1'))
from faircode import r98
from inference.ledger import sha,read,save
from inference.cohorts import select
import run
pins={"return359/bind359":"347cd3683cfe55f7ebbd405947c57040844cf568ca8e9fc69cec4fa57793e768","return361/paper361":"69a269ed0735062e459c1d2845e6ead60e5232ad3c79598ce7c8afa0e8736c5c","return362/paper362":"aed75a5bc1e348e04044d1156780cc1c3b6f1df4dcaa96d2972b740a0afab521"}
def readset(k):
    d=P/k
    assert sha(d/'receipt.json')==pins[k] and read(d/'receipt.json')==dict(complete=sha(d/'complete.json'))
    c=read(d/'complete.json')
    assert c['targets_read'] is False and c['executions']==c['calls']==0
    assert all(sha(d/n)==h for n,h in c['files'].items())
    return read(d/'ledger.json')
def build():
    routes,register,dry=map(readset,pins)
    contracts=read(P/'FAIRCode_v1_rc1/plans.json')
    ref=contracts['development']
    assert ref['p']==r98.dig(ref['doc'])=='904237c0844a6fb1f19948fad460c92153d300c4f0ada438d6775b624137a023'
    assert ref['doc']['code']=={k.replace(chr(92),'/'):v for k,v in run.project_files().items()}
    assert sha(P/'return359/bind359/ledger.json')==ref['doc']['routes']
    mask=P/'return361/paper361/ledger.json'
    assert sha(mask)==ref['doc']['membership']
    pre=read(P/'return362/paper362/protocol.json')
    assert all(pre['code'][k]==h for k,h in ref['doc']['code'].items())
    rows,drafts,final=select('development',((dict(index=x['index'],prompt_sha256=x['prompt']),dict(question=None),x) for x in routes),mask)
    assert (drafts,final)==(2664,1760)
    checks={i:vals for i,*vals in dry}
    meta={x['index']:x for x in register}
    out=[]
    for t,q,v in rows:
        i=v['index']
        assert q is None and v['split']=='development' and set(v)<={'index','prompt','split','five','six'}
        assert routes[i]['group']==meta[i]['group']
        out.append(dict(route=v,group=meta[i]['group'],control=checks[i]))
    assert len(out)==len({z['route']['index'] for z in out})==290
    assert not set(checks).difference(x['index'] for x in register)
    assert r98.dig(read(P/'FAIRCode_v1_rc1/reference/r98/protocol.json'))==r98.PH
    return dict(rows=out,pins=pins,reference=ref,prep=sha(W/'project.py'))
if __name__=='__main__':
    obj=build()
    path=W/'dev_routes.json'
    if not path.exists():save(path,obj)
    assert obj==read(path)
    print('ROUTES',len(obj['rows']),sha(path))
