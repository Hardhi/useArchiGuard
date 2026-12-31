"""Export only the fixed held-out routing coordinates and synthetic control digests."""
from pathlib import Path
import sys
W=Path(__file__).resolve().parent
P=W.parent
sys.path.insert(0,str(P/'paper363'))
from project import readset,pins,sha,read,save,select,run,r98
def build():
    d=P/'paper374'
    assert (d/'CANCEL').is_file()
    plan=read(d/'plan.json')
    assert r98.dig(plan)=='3b2e1ac776c42bbd08f93e1bfe452b68bc79760d3aa3414b67b2a913df13a060'
    assert plan['code']=={k.replace(chr(92),'/'):v for k,v in run.project_files().items()}
    assert sha(P/'return360/preflight360/receipt.json')==plan['pins']['preflight360']
    routes,register,dry=map(readset,pins)
    assert all(plan['pins'][k.split('/')[1]]==h for k,h in pins.items())
    assert sha(P/'return359/bind359/ledger.json')==plan['routes']
    masks=P/'return361/paper361/ledger.json'
    assert sha(masks)==plan['membership']
    rows,drafts,final=select('tables',((dict(index=x['index'],prompt_sha256=x['prompt']),dict(question=None),x) for x in routes),masks)
    assert final==plan['logical']==9838 and drafts+final==plan['max_calls']==21574
    checks={i:v for i,*v in dry}
    assert len(checks)==len(dry)==1770
    idx=[v['index'] for t,q,v in rows]
    assert len(idx)==len(set(idx))==1480 and r98.dig(idx)==plan['ordered']
    assert not set(idx).intersection(x['route']['index'] for x in read(P/'paper363/dev_routes.json')['rows'])
    assert all(v['split']=='evaluation' and set(v)<={'index','prompt','split','five','six'} for t,q,v in rows)
    return dict(reference=plan,exporter=sha(Path(__file__)),cancel=sha(d/'CANCEL'),
        rows=[dict(route=v,control=checks[v['index']]) for t,q,v in rows])
if __name__=='__main__':
    pack=build()
    out=W/'routes.json'
    if not out.exists():save(out,pack)
    assert read(out)==pack
    print(sha(out),len(pack['rows']),pack['cancel'])
