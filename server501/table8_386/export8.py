"""Export only RC1 T8 coordinates. Panel membership, problem clusters and split stay local."""
from pathlib import Path
import sys
from collections import Counter
W=Path(__file__).resolve().parent
P=W.parent
sys.path.insert(0,str(P/'paper363'))
from project import readset,pins,sha,read,save,select,run,r98

def build():
    routes,mask,_=map(readset,pins)
    ref=read(P/'FAIRCode_v1_rc1/plans.json')['table3']
    assert ref['p']==r98.dig(ref['doc'])=='7ec99be78d6fc025a0b00f3ace8929d293b284fb5dda1aa89ac52cddd51508f8'
    assert {k.replace(chr(92),'/'):v for k,v in run.project_files().items()}==ref['doc']['code']
    masks=P/'return361/paper361/ledger.json'
    assert sha(masks)==ref['doc']['membership'] and sha(P/'return359/bind359/ledger.json')==ref['doc']['routes']
    inputs=((dict(index=x['index'],prompt_sha256=x['prompt']),dict(question=None),x) for x in routes)
    source,_,_=select('table3',inputs,masks)
    rows=[{k:v[k] for k in ('index','prompt','main','paper_a')} for t,q,v in source if v['paper_a']]
    a=[v for v in mask if v['eight']]
    b=[v for v in mask if v['panel_b']]
    assert len(rows)==len(a)==3054 and len(b)==1323 and all(v['eight'] for v in b)
    assert all(v['index']==m['index'] and v['prompt']==m['prompt'] for v,m in zip(rows,a,strict=True))
    def tally(z):
        return {s:[len(group),len({x['group'] for x in group})] for s in ('development','evaluation','all')
                for group in [[x for x in z if s=='all' or x['split']==s]]}
    print('A and B (rows,groups)',tally(a),tally(b))
    return dict(parent=ref['p'],code=ref['doc']['code'],model=ref['doc']['model'],r98=r98.PH,
                evaluator=r98.UP,routes=ref['doc']['routes'],mask=ref['doc']['membership'],
                pins=pins,exporter=sha(Path(__file__)),rows=rows)
if __name__=='__main__':
    pack=build()
    out=W/'routes8.json'
    if not out.exists():save(out,pack)
    assert read(out)==pack
    print(sha(out),r98.dig(pack['rows']))
