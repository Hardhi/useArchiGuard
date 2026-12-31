"""Reproduce paper cohorts before inference. The historical strata are metadata only."""
from match134 import D,sha,read,key,dump,official,Counter
import frame189 as frame
def config():
    frame.parent('bind359','347cd3683cfe55f7ebbd405947c57040844cf568ca8e9fc69cec4fa57793e768')
    assert sha(D/'mask361.json')=='07c5e8cf41327c627c45de584bb7e6d14b1e515a81de2cddc90810227dfc189b'
    return dict(code=sha(D/'paper361.py'),mask=sha(D/'mask361.json'),parent=sha(D/'bind359/ledger.json'),
        targets=False,method='Original paper membership only, no old scores or execution features. No standalone Direct outside Table 5. Panel B subset only.')
def run():
    rows=read(D/'bind359/ledger.json')
    mapping={}
    for bucket in official().values():
        for t,q,u in bucket:
            mapping.setdefault((u['source'],key(''.join(u['question'].split())),key(u['answer'])),[]).append((t,u))
    ids={}
    for z in read(D/'mask361.json'):
        opts=mapping.get((z['source'],z['question'],z['answer']),[])
        t,=[t for t,u in opts if all(key(''.join(u['checks'][i].split()))==h for i,h in z['checks'])]
        j=t['index']
        assert j not in ids and rows[j]['prompt']==t['prompt_sha256']
        ids[j]=z
    assert len(ids)==3058
    out=[];c=Counter()
    for v in rows:
        j=v['index']
        assert (j in ids)==(v['split']!='fallback')
        if j not in ids:continue
        z=ids[j]
        assert v.get('sid',z['id'])==z['id']
        f='five' in v;s='six' in v;a=z['A'];b=z['B']
        if not (f or s or a):continue
        out.append(dict(index=j,prompt=v['prompt'],five=f,six=s,eight=a,panel_b=b,
                       split=v['split'],group=v['group'],id=z['id']))
        c.update(five=int(f),six=int(s),eight=int(a),panel_b=int(b),logical=7*f+3*s+3*a)
        c[v['split']]+=1
    assert [c[k] for k in ('five','six','eight','panel_b','logical')]==[1314,800,3054,1323,20760]
    assert len(out)==3056
    print('PAPER',dict(c))
    return out,dict(programs=len(out),counts=c,admission=False)
if __name__=='__main__':frame.job('paper361',config,run)
