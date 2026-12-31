"""R359: exact paper identities, frozen static only. Never open scores."""
from bind355 import src,frame,map167,D,sha,read,key,dump,section,norm,official,Counter,json,B
from pathlib import Path
import sys
W=B/'static358'
sys.path.insert(0,str(B/'hrsg_paper333'))
import rank333 as rank
def config():
    frame.parent('bind355','9c81612a1716c7066d743f9b7fca94d927157805c580cdfa3da089121563110a')
    frame.parent('match134',frame.UP['match134'])
    p=W/'frozen'
    assert sha(p/'receipt.json')=='f41c192aa22d78f4c01544144cbef9475c2c8fbae85d050ae1a2df94120a178a'
    assert sha(p/'complete.json')==read(p/'receipt.json')['complete']
    assert sha(p/'ledger.jsonl')==read(p/'complete.json')['ledger']
    assert sha(W/'inputs358.jsonl')=='4c7fac7fac4be547001a0c2c42c41708fb2565c96ba198ad3f8eefeb27118fea'
    assert sha(B/'hrsg_paper333/rank333.py')=='da709a9bf6bb768169e25f6a9f07e4990f320cc9b39c3bf15f59b5c652275f60'
    return dict(code=sha(Path(__file__)),r98=src.config(),inputs=sha(W/'inputs358.jsonl'),
        routes=sha(p/'receipt.json'),bindings=sha(D/'bind355/receipt.json'),labels=False,
        design='Table 5 seven route-only views. Table 6 matched top3 with fixed checklist-to-obligation map. Table 8 all R98; no old truncation or outcome filters. Zero LLM or execution.')
def family(text):
    cues=rank.conditions(text)
    if cues & {'boundary','tie'}:return 'O_BOUNDARY'
    if 'output' in cues:return 'O_OUTPUT'
    return 'O_FUNC'
def build():
    lookup={}
    for group in official().values():
        for t,q,u in group:
            lookup.setdefault((t['source'],norm(u['question']),key(u['answer'])),[]).append((t,q,u))
    base=read(D/'match134/ledger.json')
    rows=[]
    for i,v in enumerate(read(D/'bind355/ledger.json')):
        assert v['index']==base[i]['index']==i and v['prompt']==base[i]['prompt']
        rows.append(dict(index=i,prompt=v['prompt'],group=base[i]['group'],split=base[i]['split'],
                         eight=[x[-1] for x in v['bindings']]))
    c=Counter()
    with (W/'inputs358.jsonl').open() as data,(W/'frozen/ledger.jsonl').open() as log:
        for j,r in enumerate(map(json.loads,data)):
            z,a=json.loads(next(log)),json.loads(next(log))
            assert z['index']==j and a['pid']==z['pid']==r['source_id']
            items=r.get('table5',[])+r.get('table6',[])
            options=lookup.get((r['source'],norm(r['question']),r['answer']),[])
            (t,q,u),=[x for x in options if all(norm(x[2]['checks'][i])==norm(y) for i,_,y in items)]
            v=rows[t['index']]
            assert v['prompt']==key(q) and 'sid' not in v
            v['sid']=key(a['pid'])
            code=section(q,'Code')
            frag=r['code'].strip()
            assert code.count(frag)==1,(j,t['index'],'fragment')
            offset=len(code[:code.index(frag)].split('\n'))-len(r['code'][:r['code'].index(frag)].split('\n'))
            line=code.splitlines()
            bounds={}
            for b in r['regions']:
                lo,hi=b['start_line']+offset,b['end_line']+offset
                assert 1<=lo<=hi<=len(line) and '\n'.join(line[lo-1:hi]).strip()==b['code'].strip(),(j,t['index'],lo,hi)
                bounds[b['region_id']]=[lo,hi]
                c['regions']+=1
            if 'table5' in r:
                rank5=a['rows']['five']
                arms=dict(r['routes'],HRSG_K1=rank5[:1],HRSG_K5=rank5[:5])
                v['five']={k:[bounds[x] for x in ids] for k,ids in arms.items()}
                c['five_'+v['split']]+=1;c['five_items']+=len(r['table5'])
            if 'table6' in r:
                g=a['rows']['six']
                v['six']={k:[[bounds[x] for x in g[family(check)][k]] for check in u['checks']]
                          for k in ('lexical','full','matched_without')}
                c['six_'+v['split']]+=1;c['six_items']+=len(r['table6'])
        assert not log.read()
    assert c['regions']==17137 and c['five_items']==2497 and c['six_items']==1559
    assert len(rows)==3200 and sum('five' in v for v in rows)==1314 and sum('six' in v for v in rows)==800
    print('ALIGNED',dict(c))
    return rows,dict(counts=c,logical=dict(five=9198,six=2400,eight=9600,direct=3200),admitted=False)
if __name__=='__main__':frame.job('bind359',config,build)
