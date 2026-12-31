"""Frozen selection, deterministic allocation, CPU-only template checks."""
from pathlib import Path
import json, hashlib, os
from collections import Counter,defaultdict
from faircode import tables, r98, structure
from inference.ledger import validate
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'results'
PH='ddeb504b47edb0b670b9e2ba81e0cfb263dbfa4aacfd37d84527aa483356f566'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,obj):
    with p.open('xb') as f:append(f,obj)
def append(f,x):
    f.write((r98.dump(x)+'\n').encode());f.flush();os.fsync(f.fileno())
def check():
    manifest=ROOT/'SHA256SUMS'
    for line in manifest.read_text('utf8').splitlines():
        h,name=line.split('  ',1);p=ROOT/name
        assert p.resolve()==p and sha(p)==h,name
    return sha(manifest)
def allocate(rows):
    # Snake sorted by input length within each membership class. Never split an index.
    groups=defaultdict(list);lanes=[[] for _ in range(5)]
    for r in rows:groups[('five' in r[2],'six' in r[2])].append(r)
    for g in sorted(groups,reverse=True):
        for j,r in enumerate(sorted(groups[g],key=lambda x:(-x[0]['input_tokens'],x[0]['index']))):
            lanes[j%5 if (j//5)%2==0 else 4-j%5].append(r)
    for lane in lanes:lane.sort(key=lambda x:x[0]['index'])
    lanes.sort(key=lambda x:x[0][0]['index'])
    return lanes
def limits(rows):
    a=sum('five' in m for t,q,m in rows);b=sum('six' in m for t,q,m in rows)
    fixed=3 if any(t['index']==182 for t,q,m in rows) else 0
    logical=7*a+3*b-fixed
    return dict(rows=len(rows),five=a,six=b,prior=fixed,logical=logical,
                draft=18*b,final=logical,calls=logical+18*b,
                input=8192*(logical+18*b),output=logical*2048+18*b*128)
def load():
    cfg=read(ROOT/'protocol.json')
    assert cfg['protocol']==PH and cfg['r98']==r98.PH and cfg['evaluator']==r98.UP
    assert r98.selftest()==12 and structure.controls()
    rows=[];controls={}
    with (ROOT/'data'/'remaining.jsonl').open('rb') as f:
        for line in f:
            t,q,v,h=json.loads(line);i=t['index']
            assert i==v['index'] and t['prompt_sha256']==v['prompt']==r98.raw(q.encode())
            assert v['split']=='evaluation' and set(v)<={'five','six','prompt','index','split'}
            assert 'five' in v or 'six' in v
            if 'five' in v:assert set(v['five'])==set(tables.T5)
            if 'six' in v:assert set(v['six'])==set(tables.T6)
            rows.append((t,q,v));controls[i]=h
    ids=[t['index'] for t,q,m in rows]
    assert ids==sorted(set(ids)) and ids[0]==182 and len(ids)==1323
    assert limits(rows)==cfg['remaining'] and [limits(rows)[k] for k in ('five','six','logical')]==[969,600,8580]
    lanes=allocate(rows)
    assert [[x[0]['index'] for x in lane] for lane in lanes]==cfg['shards']
    assert sorted(i for lane in cfg['shards'] for i in lane)==ids
    bound=cfg['boundary']
    assert bound['prior_cost']['calls']==1099 and bound['prior_cost']['logical']==1258
    assert r98.dig(bound['pending'])==bound['request']=='1183c43421c79578b3715309124dd313c839becf5423619d62d4245dfb15edaa'
    assert [r['ordinal'] for r in bound['prior']]==[1096,1097,1098]
    for key in ('input','output','calls'):
        assert sum(limits(s)[key] for s in lanes)+bound['prior_cost'][key]<=cfg['max_'+key]
    return cfg,lanes,controls
def request(t,kind,limit,slot,ids):
    i=t['index']
    return dict(index=i,kind=kind,slot=slot,seed=42+i if kind=='final' else None,
                original=t['prompt_sha256'],encoded=r98.dig(ids),input_tokens=len(ids),limit=limit,protocol=PH)
def original(req,ordinal):
    r=dict(req,ordinal=ordinal);del r['slot'];return r
def boundary(cfg,req):
    if req['index']==182 and req['slot']<4:
        slot=req['slot'];b=cfg['boundary']
        ref=b['prior'][slot] if slot<3 else b['pending']
        assert original(req,1096+slot)==ref and req['kind']=='final','boundary drift'
        return 'reuse' if slot<3 else 'fulfil'
    return 'new'
def control(tok,rows,controls,cfg):
    counts=Counter();peak=0
    for t,q,m in rows:
        i=t['index'];seen={};draft=[];unique={}
        assert len(r98.ids(tok,q))==t['input_tokens']
        def ask(arm,step,msg,lim):
            nonlocal peak
            n=len(r98.ids(tok,msg))+lim;peak=max(peak,n)
            assert n<=8192 and lim==128
            body=json.loads(msg.split('\n',1)[1])
            draft.append([arm,step,r98.raw(msg.encode()),n])
            if step=='lead':
                return body['open_slots'][0]+' | distinguish boundary from usual case | inspect smallest input',False
            j=int(step[-1]);nxt=next(iter(body['next_slots']),'STOP')
            return f'A1 | boundary | {j} | {j+1} | check equality | {nxt}',False
        def emit(name,msg,meta):
            ids=r98.ids(tok,msg);h=r98.dig(ids)
            ref=r98.contract(t)
            assert not r98.check_request(ref,ref,q,msg,len(ids)) or msg==q
            if msg!=q:
                payload=msg[:-len(q)].split('\n',1)[1][:-2]
                assert r98.prefixed(tok,t,q,[payload])[0]==msg
            assert name not in seen and (name!='T5/NO_ROUTING' or msg==q)
            if i==182 and h not in unique:
                req=request(t,'final',2048,len(unique),ids)
                unique[h]=boundary(cfg,req)
            seen[name]=[h,meta];counts[name.split('/')[0]]+=1
        trace=tables.project(tok,t,q,m,ask,emit)
        assert [r98.dig(v) for v in (draft,seen,trace)]==controls[i],('control mismatch',i)
        if i==182:assert list(unique.values())[:4]==['reuse']*3+['fulfil']
    lim=limits(rows)
    assert counts=={'T5':lim['five']*7,'T6':lim['six']*3}
    return dict(rows=len(rows),counts=dict(counts),max_draft=peak,model_calls=0)
