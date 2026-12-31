"""Local-only five-shard round trip. Real frozen prefix; no scoring, no GPU."""
import tempfile,sys,os,json,io,contextlib
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import join_owner as a
from owner import ROOT,PH,read,sha,tokenizer,frozen,boundary,r98,ledger,tables
from join_owner import split5,journal,run
import warnings
warnings.filterwarnings('ignore',category=SyntaxWarning)
split5.ROOT=ROOT/sys.argv[1]/'FAIR-Code-T56-5GPU'
artifact=split5.check();cfg,lanes,controls=split5.load()
p,c,rows,route=frozen()
tok=tokenizer(p)
assert cfg['boundary']==boundary(p,c,rows,tok)
# Actual tokenizer at the boundary + a real example in each shard; other rows
# are deterministic wiring fixtures. No real submitter code or model is executed.
import torch
realids=r98.ids;realproject=tables.project
real={lane[0][0]['index'] for lane in lanes}
active=True
def project(t,tag,q,m,ask,emit):
    global active
    active=tag['index']<=182 or tag['index'] in real
    if active:return realproject(t,tag,q,m,ask,emit)
    if 'five' in m:
        for j,n in enumerate(tables.T5):emit('T5/'+n,str(j),dict(proposed=1,visible=1))
    if 'six' in m:
        for j,n in enumerate(tables.T6):
            ask('T6/'+n,'lead','4',128)
            emit('T6/'+n,str(j+6),dict(proposed=1,visible=1))
    return {}
def ids(t,msg):return realids(t,msg) if active else [11,int(msg)]
def fake(live,msg,req):
    live.model.n+=1
    return dict(ids=[128001],generated='',elapsed=0.,output_tokens=1,eos=True)
def sync(f,obj):f.write((r98.dump(obj)+'\n').encode());f.flush()
with tempfile.TemporaryDirectory() as tmp,patch.object(tables,'project',project), \
    patch.object(r98,'ids',ids),patch.object(r98,'generate',fake),patch.object(r98,'draft',fake), \
    patch.object(torch,'manual_seed',lambda s:None),patch.object(torch.cuda,'max_memory_reserved',lambda:0), \
    patch.object(journal,'append',sync):
    root=Path(tmp);run.BASE=root/'results';run.BASE.mkdir()
    proof=dict(artifact=artifact,environment={'versions':p['versions']},
               tests=[dict(rows=len(l),model_calls=0) for l in lanes])
    plan=dict(protocol=PH,artifact=artifact,control=r98.dig(proof),peak_limit=p['peak_limit'],devices=list(range(5)),
              assignment=r98.dig(cfg['shards']),boundary=cfg['boundary']['request'])
    split5.put(run.BASE/'plan.json',plan);split5.put(run.BASE/'pre.json',proof)
    order=[]
    for k,lane in enumerate(lanes):
        d=run.folder(k);d.mkdir();seed=run.initial(plan,k)
        split5.put(d/'admission.json',dict(shard=k,device=k,initial=seed))
        m=NS(model=NS(n=0,before_intent=lambda:None),tokenizer=tok)
        j=d/'events.jsonl'
        with contextlib.redirect_stdout(io.StringIO()):
            r=journal.drive(j,tok,lane,cfg,seed,m)
            assert r==journal.drive(j,tok,lane,cfg,seed)
        split5.put(d/'complete.json',dict(r,peak=0,pauses=[],last_pid=0,end=0))
        split5.put(d/'receipt.json',dict(shard=k,initial=seed,admission=sha(d/'admission.json'),
                  events=sha(j),complete=sha(d/'complete.json')))
        order.extend((t['index'],k) for t,q,v in lane)
        print('SIMULATED',k,len(lane),flush=True)
    with contextlib.redirect_stdout(io.StringIO()):run.pack(plan,cfg,artifact)
    ret=root/'return'
    archive=run.BASE/'return-T56-5GPU.tar.gz'
    a.unpack(archive,ret,sha(archive))
    s=run.collect(ret,plan,cfg,artifact)
    assert s==read(ret/'suffix.json')
    sources=[journal.records(ret/f'shard{k}'/'events.jsonl',run.initial(plan,k)) for k in range(5)]
    out=root/'canonical';out.mkdir()
    mapping,chain=a.normalized(ROOT/'private501',out,cfg,sorted(order),sources)
    assert len(mapping)==s['new']['calls'] and mapping[0]==[1099,0,182,3]
    with contextlib.redirect_stdout(io.StringIO()):r=ledger.replay(out,tok,rows,p)
    assert r['chain']==chain and Counter(r['cost'])==Counter(s['combined'])
    print('ORIGINAL_LEDGER_CPU_REPLAY_OK synthetic suffix, rows',r['cost']['programs'],'logical',r['cost']['logical'],'new real calls=0')
