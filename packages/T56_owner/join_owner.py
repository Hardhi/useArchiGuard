"""Owner-only, offline reconciliation of the five shards with the intact 501 prefix.
Use only the local trusted source bundle; never execute any code in the result tar.
"""
from owner import ROOT,PH,read,sha,tokenizer,frozen,boundary,ledger,r98
import os,json,sys,tarfile,argparse,hashlib,shutil,re
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(ROOT/'src'))
import journal,split5,run

def unpack(src,out,digest):
    assert sha(src)==digest.lower() and len(digest)==64
    expected={'plan.json','pre.json','suffix.json'}|{f'shard{k}/'+n for k in range(5)
               for n in ('admission.json','complete.json','receipt.json','events.jsonl')}
    with tarfile.open(src,'r:gz') as z:
        ms=z.getmembers()
        assert len(ms)==len(expected) and {m.name for m in ms}==expected
        assert all(m.isfile() and 0<m.size<=2**30 for m in ms)
        out.mkdir(mode=0o700)
        for m in ms:
            p=out/m.name;p.parent.mkdir(exist_ok=True,mode=0o700)
            with p.open('xb') as f:shutil.copyfileobj(z.extractfile(m),f)

def normalized(parent,output,cfg,ordered,sources):
    """Materialize a derived, original-index view; original event times remain in shard files."""
    b=cfg['boundary']
    chain=b['chain'];n=b['prior_cost']['calls'];refmap={(182,j):1096+j for j in range(3)}
    remap=[]
    with (output/'events.jsonl').open('xb') as ev,(output/'views.jsonl').open('xb') as vw:
        for name,dst in [('events.jsonl',ev),('views.jsonl',vw)]:
            with (parent/name).open('rb') as f:shutil.copyfileobj(f,dst)
        def push(dst,**data):
            nonlocal chain
            record=dict(previous=chain,**data)
            dst.write((r98.dump(record)+'\n').encode())
            chain=r98.dig(record)
        for idx,k in ordered:
            src=sources[k]
            while True:
                x=next(src)
                if x['status']=='view':
                    assert x['index']==idx
                    for a in x['results'].values():
                        assert a['ref'][0]==idx
                        a['ref']=refmap[tuple(a['ref'])]
                    push(vw,index=idx,trace=x['trace'],results=x['results'])
                    break
                r=x['request'];key=(idx,r['slot'])
                assert key not in refmap and r['index']==idx
                req=split5.original(r,n)
                if n==1099:
                    assert x['status']=='fulfil' and req==b['pending'] and x['parent']==b['chain']
                else:
                    assert x['status']=='intent'
                    push(ev,status='intent',request=req)
                done=next(src)
                assert done['status']=='done' and done['request']==r
                push(ev,status='done',request=req,response=done['response'])
                refmap[key]=n;remap.append([n,k,*key]);n+=1
        assert all(next(src,None) is None for src in sources)
    return remap,chain

def main():
    args=argparse.ArgumentParser()
    args.add_argument('archive',type=Path);args.add_argument('sha256')
    args.add_argument('--bundle',type=Path,default=ROOT/'delivery'/'FAIR-Code-T56-5GPU')
    args.add_argument('--out',type=Path,default=ROOT/'joined')
    a=args.parse_args()
    assert not a.out.exists()
    split5.ROOT=a.bundle.resolve()
    artifact=split5.check();cfg,lanes,controls=split5.load()
    for name in ['journal.py','split5.py','device.py','run.py']:
        assert (ROOT/'src'/name).read_bytes().replace(b'\r\n',b'\n')==(split5.ROOT/name).read_bytes()
    plan,meta,rows,route=frozen()
    tok=tokenizer(plan)
    assert boundary(plan,meta,rows,tok)==cfg['boundary']
    assert sorted((item for lane in lanes for item in lane),key=lambda a:a[0]['index'])==rows[157:]
    assert all(controls[x['route']['index']]==x['control'] for x in route[157:])
    assert cfg['source_hashes']==meta['frozen_parent']
    a.out.mkdir(mode=0o700)
    root=a.out/'return';unpack(a.archive,root,a.sha256)
    pr=read(root/'plan.json');proof=read(root/'pre.json')
    assert {k:v.split('+')[0] for k,v in proof['environment']['versions'].items()}==plan['versions']
    result=run.collect(root,pr,cfg,artifact)
    assert result==read(root/'suffix.json')
    order=[];sources=[]
    for k,lane in enumerate(lanes):
        d=root/f'shard{k}';path=d/'events.jsonl';seed=run.initial(pr,k)
        done=read(d/'complete.json')
        assert dict(journal.drive(path,tok,lane,cfg,seed),peak=done['peak'],pauses=done['pauses'],
                    last_pid=done['last_pid'],end=done['end'])==done
        for pause in done['pauses']:
            assert pause['initial']==seed and pause['admission']==sha(d/'admission.json')
            assert pause['peak']<=done['peak'] and pause['counts'][0]<=done['cost']['calls']
        sources.append(journal.records(path,seed))
        order.extend((t['index'],k) for t,q,v in lane)
    canonical=a.out/'canonical';canonical.mkdir(mode=0o700)
    remap,chain=normalized(ROOT/'private501',canonical,cfg,sorted(order),sources)
    assert len(remap)==result['new']['calls']
    # No GPU/model. Independent unmodified RC1 verifier checks every token and view.
    out=ledger.replay(canonical,tok,rows,plan)
    assert out['chain']==chain and out['protocol']==PH and Counter(out['cost'])==Counter(result['combined'])
    split5.put(canonical/'ordinal-map.json',remap)
    split5.put(canonical/'complete.json',out)
    split5.put(a.out/'receipt.json',dict(evaluation=PH,derived=True,original_run_completed=False,
        mode='501 prefix + 5 GPU continuation; reconstructed canonical order, not wall-clock order',
        artifact=artifact,archive=sha(a.archive),parent=cfg['source_hashes'],devices=[plan['device'],*pr['devices']],
        recovery_protocol=r98.dig(pr),suffix=sha(root/'suffix.json'),targets_read=False,
        files={p.name:sha(p) for p in canonical.iterdir()},cost=out['cost']))
    print('JOINED_CPU_VERIFIED',sha(a.out/'receipt.json'),out['cost'])
if __name__=='__main__':main()
