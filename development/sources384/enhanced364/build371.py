"""Target CPU only. Table 6 is a projection, not a second router."""
from pathlib import Path
import sys,os,json,hashlib,fcntl,shutil
from collections import Counter
N=Path(__file__).resolve().parent
B=N.parent;W=B/'natural339';F=W/'frozen'
os.umask(0o077);os.nice(6)
assert __debug__ and N.owner()=='jh' and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert not any((p/'CANCEL').exists() for p in (N,W,B)) and not list(N.rglob('STOP*')) and not list(W.rglob('STOP*'))
assert shutil.disk_usage(N).free>8*2**30
lock=(N/'route.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sys.path[:0]=[str(N),str(W),str(B/'hrsg_paper333')]
assert sha(N/'v148a_r1_codecriticbench_row_to_wrsg_to_pcr.py')=='1ae4562c655ccf6a39ca8d0fca1bfd58a144af89d1e232611fa2cbf18cbf8102'
assert sha(W/'blind.py')=='776a654b73a2ee0e47b2b6cd1e7427a38958e09b2dad109df3295e0be0658975'
assert sha(B/'hrsg_paper333/rank333.py')=='da709a9bf6bb768169e25f6a9f07e4990f320cc9b39c3bf15f59b5c652275f60'
import blind,routing371 as rt
x=blind.x;rt.rank.test()
T=B/'faircode_cpu99_20261228/bind359'
for d,s in [(F,'ae443eddcd406e811fce1944dee0f0619c24bed2de20a26aafa80a6c2e9c3a0f'),(T,'347cd3683cfe55f7ebbd405947c57040844cf568ca8e9fc69cec4fa57793e768')]:
    assert sha(d/'receipt.json')==s and sha(d/'complete.json')==x.read(d/'receipt.json')['complete']
assert sha(F/'ledger.jsonl')==x.read(F/'complete.json')['ledger']=='dbda3842458138b99cbe4dabb4df1fd5bf3fe24edad16170adeb3bece9f4aa48'
assert sha(T/'ledger.json') in x.dump(x.read(T/'complete.json'))
plan=dict(protocol='R371 single route across tables; frozen R339 regions, R333 direct AST operation before ancestor; only matched removal of encoder term; top3',labels=False,model_calls=0,executions=0,
    code=[sha(p) for p in (Path(__file__),N/'routing371.py',Path(rt.rank.__file__),N/'v148a_r1_codecriticbench_row_to_wrsg_to_pcr.py')],parents=[sha(d/'receipt.json') for d in (F,T)])
ph=x.key(x.dump(plan));mode=sys.argv[1];o=N/'routes371'
if mode=='plan':
    assert not o.exists()
    x.save(N/'routes371.plan.json',plan);print('PLAN',ph);sys.exit()
assert mode in ('run','verify') and ph==sys.argv[2] and x.read(N/'routes371.plan.json')==plan
if mode=='run':o.mkdir(mode=0o700)
assert sha(N/'routes365/dev.json')=='93b5be31e00d6c8411bd487985db38563185ff1e0bcc69b4b5c62ff7f79f4778'
ref={v['index']:v for v in x.read(N/'routes365/dev.json')}
out=[];dev=[];stats=Counter();six={}
with (F/'ledger.jsonl').open() as f:
    for r,v in zip(blind.records(),x.read(T/'ledger.json'),strict=True):
        a,b=json.loads(next(f)),json.loads(next(f))
        i=r['index']
        assert a['pid']==b['pid']==r['pid']==v['prompt'] and v['index']==i==b['index']==len(out)
        assert v['split']==r['split']
        routes=rt.route(r,b['scores'])
        assert routes['lexical']==b['views']['lexical']
        row=dict(index=i,prompt=r['pid'],group=r['group'],checks=x.key(x.dump(r['checks'])),code=x.key(r['code']),routes=routes)
        out.append(row)
        if 'six' in v:
            six[str(i)]=routes
            assert r['language'] and all(len(v['six'][k])==10 for k in routes)
        if r['split']=='development':
            dev.append(row)
            before=ref[i]['routes']['full']
            assert ref[i]['prompt']==r['pid'] and len(before)==10
            stats['dev_delta365']+=routes['full']!=before
            ops=rt.rank.operations(r['code'])
            for q,old,new in zip(r['checks'],before,routes['full'],strict=True):
                terms=rt.rank.conditions(q)
                if not terms:
                    assert old==new
                    stats['no_cue']+=1
                elif any(v&terms for v in ops.values()):
                    stats['cue_present']+=1
                    for name,regions in [('before',old),('after',new)]:
                        stats[name+'_direct']+=bool(ops.get(regions[0][0],set())&terms)
            stats['changed']+=routes['full']!=b['views']['full']
            if 'six' in v:
                stats['overlap']+=1
                for label,view in [('new',routes['full']),('old3',b['views']['full']),('old6',v['six']['full'])]:
                    stats[label+'_same_top1']+=len({tuple(row[0]) for row in view})==1
                stats['old_disagree']+=v['six']['full']!=b['views']['full']
    assert not f.read()
assert (len(out),len(six),len(dev),stats['overlap'])==(3200,800,547,148)
for k,arr in [('three',out),('six',six),('dev',dev)]:
    p=o/(k+'.json')
    if mode=='run':x.save(p,arr)
    else:assert x.read(p)==arr
full=x.read(o/'three.json')
assert all(full[int(j)]['routes']==a for j,a in x.read(o/'six.json').items())
summary=dict(protocol=ph,dev=dict(stats),targets_read=False,count=[3200,800,547],files={k:sha(o/k) for k in ('three.json','six.json','dev.json')})
if mode=='run':x.save(o/'complete.json',summary)
else:
    assert x.read(o/'complete.json')==summary
    x.save(o/'receipt.json',dict(complete=sha(o/'complete.json'),protocol=ph))
print(mode,summary)
