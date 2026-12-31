"""R395: one new segment only; R389 remains stopped. Two independent CPU replays."""
from segment395 import *
import stats as orig
import signal, ctypes
PREFIX='07d84b326ab4f28bc753d107d83ae235953847ccfe241682b7c77cece30e0528'
def checkpoint():
    p=config()
    assert sha(OUT/'prefix.json')==PREFIX
    a=read(OUT/'prefix.json')
    assert a['inputs']==PINS389 and a['events']==EVENTS and a['protocol']==P
    assert a['script']==sha(OUT/'prefix395.py') and a['rows']==N and a['cost']['calls']==END
    return p,a
def manifest():
    checkpoint()
    return dict(protocol=P,prefix=PREFIX,events=EVENTS,rows=[N,1296],ordinal=END,
        files={k:sha(OUT/k) for k in ['prefix395.py','segment395.py','chain395.py']},
        method='Read-only replay of original 1270; reconstruct prompt cache, costs and ordinal; append 26 to an independent shard; CPU replay entire blind before Oracle; original scoring and six tests. No automatic retry.')
def signed(stage):
    s=OUT/stage
    c=read(s/'complete.json')
    assert read(s/'receipt.json')==dict(protocol=P,complete=sha(s/'complete.json'),supplement=H)
    assert c['protocol']==P and c['supplement']==H and c['rows']==(1296 if stage=='blind' else 432)
    assert all(sha(s/n)==v for n,v in c['files'].items())
    if stage=='blind':
        assert c['cost']['probe']==1296 and read(s/'admission.json')['parent']==PREFIX
    else:
        assert read(s/'admission.json')['parent']==sha(OUT/'blind/receipt.json')
    return c
def gold():
    signed('blind')
    f=W/'corpus/sealed.json'
    assert sha(f)==read(W/'corpus/receipt.json')['files']['sealed.json']
    keys=read(f);assert len(keys)==432
    return keys
def combine(s):
    for name in ['calls.jsonl','predictions.jsonl']:
        with (s/name).open('xb') as out:
            for f in [W/'blind'/name,s/'tail'/name]:
                with f.open('rb') as h:shutil.copyfileobj(h,out)
            out.flush();os.fsync(out.fileno())
def data_stage(mode,stage):
    p,a=checkpoint()
    rows,bank,probe=corpus()
    keys=gold() if stage=='oracle' else None
    tok=tok_load();s=OUT/stage
    n=432 if keys else 1296
    names=['calls.jsonl','predictions.jsonl','admission.json','memory.json']
    if not keys:names+=['tail/calls.jsonl','tail/predictions.jsonl']
    if mode=='run':
        assert not os.path.lexists(s)
        cache,cost=({},Counter()) if keys else restore(tok,a)
        ready(gpu);lease=guard(gpu);resource=ready(gpu);gates()
        s.mkdir(mode=0o700)
        dest=s
        if not keys:
            dest=s/'tail';dest.mkdir(mode=0o700)
        save(s/'admission.json',dict(protocol=P,supplement=H,stage=stage,resource=resource,pid=os.getpid(),time=time.time(),
            parent=sha(OUT/'blind/receipt.json') if keys else PREFIX))
        model=model_load()
        totals=live(stage,p,tok,model,rows,bank,probe,keys,cache,cost,dest)
        save(s/'memory.json',dict(perf(gpu),end=time.time()))
        if not keys:combine(s)
    else:
        assert mode=='verify' and not (s/'receipt.json').exists()
        totals=driver.stream(rows,bank,probe,keys,stage,None,s,tok,p)
    assert read(s/'memory.json')['peak']<p['peak']
    assert read(s/'admission.json')['supplement']==H and dig(manifest())==H
    c=dict(protocol=P,supplement=H,rows=n,cost=totals,files={k:sha(s/k) for k in names})
    if mode=='run':
        save(s/'complete.json',c)
    else:
        assert read(s/'complete.json')==c
        save(s/'receipt.json',dict(protocol=P,complete=sha(s/'complete.json'),supplement=H))
        signed(stage)
    print('CLOSED',mode,stage,n,totals['calls'])
def analysis(mode):
    # Use frozen project and statistical functions. Bind only the new receipt and output locations.
    def receipt395(k,protocol_id):
        assert protocol_id==P
        return signed(k)
    def keys395(protocol_id):
        assert protocol_id==P
        return gold()
    assert sha(Path(orig.__file__))==read(W/'frozen.json')['code']['stats.py']
    orig.W=OUT
    orig.receipt=receipt395
    orig.oracle_keys=keys395
    keys_ok=signed('blind');oracle_ok=signed('oracle')
    data=orig.project(P)
    report=dict(protocol=P,supplement=H,all=orig.summarize(data),tests=orig.compare(data),
                cost=dict(blind=keys_ok['cost'],oracle=oracle_ok['cost']))
    for field in ('source','kind'):
        report[field]={k:orig.summarize([v for v in data if v[field]==k]) for k in sorted({v[field] for v in data})}
    report['EvalPlus']=orig.summarize([v for v in data if v['source']!='Original'])
    s=OUT/'analysis';doc=orig.fmt(report)
    if mode=='run':
        s.mkdir(mode=0o700)
        save(s/'results.json',report);save(s/'paired.json',data)
        with (s/'Table7.md').open('x') as f:f.write(doc)
    else:
        assert mode=='verify' and read(s/'results.json')==report and read(s/'paired.json')==data and (s/'Table7.md').read_text()==doc
        save(s/'receipt.json',dict(protocol=P,supplement=H,files={f.name:sha(f) for f in s.iterdir()}))
        print('REPORT_VERIFIED',sha(s/'receipt.json'))
def inventory():
    assert dig(manifest())==H and dig(read(OUT/'supplement.json'))==H
    for k in ['blind','oracle']:signed(k)
    rec=read(OUT/'analysis/receipt.json')
    assert rec['protocol']==P and rec['supplement']==H
    assert all(sha(OUT/'analysis'/k)==h for k,h in rec['files'].items())
    for name in ['screen','extra','corpus']:
        s=W/name;r=read(s/'receipt.json')
        assert dig(read(s/'plan.json'))==r['plan']
        assert all(sha(s/k)==v for k,v in r['files'].items())
    files={}
    for root in (W,OUT):
        for f in root.rglob('*'):
            assert not f.is_symlink()
            if f.is_file() and f.suffix!='.lock' and not (f.parent==OUT and f.name in ['main.log','inventory.json','final.json']):
                files[str(f.relative_to(B))]=sha(f)
    return files
def chain():
    parent=os.getpid()
    active=None
    def parent_guard():
        if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0) or os.getppid()!=parent:os._exit(190)
    def terminate(sig,frame):
        raise SystemExit(128+sig)
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(sig,terminate)
    assert not any(os.path.lexists(OUT/k) for k in ['start.json','blind','oracle','analysis','inventory.json','final.json'])
    assert dig(read(OUT/'supplement.json'))==H
    save(OUT/'start.json',dict(pid=parent,time=time.time(),protocol=P,supplement=H))
    try:
        for stage in ['blind','oracle','analysis']:
            for mode in ['run','verify']:
                assert dig(manifest())==H
                needs_gpu=mode=='run' and stage!='analysis'
                if needs_gpu:ready(gpu)
                print('STAGE',stage,mode,time.time())
                args=[sys.executable,'-B','-u',str(OUT/'chain395.py'),mode,H,stage,str(parent)]
                active=subprocess.Popen(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu if needs_gpu else '-1'),preexec_fn=parent_guard)
                if active.wait()!=0:raise RuntimeError((stage,mode,active.returncode))
                active=None
        items=inventory();save(OUT/'inventory.json',items)
        assert items==inventory()
        gates()
        save(OUT/'final.json',dict(protocol=P,supplement=H,inventory=sha(OUT/'inventory.json'),files=len(items),time=time.time()))
        print('TABLE7_395_VERIFIED',sha(OUT/'final.json'))
    except BaseException as err:
        if active and active.poll() is None:active.terminate()
        if not (OUT/'final.json').exists() and not (OUT/'STOP.json').exists():
            save(OUT/'STOP.json',dict(pid=parent,error=type(err).__name__,time=time.time()))
        raise
if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('check','start'):
        assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
        locks=[lock(k) for k in ['table7_389/chain.lock','table7_395/chain.lock']]
        plan=manifest();H=dig(plan)
        if mode=='check':
            hold=lock('table7_389/driver.lock')
            assert len(sys.argv)==2
            p,a=checkpoint()
            restore(tok_load(),a)
            assert orig.paired([1]*10,[0]*10,'rank',0)['p']==2/1024
            assert orig.paired([0]*4,[0]*4,'f1',1)['p']==1
            assert not any((OUT/s).exists() for s in ['start.json','blind','oracle','analysis','final.json'])
            print('READY',ready(gpu))
            save(OUT/'supplement.json',plan)
            print('CHECKED',H)
        else:
            assert sys.argv[2:]==[H]
            chain()
    else:
        assert mode in ('run','verify') and len(sys.argv)==5
        H,stage,pid=sys.argv[2:]
        assert stage in ('blind','oracle','analysis')
        assert os.getppid()==int(pid)==read(OUT/'start.json')['pid']
        assert os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' and stage!='analysis' else '-1')
        locks=[lock(k) for k in ['table7_389/driver.lock','table7_395/driver.lock']]
        assert H==dig(manifest())==dig(read(OUT/'supplement.json'))
        if stage=='analysis':analysis(mode)
        else:data_stage(mode,stage)
        gates()
