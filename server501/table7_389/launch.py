"""One-shot Table 7 chain. No retries or bypasses; a stop is terminal."""
from controls import *
import signal,ctypes
import stats as st
def precheck():
    safe(True)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and __debug__
    for p in ('blind','oracle','analysis','frozen.json','final.json','inventory.json','start.json'):
        assert not os.path.lexists(W/p),p
    p=protocol()
    assert p['routing']=='988e440eb935c47471cb3ba660ce26e6a41e984e0b06a5504fad2061c04f9815'
    rows,bank,probe=corpus()
    assert all(all(not e['failed'] or rv.verifiable(e) for e in bank[r['pid']]) for r in rows)
    assert len(rows)==p['max_probes']
    z=st.paired([1]*10,[0]*10,'rank',0)
    assert z['p']==2/1024 and z['ci95']==[1,1]
    assert st.paired([0]*4,[0]*4,'f1',1)['p']==1
    print('PREFLIGHT',dig(p),ready(gpu))
    return p
def inventory(P):
    assert dig(protocol())==P==dig(read(W/'frozen.json'))
    for k in ('blind','oracle'):receipt(k,P)
    assert read(W/'oracle/admission.json')['parent']==sha(W/'blind/receipt.json')
    a=read(W/'analysis/receipt.json')
    assert a['protocol']==P and all(sha(W/'analysis'/k)==h for k,h in a['files'].items())
    for s in ('screen','extra','corpus'):
        root=W/s;rec=read(root/'receipt.json')
        assert rec['plan']==dig(read(root/'plan.json'))
        assert all(sha(root/k)==v for k,v in rec['files'].items())
    files={}
    for f in sorted(W.rglob('*')):
        assert not f.is_symlink()
        rel=f.relative_to(W).as_posix()
        if f.is_file() and rel not in {'main.log','inventory.json','final.json'} and f.suffix!='.lock':
            files[rel]=sha(f)
    return files
def run(P,p):
    parent=os.getpid()
    active=None
    def child_guard():
        if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=parent:os._exit(190)
    def stop(sig,frame):
        if active is not None and active.poll() is None:active.terminate()
        raise SystemExit(128+sig)
    for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,stop)
    try:
        save(W/'frozen.json',p)
        save(W/'start.json',dict(pid=parent,protocol=P,time=time.time(),gpu=gpu))
        for stg in ('blind','oracle','analysis'):
            for mode in ('run','verify'):
                safe(True)
                assert dig(protocol())==P and read(W/'frozen.json')==p
                live=stg!='analysis' and mode=='run'
                if live:ready(gpu)
                args=['stats.py',mode,P] if stg=='analysis' else ['driver.py',mode,stg,P]
                print('STAGE',stg,mode,time.time())
                active=subprocess.Popen([sys.executable,'-B','-u',str(W/args[0]),*args[1:]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu if live else '-1'),preexec_fn=child_guard)
                rc=active.wait()
                if rc:raise RuntimeError((stg,mode,rc))
                active=None
        safe(True)
        files=inventory(P)
        save(W/'inventory.json',files)
        assert files==inventory(P)
        safe(True)
        save(W/'final.json',dict(protocol=P,inventory=sha(W/'inventory.json'),files=len(files),time=time.time()))
        print('TABLE7_VERIFIED',sha(W/'final.json'))
    except BaseException as exc:
        if active is not None and active.poll() is None:active.terminate()
        if not (W/'STOP.json').exists() and not (W/'final.json').exists():
            save(W/'STOP.json',dict(pid=parent,error=type(exc).__name__,time=time.time()))
        raise
if __name__=='__main__':
    hold=lock('table7_389/chain.lock')
    p=precheck()
    if sys.argv[1:]!=['plan']:
        assert sys.argv[1:]==['run',dig(p)]
        run(dig(p),p)
