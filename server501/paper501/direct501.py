"""Formal blind 501 run. Direct static held-out T5/T6; same admission lock and thermal policy."""
import os,sys,time,subprocess
from types import SimpleNamespace
from pathlib import Path
from pre501 import W,B,S,D,O as OUT,hw,sha,read,save,dig,ledger,rc,safe,G,KNOWN,inputs,REF
assert __debug__ and os.environ['PYTHONHASHSEED']=='42'
CPU=os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def files():
    fs=[W/x for x in ('export501.py','pre501.py','direct501.py','routes.json','control.json')]
    fs.extend(B/x for x in read(S/'blind.plan.json')['files'])
    fs.extend(B/'official_inputs'/x for x in ('inputs_manifest.json','codegen_blind.jsonl'))
    assert all(p==p.resolve() for p in fs)
    return {str(p.relative_to(B)):sha(p) for p in fs}
def prepare():
    rows,pack=inputs()
    ctrl=read(W/'control.json')
    assert sha(W/'control.json')=='b96e7d99b2b6dbef9bef71e7656922fa0b97c980d7177796bc2fd1c5166d8793'
    assert ctrl['source']==sha(W/'pre501.py') and ctrl['versions']==hw.versions() and ctrl['device']==G
    assert ctrl['controls']==1480 and not ctrl['labels'] and ctrl['model_calls']==0 and ctrl['dev']==sha(D)
    assert ctrl['counts']['T5']==7882 and ctrl['counts']['T6']==1956
    ref=pack['reference']
    assert ref['scope']=='tables' and ref['logical']==9838 and ref['max_calls']==21574
    assert ref['development']==ref['executions']==0 and not ref['targets_read']
    spec=dict(ref,series='paper501, T5/T6 direct official blind predictions only; no dev, no T3/T8',
              official=True,gpu=G,device=G,peak_limit=22000*2**20,known=KNOWN,files=files(),
              cap=hw.CAP[1],versions=hw.versions(),weights=hw.PINS,driver=sha(W/'direct501.py'),
              cohort=dig([[t,v] for t,q,v in rows]),parent=REF,
              schedule='by original index, T5 seven then T6 three; one GPU, held-out only; exact within-row cache',
              release='R98 in parallel. No scoring against references until all frozen, verified and returned.',
              views=[7882,1956],targets_allowed=False,retry=False)
    return spec,rows
def livecheck():
    safe()
    hw.cool(G)
    hw.perf(G)
    safe()
class MonitoredModel:
    def __init__(self,m):
        self.raw=m
        self.device=m.device
        self.n=0
    def generate(self,*args,**kw):
        livecheck()
        z=self.raw.generate(*args,**kw)
        self.n+=1
        if self.n%5==0:print('CALLS',self.n,hw.perf(G),time.time())
        return z
def summary(plan,result):
    safe()
    assert plan['files']==files() and rc.project_files()==plan['code']
    assert read(OUT/'plan.json')==plan and read(OUT/'admission.json')['ph']==dig(plan)
    assert read(OUT/'resources.json')['peak']<plan['peak_limit']
    assert result['cost']['logical']==9838 and result['cost']['programs']==1480
    assert result['cost']['calls']==read(OUT/'resources.json')['physical']
    assert result['cost']['calls']<=21574 and result['cost']['final']<=9838 and result['cost']['draft']<=11736
    return dict(result,files={n:sha(OUT/n) for n in ('plan.json','admission.json','resources.json','events.jsonl','views.jsonl')},
                targets_read=False,official=True)
def fresh():
    safe()
    assert not os.path.lexists(OUT) and not (W/'approval.json').exists()
    assert not (W/'launch.log').exists()

def main():
    mode,*args=sys.argv[1:]
    assert mode in ('plan','start','chain','infer','verify')
    assert CPU if mode!='infer' else os.environ['CUDA_VISIBLE_DEVICES']==G
    if mode in ('plan','start'):
        lease=hw.lock('paper501/launch.lock')
    elif mode=='chain':lease=hw.lock('paper501/chain.lock')
    else:lease=hw.lock('paper501/blind.lock')
    plan,rows=prepare()
    ph=dig(plan)
    planfile=W/'formal.plan.json'
    if mode=='plan':
        assert not args
        fresh()
        assert not planfile.exists()
        a=hw.ready(G)
        save(planfile,plan)
        print('PLAN',ph,sha(planfile),a,len(rows),plan['views'])
        return
    assert args==[ph] and plan==read(planfile)
    approval=dict(ph=ph,plan=sha(planfile),device=G,scope='formal T5/T6 held-out blind only',official=True,control=sha(W/'control.json'))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve())]
    if mode=='start':
        fresh()
        a=hw.ready(G);time.sleep(4);hw.ready(G);fresh()
        save(W/'approval.json',approval)
        with (W/'launch.log').open('xb') as f:
            p=subprocess.Popen(cmd+['chain',ph],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print('SUBMITTED',p.pid,ph,a)
        return
    assert read(W/'approval.json')==approval and (W/'launch.log').is_file()
    if mode=='chain':
        assert not os.path.lexists(OUT)
        print('ONCE',os.getpid(),ph)
        subprocess.run(cmd+['infer',ph],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=G))
        safe()
        assert (OUT/'complete.json').is_file() and not (OUT/'receipt.json').exists()
        subprocess.run(cmd+['verify',ph],check=True)
        print('VERIFIED',ph,sha(OUT/'receipt.json'))
        return
    tok=hw.tok_load()
    if mode=='verify':
        assert OUT.resolve()==OUT and not (OUT/'receipt.json').exists()
        with hw.lock('cpu.lock'):
            expected=summary(plan,ledger.replay(OUT,tok,rows,plan))
            assert read(OUT/'complete.json')==expected
            save(OUT/'receipt.json',dict(protocol=ph,complete=sha(OUT/'complete.json')))
            print('REPLAY',expected['cost'])
        return
    assert mode=='infer' and not os.path.lexists(OUT)
    hw.ready(G)
    device=hw.guard(G)
    stats=hw.ready(G);safe()
    OUT.mkdir(mode=0o700)
    try:
        save(OUT/'plan.json',plan)
        save(OUT/'admission.json',dict(ph=ph,pid=os.getpid(),start=time.time(),resource=stats,approval=approval))
        print('ADMITTED',os.getpid(),stats)
        m=hw.model_load()
        assert str(m.dtype)=='torch.bfloat16' and not m.training
        wrapper=MonitoredModel(m)
        livecheck()
        result=ledger.replay(OUT,tok,rows,plan,SimpleNamespace(model=wrapper,tokenizer=tok))
        save(OUT/'resources.json',dict(hw.perf(G),physical=wrapper.n,end=time.time()))
        save(OUT/'complete.json',summary(plan,result))
        print('COMPLETE',result['cost'],sha(OUT/'complete.json'))
    except BaseException as exc:
        if not (OUT/'STOP.json').exists():
            save(OUT/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
        raise
if __name__=='__main__':main()
