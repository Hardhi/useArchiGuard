"""Single-use blind joint development, 290 rows only. Not production admission."""
import os,sys,time,subprocess,shutil
from types import SimpleNamespace
from pathlib import Path
import check310 as compat
from check310 import c,hw,sha,ledger,rc,W,safe,OUT,save
from check import G,D,B,read,dig,r98
assert __debug__ and os.environ['PYTHONHASHSEED']=='42'
CPU=os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def files():
    fs=[W/x for x in ('project.py','check.py','check310.py','blind363.py','protocol.json','dev_routes.json','control.json')]
    fs.extend(B/x for x in ('runtime91.py','common91.py','journal91.py','redo96/runner100.py'))
    assert all(p==p.resolve() for p in fs)
    return {str(p.relative_to(B)):sha(p) for p in fs}
def prepare():
    rows,pack=c.inputs()
    ctrl=read(W/'control.json')
    assert sha(W/'control.json')=='f1c166bb02b720da9396c2cdfc8676909b67762aaa1f3b23028fd9e4b5ee7693'
    assert ctrl['compat']==sha(W/'check310.py') and ctrl['source']==sha(W/'check.py')
    assert ctrl['controls']==290 and not ctrl['labels'] and ctrl['model_calls']==0 and ctrl['dev']==sha(D)
    assert ctrl['versions']==hw.versions() and ctrl['device']==G
    assert sha(B/'redo96/scan317/part_000/ledger.jsonl')=='cbbe7a52b3b8bca10f314eaa84519e0c801b614af0abc073a7cc9363e025c2d2'
    ref=pack['reference']['doc']
    assert ref['scope']=='development' and ref['logical']==1760 and ref['max_calls']==4424
    assert read(W/'protocol.json')['methods']['AdvancedCritique']['generation_config_sha256']==hw.PINS['generation_config.json']
    spec=dict(ref,study='R363/501 blind development only; no official admission',
              official=False,device=G,peak_limit=22000*2**20,known=c.KNOWN,files=files(),
              cap=hw.CAP[1],dataset=hw.RECEIPT,versions=hw.versions(),weights=hw.PINS,
              cohort=dig([[t,v] for t,q,v in rows]),parent=pack['reference']['p'],verified=pack['pins'],
              schedule='by official index, then T5 seven arms and T6 three arms, shared exact cache per row',
              five=188,six=148,views=[1316,444],targets_allowed=False,
              retry=False,stop='fail closed; no restart; paired events fsync, CPU replay only')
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
    assert result['cost']['logical']==1760 and result['cost']['programs']==290
    assert result['cost']['calls']==read(OUT/'resources.json')['physical']
    assert result['cost']['calls']<=4424 and result['cost']['final']<=1760 and result['cost']['draft']<=2664
    return dict(result,files={n:sha(OUT/n) for n in ('plan.json','admission.json','resources.json','events.jsonl','views.jsonl')},
                targets_read=False,official=False)
def fresh():
    safe()
    assert not os.path.lexists(OUT) and not (W/'approval.json').exists()
    assert not (W/'launch.log').exists()

def main():
    mode,*args=sys.argv[1:]
    assert mode in ('plan','start','chain','infer','verify')
    assert CPU if mode!='infer' else os.environ['CUDA_VISIBLE_DEVICES']==G
    if mode in ('plan','start'):
        lease=hw.lock('paper363/launch.lock')
    elif mode=='chain':lease=hw.lock('paper363/chain.lock')
    else:lease=hw.lock('paper363/blind.lock')
    plan,rows=prepare()
    ph=dig(plan)
    planfile=W/'blind.plan.json'
    if mode=='plan':
        assert not args
        fresh()
        assert not planfile.exists()
        a=hw.ready(G)
        save(planfile,plan)
        print('PLAN',ph,sha(planfile),a,len(rows),plan['views'])
        return
    assert args==[ph] and plan==read(planfile)
    approval=dict(ph=ph,plan=sha(planfile),device=G,scope='blind development only',official=False,control=sha(W/'control.json'))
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
