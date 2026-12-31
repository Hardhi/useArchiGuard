"""R386: 501 static Table 8 only; one independent, within-device, prefix-paired run."""
import os,sys,time,subprocess
from types import SimpleNamespace
from pathlib import Path
from pre8 import W,B,S,D,O as OUT,hw,sha,read,save,dig,rc,safe,G,KNOWN,inputs
import ledger8 as ledger
assert __debug__ and os.environ['PYTHONHASHSEED']=='42'
CPU=os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def files():
    fs=[W/x for x in ('export8.py','pre8.py','run8.py','routes8.json','ledger8.py','control.json')]
    fs.extend([W/'test8.py',W/'fixture/test.json'])
    fs.extend(B/x for x in read(S/'blind.plan.json')['files'])
    fs.extend(B/'official_inputs'/x for x in ('inputs_manifest.json','codegen_blind.jsonl'))
    assert all(p==p.resolve() for p in fs)
    return {str(p.relative_to(B)):sha(p) for p in fs}
def prepare():
    rows,pack=inputs()
    assert sha(W/'fixture/test.json')=='30f24252c2a92a6bc6bdc50a9b899165136a8bf457e439ced745f74f58264b30'
    test=read(W/'fixture/test.json')
    assert test['source']==sha(W/'test8.py') and test['ledger']==sha(W/'ledger8.py')
    ctrl=read(W/'control.json')
    assert sha(W/'control.json')=='cde035ab5480af01623813d2124f410ae83a7d610645ea81c8cf33bb05541b80'
    assert ctrl['source']==sha(W/'pre8.py') and ctrl['versions']==hw.versions() and ctrl['device']==G
    assert ctrl['controls']==3054 and not ctrl['labels'] and ctrl['model_calls']==0 and ctrl['routes']==sha(D)
    assert ctrl['counts']['T8']==9162 and ctrl['peak_draft']<=8192
    n=len(rows)
    spec=dict(series='R386 501 standalone Table8, RC1 static, blind, independent of later Table3',
        scope='T8 only; report development overlap separately, no cross-machine merge',
        inputs={k:v for k,v in pack.items() if k!='rows'},code=pack['code'],model=pack['model'],
        r98=pack['r98'],evaluator=pack['evaluator'],official=True,gpu=G,device=G,
        peak_limit=22000*2**20,known=KNOWN,files=files(),cap=hw.CAP[0],
        versions=hw.versions(),weights=hw.PINS,driver=sha(W/'run8.py'),
        cohort=dig([[t,v] for t,q,v in rows]),parent=pack['parent'],
        schedule='original index; one trajectory per program; 5 then 0 then 1; exact within-row cache',
        programs=n,views=[3054,3054,3054],logical=3*n,max_calls=9*n,max_draft=6*n,max_final=3*n,
        max_input=9*n*8192,max_output=n*(6*128+3*2048),executions=0,targets_allowed=False,
        targets_read=False,retry=False,checkpoint='fsync events and views per row; no restart on interruption',
        scoring='Advanced R98 adapted; per-index seed 42+i; final 2048, 8192 context; no letters or caps',
        release='No targets until all formal predictions sealed, independently verified and returned.',
        statistics='Evaluation only primary: max5 vs Lead(0) and vs 1 on A and B; MSE, Holm4; 10000 paired question flips/bootstrap 42. MAE/SER>=4 secondary. Original and dev descriptive.')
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
    def before_intent(self):
        livecheck()
    def generate(self,*args,**kw):
        z=self.raw.generate(*args,**kw)
        self.n+=1
        if self.n%5==0:print('CALLS',self.n,hw.perf(G),time.time())
        return z
def summary(plan,result):
    safe()
    assert plan['files']==files() and rc.project_files()==plan['code']
    assert read(OUT/'plan.json')==plan and read(OUT/'admission.json')['ph']==dig(plan)
    assert read(OUT/'resources.json')['peak']<plan['peak_limit']
    assert result['cost']['logical']==9162 and result['cost']['programs']==3054
    assert result['cost']['calls']==read(OUT/'resources.json')['physical']
    assert result['cost']['calls']<=27486 and result['cost']['final']<=9162 and result['cost']['draft']<=18324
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
        lease=hw.lock('table8_386/launch.lock')
    elif mode=='chain':lease=hw.lock('table8_386/chain.lock')
    else:lease=hw.lock('table8_386/blind.lock')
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
    approval=dict(ph=ph,plan=sha(planfile),device=G,scope='formal Table8 only: 0/1/5 within device',official=True,control=sha(W/'control.json'))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve())]
    if mode=='start':
        fresh()
        assert __import__("shutil").disk_usage(W).free>9*2**30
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
