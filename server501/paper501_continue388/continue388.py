"""501 R388: manual continuation, never mutates the stopped runs.
A separate execution receipt pins GPU0; the model ledger keeps the original
scientific request digest and byte-identical prefix. No retries or new budget.
"""
import os,sys,time,subprocess,json
from pathlib import Path
from types import SimpleNamespace
from audit388 import (W,B,P,O,PH,G,STOPS,PARENT,hw,read,sha,dig,save,
                     prepare,precheck,safe,incident,prefix388,ledger)
EXPECTED=dict(index=182,request='1183c43421c79578b3715309124dd313c839becf5423619d62d4245dfb15edaa',
    chain='4921f5de91b5a5f4070e9555ba7442c3f8aa5886826cd6f1687c9e2b2b042029',
    prior_cost=dict(calls=1099,input=894838,output=675609,final=954,logical=1258,cached=315,programs=157,draft=145))
NAME=W.name+'/'
PLAN=W/'continuation.json'
DRIVER=Path(__file__).resolve()
def spec(plan):
    return dict(series='R388 independent continuation of paper501 on 501 only',original_protocol=PH,
        reason='One recorded final intent, thermal failure before raw.generate; send once, no repeat.',
        frozen_parent=PARENT,known_stops=STOPS,boundary=EXPECTED,
        device=G,cap=hw.CAP[0],old_device=plan['device'],device_switch_at_ordinal=1099,
        schedule='prefix [0,1099) copied verbatim, complete intent 1099 then follow original order/cache',
        evaluation='unchanged RC1 T5/T6 R98, no references, execution or tuning',
        inputs=plan['cohort'],limits={k:plan[k] for k in ('programs','logical','views','max_calls','max_input','max_output','peak_limit')},
        retry=False,targets_read=False,driver={n:sha(W/n) for n in ['audit388.py','prefix388.py','continue388.py','watch388.py']},
        resource_gate='One CPU queue up to 72h, both thermals OK on admission, GPU0 exclusively free, original hardware guards before each request. No automatic restart.')
def bind(plan,ph):
    rec=spec(plan)
    assert rec==read(PLAN) and dig(rec)==ph
    return rec
def vacant():
    safe()
    assert not any(os.path.lexists(W/n) for n in ('heldout','launch.log','submission.json'))
def room():
    safe()
    temp,ok=hw.thermal(G)
    other_temp,other_ok=hw.thermal(hw.GPU[1])
    info,jobs=hw.card(G)
    available=not jobs and int(info[2])>=23000 and int(info[3])<=5
    return ok and temp<80 and other_ok and other_temp<88 and available, (temp,ok,other_temp,other_ok,info[2:],jobs)
def slot():
    start=time.monotonic()
    while time.monotonic()-start<72*3600:
        ok,info=room()
        if ok:
            time.sleep(5)
            if room()[0]:
                hw.ready(G)
                print('READY',info,time.time(),flush=True)
                return
        print('WAIT',info,time.time(),flush=True)
        time.sleep(45)
    raise TimeoutError('no thermally safe admission within 72h; no model launch')
class Guarded:
    def __init__(self,m):
        self.raw=m
        self.device=m.device
        self.n=0
        self.allowed=False
    def before_call(self):
        assert not self.allowed
        safe()
        hw.cool(G)
        hw.perf(G)
        safe()
        self.allowed=True
    def generate(self,*args,**kwargs):
        assert self.allowed
        self.allowed=False
        result=self.raw.generate(*args,**kwargs)
        self.n+=1
        if self.n==1 or self.n%5==0:
            print('CUMULATIVE',1099+self.n,'NEW',self.n,hw.perf(G),time.time(),flush=True)
        return result
def summary(plan,ph,result):
    assert incident()==plan
    rec=bind(plan,ph)
    assert read(O/'plan.json')==plan and read(O/'continuation.json')==rec
    assert read(O/'admission.json')['ph']==ph and result['protocol']==PH
    for name in ('events.jsonl','views.jsonl'):
        with (O/name).open('rb') as f:
            assert f.read((P/name).stat().st_size)==(P/name).read_bytes()
    resources=read(O/'resources.json')
    c=result['cost']
    assert c['programs']==1480 and c['logical']==9838
    assert c['calls']==1099+resources['new_calls']==c['draft']+c['final']<=21574
    assert c['draft']<=11736 and c['final']<=9838 and resources['peak']<plan['peak_limit']
    assert all(c[k]<=plan['max_'+k] for k in ('input','output','calls'))
    names=['events.jsonl','views.jsonl','plan.json','resources.json','admission.json','continuation.json']
    return dict(result,recovery=ph,files={n:sha(O/n) for n in names},targets_read=False,
                devices=[plan['device'],G],prior_calls=1099,new_calls=resources['new_calls'])

def main():
    mode,*args=sys.argv[1:]
    assert mode in ('plan','submit','queue','infer','verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']==(G if mode=='infer' else '-1')
    lease=hw.lock(NAME+{'plan':'submit','submit':'submit','queue':'queue','infer':'blind','verify':'blind'}[mode]+'.lock')
    plan,rows=prepare()
    if mode=='plan':
        assert not args and not PLAN.exists()
        vacant()
        with hw.lock('cpu.lock'):
            assert precheck(hw.tok_load(),rows,plan)==EXPECTED
        rec=spec(plan)
        save(PLAN,rec)
        print('FROZEN',dig(rec),sha(PLAN),G,room())
        return
    ph,=args
    bind(plan,ph)
    cmd=[sys.executable,'-B','-u',str(DRIVER)]
    if mode=='submit':
        vacant()
        save(W/'submission.json',dict(protocol=ph,sha=sha(PLAN),time=time.time(),device=G))
        with (W/'launch.log').open('xb') as f:
            p=subprocess.Popen(cmd+['queue',ph],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print('SUBMITTED ONCE',p.pid,ph)
        return
    sub=read(W/'submission.json')
    assert sub['protocol']==ph and sub['sha']==sha(PLAN) and sub['device']==G
    if mode=='queue':
        assert not O.exists()
        save(W/'queue.json',dict(pid=os.getpid(),protocol=ph,start=time.time()))
        print('QUEUE',os.getpid(),ph,flush=True)
        slot()
        assert not O.exists() and incident()==plan
        subprocess.run(cmd+['infer',ph],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=G))
        safe()
        assert (O/'complete.json').exists() and not (O/'receipt.json').exists()
        subprocess.run(cmd+['verify',ph],check=True)
        print('VERIFIED',ph,sha(O/'receipt.json'),flush=True)
        return
    assert read(W/'queue.json')['pid']==os.getppid()
    if mode=='verify':
        assert not (O/'receipt.json').exists()
        with hw.lock('cpu.lock'):
            result=ledger.replay(O,hw.tok_load(),rows,plan)
            assert read(O/'complete.json')==summary(plan,ph,result)
            save(O/'receipt.json',dict(protocol=ph,evaluation=PH,complete=sha(O/'complete.json')))
            print('CPU REPLAY',result['cost'],flush=True)
        return
    assert mode=='infer' and not os.path.lexists(O)
    assert room()[0]
    hw.ready(G)
    device=hw.guard(G)
    stats=hw.ready(G)
    safe()
    O.mkdir(mode=0o700)
    try:
        save(O/'plan.json',plan)
        save(O/'continuation.json',bind(plan,ph))
        save(O/'admission.json',dict(ph=ph,evaluation=PH,pid=os.getpid(),start=time.time(),resource=stats,device=G,submission=sub))
        print('ADMITTED',os.getpid(),stats,flush=True)
        tok=hw.tok_load()
        m=hw.model_load()
        assert str(m.dtype)=='torch.bfloat16' and not m.training
        wrapper=Guarded(m)
        live=SimpleNamespace(model=wrapper,tokenizer=tok)
        result=prefix388.extend(P,O,tok,rows,plan,live,EXPECTED)
        save(O/'resources.json',dict(hw.perf(G),new_calls=wrapper.n,prior_calls=1099,end=time.time()))
        save(O/'complete.json',summary(plan,ph,result))
        print('COMPLETE',result['cost'],sha(O/'complete.json'),flush=True)
    except BaseException as exc:
        if not (O/'STOP.json').exists():save(O/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
        raise
if __name__=='__main__':main()
