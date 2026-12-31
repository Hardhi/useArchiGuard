"""R393 / 501 GPU1: independently budgeted redundancy run, not a second sample.
Original RC1 ledger and first 1099 calls are immutable. The primary handoff
has separate accounting. No selection by scores or token-level splicing.
"""
import os,sys,time,subprocess,hashlib
from pathlib import Path
from types import SimpleNamespace
W=Path(__file__).resolve().parent
O=W/'heldout'
A=W.parent/'paper501_continue388'
assert __debug__ and W.name=='t56_backup393' and W.owner()=='user50101' and not W.stat().st_mode&0o077
OLD={'audit388.py':'822b0b10921c2669d85ccf3421dcde4a8cf0fc9b241ec62ba2a80b0749f110b4',
     'prefix388.py':'1b1dfece551ae183a21b171cc8be60a3b9d9892eb755ce93a84fdf77361ae5ca',
     'continuation.json':'6dbaf102176e4ca98a6782c84ecacf01ceb9b4d9203fd344f82a5c3113641a85',
     'queue.json':'62c0f79ec8e09c22701679650107a8369fca08225bca8a7bbe426123a14e23b7',
     'submission.json':'b7973a4d543f9d80d99482d687019cd8f5dc49285708bd96d17235f8a3c538f9',
     'launch.log':'892b70fa65117c1e87a9b88b3e6f7448839ceafeba6705d270e766bd9082eaf6'}
assert all((A/n).resolve()==A/n and hashlib.sha256((A/n).read_bytes()).hexdigest()==h for n,h in OLD.items())
sys.path.insert(0,str(A))
import audit388 as audit
from audit388 import B,P,PH,STOPS,PARENT,hw,read,sha,dig,save,precheck,prefix388,ledger
G=hw.GPU[1]
assert W==B/'t56_backup393' and G=='GPU-ab1fdadd-28e9-44e3-8350-0989fd8ff200'
def safe():
    audit.safe()
    assert not any(os.path.lexists(d/'CANCEL') for d in [W,O])
    assert not os.path.lexists(A/'heldout')
def incident():
    safe()
    assert not Path('/proc/1791722').exists() and not os.path.lexists(A/'heldout')
    assert all(sha(A/n)==h for n,h in OLD.items())
    plan=audit.incident()
    assert plan['device']==G and plan['cap']==hw.CAP[1]
    return plan
def prepare():
    p,rows=audit.prepare()
    assert incident()==p and len(rows[157:])==1323
    assert [sum(k in v for t,q,v in rows[157:]) for k in ('five','six')]==[969,600]
    assert p['logical']-EXPECTED['prior_cost']['logical']==8580
    return p,rows
EXPECTED=dict(index=182,request='1183c43421c79578b3715309124dd313c839becf5423619d62d4245dfb15edaa',
    chain='4921f5de91b5a5f4070e9555ba7442c3f8aa5886826cd6f1687c9e2b2b042029',
    prior_cost=dict(calls=1099,input=894838,output=675609,final=954,logical=1258,cached=315,programs=157,draft=145))
NAME=W.name+'/'
PLAN=W/'continuation.json'
DRIVER=Path(__file__).resolve()
def spec(plan):
    return dict(series='R393 T5/6 independent user-requested parallel backup on 501 GPU1',
        original_protocol=PH,reason='The first unsent request at the recorded pre-generate failure is allowed once in this replica.',
        frozen_parent=PARENT,retired_empty_queue=OLD,known_stops=STOPS,boundary=EXPECTED,
        primary_zip_sha256='16370e6b8c7ed47edce463e3bb4a4a7785a61ca8093298d76c0cd0f4f44e63f0',
        policy='5GPU primary if completely verified; use complete verified backup only if primary unavailable or invalid before unblinding. No ranking by scores, mixing, pooling, cherry-picking or doubling N. Count shared prefix once and each suffix separately in total compute.',
        device=G,cap=hw.CAP[1],old_device=plan['device'],start_ordinal=1099,
        schedule='replay and copy exact parent, complete intent 1099, follow original request order and within-row cache',
        evaluation='unchanged RC1 static T5/T6 R98; no targets, execution or tuning',
        inputs=plan['cohort'],limits={k:plan[k] for k in ('programs','logical','views','max_calls','max_input','max_output','peak_limit')},
        suffix=dict(programs=1323,five=969,six=600,logical=8580,max_calls=19380,max_draft=10800,max_final=8580),
        retry=False,targets_read=False,driver={n:sha(W/n) for n in ['backup393.py','watch393.py','test393.py']},
        resource_gate='Single submission up to 72h waiting for idle GPU1 and both thermals, pre-intent guard. No auto-retry.')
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
    other_temp,other_ok=hw.thermal(hw.GPU[0])
    info,jobs=hw.card(G)
    available=not jobs and int(info[2])>=23000 and int(info[3])<=5
    return ok and temp<80 and other_ok and other_temp<85 and available, (temp,ok,other_temp,other_ok,info[2:],jobs)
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
        time.sleep(20)
    raise TimeoutError('no thermally safe admission within 72h; no model launch')
class Guarded:
    def __init__(self,m):
        self.raw=m
        self.device=m.device
        self.n=0
        self.allowed=False
    def before_call(self):
        assert not self.allowed
        assert self.n<19380
        safe()
        hw.cool(G)
        # An extra cooling margin, especially while the adjacent card is in use.
        if hw.thermal(G)[0]>=82:
            time.sleep(5)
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
    assert 0<resources['new_calls']<=19380 and 0<=c['draft']-145<=10800 and 0<=c['final']-954<=8580
    assert c['draft']<=11736 and c['final']<=9838 and resources['peak']<plan['peak_limit']
    assert all(c[k]<=plan['max_'+k] for k in ('input','output','calls'))
    names=['events.jsonl','views.jsonl','plan.json','resources.json','admission.json','continuation.json']
    return dict(result,recovery=ph,files={n:sha(O/n) for n in names},targets_read=False,
                replica="501-backup",device=G,prior_calls=1099,new_calls=resources['new_calls'])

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
    slot()
    hw.ready(G)
    device=hw.guard(G)
    stats=hw.ready(G)
    safe()
    O.mkdir(mode=0o700)
    try:
        assert incident()==plan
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
