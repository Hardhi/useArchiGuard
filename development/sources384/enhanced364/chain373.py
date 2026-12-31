"""One finite dependency on a live child. Never restart a worker. No timer or training."""
from card364 import *
import subprocess
from stats372 import P372,checked
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
os.umask(0o077)
parent=1915131
def live(pid):
    return (Path('/proc')/str(pid)).exists()
def check():
    safety()
    a=read(N/'review372.approval.json')
    assert a['pid']==parent and a['protocol']==P372
    assert all(sha(N/k)==v for k,v in source.items())
    assert not any((N/('score373'+s)).exists() for s in ('','.approval.json','.plan.json','.log'))
def step(script,*args):
    safety()
    subprocess.run([sys.executable,'-B','-u',str(N/(script+'.py')),*args],stdin=subprocess.DEVNULL,check=True)
def closed(d):
    c=read(d/'complete.json')
    for name,field in [('ledger','calls'),('verified','processes')]:
        if field not in c['cost']:continue
        n=0
        with (d/(name+'.jsonl')).open('rb') as stream:
            for line in stream:
                a=json.loads(line);b=json.loads(next(stream))
                assert a.pop('status')=='intent' and b.pop('status')=='done' and a['ordinal']==n
                assert all(b[k]==v for k,v in a.items())
                n+=1
        assert n==c['cost'][field]
def after():
    lease=lock('enhanced364/chain373.lock')
    check()
    for _ in range(720):
        check()
        if not live(parent):break
        time.sleep(5)
    else:raise RuntimeError('stop waiting')
    check()
    s=checked('review372',P372)
    assert (N/'review372.log').read_text().strip().splitlines()[-1]=='FINISHED '+P372+' '+s
    closed(N/'review372')
    step('stats372')
    assert read(N/'stats372.json')['receipt']==s
    check();step('score373','plan')
    plan=read(N/'score373.plan.json');p=dig(plan)
    assert plan['parent']==s and 0<=plan['max_calls']<=436 and plan['executions']==0 and plan['device']==GPU[0]
    for _ in range(30):
        safety();info,jobs=card(GPU[0]);temp,ok=thermal(GPU[0])
        assert not jobs
        if ok and temp<80 and int(info[2])>=23000 and int(info[3])<=5:break
        time.sleep(5)
    ready(GPU[0]);safety()
    with (N/'score373.log').open('xb') as out:
        subprocess.run([sys.executable,'-B','-u',str(N/'once372.py'),'once','score373',p],
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,check=True)
    safety();last=checked('score373',p)
    assert (N/'score373.log').read_text().strip().splitlines()[-1]=='FINISHED '+p+' '+last
    closed(N/'score373')
    step('stats373',p)
    print('SEALED',s,last)
source={n:sha(N/n) for n in ('chain373.py','once372.py','stats372.py','stats373.py','score373.py','cards369.py','card364.py','r98.py')}
if sys.argv[1:]==['start']:
    check()
    with (N/'chain373.log').open('xb') as out:
        a=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'wait',dig(source)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('CHAIN',a.pid,dig(source))
else:
    assert sys.argv[1:]==['wait',dig(source)]
    print('DEPENDENCY',parent,P372)
    after()
