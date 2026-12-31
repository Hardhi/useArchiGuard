"""Single user-stoppable submission. No restart or resume."""
from card364 import *
import subprocess
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
os.umask(0o077)
mode,name,p=sys.argv[1:]
assert name in ('review381','score382')
o=N/name
plan=read(N/(name+'.plan.json'))
assert dig(plan)==p and plan['device']==GPU[0] and not o.exists()
safety()
if mode=='start':
    ready(GPU[0])
    with (N/(name+'.log')).open('xb') as log:
        a=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'once',name,p],stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('PARENT',a.pid,p)
else:
    assert mode=='once'
    lease=lock('enhanced364/'+name+'.parent.lock')
    ready(GPU[0]);safety()
    save(N/(name+'.approval.json'),dict(protocol=p,time=time.time(),pid=os.getpid(),launcher=sha(Path(__file__))))
    def step(action,gpu):
        safety()
        proc=subprocess.Popen([sys.executable,'-B','-u',str(N/('review381b.py' if name=='review381' else name+'.py')),action,p],stdin=subprocess.DEVNULL,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
        print(action,proc.pid)
        if proc.wait()!=0:raise RuntimeError('child failed; preserve state')
    step('run',GPU[0])
    c=read(o/'complete.json')
    assert c['protocol']==p and c['cost']['calls']<=plan['max_calls'] and not c['targets_read']
    assert all(sha(o/n)==h for n,h in c['files'].items())
    step('verify','-1')
    assert read(o/'receipt.json')['complete']==sha(o/'complete.json')
    print('FINISHED',p,sha(o/'receipt.json'))
