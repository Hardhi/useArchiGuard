from source import *
from inference import hrsg
import torch
out=W/'routes';cor=W/'corpus'
assert sha(cor/'receipt.json')=='8e65a191a9a7d38cc7b09490eb1179c24edbacf5d5cb496e77cf471525ae8fba'
assert sha(cor/'blind.json')==read(cor/'receipt.json')['files']['blind.json']
assert sha(W/'inference/hrsg.py')=='81f02c14f7c75cb213913c90df135af75b8329e9be89cc4b3cfe42bef56c0670'
assert sha(W/'reference/hrsg/hrsg_paper333/rank333.py')=='da709a9bf6bb768169e25f6a9f07e4990f320cc9b39c3bf15f59b5c652275f60'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and not torch.cuda.is_available()
lease=lock('hrsg.lock');os.nice(6)
os.environ['V148A_R1_ROOT']=str(W/'runtime')
u=hrsg.load(W/'model.pt');hrsg.rank.test()
rows=read(cor/'blind.json')
assert len(rows)==1296 and u.routing.MAX_REGIONS==16
regs=[u.routing.structural_wrsg(r['code'],r['pid'],'python')['regions'] for r in rows]
N=sum(len(g)+1 for g in regs)
plan=dict(cap=N,tasks=432,src=sha(W/'route.py'),model=hrsg.checkpoint,state=hrsg.state,sources=hrsg.PINS,top=3,scope='Four entries scored; repeat first six cyclically solely to fit unmodified ten-entry interface. Each entry routed independently.',input=sha(cor/'blind.json'))
def check(r,g):
    assert set(r)=={'pid','code','domain','checks','question'} and len(r['checks'])==4
    assert len(g)<=16
    for x in g:
        v=r['code'].splitlines()[x['start_line']-1]
        a=dict(x,indentation=v[:len(v)-len(v.lstrip())])
        assert u.masking.neutralize(r['code'],a,language='python').strip()
if sys.argv[1]=='check':
    for r,g in zip(rows,regs):check(r,g)
    print('CHECK',dig(plan),N);sys.exit()
assert sys.argv[1:]==['run',dig(plan)]
out.mkdir(mode=0o700);save(out/'plan.json',plan)
n=0
def count(*args):
    global n
    n+=1;assert n<=N
u.model.register_forward_pre_hook(count)
with (out/'book.jsonl').open('x') as f:
    for i,(r,g) in enumerate(zip(rows,regs)):
        assert not list(W.rglob('STOP*')) and not (W/'CANCEL').exists() and shutil.disk_usage(W).free>5*2**30
        check(r,g);k=r['pid'];before=n
        emit(f,dict(intent=k,ordinal=i,start=n))
        spans=hrsg.route(u,r['code'],r['question'],(r['checks']*3)[:10],k,'python')
        assert spans[4:]==(spans[:4]*2)[:6] and n-before==len(g)+1
        emit(f,dict(done=k,ordinal=i,end=n,focus=spans[:4]))
        if i%100==0:print('ROWS',i+1,n)
assert n==N
save(out/'receipt.json',dict(plan=dig(plan),forwards=n,rows=len(rows),ledger=sha(out/'book.jsonl')))
print('SEALED',sha(out/'receipt.json'))
