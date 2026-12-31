"""Same failures, controls, seed and original prompt; replace presentation only."""
from cards377 import *
from stats372 import P372
assert __debug__ and controls341() and checks350() and tests() and controls()
mode=sys.argv[1];gpu=GPU[0];o=N/'score382'
assert mode in ('plan','run','verify') and os.environ['CUDA_VISIBLE_DEVICES']==(gpu if mode=='run' else '-1')
lease=lock('enhanced364/score382.lock');safety()
assert not o.is_symlink() and o.exists()==(mode=='verify')
assert all(sha(M/n)==PINS[n] for n in PINS if not n.endswith('safetensors'))
rows=cohort();t=tok_load()
expected=read(W/'review340.plan.json')
assert dig(expected)=='0013381d9304189023ba60df3e5e7ac566c25ae3edf38d9c14cdd51d2960b2fe'
code=pins()
assert all(code.get(n)==h for n,h in expected['code'].items() if n!='natural339/run340.py')
assert inventory('review347',R347)['protocol']=='4134d1b7f6a7bdbbe4980e8a25aa9ecf0808732d6c1fd160d41349b8e917d8c8'
assert inventory('score350',R350)['protocol']=='b8d171421ef68c7fb1a975751bbe0c2c97a5b8e5ddf3701d36aed4298ed97bd2'
scope.archive()
assert official.selftest()>=10
P381='37f9faae476ef01f65b0f1d35028bb2c9879ba588b711be9aafd95738118bbb4'
lead=checked('review381',P381)
assert read(N/'stats381.json')['receipt']==lead
assert read(N/'scope376.json')['code']==sha(N/'scope376.py') and scope.negatives()
receipt=checked('review372',P372)
assert read(N/'stats372.json')['receipt']==receipt
assert checked('score364','4f4589a3b465af7e848e45d821c50319ee5f26e7cd4005574e944f2acc67e4f6')=='d835a0bd9101291fead8a259843e36b3959d65276980f288affe2f3e01c595d7'
assert checked('score369','43dc12a42917b35d8f8a06959ee481a634858c3946c8c76b72ff5e9e43fbc1de')=='b2ab211790e6e923d32465c4860342a74a935a79b6ee7b2215ae01bd939cad09'
src=list(map(json.loads,(N/'review372/predictions.jsonl').read_bytes().splitlines()))
def cachekey(a):return (a['pid'],a['seed'],a['encoded'],a['limit'])
prior377=checked('score377','b2d519ab2e4f42b6eba39c017fed3993bf1128036fd0361b1e5bd4f2128580c0')
assert prior377==read(N/'stats377.json')['receipt']
oldby={};sources={}
for label,d in [('R350',W/'score350'),('R364',N/'score364'),('R369',N/'score369'),('R373',N/'score373'),('R377',N/'score377')]:
    for a in read(d/'outputs.json'):
        k=cachekey(a)
        assert oldby.setdefault(k,a)['generated']==a['generated']
        sources.setdefault(k,label)
assert len(oldby)==193
requests=[];index=[];shown=Counter();ptr={}
for r,z,b in zip(rows,src,scope.src(N/'review381'),strict=True):
    assert b['pid']==r['pid'] and b['group']==r['group']
    assert r['pid']==z['pid'] and r['group']==z['group'] and bool(r['fn'])==('arms' in z)
    if not r['fn']:continue
    ref=official.contract(r['tag']);seed=ref['seed'];v={}
    h=z['arms']['deep'];old,_,hidden=evidence(r,h,t)
    todo=dict(zero=evidence(r,[],t)[0],paired=old,hidden=hidden,scope=trial(r,h,t),integrated=trial(r,b['arms']['deep'],t))
    for name,(msg,meta) in todo.items():
        ids=enc(t,msg)
        assert not official.check_request(ref,ref,r['prompt'],msg,len(ids))
        tag=dict(ordinal=len(requests),pid=r['pid'],seed=seed,encoded=dig(ids),input_tokens=len(ids),limit=2048)
        key=cachekey(tag)
        if name!='integrated':assert key in oldby
        assert official.ids(t,msg)==ids
        if key not in ptr:
            ptr[key]=len(requests)
            requests.append((msg,seed,tag))
        v[name]=dict(meta,ptr=ptr[key])
        shown[name]+=int(bool(meta['shown']))
    assert len(v)==5
    index.append(dict(pid=r['pid'],group=r['group'],views=v))
assert len(index)==109
fresh=[a for _,_,a in requests if cachekey(a) not in oldby]
assert 0<=len(fresh)<=41
total=sum(a['input_tokens'] for a in fresh)
plan=dict(study=382,prior377=prior377,lead=lead,extensions=sha(N/'scope376.json'),archive=R350,extra=sha(N/'score364/receipt.json'),parent=receipt,logical=545,question_units=44,
    purpose='Blind development. R372 original, same support without passing control, extended scope on R372, integrated original Lead with clipped tails salvaged with extended scope applied at final attribution, and zero. R98 adapted request and seed. No labels.',
    code=code,versions=versions(),device=gpu,peak=22000*2**20,model=PINS,data=RECEIPT,
    views=dig(index),schedule=dig([a for _,_,a in requests]),max_calls=len(fresh),
    max_generated=len(fresh)*2048,max_input_tokens=total,executions=0,
    primary='No access to references. Report official coarse response, missing explicit totals and exploratory item changes. Paired vs hidden on shown controls; scope vs hidden; integrated vs scope; integrated vs paired (whole cohort). Later after independent gate only: MSE primary, MAE SER secondary. No promotion by score direction.')
P=dig(plan);planfile=N/'score382.plan.json'
if mode=='plan':
    assert not planfile.exists()
    save(planfile,plan);print('PLAN',P,len(requests),len(fresh),shown);sys.exit()
assert P==sys.argv[2] and read(planfile)==plan
def drive(m=None):
    j=Journal(o,dict(plan,gpu=gpu),t,m);pred=[]
    for msg,seed,tag in requests:
        safety()
        if cachekey(tag) in oldby:
            a=oldby[cachekey(tag)]
            assert a['input_tokens']==tag['input_tokens']
            pred.append(dict(a,ordinal=tag['ordinal'],cache=[sources[cachekey(tag)],a['ordinal']],blocks=diagnostic(a['generated'],a['cut'])))
            continue
        if m is not None:
            safety();cool(gpu);perf(gpu)
        before=j.totals['length_limited']
        y=j.ask([tag['pid'],tag['ordinal']],msg,2048,seed)
        cut=j.totals['length_limited']!=before
        pred.append(dict(tag,generated=y,cut=cut,blocks=diagnostic(y,cut),diagnostic_items=explicit(y,cut),explicit_total=None if cut else extract(y)))
    cost=j.finish()
    if not fresh:cost=dict(calls=0,input_tokens=0,generated=0)
    assert cost.get('calls',0)==len(fresh) and cost.get('input_tokens',0)==total
    if m is not None:
        save(o/'outputs.json',pred);save(o/'views.json',index)
    else:
        assert read(o/'outputs.json')==pred and read(o/'views.json')==index
    return cost
def summary(cost):
    safety()
    assert code==pins() and read(o/'protocol.json')==plan and read(o/'admission.json')['protocol']==P
    assert read(o/'memory.json')['peak']<plan['peak']
    return dict(protocol=P,cost=cost,rows=109,targets_read=False,files={n:sha(o/n) for n in ('admission.json','protocol.json','memory.json','ledger.jsonl','outputs.json','views.json')})
if mode=='verify':
    assert not (o/'receipt.json').exists()
    report=summary(drive());assert report==read(o/'complete.json')
    save(o/'receipt.json',dict(complete=sha(o/'complete.json'),protocol=P))
    print('VERIFIED',sha(o/'receipt.json'),report['cost']);sys.exit()
if not fresh:
    assert mode=='run'
    o.mkdir(mode=0o700)
    save(o/'protocol.json',plan);save(o/'admission.json',dict(pid=os.getpid(),protocol=P,cache_only=True,start=time.time()))
    cost=drive('cache_only')
    save(o/'memory.json',dict(peak=0,end=time.time()))
    save(o/'complete.json',summary(cost));print('CACHE ONLY',sha(o/'complete.json'));sys.exit()
import torch
a=ready(gpu);device=guard(gpu);ready(gpu);safety()
o.mkdir(mode=0o700)
try:
    save(o/'protocol.json',plan);save(o/'admission.json',dict(pid=os.getpid(),protocol=P,resource=a,start=time.time()))
    m=model_load();cost=drive(m)
    save(o/'memory.json',dict(perf(gpu),end=time.time()))
    save(o/'complete.json',summary(cost))
    print('COMPLETE',sha(o/'complete.json'),cost)
except BaseException as exc:
    if not (o/'STOP.json').exists():save(o/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
    raise
