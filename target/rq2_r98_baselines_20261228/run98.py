"""R98: four isolated streams sharing one serial batch-1 inference process."""
import base64, hashlib, json, math, os, shutil, subprocess, sys, time, zlib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
D=Path(__file__).resolve().parent
assert __debug__ and D==Path('/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/rq2_r98_baselines_20261228') and D.stat().st_uid==os.getuid() and D.owner()=='jh'
A=D.parent/'rq2_r90_adapted_20261228'
assert hashlib.sha256((A/'adapt90.py').read_bytes()).hexdigest()=='e16454476de3b8b35bfeccccd084e1f2c7936ad42d77d4d4f8231a55f3c48188'
sys.path.insert(0,str(A))
import adapt90 as a
from native90 import sha,read,digest,save,log
n=a.n
assert Path(a.__file__).resolve()==A/'adapt90.py'
N='AdvancedCritique'
ARMS=(N,*a.ARMS)
PINS=dict(zip(ARMS,[a.NATIVE,'700a17cbc0d12d708d6a71363f33cbfe47971894df72fe62170c47fedf25012a',
 '6b579f94fd1c89e009de7db26ffac7133e0006a66777d766fdef4f8c6a2e2471','b2a279e3113f80d1c517e278df1939b64112f392d3cfac45d9dab32a25edfdac']))
OLD={'STOP.json':'f1fcab2062f29c5eed9499b7ac3e80a206e23a5d7af98767ae91a45e59eafbda',
 'ledger.jsonl':'ce5eadea083ac9be3223581fd3fffe2dd25f87fcf0758993d91f95c72f909a65',
 'predictions.jsonl':'580abc46d9f3dd9a7a8e267874f898ab73401f464fa918346c15a721b05f61a3',
 'admission.json':'e3c68f11ee8be6b8bc05839de10695af4f90a5c1e3f10a61a4108f0661323340',
 'protocol.json':a.PINS['protocol.json']}
ROOT=D/'live'
GIB=1024**3

def prior(full):
    n.integrity();g=n.g
    assert not list(D.rglob('STOP.json')) and not list(A.rglob('STOP.json'))
    assert not any(os.path.lexists(A/x/'live01') for x in a.ARMS)
    assert list(n.D.rglob('STOP.json'))==[n.O/'STOP.json']
    assert {p.name:sha(p) for p in n.O.iterdir()}==OLD
    assert sha(n.D/'native_run01.log')=='76741bbad387a27a0164b2099d4998c3d98fd9aa12f5a24513d43d615d6adb8e'
    assert not os.path.lexists(n.S/'live01') and not list(g.F.rglob('STOP.json'))
    g.check_sources(read(n.S/'pins.json')['files'])
    old=read(n.S/'done.json')
    for i,name in enumerate(g.NAMES):
        files=g.check_result(i) if i else (g.rq2(True) if full else [g.F/'complete.json',g.W/'verified01.json'])
        for p in files:assert sha(p)==old[name][p.name]

def plan(full=False):
    prior(full)
    t,rows,cfg=a.setup();report=a.preflight(t,rows)
    specs={N:cfg}
    for arm in a.ARMS:
        spec=a.config(arm,cfg);specs[arm]=spec
        assert spec==read(A/arm/'protocol.json') and read(A/arm/'preflight.json')==dict(report,protocol=digest(spec))
    assert {k:digest(v) for k,v in specs.items()}==PINS and len(rows)==3200
    doc=dict(version='R98',source={p:sha(D/p) for p in ('run98.py','test98.py')},order=list(ARMS),
        execution='one shared model, serial batch=1 by index then arm, isolated torch RNG, separate journals; no runtime GPU exclusivity; wait on low free memory',
        checkpoint='fsync per call, replay validated closed prefix only, no retry; global ordinal and hash chain',
        archive=OLD,excluded_cost=dict(calls=1380,input_tokens=1453553,generated_tokens=998314),
        methods=specs,preflight=report,targets_read=False,max_calls=sum(v['max_calls'] for v in specs.values()))
    assert doc['max_calls']==54400
    return t,rows,doc

def pack(tensor):return base64.b64encode(zlib.compress(tensor.cpu().numpy().tobytes())).decode('ascii')
def unpack(s):
    import torch
    return torch.tensor(list(zlib.decompress(base64.b64decode(s,validate=True))),dtype=torch.uint8)
def rng():
    import torch
    return [pack(torch.get_rng_state()),pack(torch.cuda.get_rng_state())]
def restore(state):
    import torch
    torch.set_rng_state(unpack(state[0]));torch.cuda.set_rng_state(unpack(state[1]))
    assert rng()==state

def room():
    import torch
    waiting=False
    while True:
        free,total=torch.cuda.mem_get_info()
        available=free+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        if available>=8*GIB and shutil.disk_usage(D).free>=5*GIB:
            if waiting:print('RESUMED',int(time.time()))
            return
        if not waiting:print('WAIT_MEMORY_OR_DISK',int(time.time()),available)
        waiting=True;time.sleep(15)

def validate(z,tag,t):
    if tag['stage']=='final':return n.validate(z,tag,t)
    seq=z['ids']
    assert 0<len(seq)==z['output_tokens'] and all(type(x)==int and 0<=x<128256 for x in seq)
    assert z['eos']==(seq[-1] in (128001,128009)) and not set(seq[:-1]).intersection((128001,128009))
    assert z['generated']==t.decode(seq,skip_special_tokens=True) and math.isfinite(z['elapsed']) and z['elapsed']>=0
    assert z['output_tokens']<=tag['limit'] and (z['eos'] or z['output_tokens']==tag['limit'])

class Boundary(Exception):pass

def replay(root,t,rows,doc,mode,model=None):
    """Read only the pre-existing file prefixes. Never read through to fresh appends."""
    assert mode in ('verify','prefix','run') and (mode=='run')==(model is not None)
    ph=digest(doc);chain=ph;total=0;states={};cost={k:Counter() for k in ARMS}
    with ExitStack() as stack:
        # Readers must capture exact original lengths before writes.
        def stream(p):
            f=stack.enter_context(p.open(encoding='utf8'));end=p.stat().st_size
            def records():
                while f.tell()<end:
                    s=f.readline();assert s.endswith('\n') and f.tell()<=end
                    yield json.loads(s)
            return records()
        files={(k,j):root/k/(j+'.jsonl') for k in ARMS for j in ('ledger','predictions')}
        readers={key:stream(p) for key,p in files.items()}
        writers={key:stack.enter_context(p.open('a',encoding='utf8')) for key,p in files.items()} if model else {}
        def eof():assert all(next(v,None) is None for v in readers.values()),'noncontiguous prefix'
        def one(arm,p,q):
            nonlocal total,chain
            c=cost[arm];start=c['calls'];i=p['index'];pr=doc['methods'][arm]
            assert c['answers']==i
            def ask(stage,msg,limit):
                nonlocal total,chain
                final=stage=='final';tokens=a.ids(t,msg)
                assert 0<len(tokens)<8192 and (final or len(tokens)+limit<=8192)
                assert c['calls']<pr['max_calls'] and c['calls']-start<pr.get('per_answer_max_calls',1)
                assert c['input_tokens']+len(tokens)<=pr['max_input_tokens']
                assert c['generated_tokens']+limit<=pr['max_generated_tokens'] and total<doc['max_calls']
                seed=42+i if arm!=N and final else (42 if arm not in states else None)
                tag=dict(arm=arm,protocol=ph,method=PINS[arm],index=i,stage=stage,ordinal=c['calls'],
                    step=total,previous=chain,original=p['prompt_sha256'],encoded=digest(tokens),
                    input_tokens=len(tokens),limit=limit,seed=seed,stream=digest(states.get(arm)))
                if arm==N:assert tag['encoded']==p['encoded'] and len(tokens)==p['input_tokens']
                key=(arm,'ledger');r=readers[key];intent=dict(tag,status='intent')
                entry=next(r,None)
                if entry is not None:
                    assert entry==intent
                    d=next(r,None);assert d is not None,'unresolved intent'
                    assert d==dict(tag,status='done',event=d['event'],rng=d['rng'],checksum=d['checksum'])
                    assert d['checksum']==digest({k:v for k,v in d.items() if k!='checksum'})
                else:
                    eof()
                    if mode=='prefix':raise Boundary
                    assert model is not None,'incomplete journal'
                    import torch
                    room()
                    if seed is None:restore(states[arm])
                    else:torch.manual_seed(seed)
                    log(writers[key],intent)
                    z=n.generate(model,msg,tag) if final else a.draft(model,msg,limit)
                    d=dict(tag,status='done',event=z,rng=rng());d['checksum']=digest(d)
                    log(writers[key],d)
                    assert torch.cuda.max_memory_reserved()<pr['peak_limit']
                z=d['event'];validate(z,tag,t)
                assert len(d['rng'])==2 and all(0<len(x)<20000 for x in d['rng'])
                states[arm]=d['rng'];chain=d['checksum'];total+=1
                c.update(calls=1,input_tokens=len(tokens),generated_tokens=z['output_tokens'],
                    final_limited=int(final and not z['eos']),draft_limited=int(not final and not z['eos']))
                return z if final else z['generated']
            extra={};msg=q
            if arm!=N:
                raw,meta=a.notes(arm,q,ask);msg,aux=a.prefixed(t,p,q,raw)
                assert msg.endswith(q) and len(a.ids(t,msg))<=p['input_tokens']+a.allowance(p)
                extra=dict(analysis=meta,extra=aux,scorer_prompt=n.raw(msg))
                c.update(notes_clipped=int(any(aux['clipped'])))
            z=ask('final',msg,2048)
            pred=dict(**p,protocol=ph,method=arm,generated=z['generated'],generated_tokens=z['output_tokens'],
                      eos=z['eos'],calls=c['calls']-start,chain=chain,**extra)
            key=(arm,'predictions');old=next(readers[key],None)
            if old is not None:assert pred==old
            else:
                eof()
                if mode=='prefix':raise Boundary
                assert model is not None
                log(writers[key],pred)
            c.update(answers=1)
        try:
            for p,q in rows:
                for arm in ARMS:one(arm,p,q)
                if model and p['index']%10==0:print('ROWS',p['index']+1,total,chain)
            assert cost[N]['input_tokens']==doc['methods'][N]['max_input_tokens']
        except Boundary:assert mode=='prefix'
        eof()
        return dict(steps=total,chain=chain,cost={k:dict(v) for k,v in cost.items()})

def newroot(root,ph):
    root.mkdir(mode=0o700)
    for arm in ARMS:
        d=root/arm;d.mkdir(mode=0o700)
        save(d/'binding.json',dict(arm=arm,protocol=ph,method=PINS[arm]))
        for f in ('ledger.jsonl','predictions.jsonl'):(d/f).touch(exist_ok=False)

def stamps(root,ph):
    assert not list(root.rglob('STOP.json'))
    adm=sorted(root.glob('admission_*.json'));assert adm
    for i,p in enumerate(adm):
        v=read(p);assert p.name==f'admission_{i:04}.json' and v['protocol']==ph
        assert v['model']==n.MODEL and v['gpu']==n.GPU and v['pid']>0
        assert v['previous']==(sha(adm[i-1]) if i else None)
    for arm in ARMS:
        assert read(root/arm/'binding.json')==dict(arm=arm,protocol=ph,method=PINS[arm])
    return {p.name:sha(p) for p in adm}

def inventory(arm):
    return {k:sha(ROOT/arm/k) for k in ('binding.json','ledger.jsonl','predictions.jsonl')}

def prefix(t,rows,doc):
    ph=digest(doc);adm=stamps(ROOT,ph)
    for p in ROOT.glob('admission_*.json'):assert not Path('/proc',str(read(p)['pid'])).exists()
    assert not list(ROOT.rglob('receipt.json')) and not list(ROOT.rglob('complete.json'))
    return dict(admissions=adm,files={k:inventory(k) for k in ARMS},boundary=replay(ROOT,t,rows,doc,'prefix'))

def seal(t,rows,doc,create):
    ph=digest(doc);adm=stamps(ROOT,ph);result=replay(ROOT,t,rows,doc,'verify')
    assert len(rows)==3200 and all(v['answers']==3200 for v in result['cost'].values())
    receipts={}
    for k in ARMS:
        d=ROOT/k;cc=d/'complete.json';rr=d/'receipt.json'
        info=dict(arm=k,protocol=ph,method=PINS[k],targets_read=False,admissions=adm,
                  files=inventory(k),cost=result['cost'][k],last_chain=result['chain'])
        if create and not cc.exists():save(cc,info)
        assert read(cc)==info
        receipt=dict(complete=sha(cc),predictions=sha(d/'predictions.jsonl'))
        if create and not rr.exists():save(rr,receipt)
        assert read(rr)==receipt
        receipts[k]=sha(rr)
    final=dict(receipts=receipts,protocol=ph,**result)
    if create and not (ROOT/'receipt.json').exists():save(ROOT/'receipt.json',final)
    assert read(ROOT/'receipt.json')==final
    print('VERIFIED',sha(ROOT/'receipt.json'),final)
    return result

def run(t,rows,doc,expected):
    import torch
    ph=digest(doc)
    assert shutil.disk_usage(D).free>5*GIB
    if expected=='fresh':assert not os.path.lexists(ROOT)
    else:assert digest(prefix(t,rows,doc))==expected
    # Keep the project advisory locks and original model identity checks at cold start.
    idle=n.g.idle();locks,factory,adm=n.engine.admit()
    assert locks and adm['model']==n.MODEL and adm['pid']==os.getpid()
    if expected=='fresh':newroot(ROOT,ph)
    else:assert digest(prefix(t,rows,doc))==expected
    prior_adm=sorted(ROOT.glob('admission_*.json'))
    save(ROOT/f'admission_{len(prior_adm):04}.json',dict(adm,protocol=ph,gpu=n.GPU,idle=idle,
         prefix=expected,previous=sha(prior_adm[-1]) if prior_adm else None,time=time.time()))
    try:
        m=factory();cfg=doc['methods'][N]
        assert m.max_context==8192 and str(m.model.dtype)=='torch.bfloat16'
        assert all(getattr(m.model.generation_config,k)==cfg['generation_defaults'][k] for k in ('temperature','top_p','do_sample','eos_token_id'))
        assert torch.cuda.max_memory_reserved()<cfg['peak_limit']
        print('READY',os.getpid(),ph,expected)
        result=replay(ROOT,t,rows,doc,'run',m)
        print('GENERATED',result,'peak',torch.cuda.max_memory_reserved())
        n.integrity();assert sha(D/'run98.py')==doc['source']['run98.py']
        assert result==seal(t,rows,doc,True)
    except BaseException as exc:
        save(ROOT/'STOP.json',dict(error=type(exc).__name__,time=time.time(),pid=os.getpid()))
        raise

def main():
    mode,target,*args=sys.argv[1:]
    assert mode in ('freeze','check','run','verify','prefix','finish')
    t,rows,doc=plan(mode=='run');ph=digest(doc);path=D/'protocol.json'
    if mode=='freeze':
        assert not os.path.lexists(ROOT) and target==sha(D/'run98.py') and args==[sha(D/'test98.py')]
        save(path,doc)
    else:assert ph==target
    assert read(path)==doc
    print('PROTOCOL',ph,sha(path),doc['order'],doc['max_calls'])
    if mode=='run':
        assert len(args)==1
        run(t,rows,doc,args[0])
    if mode=='prefix':
        v=prefix(t,rows,doc);print('PREFIX',digest(v),v['boundary'])
    if mode in ('verify','finish'):
        if mode=='finish':
            for p in ROOT.glob('admission_*.json'):assert not Path('/proc',str(read(p)['pid'])).exists()
        seal(t,rows,doc,mode=='finish')

if __name__=='__main__':main()
