"""R100 execution-enabled 501 fresh blind development. Append-only, verified sequential replay per seed."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from journal91 import *
assert ROOT==D/'redo96' and ROOT.stat().st_uid==os.getuid() and __debug__
assert all(os.environ[k]==v for k,v in {'PYTHONNOUSERSITE':'1','TRANSFORMERS_OFFLINE':'1',
    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}.items())
CAP=['bce454b5ca04d304bf9ed3dc1b8b6d970faac05322e57aaae8593bad747f1adc',
     '9f0255970f55c56e25eb4b1342e553713a62dc340fc773999e3e77e76393096c']
MINFREE=1200*1024**2
def thermal(gpu):
    cmd=['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown','--format=csv,noheader,nounits']
    temp,sw,hw=subprocess.check_output(cmd,text=True).strip().split(', ')
    assert {sw,hw}<={'Not Active','Active'}
    return int(temp),sw=='Not Active' and hw=='Not Active'
def ready(gpu):
    temp,ok=thermal(gpu)
    assert ok and temp<80 and shutil.disk_usage(ROOT).free>MINFREE
    return dict(card=free(gpu),temp=temp)
def cool(gpu):
    temp,ok=thermal(gpu)
    if not ok or temp>=88:
        print('cooling',temp)
        for _ in range(60):
            time.sleep(3)
            temp,ok=thermal(gpu)
            if ok and temp<=78:break
        else:raise RuntimeError('thermal hold')
    assert shutil.disk_usage(ROOT).free>MINFREE

def scan(path,start=0):
    n=start;tag=None
    with path.open('rb') as f:
        for line in f:
            assert line.endswith(b'\n')
            obj=json.loads(line)
            status=obj.pop('status')
            assert obj['ordinal']==n
            if tag is None:
                assert status=='intent' and 'output' not in obj
                tag=obj
            else:
                assert status=='done' and isinstance(obj.pop('output'),list) and obj==tag
                tag=None;n+=1
    if tag is not None:raise ValueError('unresolved intent; no resume')
    return n

def chain(out,ph):
    parts=sorted(out.glob('part_*'));parents=[];n=0
    for i,s in enumerate(parts):
        assert s==out/('part_%03d'%i) and not s.is_symlink()
        a=read(s/'admission.json')
        assert a['protocol']==ph and a['parents']==parents and a['start']==n
        assert not (s/'STOP.json').exists()
        n=scan(s/'ledger.jsonl',n)
        parents.append(dict(ledger=sha(s/'ledger.jsonl'),admission=sha(s/'admission.json'),end=n))
    return parts,parents,n

class Stream:
    def __init__(self,p,t,parts,parents,live=None):
        self.p=p;self.t=t;self.parts=parts;self.parents=parents;self.live=live
        self.idx=0;self.j=None;self.cost=Counter();self.limited=False
    def close(self):
        if self.j is not None:
            self.j.finish();self.j=None
    def ask(self,key,q,n,seed=42,choice=False):
        while self.idx<len(self.parts) and self.cost['calls']==self.parents[self.idx]['end']:
            self.close();self.idx+=1
        if not self.j:
            if self.idx<len(self.parts):
                self.j=Journal(self.parts[self.idx],self.p,self.t)
            else:
                if not self.live:raise ValueError('missing calls')
                # Load only after the whole previous trace has been reproduced exactly.
                self.j=self.live(self.cost['calls'])
            self.j.totals=self.cost
        if self.j.live and (n==2048 or self.cost['calls']%3==0):
            cool(self.p['gpu'])
        before=self.cost['length_limited']
        v=self.j.ask(key,q,n,seed,choice)
        self.limited=self.cost['length_limited']>before
        assert self.cost['input_tokens']<=self.p['max_input_tokens']
        return v
    def finish(self):
        self.close()
        assert not self.parents or self.cost['calls']>=self.parents[-1]['end']
        return dict(self.cost)

def replay(p,out,t,driver,rows,bank,live=None):
    parts,parents,n=chain(out,dig(p))
    j=Stream(p,t,parts,parents,live)
    pred,stats=driver(rows,bank,j,t)
    return pred,stats,j.finish()

def dispatch100(name,ix,spec,driver,modules):
    from exec100 import safe_prefix
    gpu=GPU[ix];cap=D/('capacity'+str(ix))
    assert sha(cap/'receipt.json')==CAP[ix]
    verify(cap,dig(read(cap/'protocol.json')))
    code=['redo96/runner100.py','common91.py','runtime91.py','journal91.py','redo96/runner96.py','redo96/'+name+'.py']+modules
    p=dict(spec,code={k:sha(D/k) for k in code},gpu=gpu,model=PINS,versions=versions(),
           scope='fresh active verification in 501 blind development; no legacy results; candidate cost in summary and verified.jsonl',capacity=CAP[ix],data=RECEIPT,
           max_input_tokens=spec['max_calls']*8192,no_retries=True,peak_limit=22000*1024**2,
           replay='per-call seed recorded; exact complete prefix only; append new part with parent hashes')
    rows,bank=data();t=tok_load()
    pre=driver(rows,bank,None,t)
    p['preflight']=pre
    ph=dig(p);mode=sys.argv[1];out=ROOT/name;plan=ROOT/(name+'.plan.json')
    if mode=='plan':
        assert not os.path.lexists(out)
        save(plan,p)
        print('PLAN',name,ph,pre);return
    assert mode in ['run','verify','check','resume','seal'] and read(plan)==p and sys.argv[2]==ph
    if mode=='check':
        print('CHECK',name,ph,pre);return
    if mode!='verify':
        assert os.environ['CUDA_VISIBLE_DEVICES']==gpu
        if mode!='seal':ready(gpu)
        lease=guard(gpu) if mode!='seal' else lock(gpu+'.lock')
        if mode=='run':
            assert not os.path.lexists(out)
            ready(gpu);out.mkdir(mode=0o700);save(out/'protocol.json',p)
        assert out.resolve()==out and read(out/'protocol.json')==p and not (out/'STOP.json').exists()
        assert not any((out/x).exists() for x in ('complete.json','receipt.json'))
        parts,parents,n=chain(out,ph)
        if mode!='run':
            assert parts and sys.argv[3]==dig([parents,[sha(z) for z in sorted(out.glob('part_*/verified.jsonl'))]])
            assert safe_prefix(out)<=p['max_new_processes']
            assert all(not Path('/proc',str(read(s/'admission.json')['pid'])).exists() for s in parts)
        seg=out/('part_%03d'%len(parts))
        def begin(ordinal):
            assert ordinal==n and chain(out,ph)[1]==parents
            info=ready(gpu);seg.mkdir()
            save(seg/'admission.json',dict(protocol=ph,pid=os.getpid(),gpu=gpu,start=n,
                 parents=parents,action=mode,time=time.time(),**info))
            m=model_load()
            return Journal(seg,p,t,m)
        try:
            pred,stats,cost=replay(p,out,t,driver,rows,bank,None if mode=='seal' else begin)
            if seg.exists():save(seg/'memory.json',perf(gpu))
            assert replay(p,out,t,driver,rows,bank)==(pred,stats,cost)
            for k,x in [('predictions.json',pred),('summary.json',stats)]:
                if not (out/k).exists():save(out/k,x)
                assert read(out/k)==x
            assert all(sha(D/k)==h for k,h in p['code'].items()) and read(plan)==p
            parts,parents,n=chain(out,ph)
            assert n==cost['calls'] and parts
            files=['protocol.json','predictions.json','summary.json']+[str(f.relative_to(out)) for s in parts for f in s.iterdir()]
            assert safe_prefix(out)==stats['processes']<=p['max_new_processes']
            bind(out,ph,files,dict(cost,processes=stats['processes']))
        except BaseException as exc:
            if seg.exists() and not (out/'receipt.json').exists():
                save(seg/'STOP.json',dict(error=type(exc).__name__,pid=os.getpid(),time=time.time()))
            raise
    cc=verify(out,ph)
    if mode=='verify':
        cost=cc['cost'].copy();assert cost.pop('processes')==safe_prefix(out)<=p['max_new_processes']
        assert replay(p,out,t,driver,rows,bank)==(read(out/'predictions.json'),read(out/'summary.json'),cost)
    print('OK',mode,name,sha(out/'receipt.json'),cc['cost'])
