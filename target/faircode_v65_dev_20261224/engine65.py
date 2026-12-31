"""Write-once model call journal, deterministic transcript replay, GPU admission."""
from inputs65 import *
from cpu65 import CPU,verified
from experiment import _fixed_gate
from run_development_replay import bind_scorer,_idle_gpu
import os,math,time
GPU='GPU-16b75f33-4575-6608-9365-ed95ecc8b08e'
MODEL='ada35c4112d5ce7060b38942d4e7a195add9e9774aa6a12e4cd60ead777d4ed9'
POOLPIN='32bb443fa52beba3fceb02376ab50c85c1b48531b42fc76c9f1960d12169d4f2'
REV=HERE/'review01'
def base():
    assert sha(CPU/'complete.json')==POOLPIN
    bundle=data()
    pool=verified(bundle)
    return bundle,pool
def admit():
    locks=[b.acquire(x) for x in (b.ROOT/'v12_to_strict_pipeline.lock',b.BASE/'.a1_advisory_execution.lock')]
    def guard():
        g=_idle_gpu(GPU)
        assert not g['compute_apps'] and g['memory_free_mib']>=40000 and g['utilization_gpu']<=5
        return g
    pre=guard()
    gate,_=_fixed_gate(b.ANALYSIS,b.pr['receipt'])
    factory,_,uuid,model_sha=bind_scorer(b.ANALYSIS,{'run_root':gate['run_root']})
    assert uuid==GPU and model_sha==MODEL
    import torch
    torch.manual_seed(42)
    return locks,factory,dict(before=pre,after=guard(),model=MODEL,pid=os.getpid())

class Journal:
    def __init__(self,folder,limit,model=None,f=None,prior=None):
        self.limit=limit; self.cost=Counter(); self.cache={};self.n=0
        self.model=model;self.f=f
        self.prior=prior or {}
        self.reader=None if model else iter(entries(folder/'ledger.jsonl'))
    def factory(self,links):
        def ask(kind,msg,options):
            h=digest([kind,msg,options])
            links.append(h)
            if h in self.prior:
                self.cost['historical']+=1
                return self.prior[h]
            if h in self.cache:
                self.cost['reuse']+=1
                return self.cache[h]
            self.n+=1
            assert self.n<=self.limit
            tag=dict(key=h,kind=kind,ordinal=self.n)
            if self.reader:
                start,end=next(self.reader),next(self.reader)
                assert start==dict(tag,status='intent') and end==dict(tag,status='done',event=end['event'])
                ev=end['event']
            else:
                if self.n%100==1:
                    assert all(x['pid']==os.getpid() for x in _idle_gpu(GPU)['compute_apps'])
                    print(self.n,dict(self.cost),flush=True)
                log(self.f,dict(tag,status='intent'))
                try:
                    if kind=='native':
                        _,ev=self.model.generate(msg,256,stop_on_native_score=True,native_score_has_evidence=options)
                    elif kind=='numeric':
                        from tiers import numerical
                        ev=numerical(self.model,msg)
                    else:ev=self.model.classify(msg,options)
                except ValueError as e:
                    if not str(e).startswith('Context exceeds model limit:'):raise
                    ev=dict(model_calls=0,input_tokens=0,generated_tokens=0,seconds=0,blocked=True)
                self.model.events.clear()
                log(self.f,dict(tag,status='done',event=ev))
            if ev['model_calls']==0:
                assert ev.get('blocked')
                self.cost['blocked']+=1
            else:
                assert ev['model_calls']==1 and ev['input_tokens']>0
                if kind not in ('numeric','native'):
                    logits=ev['label_logits']
                    assert len(logits)==len(options) and all(map(math.isfinite,logits))
                    assert options[logits.index(max(logits))]==ev['label']
                self.cost[kind]+=1
            self.cost.update({k:ev[k] for k in ('model_calls','input_tokens','generated_tokens','seconds')})
            self.cache[h]=ev
            return ev
        return ask
    def finish(self):
        if self.reader:assert next(self.reader,None) is None
        assert self.n==len(self.cache)==self.cost['model_calls']+self.cost['blocked']
        return self.cost

def replay(folder,spec,fn,sealed=True,prior=None):
    if sealed:verify(folder,spec)
    assert read(folder/'protocol.json')==spec
    journal=Journal(folder,spec['limit'],prior=prior)
    pred=iter(entries(folder/'predictions.jsonl'));n=0
    for row in fn(journal.factory):
        assert next(pred)==row
        n+=1
    assert next(pred,None) is None and n==spec['records']
    cost=journal.finish()
    if sealed:assert cost==read(folder/'complete.json')['cost']
    return cost

def run(folder,spec,fn,prior=None):
    assert not folder.exists() and digest(spec)==sys.argv[2]
    locks,factory,admission=admit()
    folder.mkdir(mode=0o700)
    save(folder/'protocol.json',spec);save(folder/'admission.json',admission)
    try:
        import torch
        model=factory()
        with (folder/'ledger.jsonl').open('x') as f,(folder/'predictions.jsonl').open('x') as dest:
            journal=Journal(folder,spec['limit'],model,f,prior)
            for row in fn(journal.factory):log(dest,row)
        assert all(sha(HERE/k)==v for k,v in spec['source'].items()) and sha(CPU/'complete.json')==POOLPIN
        cost=journal.finish()
        assert cost==replay(folder,spec,fn,False,prior)
        seal(folder,'protocol.json admission.json predictions.jsonl ledger.jsonl',cost=cost,records=spec['records'],
             peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated())
        print(verify(folder,spec))
    except BaseException as e:
        save(folder/'STOP.json',dict(reason=type(e).__name__))
        raise
