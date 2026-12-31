"""Portable independent replication, no execution or reference access."""
import sys,os,time,json,shutil,subprocess,platform,importlib.metadata,re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from util import ROOT,read,sha,check,load
import projection,ledger
from faircode import r98
save=ledger.save
def preflight(tok,rows,data,group,cfg):
    tally=Counter();peak=0;hashes=[]
    for (t,q,m),rec in zip(rows,data,strict=True):
        i=t['index']
        if len(hashes)%250==0:print('CHECK',len(hashes),len(rows))
        assert len(r98.ids(tok,q))==t['input_tokens']
        seen={};draft=[]
        def ask(arm,step,msg,lim):
            nonlocal peak
            n=len(r98.ids(tok,msg))+lim
            peak=max(n,peak)
            assert n<=8192 and lim==128
            body=json.loads(msg.split('\n',1)[1])
            draft.append([arm,step,r98.raw(msg.encode()),n])
            if step=='lead':
                s=body['open_slots'][0]
                return s+' | distinguish boundary from usual case | inspect smallest input',False
            j=int(step[-1]);nxt=next(iter(body['next_slots']),'STOP')
            return f'A1 | boundary | {j} | {j+1} | check equality | {nxt}',False
        def emit(name,msg,meta):
            ids=r98.ids(tok,msg)
            risk=r98.check_request(r98.contract(t),r98.contract(t),q,msg,len(ids))
            if msg!=q:
                payload=msg[:-len(q)].split('\n',1)[1][:-2]
                assert r98.prefixed(tok,t,q,[payload])[0]==msg
            assert not risk or msg==q
            assert name not in seen and (name!='T5/NO_ROUTING' or msg==q)
            seen[name]=[r98.dig(ids),meta]
            tally[name.split('/')[0]]+=1
            tally['raw']+=int(q==msg)
            tally['partial']+=int(meta['visible']<meta['proposed'])
        trace=projection.project(tok,t,q,m,ask,emit)
        if group=='56':
            assert [r98.dig(v) for v in (draft,seen,trace)]==rec['control'],i
        else:
            assert list(seen)==['T8/5','T8/0','T8/1'] and len(draft)<=6
            assert len(trace['T8/5']['history'])<=5
            tally[trace['T8/5']['stop']]+=1
        hashes.append(r98.dig([i,draft,seen,trace]))
    assert dict(tally)==cfg['counts'] and peak==cfg['peak_draft'],(tally,peak)
    if group=='8':assert r98.dig(hashes)==cfg['control_hash']
    return dict(counts=dict(tally),peak=peak,rows=len(rows),digest=r98.dig(hashes),calls=0)
def safe(out):
    assert not any(list(d.glob('STOP*')) or (d/'CANCEL').exists() for d in (ROOT,ROOT/'results',out))
    assert shutil.disk_usage(ROOT).free>5*2**30
def query(gpu,key):
    return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-'+key,'--format=csv,noheader,nounits'],text=True).strip()
def card(gpu,initial):
    ids=set(query(gpu,'compute-apps=pid').split())
    if initial:assert not ids,'GPU occupied'
    else:assert ids<={str(os.getpid())},'GPU shared'
    values=query(gpu,'gpu=uuid,memory.free,utilization.gpu,temperature.gpu,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown').split(', ')
    u,free,util,temp,sw,hw=values
    assert u==gpu and {sw,hw}<={'Active','Not Active'}
    ok=sw==hw=='Not Active'
    if initial:assert ok and int(free)>=23000 and int(util)<=5 and int(temp)<80,values
    return int(temp),ok
class Guard:
    def __init__(self,model,gpu,out):
        self.model=model;self.gpu=gpu;self.out=out;self.device=model.device;self.n=0
    def before_intent(self):
        safe(self.out)
        temp,ok=card(self.gpu,False)
        if not ok or temp>=88:
            print('COOLING',temp)
            for _ in range(60):
                time.sleep(3)
                safe(self.out)
                temp,ok=card(self.gpu,False)
                if ok and temp<=78:break
            else:raise RuntimeError('thermal hold')
    def generate(self,*args,**kwargs):
        z=self.model.generate(*args,**kwargs)
        self.n+=1
        if self.n%5==0:print('CALLS',self.n,time.time())
        return z
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','pre','run','verify','pack'])
    p.add_argument('group',choices=['56','8'])
    p.add_argument('--model',type=Path)
    args=p.parse_args()
    group=args.group;mode=args.mode
    artifact=check()
    cfg,rows,data=load(group)
    spec=cfg[group]
    base=ROOT/'results';out=base/('table'+group)
    print('BLIND',group,len(rows),'views',spec['views'],'max calls',spec['max_calls'])
    if mode=='check':return
    import fcntl
    base.mkdir(mode=0o700,exist_ok=True)
    def lock(n):
        f=(base/(n+'.lock')).open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return f
    lease=lock('table'+group)
    safe(out)
    if mode=='pack':
        import tarfile
        receipt=read(out/'receipt.json')
        assert receipt['artifact']==artifact and receipt['group']==group
        assert receipt['files']==inventory(out)
        archive=base/('return-'+group+'.tar.gz')
        with tarfile.open(archive,'x:gz') as tar:
            for n in [*receipt['files'],'receipt.json']:tar.add(out/n,arcname=out.name+'/'+n,recursive=False)
        print('RETURN',archive,sha(archive));return
    assert args.model and args.model.is_dir(),'--model must point to the local model'
    assert os.environ.get('PYTHONHASHSEED')=='42' and os.environ.get('HF_HUB_OFFLINE')=='1','Use bash go.sh'
    if mode!='run':os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if mode in ('pre','run'):assert not out.exists(),'Existing run: do not overwrite or repeat'
    versions={n:importlib.metadata.version(n) for n in cfg['versions']}
    assert {n:v.split('+')[0] for n,v in versions.items()}==cfg['versions'],versions
    for n,h in cfg['weights'].items():
        assert sha(args.model/n)==h,'Wrong model file: '+n
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    control=base/('pre-'+group+'.json')
    expected=dict(artifact=artifact,versions=versions,group=group,python=platform.python_version())
    if mode=='pre':
        res=preflight(tok,rows,data,group,spec)
        record=dict(expected,checks=res)
        if not control.exists():save(control,record)
        assert read(control)==record
        print('PRE_OK',res);return
    proof=read(control)
    assert proof==dict(expected,checks=proof['checks']) and proof['checks']['counts']==spec['counts']
    assert proof['checks']['rows']==len(rows) and proof['checks']['calls']==0
    common=dict(spec,**expected,control=sha(control),peak_limit=cfg['peak_limit'],r98=cfg['r98'],
                evaluator=cfg['evaluator'],targets_read=False,official=False,replication=True)
    if mode=='verify':
        plan=read(out/'plan.json')
        assert plan==dict(common,device=plan['device']) and not (out/'receipt.json').exists()
        res=ledger.replay(out,tok,rows,plan)
        assert res==read(out/'complete.json')
        dev=read(out/'resources.json')
        assert dev['peak']<plan['peak_limit'] and dev['calls']==res['cost']['calls']
        safe(out)
        save(out/'receipt.json',dict(artifact=artifact,group=group,files=inventory(out),cost=res['cost'],protocol=res['protocol']))
        print('VERIFIED',group,res['cost']);return
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert re.fullmatch(r'GPU-[a-fA-F0-9-]{36}',gpu),'Select one physical GPU UUID'
    glock=lock(gpu)
    assert shutil.disk_usage(ROOT).free>9*2**30
    card(gpu,True);time.sleep(3);card(gpu,True)
    import torch
    from transformers import AutoModelForCausalLM
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    device=dict(uuid=gpu,name=torch.cuda.get_device_name(0),cuda=torch.version.cuda)
    plan=dict(common,device=device)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True,
           trust_remote_code=False,use_safetensors=True,device_map={'':'cuda:0'},low_cpu_mem_usage=True).eval()
    gen=model.generation_config
    assert model.dtype==torch.bfloat16 and model.config.max_position_embeddings==8192
    assert gen.do_sample and gen.temperature==.6 and gen.top_p==.9 and gen.eos_token_id==[128001,128009]
    guard=Guard(model,gpu,out)
    guard.before_intent()
    out.mkdir(mode=0o700)
    try:
        save(out/'plan.json',plan)
        save(out/'control.json',proof)
        save(out/'admission.json',dict(protocol=r98.dig(plan),pid=os.getpid(),start=time.time()))
        res=ledger.replay(out,tok,rows,plan,SimpleNamespace(model=guard,tokenizer=tok))
        assert guard.n==res['cost']['calls'] and check()==artifact
        safe(out)
        save(out/'resources.json',dict(peak=torch.cuda.max_memory_reserved(),calls=guard.n,end=time.time()))
        save(out/'complete.json',res)
        print('COMPLETE',res['cost'])
    except BaseException as exc:
        save(out/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
        raise
    os.execve(sys.executable,[sys.executable,'-B','-u',str(ROOT/'run.py'),'verify',group,'--model',str(args.model)],
              dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
def inventory(out):
    names=['plan.json','control.json','admission.json','events.jsonl','views.jsonl','resources.json','complete.json']
    assert {p.name for p in out.iterdir()}-{'receipt.json'}==set(names)
    for n in names:assert not (out/n).is_symlink()
    assert read(out/'admission.json')['protocol']==r98.dig(read(out/'plan.json'))
    assert sha(out/'control.json')==read(out/'plan.json')['control']
    return {n:sha(out/n) for n in names}
if __name__=='__main__':main()
