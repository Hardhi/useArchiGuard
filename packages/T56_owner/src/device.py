"""One allocated physical card per shard, no background scheduling or shared use."""
import os,subprocess,time,re,shutil,platform,importlib.metadata,sys
from contextlib import contextmanager
from pathlib import Path
from split5 import ROOT,BASE,sha
from journal import CoolPause

def safe():
    assert all(not any(d.glob('STOP*')) and not (d/'CANCEL').exists() for d in (ROOT,BASE))
    assert shutil.disk_usage(ROOT).free>5*2**30,'disk safety limit'

@contextmanager
def lock(path):
    import fcntl
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def query(gpu,fields):
    return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-'+fields,
        '--format=csv,noheader,nounits'],text=True,timeout=20).strip()
def devices(selection):
    selected=[s.strip() for s in selection.split(',')]
    assert len(selected)==5,'provide five allocated physical GPUs'
    def resolve(s):
        assert re.fullmatch(r'(?:[0-9]+|GPU-[a-fA-F0-9-]{36})',s)
        uid=query(s,'gpu=uuid')
        assert re.fullmatch('GPU-[a-fA-F0-9-]{36}',uid)
        return uid
    uuids=list(map(resolve,selected))
    assert len(set(uuids))==5,'duplicate GPU'
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        # With restricted/remapped devices fail closed rather than guessing the host mapping.
        allowed=[s.strip() for s in visible.split(',')]
        assert set(uuids)<=set(map(resolve,allowed)),'outside the process allocation'
    return uuids
def card(gpu,empty):
    fields='gpu=uuid,memory.total,memory.free,utilization.gpu,temperature.gpu,'
    tail='clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown'
    try:values=query(gpu,fields+tail)
    except subprocess.CalledProcessError:values=query(gpu,fields+tail.replace('throttle','event'))
    u,total,free,util,temp,sw,hw=[v.strip() for v in values.split(',')]
    jobs=set(query(gpu,'compute-apps=pid').split())
    assert u==gpu and {sw,hw}<={'Active','Not Active'},'temperature telemetry unavailable'
    assert not jobs if empty else jobs<={str(os.getpid())},'GPU not exclusive'
    cool=sw==hw=='Not Active'
    if empty:
        assert cool and int(temp)<80 and int(util)<=5 and int(free)>=23000,('GPU not ready',gpu,values)
    return dict(uuid=u,total=int(total),free=int(free),util=int(util),temp=int(temp),cool=cool)
def precheck(cards):
    safe()
    assert shutil.disk_usage(ROOT).free>10*2**30,'leave more than 10 GiB free to start'
    for gpu in cards:card(gpu,True)
    time.sleep(4)
    return [card(g,True) for g in cards]
def environment(model,cfg,full):
    assert sys.version_info>=(3,10) and not sys.flags.optimize
    assert all(os.environ.get(k)==v for k,v in dict(PYTHONHASHSEED='42',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1').items()),'use bash go.sh'
    versions={n:importlib.metadata.version(n) for n in cfg['versions']}
    assert {n:v.split('+')[0] for n,v in versions.items()}==cfg['versions'],versions
    assert model and model.is_absolute() and model.is_dir()
    assert not any((model/n).exists() for n in ('adapter_config.json','model.safetensors','chat_template.jinja','chat_templates'))
    for name,h in cfg['weights'].items():
        if full or not name.endswith('.safetensors'):assert sha(model/name)==h,'wrong model file '+name
    return dict(python=platform.python_version(),versions=versions)
def tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
class Guard:
    def __init__(self,model,gpu,limit):
        self.model=model;self.gpu=gpu;self.device=model.device;self.limit=limit;self.n=0;self.ready=False
    def before_intent(self):
        import torch
        safe()
        assert not self.ready and torch.cuda.max_memory_reserved()<self.limit
        v=card(self.gpu,False)
        if not v['cool'] or v['temp']>=88:
            print('COOLING',v['temp'],flush=True)
            for _ in range(60):
                time.sleep(3);safe()
                v=card(self.gpu,False)
                if v['cool'] and v['temp']<=78:break
            else:raise CoolPause('180s thermal hold before the next intent')
        self.ready=True
    def generate(self,*a,**kw):
        assert self.ready
        self.ready=False
        z=self.model.generate(*a,**kw);self.n+=1
        if self.n==1 or self.n%10==0:print('NEW_CALLS',self.n,time.time(),flush=True)
        return z
def model_load(path,gpu,limit):
    import torch
    from transformers import AutoModelForCausalLM
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==gpu
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0]>=8
    raw=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,device_map={'':'cuda:0'},low_cpu_mem_usage=True).eval()
    gen=raw.generation_config
    assert raw.dtype==torch.bfloat16 and not raw.training and raw.config.max_position_embeddings==8192
    assert gen.do_sample and gen.temperature==.6 and gen.top_p==.9 and gen.eos_token_id==[128001,128009]
    assert torch.cuda.max_memory_reserved()<limit
    return Guard(raw,gpu,limit),dict(name=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
                                  capability=list(torch.cuda.get_device_capability(0)))
