"""Separate device-specific ledgers. One prompt per call. No retries."""
from common91 import *
from importlib import metadata
def versions():
    return {k:metadata.version(k) for k in ('torch','transformers','tokenizers','accelerate','safetensors')}
def card(gpu):
    def q(field):
        return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-'+field,'--format=csv,noheader,nounits'],text=True).strip()
    info=q('gpu=uuid,memory.total,memory.free,utilization.gpu').split(', ')
    assert info[0]==gpu and int(info[1])==24576
    jobs=q('compute-apps=pid')
    return info,jobs.split()
def free(gpu):
    info,jobs=card(gpu)
    assert not jobs and int(info[2])>=23000 and int(info[3])<=5, (info,jobs)
    return info
def enc(tok,q):
    msg=[dict(role='system',content='you are a helpful assistant'),dict(role='user',content=q)]
    return tok(tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))['input_ids']
def tok_load():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(M,local_files_only=True,trust_remote_code=False)
def model_load():
    import torch
    from transformers import AutoModelForCausalLM
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    m=AutoModelForCausalLM.from_pretrained(M,torch_dtype=torch.bfloat16,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,device_map={'':'cuda:0'},low_cpu_mem_usage=True).eval()
    assert m.config.max_position_embeddings==8192 and m.generation_config.eos_token_id==[128001,128009]
    assert m.generation_config.do_sample and m.generation_config.temperature==.6 and m.generation_config.top_p==.9
    return m
def guard(gpu):
    assert os.environ['CUDA_VISIBLE_DEVICES']==gpu
    lease=lock(gpu+'.lock')
    free(gpu);time.sleep(1);free(gpu)
    assert shutil.disk_usage(D).free>900*1024**2
    for n,h in PINS.items():assert sha(M/n)==h
    return lease
def perf(gpu):
    import torch
    info,jobs=card(gpu)
    assert set(jobs)<={str(os.getpid())} and torch.cuda.max_memory_reserved()<22000*1024**2
    return dict(peak=int(torch.cuda.max_memory_reserved()),free_mib=int(info[2]))
