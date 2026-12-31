"""Advanced Critique Code Generation. Input-only generation; no access to ratings."""
import os, sys, time, json, hashlib, math, shutil
from collections import Counter
from pathlib import Path
from importlib import metadata
D = Path(__file__).resolve().parent
B = D.parent
O = D/'live01'
S = B/'faircode_r89_stability_dev_20261228'
E = B/'faircode_v66_dev_20261224'
M = B.parent/'model/Meta-Llama-3-8B-Instruct'
GPU = 'GPU-16b75f33-4575-6608-9365-ed95ecc8b08e'
MODEL = 'ada35c4112d5ce7060b38942d4e7a195add9e9774aa6a12e4cd60ead777d4ed9'
MAX_NEW = 2048
MAX_CTX = 8192
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def raw(s):
    return hashlib.sha256(s.encode()).hexdigest()
def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
def digest(x): return raw(dump(x))
def read(p): return json.loads(p.read_bytes())
def log(f,x):
    f.write(dump(x)+'\n');f.flush();os.fsync(f.fileno())
def save(p,x):
    with p.open('x',encoding='utf8') as f:log(f,x)
assert __debug__ and D==Path('/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/rq2_r90_native_codegen_20261228')
assert os.getuid()==D.stat().st_uid==B.stat().st_uid and B.owner()=='jh'
os.umask(0o077)
assert all(os.environ[k]==v for k,v in dict(CUDA_VISIBLE_DEVICES=GPU,PYTHONHASHSEED='42',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1').items())
pins={
 D/'codegen_blind.jsonl':'ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365',
 E/'engine66.py':'52140c3ac38716d16febe51c49516d66f483c08b495b472cc3d20c843434644e',
 E/'common66.py':'b751c9677baf9da9ddf8fdf9a92358c1c2bae8d0282fb9e63add5cd04f54467d',
 E/'bridge66.py':'acc6c8d4f26927738ede95d817c108b6f64e066c230c96c506c615b7d66c8391',
 S/'guards89.py':'722075e36c61f7374149912efbb0c4a9fa7a17cc53b05edcd53b8581488006dd',
 S/'pins.json':'77841bd7f82c78aa13ab5f9dd54c3aa9321ba8c727d98a10bfb5e021c6388d5b',
 S/'done.json':'703090c7b607a58fcb50c3b3e1afb80e6e5bd47841d572495d869f41892603cf',
 B/'faircode_r90_ccb_advanced_20261228/infer_qwen.py.upstream':'5ea225f7bc525234b4132c6a69d69a87bf9e06a336c8affbc594282470026f19',
 B/'faircode_r90_ccb_advanced_20261228/eval_all_end_to_end.py.upstream':'95a2b54606bf899a91704c19f82444ba16ebc61b9f889fd03be4f6c426702e7d'}
def integrity():
    for path,want in pins.items():assert path.resolve()==path and sha(path)==want,path
integrity()
sys.path[:0]=[str(S),str(E)]
import guards89 as g
import engine66 as engine
assert engine.MODEL==MODEL and engine.GPU==g.GPU==GPU
def prior(full):
    assert not os.path.lexists(S/'live01') and not list(D.rglob('STOP.json'))
    g.check_sources(read(S/'pins.json')['files'])
    old=read(S/'done.json')
    for i,name in enumerate(g.NAMES):
        files=g.check_result(i) if i else (g.rq2(True) if full else [g.F/'complete.json',g.W/'verified01.json'])
        for p in files:assert sha(p)==old[name][p.name]
    assert not list(g.F.rglob('STOP.json'))

def messages(q):
    return [{'role':'system','content':'you are a helpful assistant'},{'role':'user','content':q}]
def encode(t,q):
    s=t.apply_chat_template(messages(q),tokenize=False,add_generation_prompt=True)
    return t([s],return_tensors='pt')
def prepare():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(str(M),trust_remote_code=False,local_files_only=True)
    records=[];sources=Counter();ids=set();total=0
    with (D/'codegen_blind.jsonl').open(encoding='utf8') as f:
        for i,line in enumerate(f):
            row=json.loads(line);assert set(row)=={'source','question'}
            q=row['question'];k=raw(q)
            assert k not in ids and 'comprehensive score' in q.lower() and 'is_assistant_correct' not in q.lower()
            x=encode(t,q).input_ids[0].tolist();n=len(x)
            assert 0<n<MAX_CTX
            sources[row['source']]+=1;ids.add(k);total+=n
            records.append((dict(index=i,source=row['source'],prompt_sha256=k,input_tokens=n,encoded=digest(x)),q))
    assert len(records)==3200 and sources=={s:800 for s in ('mbpp','codeforce','live-code-bench','debug')}
    cfg=dict(name='Advanced Critique / published run prompts / Code Generation only',source_counts=dict(sources),
        upstream='m-a-p/CodeCriticBench@90865cf974568545d20ba089fc5ae6b7006cc6af : archived Advanced prompt field, original order',
        code=digest({str(p.relative_to(B)):v for p,v in pins.items()}),script=sha(Path(__file__)),
        inputs_sha256=pins[D/'codegen_blind.jsonl'],manifest=digest([p for p,q in records]),
        model='Meta-Llama-3-8B-Instruct',model_manifest=MODEL,gpu=GPU,seed=42,
        generation_config_sha256=sha(M/'generation_config.json'),generation_defaults=read(M/'generation_config.json'),
        versions={k:metadata.version(k) for k in ('torch','transformers','tokenizers','accelerate')},
        instruction='you are a helpful assistant',single_sample=True,raw_text=True,extra_execution=False,
        evaluation='author _eval_advanced_coarse on matching official CodeGen prompts, separate after freeze; predictions only',
        max_calls=3200,max_input_tokens=total,max_generated_tokens=MAX_NEW*3200,max_new_tokens=MAX_NEW,
        max_context=MAX_CTX,short_room=[p['index'] for p,q in records if p['input_tokens']+MAX_NEW>MAX_CTX],
        long_input_policy='Never truncate input. Stop entire run if no EOS when native context reached before 2048.',
        peak_limit=47*1024**3,no_retries=True,targets_read=False)
    print('BIND',digest(cfg),'inputs',total,'short_room',cfg['short_room'],'max',max(p['input_tokens'] for p,q in records))
    return t,records,cfg

def validate(z,p,t):
    assert set(z)=={'ids','generated','output_tokens','eos','elapsed'}
    seq=z['ids'];n=len(seq);assert n==z['output_tokens'] and 0<n<=MAX_NEW and n+p['input_tokens']<=MAX_CTX
    assert all(isinstance(x,int) and 0<=x<128256 for x in seq)
    assert not any(x in (128001,128009) for x in seq[:-1])
    assert z['eos']==(seq[-1] in (128001,128009)) and (z['eos'] or n==MAX_NEW)
    assert z['generated']==t.decode(seq,skip_special_tokens=True)
    assert math.isfinite(z['elapsed']) and z['elapsed']>=0

def generate(m,q,p):
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    class StopAtNativeWindow(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            return input_ids.shape[1]>=MAX_CTX
    encoded=encode(m.tokenizer,q).to(m.model.device)
    assert digest(encoded.input_ids[0].tolist())==p['encoded']
    kw={}
    if p['input_tokens']+MAX_NEW>MAX_CTX:kw['stopping_criteria']=StoppingCriteriaList([StopAtNativeWindow()])
    start=time.monotonic()
    with torch.inference_mode():
        out=m.model.generate(**encoded,max_new_tokens=MAX_NEW,**kw)
    seq=out[0,p['input_tokens']:].cpu().tolist()
    return dict(ids=seq,output_tokens=len(seq),eos=seq[-1] in (128001,128009),
                generated=m.tokenizer.batch_decode([seq],skip_special_tokens=True)[0],elapsed=time.monotonic()-start)

def trial(t,records,cfg,model=None):
    cost=Counter();ph=digest(cfg)
    if model:import torch
    mode='x' if model else 'r'
    with (O/'ledger.jsonl').open(mode,encoding='utf8') as ledger,(O/'predictions.jsonl').open(mode,encoding='utf8') as dst:
        for p,q in records:
            tag=dict(protocol=ph,**p)
            intent=dict(tag,status='intent')
            assert cost['calls']==p['index']<cfg['max_calls']
            if model:
                if p['index']%20==0:
                    snap=engine._idle_gpu(GPU)
                    assert all(x['pid']==os.getpid() for x in snap['compute_apps'])
                    print('DONE',p['index'],'/ 3200',dict(cost),'peak',torch.cuda.max_memory_reserved())
                log(ledger,intent)
                z=generate(model,q,p)
                log(ledger,dict(tag,status='done',event=z))
                assert torch.cuda.max_memory_reserved()<cfg['peak_limit']
            else:
                assert json.loads(next(ledger))==intent
                done=json.loads(next(ledger));z=done['event']
                assert done==dict(tag,status='done',event=z)
            validate(z,p,t)
            prediction=dict(tag,generated=z['generated'],generated_tokens=z['output_tokens'],eos=z['eos'])
            if model:log(dst,prediction)
            else:assert json.loads(next(dst))==prediction
            cost.update(calls=1,input_tokens=p['input_tokens'],generated_tokens=z['output_tokens'],reached_2048=int(not z['eos']))
            assert cost['input_tokens']<=cfg['max_input_tokens'] and cost['generated_tokens']<=cfg['max_generated_tokens']
        if not model:assert next(ledger,None) is None and next(dst,None) is None
    assert cost['calls']==3200 and cost['input_tokens']==cfg['max_input_tokens']
    return dict(cost)
def main():
    mode=sys.argv[1];assert mode in ['freeze','run','verify']
    if mode!='verify':assert not os.path.lexists(O)
    prior(mode=='run')
    t,records,cfg=prepare()
    ph=digest(cfg)
    if mode=='freeze':
        assert not (D/'protocol.json').exists()
        save(D/'inputs_manifest.json',[p for p,q in records])
        save(D/'protocol.json',cfg)
        print('FROZEN',sha(D/'protocol.json'),sha(D/'inputs_manifest.json'));return
    assert ph==sys.argv[2] and read(D/'protocol.json')==cfg and read(D/'inputs_manifest.json')==[p for p,q in records]
    files=['protocol.json','admission.json','predictions.jsonl','ledger.jsonl']
    if mode=='run':
        assert not os.path.lexists(O) and shutil.disk_usage(D).free>5*1024**3
        idle=g.idle()
        locks,factory,adm=engine.admit()
        assert locks and adm['model']==MODEL and adm['pid']==os.getpid()
        O.mkdir(mode=0o700)
        try:
            save(O/'protocol.json',cfg)
            import torch
            m=factory()
            assert m.max_context==MAX_CTX and str(m.model.dtype)=='torch.bfloat16'
            assert torch.cuda.max_memory_reserved()<cfg['peak_limit']
            gen=m.model.generation_config
            assert all(getattr(gen,k)==cfg['generation_defaults'][k] for k in ('temperature','top_p','do_sample','eos_token_id'))
            torch.manual_seed(42)
            save(O/'admission.json',dict(adm,idle=idle,model_defaults=gen.to_dict(),seed=42))
            cost=trial(t,records,cfg,m)
            integrity()
            assert cost==trial(t,records,cfg)
            save(O/'complete.json',dict(protocol=ph,targets_read=False,cost=cost,peak=torch.cuda.max_memory_reserved(),
                 files={n:sha(O/n) for n in files}))
            save(O/'receipt.json',dict(complete=sha(O/'complete.json'),predictions=sha(O/'predictions.jsonl')))
        except BaseException as ex:
            save(O/'STOP.json',dict(error=type(ex).__name__,timestamp=time.time(),pid=os.getpid()))
            raise
    else:
        cc=read(O/'complete.json')
        assert not cc['targets_read'] and cc['protocol']==ph and cc['peak']<cfg['peak_limit']
        assert cc['files']=={n:sha(O/n) for n in files} and read(O/'protocol.json')==cfg
        assert read(O/'receipt.json')==dict(complete=sha(O/'complete.json'),predictions=sha(O/'predictions.jsonl'))
        assert cc['cost']==trial(t,records,cfg)
    print('OK',mode,sha(O/'receipt.json'))
if __name__=='__main__':main()
