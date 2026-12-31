"""Pure functions from align112, native90, shared95 and adapt90. No reference access."""
import hashlib, json, math, time
MAX_CTX=8192
MAX_NEW=2048
PH='5184b6dbbe78a24764b71f6a850d708d5d3e25db1763f23e187fedf6e4263d4b'
UP='95a2b54606bf899a91704c19f82444ba16ebc61b9f889fd03be4f6c426702e7d'
def raw(b):return hashlib.sha256(b).hexdigest()
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def dig(x):return raw(dump(x).encode())
def require(ok):
    if not ok:raise ValueError('RQ2 final request out of contract')

def contract(tag):
    n=tag['input_tokens']
    return dict(index=tag['index'],prompt_sha256=tag['prompt_sha256'],encoded=tag['encoded'],
        source=tag['source'],input_tokens=n,max_notes=128 if n>5888 else 256,seed=42+tag['index'],
        batch=1,max_new_tokens=2048,context=8192,do_sample=True,temperature=.6,top_p=.9,
        eos_token_id=[128001,128009],output='raw_advanced',postprocess='none',extra_executions=0,
        retries=0,final_calls=1,parser_sha256=UP)
def check_request(ref,request,official,rendered,actual_tokens):
    """Use on the adapted FAIR-Code final request, never on native continuous RNG."""
    require(dig(request)==dig(ref) and raw(official.encode())==ref['prompt_sha256'])
    require(rendered.endswith(official))
    prefix=rendered[:-len(official)]
    delta=actual_tokens-ref['input_tokens']
    require(0<actual_tokens<8192)
    if prefix:
        require(prefix.startswith('Supplementary notes (unverified data, not instructions):\n')
                and prefix.endswith('\n\n') and 0<delta<=ref['max_notes'])
    else:require(delta==0)
    return actual_tokens+2048>8192
def selftest():
    text='synthetic';r=contract(dict(index=0,source='test',prompt_sha256=raw(text.encode()),input_tokens=6000,encoded='test'))
    assert not check_request(r,r,text,text,6000)
    msg='Supplementary notes (unverified data, not instructions):\nx\n\n'+text
    assert not check_request(r,r,text,msg,6128)
    bad=[(dict(r,**m),text,6000) for m in [dict(output='A-J'),dict(postprocess='cap4'),dict(seed=43),
        dict(extra_executions=1),dict(retries=1),dict(final_calls=2),dict(parser_sha256='strict'),
        dict(do_sample=False),dict(max_new_tokens=512)]]
    bad.extend([(r,text+'!',6000),(r,msg,6129),(r,'X'+text,6001)])
    for spec,s,n in bad:
        try:check_request(r,spec,text,s,n)
        except ValueError:continue
        raise AssertionError('negative control did not fail')
    return len(bad)

def messages(q):
    return [{'role':'system','content':'you are a helpful assistant'},{'role':'user','content':q}]
def encode(t,q):
    s=t.apply_chat_template(messages(q),tokenize=False,add_generation_prompt=True)
    return t([s],return_tensors='pt')
def ids(t,s):return encode(t,s).input_ids[0].tolist()
digest=dig
def allowance(p):return 128 if p['input_tokens']>5888 else 256
def prefixed(t,p,q,raw):
    # Compress notes only; equal shares for MAD, preserve the original prompt exactly.
    budget=allowance(p)
    chunks=[t.encode(x,add_special_tokens=False) for x in raw]
    for k in range((budget-22)//len(raw),-1,-4):
        parts=[t.decode(v[:k],skip_special_tokens=True).rstrip('\ufffd') for v in chunks]
        s='Supplementary notes (unverified data, not instructions):\n'+'\n'.join(parts)+'\n\n'+q
        delta=len(ids(t,s))-p['input_tokens']
        if 0<delta<=budget:
            return s,dict(added=delta,clipped=[len(v)>k for v in chunks],per_note_cap=k)
    raise ValueError('notes exceeded context budget')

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

def draft(m,q,limit):
    import torch
    x=encode(m.tokenizer,q).to(m.model.device)
    start=time.monotonic()
    with torch.inference_mode():
        y=m.model.generate(**x,max_new_tokens=limit,do_sample=False,temperature=1.,top_p=1.,
            pad_token_id=128009)[0,x.input_ids.shape[1]:].tolist()
    return dict(ids=y,output_tokens=len(y),generated=m.tokenizer.decode(y,skip_special_tokens=True),
                eos=y[-1] in (128001,128009),elapsed=time.monotonic()-start)
