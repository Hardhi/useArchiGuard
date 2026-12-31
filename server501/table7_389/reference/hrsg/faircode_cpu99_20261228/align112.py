"""RQ2 blind preflight and final-request checks. Uses no predictions, ratings or model."""
import os,sys,json,hashlib,re,fcntl
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
F=D.parent/'rq2_r98_baselines_20261228'
R=D.parent/'rq2_r90_native_codegen_20261228'
A=D.parent/'rq2_r90_adapted_20261228'
U=D.parent/'faircode_r90_ccb_advanced_20261228'/'eval_all_end_to_end.py.upstream'
PH='5184b6dbbe78a24764b71f6a850d708d5d3e25db1763f23e187fedf6e4263d4b'
UP='95a2b54606bf899a91704c19f82444ba16ebc61b9f889fd03be4f6c426702e7d'
RH='604b207521700109dd2845a83a045dd1186c1ce42c9f3dcbedc3ad720f5f3e8f'
def raw(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    assert p.resolve()==p
    return raw(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def dig(x):return raw(dump(x).encode())
def save(p,x):
    with p.open('x') as f:
        f.write(dump(x)+'\n');f.flush();os.fsync(f.fileno())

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

def protocol():
    doc=read(F/'protocol.json');assert dig(doc)==PH and sha(U)==UP and not doc['targets_read']
    a=doc['methods'];native=a['AdvancedCritique']
    assert sha(F/'run98.py')==doc['source']['run98.py'] and sha(R/'native90.py')==native['script']
    assert sha(R/'codegen_blind.jsonl')==native['inputs_sha256']
    assert native['max_new_tokens']==2048 and native['single_sample'] and not native['extra_execution']
    for arm in ('CodeJudge','CheckEval','MAD'):
        x=a[arm]
        assert x['defaults']==native['generation_defaults'] and x['model']==native['model_manifest']
        assert x['no_retries'] and x['max_executions']==0 and x['max_context']==8192
        assert sha(A/'adapt90.py')==x['runner'] and sha(R/'inputs_manifest.json')==x['bindings']['inputs_manifest.json']
        assert 'Per-index seed 42+index' in x['scoring'] and 'Original coarse parser' in x['scoring']
    cfg=native['generation_defaults']
    assert cfg['do_sample'] and cfg['temperature']==.6 and cfg['top_p']==.9 and cfg['eos_token_id']==[128001,128009]
    z=A/'render01'
    assert sha(z/'receipt.json')==RH and sha(z/'complete.json')==read(z/'receipt.json')['complete']
    assert all(sha(z/k)==v for k,v in read(z/'complete.json')['files'].items())
    return dict(script=sha(Path(__file__)),r98=PH,shared_render=RH,evaluator=UP,model=native['model_manifest'],
        objective='Official Advanced comprehensive MSE; MAE, SER(abs error >=4) secondary. No letter conversion, cap, or special retry. Keep native RNG separate.',
        limits='Blind input and metadata only. Real FAIR-Code requests, note provenance, raw token replay, official parser positions and permissions still require independent verification. Not an admission or performance test.')

def audit():
    rows=[];long=[];c=Counter()
    tags=read(R/'inputs_manifest.json')
    render=read(A/'render01'/'ledger.json')
    assert dig(tags)==read(F/'protocol.json')['methods']['AdvancedCritique']['manifest']
    with (R/'codegen_blind.jsonl').open() as f:
        for i,(line,t,s) in enumerate(zip(f,tags,render,strict=True)):
            x=json.loads(line);assert set(x)=={'source','question'}
            q=x['question'];a=q.partition('--- Start of Question ---')[0]
            b=q.split('--- Start of Evaluation Problems ---')[1]
            body,sep,post=b.partition('--- End of Evaluation Problems ---')
            assert sep and re.findall(r'(?m)^\s*(10|[1-9])\.',body)==list(map(str,range(1,11)))
            inst=a+'\n'+post
            assert all(re.search(p,inst,re.I) for p in (r'\bComprehensive Score\s*:',r'\binteger\b',r'\b1\s*(?:to|-|through|~)\s*10\b'))
            assert not re.search(r'\bA\s*(?:to|-|through|~)\s*J\b|ABCDEFGHIJ|A\s*[,/]\s*B\s*[,/]\s*C|A\s*[=:]\s*1\s*[,;]\s*B',inst,re.I)
            spec=contract(t)
            assert i==s['index']==t['index'] and s['seed']==spec['seed'] and x['source']==t['source']
            assert 0<s['added']<=spec['max_notes'] and s['tokens']==s['added']+t['input_tokens']
            if check_request(spec,spec,q,q,t['input_tokens']):long.append(i)
            c[t['source']]+=1;rows.append(spec)
    assert len({r['prompt_sha256'] for r in rows})==len(rows)==3200
    assert long==[2889,2931,3000] and len(c)==4 and set(c.values())=={800}
    return rows,dict(n=len(rows),sources=c,ten_checks=len(rows),integer_scale_and_comprehensive=len(rows),
        letter_contract_hits=0,render_and_seed_checked=len(rows),long=long,negative_controls=selftest())

def main():
    assert __debug__ and D.name=='faircode_cpu99_20261228' and D.owner()=='jh' and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    os.umask(0o077);os.nice(8)
    lock=(D/'cpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=sys.argv[1];out=D/'align112';p=protocol();h=dig(p)
    if m=='check':
        assert not os.path.lexists(out)
        print('CHECK',h,audit()[1]);return
    assert m in ('run','verify') and h==sys.argv[2]
    if m=='run':assert not os.path.lexists(out)
    ledger,stats=audit()
    data={'protocol.json':p,'ledger.json':ledger,'summary.json':stats}
    assert protocol()==p
    if m=='run':
        out.mkdir(mode=0o700)
        for n,v in data.items():save(out/n,v)
    assert all(read(out/n)==v for n,v in data.items())
    c=dict(files={n:sha(out/n) for n in data},protocol=h,targets_read=False,calls=0,executions=0)
    if m=='run':save(out/'complete.json',c)
    assert read(out/'complete.json')==c
    receipt=dict(complete=sha(out/'complete.json'))
    if m=='run':save(out/'receipt.json',receipt)
    assert read(out/'receipt.json')==receipt
    print(m,sha(out/'receipt.json'),stats)
if __name__=='__main__':main()
