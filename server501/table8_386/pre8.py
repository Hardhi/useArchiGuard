"""Independent R386 T8 only. Immutable RC1 projection, no T3 results, no labels."""
import os,sys,json,time,shutil,subprocess
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
S=B/'paper363'
sys.path[:0]=[str(S),str(B),str(B/'redo96')]
import check310 as compat
from check310 import c,hw,sha,ledger,rc,save
from check import read,dig,r98,tables,structure
G=hw.GPU[0]
assert __debug__ and W==hw.D/'table8_386' and W.owner()=='user50101' and not W.stat().st_mode&0o077
D=W/'routes8.json'
O=W/'depth'
EXPECTED='70077b73b4f461f1e6fee86afe041732f8e1cdeb6d5f960068173e175aa8904e'
KNOWN=dict(c.KNOWN)
KNOWN['paper363/dev_blind/STOP.json']='e256d6d7d4ba68eccb1ebd14af1083d5e39f12f7ad41e080363ad6f746a15a23'
def safe():
    assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==KNOWN
    assert not any(os.path.lexists(p/'CANCEL') for p in (W,B,O))
    assert shutil.disk_usage(W).free>5*2**30
def inputs():
    safe()
    assert sha(D)==EXPECTED
    ref=read(D)
    assert ref['parent']=='7ec99be78d6fc025a0b00f3ace8929d293b284fb5dda1aa89ac52cddd51508f8'
    assert ref['exporter']==sha(W/'export8.py') and ref['evaluator']==r98.UP
    assert rc.project_files()==ref['code'] and structure.controls() and r98.selftest()==12
    assert sha(S/'blind.plan.json')=='f13e6c61adfae5d947ecc1dcee33370e9f348e3a21dcdd3bc0d6769c73b159c5'
    parent=read(S/'blind.plan.json')
    assert all(sha(B/n)==h for n,h in parent['files'].items())
    assert hw.PINS==parent['weights'] and hw.versions()==parent['versions']
    assert G==hw.GPU[0] and sha(B/'capacity0/receipt.json')==hw.CAP[0]
    cap=B/'capacity0';cfg=read(cap/'protocol.json')
    hw.verify(cap,dig(cfg))
    assert cfg['model']==hw.PINS and cfg['versions']==hw.versions() and cfg['tokens']==8192 and cfg['gpu']==G
    assert all(sha(B/n)==h for n,h in cfg['files'].items()) and read(cap/'summary.json')['peak']<22000*2**20
    assert dig(read(S/'protocol.json'))==ref['r98']==r98.PH
    params=read(S/'protocol.json')['methods']['AdvancedCritique']
    assert params['model_manifest']==ref['model'] and params['generation_defaults']==read(hw.M/'generation_config.json')
    assert all(sha(hw.M/n)==h for n,h in hw.PINS.items() if not n.endswith('safetensors'))
    root=B/'official_inputs'
    assert sha(root/'inputs_manifest.json')=='a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef'
    assert sha(root/'codegen_blind.jsonl')=='ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365'
    tags=read(root/'inputs_manifest.json')
    rows=[]
    requested=ref['rows']
    idx=[v['index'] for v in requested]
    assert len(tags)==3200 and idx==sorted(set(idx)) and len(idx)==3054
    assert dig(requested)=='7b3b18cdf3cb9a63277a9835746a734ac1d3c7708de3118dbdbefd5444cb4d6c'
    wanted=set(idx)
    with (root/'codegen_blind.jsonl').open() as f:
        for i,(t,line) in enumerate(zip(tags,f,strict=True)):
            if i not in wanted:continue
            x=json.loads(line);q=x['question'];v=requested[len(rows)]
            assert t['index']==v['index']==i and x['source']==t['source'] and v['paper_a'] is True
            assert r98.raw(q.encode())==t['prompt_sha256']==v['prompt']
            assert set(v)=={'index','prompt','main','paper_a'} and len(v['main'])==10
            rows.append((t,q,v))
    assert len(rows)==3054
    return rows,ref
def project(tok,t,q,m,ask,emit):
    # Only the ledger names change; T3 is the internal full-depth alias in RC1.
    def draft(arm,step,msg,lim):
        assert arm=='T3' and lim==128
        return ask('T8/5',step,msg,lim)
    def score(name,msg,meta):
        assert name in ('T3','T8/0','T8/1')
        return emit('T8/5' if name=='T3' else name,msg,meta)
    traces=tables.project(tok,t,q,m,draft,score)
    assert set(traces)=={'T3'}
    return {'T8/5':traces['T3']}
def test(rows,pack):
    from collections import Counter
    tok=hw.tok_load();hashes=[]
    tally=Counter();peak=0
    for (t,q,m),rec in zip(rows,pack['rows'],strict=True):
        i=t['index']
        assert len(r98.ids(tok,q))==t['input_tokens']
        if len(hashes)%250==0:print('CONTROL',i,flush=True)
        seen={};draft=[];stage={}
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
            ref=r98.contract(t)
            encoded=r98.ids(tok,msg)
            risk=r98.check_request(ref,r98.contract(t),q,msg,len(encoded))
            if msg!=q:
                payload=msg[:-len(q)].split('\n',1)[1][:-2]
                assert r98.prefixed(tok,t,q,[payload])[0]==msg
            assert not risk or msg==q
            assert name not in seen and name in ('T8/5','T8/0','T8/1')
            seen[name]=[dig(encoded),meta]
            tally[name.split('/')[0]]+=1
            tally['raw']+=int(q==msg)
            tally['partial']+=int(meta['visible']<meta['proposed'])
        trace=project(tok,t,q,m,ask,emit)
        assert list(seen)==['T8/5','T8/0','T8/1'] and len(draft)<=6
        assert len(trace['T8/5']['history'])<=5
        hashes.append(dig([i,draft,seen,trace]))
        tally[trace['T8/5']['stop']]+=1
    assert tally['T8']==9162 and peak<=8192
    return dict(counts=dict(tally),peak_draft=peak,controls=len(hashes),device=G,model_calls=0,labels=False,
                control_hash=dig(hashes),routes=sha(D),source=sha(Path(__file__)),versions=hw.versions())
if __name__=='__main__':
    assert sys.argv[1:]==['pre'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    lease=hw.lock('table8_386/pre.lock')
    assert not O.exists() and not (W/'control.json').exists()
    rows,pack=inputs()
    print('BOUND',len(rows),flush=True)
    result=test(rows,pack)
    safe()
    save(W/'control.json',result)
    print('PASSED',result,sha(W/'control.json'))
