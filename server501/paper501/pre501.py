"""501 T5/T6 only; same frozen projections and scoring as original direct plan."""
import os,sys,json,time,shutil,subprocess
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
S=B/'paper363'
sys.path[:0]=[str(S),str(B),str(B/'redo96')]
import check310 as compat
from check310 import c,hw,sha,ledger,rc,save
from check import G,read,dig,r98,tables,structure
assert __debug__ and W==hw.D/'paper501' and W.owner()=='user50101' and not W.stat().st_mode&0o077
D=W/'routes.json'
O=W/'heldout'
REF='3b2e1ac776c42bbd08f93e1bfe452b68bc79760d3aa3414b67b2a913df13a060'
EXPECTED='bda09228cf4cb77e81dfdad91201aaaf8fe8868fb511f1c764d170964d259187'
KNOWN=dict(c.KNOWN)
KNOWN['paper363/dev_blind/STOP.json']='e256d6d7d4ba68eccb1ebd14af1083d5e39f12f7ad41e080363ad6f746a15a23'
def safe():
    assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==KNOWN
    assert not any(os.path.lexists(p/'CANCEL') for p in (W,B,O))
    assert shutil.disk_usage(W).free>5*2**30
def inputs():
    safe()
    assert sha(D)==EXPECTED
    pack=read(D);ref=pack['reference']
    assert dig(ref)==REF and sha(W/'export501.py')==pack['exporter']
    assert pack['cancel']=='14790233b966933bacd7b730177e9c298fc2b338df9268a7191cdb48c5f608bc'
    assert rc.project_files()==ref['code'] and structure.controls() and r98.selftest()==12
    assert sha(S/'blind.plan.json')=='f13e6c61adfae5d947ecc1dcee33370e9f348e3a21dcdd3bc0d6769c73b159c5'
    parent=read(S/'blind.plan.json')
    assert all(sha(B/n)==h for n,h in parent['files'].items())
    assert hw.PINS==parent['weights'] and hw.versions()==parent['versions']
    assert G==parent['device']==hw.GPU[1] and sha(B/'capacity1/receipt.json')==hw.CAP[1]
    cap=B/'capacity1';cfg=read(cap/'protocol.json')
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
    idx=[x['route']['index'] for x in pack['rows']]
    assert len(tags)==3200 and idx==sorted(set(idx)) and len(idx)==1480 and dig(idx)==ref['ordered']
    assert not set(idx).intersection(x['route']['index'] for x in read(S/'dev_routes.json')['rows'])
    wanted=set(idx);rows=[]
    with (root/'codegen_blind.jsonl').open() as f:
        for i,(t,ln) in enumerate(zip(tags,f,strict=True)):
            if i not in wanted:continue
            x=json.loads(ln);q=x['question'];v=pack['rows'][len(rows)]['route']
            assert t['index']==v['index']==i and x['source']==t['source'] and v['split']=='evaluation'
            assert r98.raw(q.encode())==t['prompt_sha256']==v['prompt'] and set(v)<={'index','prompt','five','six','split'}
            rows.append((t,q,v))
    assert [sum(k in v for t,q,v in rows) for k in ['five','six']]==[1126,652]
    return rows,pack
def test(rows,pack):
    from collections import Counter
    tok=hw.tok_load()
    tally=Counter();peak=0
    for (t,q,m),rec in zip(rows,pack['rows'],strict=True):
        i=t['index']
        assert len(r98.ids(tok,q))==t['input_tokens']
        if len(tally) and tally['T5']%700==0:print('CONTROL',i,flush=True)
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
            assert (name not in ('Direct','T5/NO_ROUTING')) or msg==q
            seen[name]=[dig(encoded),meta]
            tally[name.split('/')[0]]+=1
            tally['raw']+=int(q==msg)
            tally['partial']+=int(meta['visible']<meta['proposed'])
        trace=tables.project(tok,t,q,m,ask,emit)
        assert [dig(draft),dig(seen),dig(trace)]==rec['control'],('input disagreement',i)
    assert [tally[k] for k in ('T5','T6','T8','Direct')]==[7882,1956,0,0]
    return dict(counts=dict(tally),peak_draft=peak,controls=1480,device=G,model_calls=0,labels=False,
                dev=sha(D),source=sha(Path(__file__)),versions=hw.versions())

if __name__=='__main__':
    assert sys.argv[1:]==['pre'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    lease=hw.lock('paper501/pre.lock')
    assert not O.exists() and not (W/'control.json').exists()
    rows,pack=inputs()
    print('BOUND',len(rows),flush=True)
    result=test(rows,pack)
    safe()
    save(W/'control.json',result)
    print('PASSED',result,sha(W/'control.json'))
