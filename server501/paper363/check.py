"""501 GPU1: blind development only. No official/evaluation data loader."""
import os,sys,json,hashlib,shutil,time
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
sys.path[:0]=[str(W),str(B),str(B/'redo96')]
import runner100 as hw
import run as rc
from faircode import r98,tables,structure
from inference import ledger
from common91 import sha,read,dig,save
assert __debug__ and W==hw.D/'paper363' and W.owner()=='user50101' and not W.stat().st_mode&0o077
G=hw.GPU[1]
D=W/'dev_routes.json'
OUT=W/'dev_blind'
KNOWN={'redo96/formal184/STOP.json':'d5fc73ba93f412a67b310871a8a1bc48567cae0817d21077f6ac44519d3909f4',
'redo96/scan317/part_000/STOP.json':'4dcb6bd75380971d308451afa2b1841d884b7bb574f0aad702027e324f0b2ef1',
'hrsg_paper334/frozen/STOP.json':'4e3b9cdffa418d341781bc633be52d0f4def7cf455925d1f2fd76a73db0402d7'}
def safe():
    assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==KNOWN
    assert not any(os.path.lexists(p/'CANCEL') for p in (W,B,OUT))
    assert shutil.disk_usage(W).free>5*2**30
def inputs():
    safe()
    assert sha(D)=='93e1e73b29035f7b095f2a7bdf886ef0b666429d81b2d8f40490eb0569601892'
    pack=read(D)
    assert sha(W/'project.py')==pack['prep']
    ref=pack['reference']
    assert ref['p']==dig(ref['doc'])=='904237c0844a6fb1f19948fad460c92153d300c4f0ada438d6775b624137a023'
    assert pack['pins']['return362/paper362']=='aed75a5bc1e348e04044d1156780cc1c3b6f1df4dcaa96d2972b740a0afab521'
    assert dig(read(W/'protocol.json'))==ref['doc']['r98']==r98.PH
    assert rc.project_files()==ref['doc']['code'] and structure.controls() and r98.selftest()==12
    cap=B/'capacity1'
    assert sha(cap/'receipt.json')==hw.CAP[1]
    capcfg=read(cap/'protocol.json')
    hw.verify(cap,dig(capcfg))
    assert capcfg['model']==hw.PINS and capcfg['versions']==hw.versions()
    assert capcfg['gpu']==G and capcfg['tokens']==8192 and read(cap/'summary.json')['peak']<22000*2**20
    assert all(sha(B/n)==h for n,h in capcfg['files'].items())
    assert all(sha(hw.M/n)==h for n,h in hw.PINS.items() if not n.endswith('safetensors'))
    assert read(hw.M/'generation_config.json')==read(W/'protocol.json')['methods']['AdvancedCritique']['generation_defaults']
    base={r['tag']['index']:r for r in hw.data()[0]}
    assert len(base)==547
    rows=[]
    for x in pack['rows']:
        v=x['route']
        assert set(v)<={'index','prompt','split','five','six'} and v['split']=='development'
        b=base[v['index']]
        tag,q=b['tag'],b['prompt']
        assert tag['prompt_sha256']==v['prompt']==r98.raw(q.encode()) and b['group']==x['group']
        rows.append((tag,q,v))
    idx=[t['index'] for t,q,v in rows]
    assert idx==sorted(set(idx)) and len(rows)==290
    assert [sum(k in v for t,q,v in rows) for k in ['five','six']]==[188,148]
    return rows,pack

def test(rows,pack):
    from collections import Counter
    tok=hw.tok_load()
    tally=Counter();peak=0
    for (t,q,m),rec in zip(rows,pack['rows'],strict=True):
        i=t['index']
        assert len(r98.ids(tok,q))==t['input_tokens']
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
    assert [tally[k] for k in ('T5','T6','T8','Direct')]==[1316,444,0,0]
    return dict(counts=dict(tally),peak_draft=peak,controls=290,device=G,model_calls=0,labels=False,
                dev=sha(D),source=sha(Path(__file__)),versions=hw.versions())
if __name__=='__main__':
    assert sys.argv[1:]==['pre'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    lease=hw.lock('paper363/check.lock')
    assert not OUT.exists() and not (W/'control.json').exists()
    print('INPUTS');rows,pack=inputs();print('BOUND',len(rows))
    res=test(rows,pack);safe()
    save(W/'control.json',res)
    print('CHECKED',res,sha(W/'control.json'))
