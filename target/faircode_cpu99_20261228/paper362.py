"""Target CPU only. Exercise projections on all real blind inputs with synthetic actions."""
import sys, os, json, hashlib, time
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
B=ROOT.parent
D=B/'faircode_cpu99_20261228'
sys.path[:0]=[str(ROOT),str(D)]
import frame189 as frame, static311 as src, run as system
from faircode import r98, controller as ctl, tables
from match134 import sha, read, key, dump
def config():
    frame.parent('bind359','347cd3683cfe55f7ebbd405947c57040844cf568ca8e9fc69cec4fa57793e768')
    assert sha(D/'bind359/ledger.json')=='cf36d8ced58036a4e616d4915e3983cb939a62d4791c5f092d5de22bbf285ca9'
    assert r98.PH==src.align.PH and r98.UP==src.align.UP
    return dict(paper=sha(D/'paper361/ledger.json'),r98=src.config(),code={str(p.relative_to(ROOT)):sha(p) for p in
        [Path(__file__),ROOT/'run.py',*sorted((ROOT/'inference').glob('*.py')),*sorted((ROOT/'faircode').glob('*.py'))]},
        controls=r98.selftest(),calls=0,executions=0,targets=False,synthetic_actions=True,admission=False)
def run():
    ids,pref=src.functions()
    tok=src.AutoTokenizer.from_pretrained(str(src.M),local_files_only=True,trust_remote_code=False)
    inputs={t['index']:v for scope in ('development','tables') for t,q,v in system.prepare(scope)[1]}
    assert len(inputs)==1770
    tags=read(src.R/'inputs_manifest.json')
    rows=[];tally=Counter();peak=0
    with (src.R/'codegen_blind.jsonl').open() as f:
        for i,(ln,t) in enumerate(zip(f,tags,strict=True)):
            if i not in inputs:continue
            m=inputs[i]
            x=json.loads(ln);q=x['question']
            assert x['source']==t['source'] and i==m['index']==t['index']
            assert src.align.contract(t)==r98.contract(t)
            assert key(dump(ids(tok,q)))==t['encoded']
            seen={};draft=[];stage={}
            def ask(arm,step,msg,lim):
                nonlocal peak
                n=len(ids(tok,msg))+lim
                peak=max(n,peak)
                assert n<=8192 and lim==128
                body=json.loads(msg.split('\n',1)[1])
                draft.append([arm,step,key(msg),n])
                if step=='lead':
                    s=body['open_slots'][0]
                    return s+' | distinguish boundary from usual case | inspect smallest input',False
                j=int(step[-1]);nxt=next(iter(body['next_slots']),'STOP')
                return f'A1 | boundary | {j} | {j+1} | check equality | {nxt}',False
            def emit(name,msg,meta):
                ref=src.align.contract(t)
                encoded=ids(tok,msg)
                risk=src.align.check_request(ref,r98.contract(t),q,msg,len(encoded))
                if msg!=q:
                    payload=msg[:-len(q)].split('\n',1)[1][:-2]
                    assert pref(tok,t,q,[payload])[0]==msg
                assert not risk or msg==q
                assert (name not in ('Direct','T5/NO_ROUTING')) or msg==q
                seen[name]=[key(dump(encoded)),meta]
                tally[name.split('/')[0]]+=1
                tally['raw']+=int(q==msg)
                tally['partial']+=int(meta['visible']<meta['proposed'])
            trace=tables.project(tok,t,q,m,ask,emit)
            tally.update(arms=len(trace),drafts=len(draft),unique_final=len({z[0] for z in seen.values()}))
            tally.update(a['stop'] for a in trace.values())
            rows.append([i,key(dump(draft)),key(dump(seen)),key(dump(trace))])
            if not i%200:print('ROWS',i+1)
    assert [tally[k] for k in ('T5','T6','T8','Direct')]==[9198,2400,0,0]
    print('COUNTS',dict(tally),peak)
    return rows,dict(counts=dict(tally),peak=peak,synthetic_actions=True,admission=False)
if __name__=='__main__':frame.job('paper362',config,run)
