"""Owner-side only. Never included in the handoff. No ground truth/score parsing."""
import sys, json, hashlib, argparse, os
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
B=ROOT.parent
sys.path.insert(0,str(B/'FAIRCode_v1_rc1'))
from faircode import r98, tables
from inference import ledger
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
PH='ddeb504b47edb0b670b9e2ba81e0cfb263dbfa4aacfd37d84527aa483356f566'
def frozen():
    parent=B/'paper501'
    continuation=B/'paper501_continue388'/'continuation.json'
    assert sha(continuation)=='6dbaf102176e4ca98a6782c84ecacf01ceb9b4d9203fd344f82a5c3113641a85'
    c=read(continuation)
    for n,h in c['frozen_parent'].items():
        p=ROOT/'private501'/Path(n).name
        if not p.is_file():p=parent/('formal.plan.json' if n=='heldout/plan.json' else Path(n).name)
        assert sha(p)==h,n
    plan=read(parent/'formal.plan.json')
    assert r98.dig(plan)==PH==c['original_protocol']
    for n,h in plan['code'].items():
        if n.startswith('faircode/') or n=='inference/ledger.py':
            assert sha(B/'FAIRCode_v1_rc1'/n)==h,n
    def bound(n):
        p=B/n
        assert sha(p)==plan['files'][n],n
        return p
    tags=read(bound('official_inputs/inputs_manifest.json'))
    lines=bound('official_inputs/codegen_blind.jsonl').read_bytes().splitlines()
    route=read(bound('paper501/routes.json'))['rows']
    assert len(tags)==len(lines)==3200 and len(route)==1480
    rows=[]
    for rec in route:
        m=rec['route'];i=m['index'];t=tags[i];x=json.loads(lines[i]);q=x['question']
        assert set(t)=={'index','encoded','source','input_tokens','prompt_sha256'}
        assert set(x)=={'source','question'} and t['source']==x['source']
        assert i==t['index'] and m['prompt']==t['prompt_sha256']==r98.raw(q.encode())
        assert m['split']=='evaluation' and set(rec)=={'route','control'}
        assert set(m)<={'five','six','split','index','prompt'}
        rows.append((t,q,m))
    assert r98.dig([[t,m] for t,q,m in rows])==plan['cohort']
    assert r98.dig([t['index'] for t,q,m in rows])==plan['ordered']
    assert read(ROOT/'private501'/'STOP.json')['error']=='RuntimeError'
    assert 'RuntimeError: thermal hold' in (ROOT/'private501'/'launch.log').read_text(encoding='utf8')
    return plan,c,rows,route

def tokenizer(plan):
    sys.path.insert(0,str(B.parent/'.review_python_deps'))
    from transformers import PreTrainedTokenizerFast
    path=B.parent/'ArchiGuard_R2_12_REGEX_ESCAPE_20260922'/'reference_tokenizer'
    for n in ['tokenizer.json','special_tokens_map.json','tokenizer_config.json']:
        assert sha(path/n)==plan['weights'][n]
    return PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True,trust_remote_code=False)

def boundary(plan,c,rows,tok):
    # Read only the frozen log via the exact original projection and hash chain.
    src=ROOT/'private501'
    cost=Counter()
    chain=PH
    partial=[]
    class Reached(Exception):pass
    with (src/'events.jsonl').open('rb') as ev,(src/'views.jsonl').open('rb') as vw:
        def expect(f,record):
            nonlocal chain
            record=dict(previous=chain,**record)
            assert next(f)==(r98.dump(record)+'\n').encode()
            chain=r98.dig(record)
        try:
            for tag,original,row in rows:
                cache={};results={};i=tag['index']
                def call(kind,msg,limit):
                    seed=42+i if kind=='final' else None
                    ids=r98.ids(tok,msg);key=(kind,seed,limit,r98.dig(ids))
                    if key in cache:
                        cost['cached']+=1
                        return cache[key]
                    req=dict(index=i,kind=kind,ordinal=cost['calls'],seed=seed,original=tag['prompt_sha256'],
                             encoded=key[-1],input_tokens=len(ids),limit=limit,protocol=PH)
                    expect(ev,dict(status='intent',request=req))
                    if cost['calls']==1099:
                        assert dict(index=i,chain=chain,request=r98.dig(req),prior_cost=dict(cost))==c['boundary']
                        assert not ev.read() and not vw.read()
                        assert i==182 and len(partial)==3 and all(a['kind']=='final' for a in partial+[req])
                        assert [a['ordinal'] for a in partial]==[1096,1097,1098]
                        raise Reached(req)
                    pos=ev.tell();resp=json.loads(next(ev))['response'];ev.seek(pos)
                    expect(ev,dict(status='done',request=req,response=resp))
                    ledger.validate(resp,req,tok)
                    if i==182:partial.append(req)
                    cost.update(calls=1,input=len(ids),output=resp['output_tokens']);cost[kind]+=1
                    cache[key]=(resp,req['ordinal'])
                    return cache[key]
                def ask(arm,step,msg,limit):
                    z,ref=call('draft',msg,limit);results[arm+'/'+step]=dict(ref=ref)
                    return z['generated'],not z['eos']
                def emit(name,msg,meta):
                    z,ref=call('final',msg,2048)
                    results[name]=dict(ref=ref,sha=r98.raw(msg.encode()),**meta)
                    cost['logical']+=1
                trace=tables.project(tok,tag,original,row,ask,emit)
                expect(vw,dict(index=i,trace=trace,results=results))
                cost['programs']+=1
        except Reached as result:
            print('PREFIX_CPU_OK',dict(cost),'first remaining index',i,'ordinal',1099,flush=True)
            return dict(c['boundary'],prior=partial,pending=result.args[0])
    raise AssertionError('no exact boundary')

if __name__=='__main__':
    plan,c,rows,route=frozen()
    x=boundary(plan,c,rows,tokenizer(plan))
    ledger.save(ROOT/'boundary.json',x)
