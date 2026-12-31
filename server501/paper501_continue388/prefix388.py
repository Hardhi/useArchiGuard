"""Manual continuation for the single documented, pre-generation thermal stop.
Reconstruct every record from the frozen projection. Never issue another intent
for ordinal 1099. No model is permitted before the exact boundary is reproduced.
The unmodified RC1 ledger independently verifies the cumulative files on exit.
"""
from collections import Counter
import os, json, shutil
from contextlib import ExitStack
from faircode import r98, tables
from inference.ledger import validate, log
from common91 import sha

class Checked(Exception):
    pass

def extend(parent,out,tok,rows,protocol,model=None,expected=None):
    assert (model is None)==(expected is None)
    ph=r98.dig(protocol)
    cost=Counter()
    chain=ph
    with (parent/'events.jsonl').open('r',encoding='utf8') as events, \
         (parent/'views.jsonl').open('r',encoding='utf8') as views, ExitStack() as stack:
        active=False
        def same(file,record):
            line=file.readline()
            assert line and line==r98.dump(record)+'\n', 'parent serialization or chain mismatch'
        def event(file,obj):
            nonlocal chain
            record=dict(previous=chain,**obj)
            if active:log(file,record)
            else:same(file,record)
            chain=r98.dig(record)
        def fork(req):
            nonlocal events,views,active
            assert not active and req['ordinal']==cost['calls']==1099 and req['kind']=='final'
            assert cost['programs']==157 and not events.read() and not views.read()
            witness=dict(chain=chain,request=r98.dig(req),index=req['index'],prior_cost=dict(cost))
            if model is None:raise Checked(witness)
            assert expected==witness
            def copy(name):
                target=stack.enter_context((out/name).open('xb'))
                with (parent/name).open('rb') as f:shutil.copyfileobj(f,target)
                target.flush();os.fsync(target.fileno());target.close()
                assert sha(out/name)==sha(parent/name)
                return stack.enter_context((out/name).open('a',encoding='utf8'))
            events=copy('events.jsonl')
            views=copy('views.jsonl')
            active=True
            model.model.before_call()
        for tag,original,row in rows:
            i=tag['index']
            assert not list(out.parent.glob('STOP*')) and not list(out.glob('STOP*'))
            assert shutil.disk_usage(out).free>5*2**30
            cache={};results={}
            def call(kind,msg,limit):
                seed=42+i if kind=='final' else None
                ids=r98.ids(tok,msg)
                k=(kind,seed,limit,r98.dig(ids))
                if k in cache:
                    cost['cached']+=1
                    return cache[k]
                assert 0<len(ids)<8192 and (kind=='final' or len(ids)+limit<=8192)
                assert cost['calls']<protocol['max_calls']
                assert cost['input']+len(ids)<=protocol['max_input']
                assert cost['output']+limit<=protocol['max_output']
                req=dict(index=i,kind=kind,ordinal=cost['calls'],seed=seed,original=tag['prompt_sha256'],
                         encoded=k[-1],input_tokens=len(ids),limit=limit,protocol=ph)
                if active:model.model.before_call()
                event(events,dict(status='intent',request=req))
                if not active and req['ordinal']==1099:fork(req)
                if active:
                    import torch
                    if kind=='final':
                        torch.manual_seed(seed)
                        z=r98.generate(model,msg,req)
                    else:z=r98.draft(model,msg,limit)
                    log(events,dict(previous=chain,status='done',request=req,response=z))
                    assert torch.cuda.max_memory_reserved()<protocol['peak_limit']
                else:
                    line=events.readline()
                    obj=json.loads(line);z=obj['response']
                    assert line==r98.dump(dict(previous=chain,status='done',request=req,response=z))+'\n'
                advance(dict(previous=chain,status='done',request=req,response=z))
                validate(z,req,tok)
                cost.update(calls=1,input=len(ids),output=z['output_tokens'])
                cost[kind]+=1
                cache[k]=(z,req['ordinal'])
                return cache[k]
            def advance(record):
                nonlocal chain
                chain=r98.dig(record)
            def ask(arm,step,msg,limit):
                z,ref=call('draft',msg,limit)
                results[arm+'/'+step]=dict(ref=ref)
                return z['generated'],not z['eos']
            def emit(name,msg,meta):
                z,ref=call('final',msg,2048)
                results[name]=dict(ref=ref,sha=r98.raw(msg.encode()),**meta)
                cost['logical']+=1
            trace=tables.project(tok,tag,original,row,ask,emit)
            event(views,dict(index=i,trace=trace,results=results))
            cost['programs']+=1
            if i%50==0:print('PROGRESS',i,dict(cost),flush=True)
        assert active and model.model.n==cost['calls']-1099
    assert cost['programs']==protocol['programs'] and cost['logical']==protocol['logical']
    return dict(protocol=ph,cost=dict(cost),chain=chain,events=sha(out/'events.jsonl'),views=sha(out/'views.jsonl'))
