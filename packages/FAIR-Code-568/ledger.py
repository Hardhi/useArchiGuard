"""Blind batch runner. Admission, raw generation, strict no-model replay are separate."""
from collections import Counter
import os, json, hashlib, shutil, time
from pathlib import Path
from faircode import r98
import projection as tables
from util import sha

def read(p):
    return json.loads(p.read_bytes())

def log(f,x):
    f.write(r98.dump(x)+'\n')
    f.flush()
    os.fsync(f.fileno())

def save(p,x):
    with p.open('x',encoding='utf-8') as f:
        log(f,x)

def validate(z,tag,tok):
    if tag['kind']=='final':
        r98.validate(z,tag,tok)
    else:
        y=z['ids']
        assert all(type(k) is int and 0<=k<128256 for k in y)
        assert z['output_tokens']==len(y) and 0<len(y)<=tag['limit']
        assert not any(k in (128001,128009) for k in y[:-1])
        assert z['eos']==(y[-1] in (128001,128009)) and (z['eos'] or len(y)==tag['limit'])
        assert tok.decode(y,skip_special_tokens=True)==z['generated']

def replay(out,tok,rows,protocol,model=None):
    """Each physical request is written before inference. Never repeat a request
    after a crash. A prefix is reusable only after separate recovery review."""
    mode='x' if model is not None else 'r'
    ph=r98.dig(protocol)
    cost=Counter()
    chain=ph
    with (out/'events.jsonl').open(mode,encoding='utf8') as events, \
         (out/'views.jsonl').open(mode,encoding='utf8') as views:
        def event(file,obj):
            nonlocal chain
            record=dict(previous=chain,**obj)
            if model is not None:
                log(file,record)
            else:
                assert json.loads(next(file))==record
            chain=r98.dig(record)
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
                assert cost['calls']<protocol['max_calls'] and cost[kind]<protocol['max_'+kind]
                if model is not None:model.model.before_intent()
                assert cost['input']+len(ids)<=protocol['max_input']
                assert cost['output']+limit<=protocol['max_output']
                req=dict(index=i,kind=kind,ordinal=cost['calls'],seed=seed,original=tag['prompt_sha256'],
                         encoded=k[-1],input_tokens=len(ids),limit=limit,protocol=ph)
                event(events,dict(status='intent',request=req))
                if model is not None:
                    import torch
                    if kind=='final':
                        torch.manual_seed(seed)
                        z=r98.generate(model,msg,req)
                    else:z=r98.draft(model,msg,limit)
                    log(events,dict(previous=chain,status='done',request=req,response=z))
                    assert torch.cuda.max_memory_reserved()<protocol['peak_limit']
                else:
                    obj=json.loads(next(events));z=obj['response']
                    assert obj==dict(previous=chain,status='done',request=req,response=z)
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
            if 'main' in row:
                assert set(trace)=={'T8/5'} and len(trace['T8/5']['history'])<=5
                assert [k for k,r in results.items() if 'visible' in r]==['T8/5','T8/0','T8/1']
            else:
                assert len([k for k,r in results.items() if 'visible' in r])==7*('five' in row)+3*('six' in row)
            event(views,dict(index=i,trace=trace,results=results))
            cost['programs']+=1
            if i%50==0:print('PROGRESS',i,dict(cost),flush=True)
        if model is None:assert not events.read() and not views.read()
    assert cost['programs']==protocol['programs'] and cost['logical']==protocol['logical']
    return dict(protocol=ph,cost=dict(cost),chain=chain,events=sha(out/'events.jsonl'),views=sha(out/'views.jsonl'))
