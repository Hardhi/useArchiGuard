"""Per-shard append-only evidence; same projection for generation and CPU replay."""
import json,os
from collections import Counter
from contextlib import ExitStack
from faircode import tables,r98
from split5 import limits,boundary,request,validate,append,sha
class CoolPause(Exception):
    """Exited before issuing the next request. Not an unresolved generation."""
def records(path,initial):
    prev=initial
    with path.open('rb') as f:
        for line in f:
            assert line.endswith(b'\n'),'partial record: do not resume'
            x=json.loads(line)
            assert r98.dump(x).encode()+b'\n'==line and x['previous']==prev
            prev=r98.dig(x)
            yield x
def scan(path,initial):
    n=programs=0;pending=None
    for x in records(path,initial):
        if x['status'] in ('intent','fulfil'):
            assert pending is None
            pending=x['request']
        elif x['status']=='done':
            assert pending==x['request'];pending=None;n+=1
        else:
            assert pending is None and x['status']=='view'
            programs+=1
    assert pending is None,'unresolved generation: preserve all files, do not retry'
    return n,programs
def drive(path,tok,rows,cfg,initial,live=None):
    # Only explicit resume enters with an existing incomplete journal.
    bounds=limits(rows);cost=Counter();previous=initial
    size=path.stat().st_size if path.exists() else 0
    old=0
    if size:old,_=scan(path,initial)
    with ExitStack() as stack:
        reader=stack.enter_context(path.open('rb')) if size else None
        writer=None
        def historic():
            return reader is not None and reader.tell()<size
        def entry(obj):
            nonlocal previous,writer
            rec=dict(previous=previous,**obj)
            if historic():
                assert reader.readline()==(r98.dump(rec)+'\n').encode(),'replay mismatch'
            else:
                assert live is not None,'missing event'
                if writer is None:
                    assert not path.exists() or path.stat().st_size==size
                    writer=stack.enter_context(path.open('ab' if path.exists() else 'xb'))
                append(writer,rec)
            previous=r98.dig(rec)
        for t,q,v in rows:
            idx=t['index'];cache={};results={}
            def call(kind,msg,lim):
                ids=r98.ids(tok,msg)
                req=request(t,kind,lim,len(cache),ids)
                k=(kind,req['seed'],lim,req['encoded'])
                if k in cache:
                    cost['cached']+=1
                    return cache[k]
                assert 0<len(ids)<8192 and (kind=='final' or len(ids)+lim<=8192)
                mode=boundary(cfg,req);ref=[idx,req['slot']]
                if mode=='reuse':
                    # These are final scores only: never needed as input to a later call.
                    cost['prior']+=1
                    cache[k]=(None,ref)
                    return cache[k]
                assert cost['calls']<bounds['calls'] and cost[kind]<bounds[kind]
                assert cost['input']+len(ids)<=bounds['input'] and cost['output']+lim<=bounds['output']
                past=historic()
                if not past:
                    assert live is not None,'truncated journal'
                    live.model.before_intent()
                # fulfil links the original intent, not a second original intent.
                ev=dict(status='intent',request=req)
                if mode=='fulfil':
                    ev.update(status='fulfil',parent=cfg['boundary']['chain'])
                    cost['fulfil']+=1
                entry(ev)
                if past:
                    assert historic()
                    pos=reader.tell();resp=json.loads(reader.readline())['response'];reader.seek(pos)
                else:
                    import torch
                    if kind=='final':
                        torch.manual_seed(req['seed'])
                        resp=r98.generate(live,msg,req)
                    else:resp=r98.draft(live,msg,lim)
                entry(dict(status='done',request=req,response=resp))
                validate(resp,req,tok)
                if not past:assert torch.cuda.max_memory_reserved()<cfg['peak_limit']
                cost.update(calls=1,input=len(ids),output=resp['output_tokens']);cost[kind]+=1
                cache[k]=(resp,ref)
                return cache[k]
            def ask(arm,step,msg,lim):
                z,ref=call('draft',msg,lim);results[arm+'/'+step]=dict(ref=ref)
                return z['generated'],not z['eos']
            def emit(name,msg,meta):
                _,ref=call('final',msg,2048)
                results[name]=dict(ref=ref,sha=r98.raw(msg.encode()),**meta)
                cost['logical']+=1
            trace=tables.project(tok,t,q,v,ask,emit)
            assert sum('visible' in x for x in results.values())==7*('five' in v)+3*('six' in v)
            entry(dict(status='view',index=idx,trace=trace,results=results))
            cost['rows']+=1
            if live and (cost['rows']%5==0 or cost['rows']==1):
                print('ROWS',cost['rows'],'/',len(rows),'CLOSED',cost['calls'],flush=True)
        assert not historic() and (live is None or old+live.model.n==cost['calls'])
    cost['logical']-=cost['prior']
    assert cost['logical']==bounds['logical'] and cost['prior']==bounds['prior']
    assert cost['fulfil']==int(bool(bounds['prior'])) and cost['rows']==len(rows)
    return dict(chain=previous,sha256=sha(path),cost=dict(cost))
