"""No network, no GPU, no dataset labels. Exercise stop/resume and cache."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import tempfile,sys,copy
from split5 import load,check,request,original,put,read
from faircode import r98,tables
import journal

def smoke():
    check();cfg,lanes,_=load()
    assert [len(lane) for lane in lanes]==[265,265,265,264,264]
    # A synthetic ten-view overlap with three inherited, one pending and one cache hit.
    row=[({'index':182,'prompt_sha256':'test'},'q',{'five':{},'six':{}})]
    def project(tok,t,q,v,ask,emit):
        for j in range(10):emit(str(j),str(min(j,8)),{'visible':0})
        return {}
    tok=NS(decode=lambda ids,**kw:'synthetic')
    def ids(t,s):return [1,int(s)]
    def fake(live,msg,req):
        live.model.n+=1
        return dict(ids=[128001],generated='synthetic',elapsed=0.,output_tokens=1,eos=True)
    def live(pause=None):
        def gate():
            if model.n==pause:raise journal.CoolPause()
        model=NS(n=0,before_intent=gate)
        return NS(model=model)
    def reject(f):
        try:f()
        except (AssertionError,ValueError):return
        raise AssertionError('accepted invalid data')
    b=cfg['boundary']
    orig=[original(request(row[0][0],'final',2048,i,[1,i]),1096+i) for i in range(4)]
    b.update(prior=orig[:3],pending=orig[3])
    torch=NS(cuda=NS(max_memory_reserved=lambda:0),manual_seed=lambda n:None)
    with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,torch=torch), \
         patch.object(tables,'project',project),patch.object(r98,'ids',ids),patch.object(r98,'generate',fake):
        p=Path(tmp)/'s.jsonl'
        def go(m=None):return journal.drive(p,tok,row,cfg,'test',m)
        bad=copy.deepcopy(cfg);bad['boundary']['pending']['seed']=0
        wrong=live()
        reject(lambda:journal.drive(p,tok,row,bad,'test',wrong))
        assert wrong.model.n==0 and not p.exists()
        a=live(2)
        try:go(a)
        except journal.CoolPause:pass
        else:raise AssertionError('missed pause')
        assert journal.scan(p,'test')==(2,0)
        m=live();result=go(m)
        assert result==go() and a.model.n==2 and m.model.n==4
        assert result['cost']['cached']==1 and result['cost']['fulfil']==1
        first=next(journal.records(p,'test'))
        assert first['status']=='fulfil' and first['request']['slot']==3
        with p.open('ab') as out:
            journal.append(out,dict(previous=result['chain'],status='intent',request=orig[0]))
        m=live();reject(lambda:go(m));assert m.model.n==0
        reject(lambda:journal.scan(p,'wrong'))
    print('SMOKE_OK: five shards, boundary, cache, safe pause, validated resume, replay, tamper and unresolved rejection; real calls=0')
if __name__=='__main__':smoke()
