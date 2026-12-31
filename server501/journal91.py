from runtime91 import *
class Journal:
    def __init__(self,out,config,t,m=None):
        self.live=m is not None;self.m=m;self.t=t;self.cfg=config
        self.f=(out/'ledger.jsonl').open('x' if self.live else 'r')
        self.totals=Counter()
    def ask(self,key,q,n,seed=42,choice=False):
        ids=enc(self.t,q)
        assert len(ids)+n<=8192 and 0<n<=2048
        c=self.totals
        assert c['calls']<self.cfg['max_calls'] and c['generated']+n<=self.cfg['max_generated']
        if self.live and not c['calls']%20:
            print('progress',dict(c),perf(self.cfg['gpu']))
            assert shutil.disk_usage(D).free>512*1024**2
        tag=dict(key=key,ordinal=c['calls'],encoded=dig(ids),input_tokens=len(ids),limit=n,seed=seed,choice=choice)
        if self.live:
            import torch
            log(self.f,dict(tag,status='intent'))
            with torch.inference_mode():
                x=torch.tensor([ids],device='cuda')
                torch.manual_seed(seed)
                if choice:
                    v=self.m(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1]
                    yy,nn=[self.t.encode(s,add_special_tokens=False) for s in ('Yes','No')]
                    assert len(yy)==len(nn)==1
                    y=[float(v[i]) for i in (yy[0],nn[0])]
                else:
                    y=self.m.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=n,
                        pad_token_id=128009,**({} if n==2048 else {'do_sample':False,'top_p':1.,'temperature':1.}))[0,len(ids):].tolist()
            log(self.f,dict(tag,status='done',output=y))
        else:
            assert json.loads(next(self.f))==dict(tag,status='intent')
            done=json.loads(next(self.f));y=done['output'];assert done==dict(tag,status='done',output=y)
        c.update(calls=1,input_tokens=len(ids),generated=0 if choice else len(y),choice=int(choice))
        if choice:
            assert len(y)==2 and all(math.isfinite(i) for i in y)
            return y[0]-y[1]
        assert 0<len(y)<=n and all(type(i)==int and 0<=i<128256 for i in y)
        eos=(128001,128009)
        assert not set(y[:-1]).intersection(eos) and (y[-1] in eos or len(y)==n)
        c['length_limited']+=int(y[-1] not in eos)
        return self.t.decode(y,skip_special_tokens=True)
    def finish(self):
        if not self.live:assert next(self.f,None) is None
        self.f.close();return dict(self.totals)

def dispatch(name,ix,spec,driver):
    cap=D/('capacity'+str(ix))
    assert sha(cap/'receipt.json')==['bce454b5ca04d304bf9ed3dc1b8b6d970faac05322e57aaae8593bad747f1adc','9f0255970f55c56e25eb4b1342e553713a62dc340fc773999e3e77e76393096c'][ix]
    verify(cap,dig(read(cap/'protocol.json')))
    p=dict(spec,device_index=ix,gpu=GPU[ix],model=PINS,versions=versions(),scope='development only, no GT',
           data=RECEIPT,capacity=sha(cap/'receipt.json'),seed=42,peak_limit=22000*1024**2,
           max_input_tokens=spec['max_calls']*8192,no_retries=True,max_new_processes=0,
           code={s:sha(D/s) for s in ('common91.py','runtime91.py','journal91.py',Path(sys.argv[0]).name)})
    ph=dig(p);mode=sys.argv[1];out=D/name;pre=D/(name+'.json')
    rows,events=data();tokenizer=tok_load()
    if mode=='plan':
        assert not pre.exists() and not out.exists()
        info=driver(rows,events,None,tokenizer)
        print('PLAN',ph,info)
        save(pre,dict(protocol=p,preflight=info))
        return
    assert mode in ('run','verify') and sys.argv[2]==ph and read(pre)['protocol']==p
    assert driver(rows,events,None,tokenizer)==read(pre)['preflight']
    if mode=='run':
        assert not out.exists()
        lease=guard(p['gpu'])
        out.mkdir();save(out/'protocol.json',p)
        try:
            save(out/'admission.json',dict(pid=os.getpid(),gpu=p['gpu'],card=free(p['gpu'])))
            m=model_load()
            j=Journal(out,p,tokenizer,m)
            pred,report=driver(rows,events,j,tokenizer);cost=j.finish()
            save(out/'predictions.json',pred);save(out/'summary.json',report)
            save(out/'memory.json',perf(p['gpu']))
            j=Journal(out,p,tokenizer)
            assert driver(rows,events,j,tokenizer)==(pred,report) and cost==j.finish()
            assert all(sha(D/n)==h for n,h in p['code'].items())
            bind(out,ph,['protocol.json','admission.json','ledger.jsonl','predictions.json','memory.json','summary.json'],cost)
        except BaseException as exc:
            save(out/'STOP.json',dict(error=type(exc).__name__,pid=os.getpid(),timestamp=time.time()));raise
    cc=verify(out,ph)
    if mode=='verify':
        j=Journal(out,p,tokenizer)
        assert driver(rows,events,j,tokenizer)==(read(out/'predictions.json'),read(out/'summary.json')) and j.finish()==cc['cost']
    print('OK',mode,sha(out/'receipt.json'),cc['cost'])
