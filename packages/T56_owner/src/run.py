"""Private five-GPU suffix driver. Run through go.sh."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import argparse,sys,os,subprocess,time,json,tarfile
from split5 import ROOT,BASE,PH,read,sha,put,check,load,control,limits
from faircode import r98
import journal,device

def folder(k):return BASE/f'shard{k}'
def initial(plan,k):return r98.dig([plan,k])
def pauses(k):
    return [read(f) for f in sorted(BASE.glob(f'shard{k}.pause.*.json'))]
def clean_pause(k,d,seed):
    history=pauses(k);j=d/'events.jsonl'
    assert history,'unplanned exit: preserve evidence; not an approved cooling pause'
    last=history[-1]
    assert last['initial']==seed and last['admission']==sha(d/'admission.json')
    assert last['events']==(sha(j) if j.exists() else None),'pause checkpoint changed'
    assert last['counts']==(list(journal.scan(j,seed)) if j.exists() else [0,0])
    return history
def status(lanes):
    for k,rows in enumerate(lanes):
        d=folder(k);j=d/'events.jsonl'
        state=next((s for s in ('STOP','receipt','complete','admission') if (d/(s+'.json')).exists()),'not_started')
        n=closed=views=0
        if j.exists():
            with j.open('rb') as f:
                for line in f:
                    if not line.endswith(b'\n'):break
                    s=json.loads(line)['status']
                    n+=s in ('intent','fulfil');closed+=s=='done';views+=s=='view'
        print(k,state,'rows',views,'/',len(rows),'closed',closed,'pending',n-closed,'cooling pauses',len(pauses(k)))
def verify_receipt(d,plan,k):
    assert not list(d.glob('STOP*')) and d.is_dir() and not d.is_symlink()
    expected={'admission.json','events.jsonl','complete.json','receipt.json'}
    assert {p.name for p in d.iterdir()}==expected and not any(p.is_symlink() for p in d.iterdir())
    f=read(d/'receipt.json');a=read(d/'admission.json');r=read(d/'complete.json')
    assert a['initial']==initial(plan,k) and a['device']==plan['devices'][k] and a['shard']==k
    assert f==dict(shard=k,initial=initial(plan,k),admission=sha(d/'admission.json'),
                   events=sha(d/'events.jsonl'),complete=sha(d/'complete.json'))
    assert r['sha256']==f['events'] and r['peak']<plan['peak_limit']
    return r['cost']
def validate_plan(plan,cfg,artifact,proof):
    assert plan['protocol']==PH and plan['artifact']==artifact and len(set(plan['devices']))==len(plan['devices'])==5
    assert plan['control']==r98.dig(proof) and proof['artifact']==artifact and plan['peak_limit']==cfg['peak_limit']
    assert plan['assignment']==r98.dig(cfg['shards']) and plan['boundary']==cfg['boundary']['request']
    assert [x['rows'] for x in proof['tests']]==list(map(len,cfg['shards']))
    assert all(x['model_calls']==0 for x in proof['tests'])
def collect(root,plan,cfg,artifact):
    validate_plan(plan,cfg,artifact,read(root/'pre.json'))
    delta=Counter()
    for k in range(5):delta.update(verify_receipt(root/f'shard{k}',plan,k))
    assert delta['fulfil']==1 and delta['prior']==3 and delta['rows']==1323 and delta['logical']==8580
    assert delta['calls']==delta['final']+delta['draft']
    total=Counter(cfg['boundary']['prior_cost'])
    for key in ('input','output','draft','final','calls','logical','cached'):total[key]+=delta[key]
    total['programs']+=delta['rows']
    assert total['programs']==1480 and total['logical']==9838 and total['draft']<=11736 and total['final']<=9838
    for key in ('input','output','calls'):assert total[key]<=cfg['max_'+key]
    return dict(plan=r98.dig(plan),new=dict(delta),combined=dict(total),targets_read=False,
                receipts=[sha(root/f'shard{k}'/'receipt.json') for k in range(5)])
def pack(plan,cfg,artifact):
    summary=collect(BASE,plan,cfg,artifact)
    rec=BASE/'suffix.json'
    if not rec.exists():put(rec,summary)
    assert read(rec)==summary
    final=BASE/'return-T56-5GPU.tar.gz'
    if not final.exists():
        tmp=BASE/'return-T56-5GPU.incomplete'
        with tarfile.open(tmp,'x:gz') as z:
            for p in [BASE/'pre.json',BASE/'plan.json',rec]+[p for k in range(5) for p in sorted(folder(k).iterdir())]:
                assert not p.is_symlink()
                z.add(p,arcname=p.relative_to(BASE).as_posix(),recursive=False)
        os.rename(tmp,final)
    with tarfile.open(final,'r:gz') as z:
        assert len(z.getmembers())==23
        for m in z:
            assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
            assert z.extractfile(m).read()==(BASE/m.name).read_bytes()
    print('SUFFIX_VERIFIED',summary['combined'],'owner must still replay the unified ledger')
    print('RETURN',final,sha(final))
def worker(args,cfg,lanes,plan,proof,artifact):
    k=args.shard;d=folder(k);gpu=plan['devices'][k];seed=initial(plan,k)
    assert os.getppid()==args.parent and args.parent>1
    assert device.environment(args.model,cfg,False)==proof['environment']
    with device.lock(BASE/f'shard{k}.lock'),device.lock(BASE/(gpu+'.lock')):
        device.safe()
        assert not list(d.glob('STOP*')) and not (d/'receipt.json').exists()
        verify=args.action=='_verify'
        assert os.environ['CUDA_VISIBLE_DEVICES']==('-1' if verify else gpu)
        tok=device.tokenizer(args.model)
        if verify:
            done=read(d/'complete.json')
            result=journal.drive(d/'events.jsonl',tok,lanes[k],cfg,seed)
            assert dict(result,peak=done['peak'],pauses=pauses(k),last_pid=done['last_pid'],end=done['end'])==done
            assert done['peak']<cfg['peak_limit']
            assert check()==artifact
            put(d/'receipt.json',dict(shard=k,initial=seed,admission=sha(d/'admission.json'),
                 events=sha(d/'events.jsonl'),complete=sha(d/'complete.json')))
            print('SHARD_VERIFIED',k,verify_receipt(d,plan,k))
            return
        assert not (d/'complete.json').exists()
        start=device.card(gpu,True)
        guard,hw=device.model_load(args.model,gpu,cfg['peak_limit'])
        import torch
        if d.exists():
            old=read(d/'admission.json')
            assert old['initial']==seed and old['device']==gpu and old['hardware']==hw
            history=clean_pause(k,d,seed)
        else:
            history=[]
            assert not pauses(k)
            d.mkdir(mode=0o700)
            put(d/'admission.json',dict(shard=k,initial=seed,device=gpu,hardware=hw,pid=os.getpid(),
                                       start=time.time(),card=start))
        print('ADMITTED',k,os.getpid(),gpu,time.time())
        try:
            result=journal.drive(d/'events.jsonl',tok,lanes[k],cfg,seed,SimpleNamespace(model=guard,tokenizer=tok))
            device.safe()
            assert check()==artifact and torch.cuda.max_memory_reserved()<cfg['peak_limit']
            peak=max([int(torch.cuda.max_memory_reserved())]+[h['peak'] for h in history])
            put(d/'complete.json',dict(result,peak=peak,pauses=history,last_pid=os.getpid(),end=time.time()))
            print('SHARD_COMPLETE',k,result['cost'])
        except journal.CoolPause:
            j=d/'events.jsonl'
            counts=list(journal.scan(j,seed)) if j.exists() else [0,0]
            put(BASE/f'shard{k}.pause.{len(history):06}.json',
                dict(initial=seed,pid=os.getpid(),time=time.time(),counts=counts,
                     admission=sha(d/'admission.json'),events=sha(j) if j.exists() else None,
                     peak=int(torch.cuda.max_memory_reserved())))
            print('THERMAL_PAUSE before next intent; use manual resume only after cooling')
            raise SystemExit(75)
        except BaseException as exc:
            put(d/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
            raise

def orchestrate(args,cfg,lanes,proof,artifact):
    fresh=args.action=='run'
    name=BASE/'plan.json'
    assert fresh== (not name.exists()),'run is first launch only; check status and instructions'
    active=[];verify=[]
    if fresh:
        assert not any(folder(k).exists() for k in range(5))
        cards=device.devices(args.gpus)
        samples=device.precheck(cards)
        plan=dict(protocol=PH,artifact=artifact,control=r98.dig(proof),devices=cards,initial_samples=samples,
                  assignment=r98.dig(cfg['shards']),boundary=cfg['boundary']['request'],start=time.time(),
                  peak_limit=cfg['peak_limit'],mode='five-way, per-program cache, cross-host recovery')
        validate_plan(plan,cfg,artifact,proof);put(name,plan)
    else:
        plan=read(name);validate_plan(plan,cfg,artifact,proof)
        cards=plan['devices']
    for k in range(5):
        d=folder(k)
        with device.lock(BASE/f'shard{k}.lock'):
            assert not list(d.glob('STOP*')) and not d.is_symlink(),'STOP or unsafe path; no retry'
            if (d/'receipt.json').exists():verify_receipt(d,plan,k);continue
            if (d/'complete.json').exists():verify.append(k);continue
            if d.exists():
                assert read(d/'admission.json')['initial']==initial(plan,k)
                clean_pause(k,d,initial(plan,k))
            active.append(k)
    if active and not fresh:
        assert device.devices(args.gpus)==cards,'same five GPUs in same order required'
        device.precheck([cards[k] for k in active])
    def launch(k,mode):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[k] if mode=='_infer' else '-1')
        cmd=[sys.executable,'-B','-u',str(ROOT/'run.py'),mode,'--shard',str(k),'--parent',str(os.getpid()),
             '--model',str(args.model)]
        with (BASE/f'shard{k}.log').open('ab') as log:
            return subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    def wait(jobs):
        failed=[]
        for k,p in jobs:
            rc=p.wait();print('EXIT',k,rc,flush=True)
            if rc:failed.append((k,rc))
        return failed
    jobs=[(k,launch(k,'_infer')) for k in active]
    failed=wait(jobs)
    verify.extend(k for k,p in jobs if p.returncode==0)
    failed+=wait([(k,launch(k,'_verify')) for k in verify])
    if failed:raise SystemExit('Not sealed; inspect results/shardN.log and status: '+repr(failed))
    pack(plan,cfg,artifact)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','pre','run','resume','status','pack','_infer','_verify'])
    p.add_argument('--model',type=Path);p.add_argument('--gpus')
    p.add_argument('--parent',type=int);p.add_argument('--shard',type=int,choices=range(5))
    args=p.parse_args()
    artifact=check();cfg,lanes,controls=load()
    if args.action=='status':status(lanes);return
    if args.action=='check':
        for k,lane in enumerate(lanes):print('SHARD',k,limits(lane))
        print('CHECK_OK',artifact);return
    assert sys.platform.startswith('linux') and not BASE.is_symlink()
    BASE.mkdir(mode=0o700,exist_ok=True);device.safe()
    pre=BASE/'pre.json'
    if args.action in ('_infer','_verify'):
        plan=read(BASE/'plan.json');proof=read(pre)
        validate_plan(plan,cfg,artifact,proof)
        return worker(args,cfg,lanes,plan,proof,artifact)
    with device.lock(BASE/'owner.lock'):
        if args.action=='pack':return pack(read(BASE/'plan.json'),cfg,artifact)
        if args.action=='pre':os.environ['CUDA_VISIBLE_DEVICES']='-1'
        env=device.environment(args.model,cfg,True)
        if args.action=='pre':
            assert not (BASE/'plan.json').exists()
            tok=device.tokenizer(args.model);tests=[]
            for k,lane in enumerate(lanes):
                tests.append(control(tok,lane,controls,cfg))
                print('CONTROL',k,tests[-1],flush=True)
            proof=dict(artifact=artifact,environment=env,tests=tests)
            if not pre.exists():put(pre,proof)
            assert read(pre)==proof
            print('PRE_OK',r98.dig(proof));return
        proof=read(pre)
        assert proof['environment']==env and proof['artifact']==artifact
        orchestrate(args,cfg,lanes,proof,artifact)
if __name__=='__main__':main()
