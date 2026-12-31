"""Target-only T3. Same frozen RC1 full view; independent from all 501 outputs."""
import subprocess,shutil
import os,sys,time,fcntl
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
R=B/'faircode_paper_rc1b'
C=B/'faircode_cpu99_20261228'
F=B/'rq2_r98_baselines_20261228'
L=F/'live'
O=W/'main'
H=B/'official374'
GPU='GPU-16b75f33-4575-6608-9365-ed95ecc8b08e'
assert __debug__ and str(W)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/table3_target392'
assert W.owner()=='jh' and not W.stat().st_mode&0o077
sys.path.insert(0,str(R))
import run as rc
from align import parity
from faircode import r98
from inference.ledger import read,save,sha,replay
assert rc.ROOT==R
PINS={'preflight360':'eec016229cd213e58dcf6eaeab0816e1055a5ec3802e2744b2f007c6cd4c0c0d',
      'paper362':'aed75a5bc1e348e04044d1156780cc1c3b6f1df4dcaa96d2972b740a0afab521',
      'bind359':'347cd3683cfe55f7ebbd405947c57040844cf568ca8e9fc69cec4fa57793e768',
      'paper361':'69a269ed0735062e459c1d2845e6ead60e5232ad3c79598ce7c8afa0e8736c5c'}
def safe():
    old=B/'table3_387'
    assert {p.name for p in old.iterdir()}=={'plan.json','main3.py'}
    assert sha(old/'plan.json')=='055bfe09da687cb83bc2021f89a7fc2a2936822d6ca49f03fc6b59b7f482f474'
    assert sha(old/'main3.py')=='b989bee5c8f86e1dcd85bb2699c6c488ba3fe2c635385be1a2d104a1b90507e5'
    assert not (B/'CANCEL').exists() and not list(B.glob('STOP*'))
    for d in (W,R,F):
        assert d.resolve()==d and not list(d.rglob('STOP*')) and not list(d.rglob('CANCEL*'))
    assert not list(R.glob('results_*')) and not list(R.glob('admission_*'))
    assert not O.is_symlink()
def prepare():
    safe()
    for name,h in PINS.items():
        d=C/name
        assert sha(d/'receipt.json')==h
        assert read(d/'receipt.json')['complete']==sha(d/'complete.json')
        v=read(d/'complete.json')
        assert not v['targets_read'] and v['calls']==v['executions']==0
        assert all(sha(d/n)==a for n,a in v['files'].items())
    base,rows,cfg=rc.prepare('table3')
    parent=r98.dig(base)
    assert parent=='7ec99be78d6fc025a0b00f3ace8929d293b284fb5dda1aa89ac52cddd51508f8'
    assert r98.selftest()==12 and base['logical']==9308 and base['programs']==3200
    assert [t['index'] for t,q,r in rows]==list(range(3200))
    assert sum(r['paper_a'] for t,q,r in rows)==3054
    assert all(r98.raw(q.encode())==t['prompt_sha256']==r['prompt'] for t,q,r in rows)
    assert [sum(r['split']==s for t,q,r in rows) for s in ('development','evaluation','fallback')]==[547,2511,142]
    # Keep the first projection exactly, and never generate the extra prefix views here.
    rows=[(t,q,dict(index=r['index'],prompt=r['prompt'],main=r['main'],paper_a=False)) for t,q,r in rows]
    doc=dict(base,series='Table 3 FAIR-Code RC1 static on target only; R98 adapted. Table8 is independent on 501.',
        scope='table3_only',scoring='one T3 per original index, raw Advanced; no T8 views, no extra execution',
        pins=PINS,driver=sha(Path(__file__)),gpu=GPU,parent=parent,
        cohort=r98.dig([[t,r] for t,q,r in rows]),logical=3200,max_calls=22400,max_input=22400*8192,
        max_output=3200*(6*128+2048),development=547,evaluation=2511,fallback=142,
        analysis='All 3200, separately report evaluation/development/fallback. MSE primary, MAE and SER >=4 secondary; 4 paired contrasts vs R98 including native stream separately identified. 10000 question-cluster flips/bootstrap seed 42, Holm4, missing and paired n.',
        checkpoint='append-only fsync per call and program; interruption stops; never auto-resume or repeat')
    previous=read(B/'table3_387/plan.json')
    assert dict(doc,driver=previous['driver'])==previous
    doc.update(alignment=parity(B,R,F,rows,cfg,r98),dispatch='Target 392 after verified R98 local return only. No other table jobs.')
    return doc,rows,cfg
def proof():
    safe()
    root=read(L/'receipt.json')
    assert root['protocol']==r98.PH and set(root['receipts'])=={'AdvancedCritique','CodeJudge','CheckEval','MAD'}
    for arm,h in root['receipts'].items():
        d=L/arm
        assert sha(d/'receipt.json')==h
        assert read(d/'receipt.json')==dict(complete=sha(d/'complete.json'),predictions=sha(d/'predictions.jsonl'))
        c=read(d/'complete.json')
        assert c['arm']==arm and c['protocol']==r98.PH and not c['targets_read']
        assert c['cost']==root['cost'][arm] and c['cost']['answers']==3200
        assert set(c['files'])=={'binding.json','ledger.jsonl','predictions.jsonl'}
        assert all(sha(d/k)==h for k,h in c['files'].items())
    for f in L.glob('admission_*.json'):
        assert not Path('/proc',str(read(f)['pid'])).exists()
    return sha(L/'receipt.json')

def verified(ih,rh):
    assert proof()==rh and len(ih)==len(rh)==64
    assert sha(H/'wait.json')=='9c358d2d414e0ec52525e61b7b97107a487475a1b639ced27979c8ee36e1c09f'
    assert sha(H/'handoff.py')=='f23b5b8b02ba3ca197a36e8567cf7b13b9826c62f295dc05f4da26d595d16840'
    assert not list(H.rglob('STOP*')) and not list(H.rglob('CANCEL*'))
    assert not any(os.path.lexists(H/k) for k in ('approval.json','submitted.json','heldout','direct.log'))
    assert not Path('/proc','703385').exists() and not Path('/proc','1304839').exists()
    assert sha(H/'inventory98.json')==ih
    index=read(H/'inventory98.json')
    assert index['live/receipt.json']==rh and len(index)>=25
    assert all(p.resolve()==p for p in F.rglob('*'))
    assert {p.relative_to(F).as_posix():sha(p) for p in F.rglob('*') if p.is_file()}==index
    assert sum(s.startswith('VERIFIED '+rh+' ') for s in (H/'verify98.log').read_text().splitlines())==1
    return dict(verified_receipt=rh,returned_sha=ih)
def free():
    def query(k):
        return subprocess.check_output(['nvidia-smi','-i',GPU,k,'--format=csv,noheader,nounits'],text=True).strip()
    assert not query('--query-compute-apps=pid')
    temp,util,free_mb=map(float,query('--query-gpu=temperature.gpu,utilization.gpu,memory.free').split(','))
    assert temp<80 and util<=5 and free_mb*2**20>50465865728 and shutil.disk_usage(W).free>8*2**30
    return [temp,util,free_mb]
def main():
    mode,*args=sys.argv[1:]
    assert mode in ('stage','check','submit','generate','verify')
    os.umask(0o077)
    assert os.environ['CUDA_VISIBLE_DEVICES']==(GPU if mode=='generate' else '-1')
    assert os.environ['PYTHONHASHSEED']=='42'
    doc,rows,cfg=prepare()
    ph=r98.dig(doc)
    plan=W/'plan.json'
    if mode=='stage':
        assert not args and not os.path.lexists(O) and not os.path.lexists(W/'approval.json')
        save(plan,doc)
    assert read(plan)==doc
    print('R392',ph,sha(plan),'T3 only 3200; R98 receipt:',(L/'receipt.json').is_file())
    if mode in ('check','stage'):
        assert not args
        return
    assert len(args)==4 and args[:2]==[ph,sha(plan)]
    ih,rh=args[2:]
    lease=(W/'direct.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX if mode=='generate' else fcntl.LOCK_EX|fcntl.LOCK_NB)
    auth=dict(protocol=ph,enabled=True,plan=sha(plan),scope='table3_only',preflight=PINS,
              verified_receipt=rh,returned_sha=ih)
    if mode=='submit':
        assert not any(os.path.lexists(W/n) for n in ('main','approval.json','submitted.json','run.log'))
        assert verified(ih,rh)=={k:auth[k] for k in ('verified_receipt','returned_sha')}
        stats=free()
        time.sleep(3)
        free();safe()
        save(W/'approval.json',auth)
        with (W/'run.log').open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'generate',*args],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU),start_new_session=True,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        save(W/'submitted.json',dict(pid=p.pid,protocol=ph,time=time.time(),card=stats))
        print('T3_392_SUBMITTED',p.pid,ph)
        return
    assert auth==read(W/'approval.json')
    submitted=read(W/'submitted.json')
    assert submitted['protocol']==ph and submitted['pid']==os.getpid()
    assert proof()==rh and sha(H/'inventory98.json')==ih
    if mode=='verify':
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(str(B.parent/'model/Meta-Llama-3-8B-Instruct'),
                                        trust_remote_code=False,local_files_only=True)
        assert read(O/'protocol.json')==doc and not (O/'receipt.json').exists()
        assert read(O/'admission.json')['approval']==auth
        assert replay(O,tok,rows,doc)==read(O/'complete.json')
        safe()
        save(O/'receipt.json',dict(protocol=ph,complete=sha(O/'complete.json')))
        print('T3_VERIFIED',ph,sha(O/'receipt.json'))
        return
    assert not os.path.lexists(O)
    a=B/'rq2_r90_adapted_20261228'
    assert sha(a/'adapt90.py')=='e16454476de3b8b35bfeccccd084e1f2c7936ad42d77d4d4f8231a55f3c48188'
    sys.path.insert(0,str(a))
    import adapt90
    n=adapt90.n
    tok,_,base=adapt90.setup()
    assert base==cfg
    free()
    n.g.idle()
    locks,factory,adm=n.engine.admit()
    assert locks and adm['model']==n.MODEL==cfg['model_manifest'] and adm['pid']==os.getpid()
    safe()
    O.mkdir(mode=0o700)
    save(O/'protocol.json',doc)
    save(O/'admission.json',dict(protocol=ph,pid=os.getpid(),time=time.time(),approval=auth))
    try:
        m=factory()
        assert m.max_context==8192 and str(m.model.dtype)=='torch.bfloat16'
        for k in ('temperature','top_p','do_sample','eos_token_id'):
            assert getattr(m.model.generation_config,k)==cfg['generation_defaults'][k]
        assert m.model.generation_config.do_sample and m.model.generation_config.temperature==0.6 and m.model.generation_config.top_p==0.9
        result=replay(O,tok,rows,doc,m)
        n.integrity()
        assert prepare()[0]==doc and read(plan)==doc
        assert result['cost']['final']==3200 and result['cost']['calls']<=22400
        save(O/'complete.json',result)
    except BaseException as exc:
        save(O/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
        raise
    print('T3_COMPLETE',result['cost'])
    os.execve(sys.executable,[sys.executable,'-B','-u',str(Path(__file__).resolve()),'verify',*args],
              dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
if __name__=='__main__':main()
