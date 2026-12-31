"""Authorized early aggregate for the four R98 baselines only. No inference and no FAIR-Code scoring."""
from pathlib import Path
import math,os,sys,hashlib,json,re,time,itertools
from collections import Counter
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_loader,module_from_spec
import numpy as np

W=Path(__file__).resolve().parent
B=W.parent
assert __debug__ and str(W)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/r98_baselines_early394'
assert W.owner()=='jh' and not W.stat().st_mode&0o077 and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
os.umask(0o077)
os.nice(6)
F=B/'rq2_r98_baselines_20261228'
L=F/'live'
D=B/'faircode_r90_ccb_advanced_20261228'
N=B/'rq2_r90_native_codegen_20261228'
U=D/'eval_all_end_to_end.py.upstream'
Y=D/'archive_reference_blind.jsonl'
K=B/'faircode_cpu99_20261228/bind359/ledger.json'
T=B/'table3_target392/main'
P='5184b6dbbe78a24764b71f6a850d708d5d3e25db1763f23e187fedf6e4263d4b'
ARMS=['AdvancedCritique','CodeJudge','CheckEval','MAD']
PAIRS=list(itertools.combinations(ARMS,2))
OUTCOMES=['MSE','MAE','SER']
def sha(p):
    assert p.resolve()==p
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def data(p):return json.loads(p.read_bytes())
def lines(p):
    with p.open('rb') as f:
        for raw in f:
            assert raw.endswith(b'\n')
            yield json.loads(raw)
def dump(d):return json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def save(n,obj):
    with (W/n).open('x',encoding='utf8') as f:
        f.write(dump(obj)+'\n');f.flush();os.fsync(f.fileno())
def dig(obj):return hashlib.sha256(dump(obj).encode()).hexdigest()

def stopped():
    # Check identity, state and unchanged opaque file digests only. No T3 record decoding.
    p=Path('/proc/2761495')
    assert (p/'stat').read_text().split()[2]=='T'
    assert p.stat().st_uid==os.getuid() and data(T/'admission.json')['pid']==2761495
    assert sha(T/'admission.json')=='19ee0cec3c13eae401b951a9591d5db13fccc5563f03669c3e67962025f6dedf'
    assert sha(T/'protocol.json')=='544a43cd3b2f85535a5482f286b3eddfcd9c23142f3b2cf7d373b39daa4a0f42'
    assert sha(T/'events.jsonl')=='d5848f31c331aeb95edd9ecdcb4887f37cd99f645e3020ffe29d3dd50eeb9d17'
    assert sha(T/'views.jsonl')=='43e3d1b086235374151cc0b19427ab42e23c9af6f4b36ce74fd8261e7a8ed3d4'
    assert all(not list(d.rglob('STOP*')) and not list(d.rglob('CANCEL*')) for d in (T.parent,F,W))

def prepare():
    stopped()
    inv=B/'official374/inventory98.json'
    assert sha(inv)=='3caf465d842d5646274d9bf69cfed796ba6692c9329fb4615ac0367e437fd738'
    idx=data(inv)
    assert sha(L/'receipt.json')==idx['live/receipt.json']=='cb853598d0bb8a2a0adb43fef00877cbae02ef5512b00faaeba774736fb321f1'
    root=data(L/'receipt.json')
    assert root['protocol']==P==dig(data(F/'protocol.json')) and set(root['receipts'])==set(ARMS)
    assert root['steps']==53548
    assert sha(N/'inputs_manifest.json')=='a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef'
    assert sha(K)=='cf36d8ced58036a4e616d4915e3983cb939a62d4791c5f092d5de22bbf285ca9'
    assert sha(U)=='95a2b54606bf899a91704c19f82444ba16ebc61b9f889fd03be4f6c426702e7d'
    assert sha(Y)=='0e6d1436db330ba9d9db42d5be154caa10119a9c6189f61db813872eed966933'
    assert sha(B/'enhanced378/parse377.py')=='02dd4b3612a1bc8e60695e3be73a3083df64d359f1c65f5d2c12981afe622c54'
    assert sha(B/'paired385/paired.py')=='2a1152fe521e35e35a08d1b97bfaed81d23c62c61baeec79ab764ffdb59c413d'
    pred={}
    for a,h in root['receipts'].items():
        d=L/a
        assert sha(d/'receipt.json')==h
        receipt=data(d/'receipt.json')
        assert sha(d/'complete.json')==receipt['complete']
        c=data(d/'complete.json')
        assert c['protocol']==P and c['arm']==a and not c['targets_read'] and c['cost']['answers']==3200
        assert c['cost']==root['cost'][a] and c['last_chain']==root['chain']
        pred[a]=sha(d/'predictions.jsonl')
        assert pred[a]==receipt['predictions']==idx['live/'+a+'/predictions.jsonl']==c['files']['predictions.jsonl']
    tags=data(N/'inputs_manifest.json');rows=data(K)
    assert len(rows)==len(tags)==len(set(t['prompt_sha256'] for t in tags))==3200
    assert all(t['index']==r['index']==i and t['prompt_sha256']==r['prompt'] for i,(t,r) in enumerate(zip(tags,rows)))
    assert len(set(r['group'] for r in rows))==1976
    assert Counter(r['split'] for r in rows)==dict(development=547,evaluation=2511,fallback=142)
    return dict(scope='User-requested early R98 aggregate before FAIR-Code freeze; held model paused; no tuning. No FAIR-Code output or formal contrast.',
        paused_pid=2761495,protocol=P,receipt=sha(L/'receipt.json'),predictions=pred,reference=sha(Y),upstream=sha(U),
        code=sha(Path(__file__)),groups=sha(K),units=3200,clusters=1976,comparisons=PAIRS,
        design='All 3200 matched source+full prompt SHA. Official Advanced coarse, no replacement, no trimming. Difference first minus second. MSE: Holm6. MAE/SER>=4: secondary Holm12. All 18 also reported. Question-cluster bootstrap percentile & two-sided sign flips, 10000 each, seed 42. Separate family from FAIR-Code. Subsets and strict parse common coverage descriptive.',
        new_model_calls=0),tags,rows

def predictions(a,tags,rating,mod,diag):
    ev=mod.Eval_CodeCriticBench.__new__(mod.Eval_CodeCriticBench)
    ev.output_key_name='generated';ev.advanced_data=[]
    kinds=Counter();explicit=[];expected=[]
    for i,(t,r) in enumerate(zip(tags,lines(L/a/'predictions.jsonl'),strict=True)):
        assert r['method']==a and r['protocol']==P and all(r[k]==v for k,v in t.items())
        s=r['generated']
        assert isinstance(s,str)
        v,kind=diag.coarse(s)
        expected.append(v);kinds[kind]+=1
        kinds['truncated']+=int(not r['eos'])
        kinds['zero']+=int(v==0);kinds['outside_1_to_10']+=int(not 1<=v<=10)
        explicit.append(kind=='comprehensive' and 1<=v<=10)
        ev.advanced_data.append(dict(generated=s,source=r['source'],rating=rating[i]))
    # Capture the official predictions at the exact MSE boundary; no QA observations in CodeGen.
    calls=[]
    def mse(g,p):
        if not g:return None
        calls.append((g,p))
        return mod.Eval_CodeCriticBench._cal_mse(g,p)
    ev._cal_mse=mse
    ev._eval_advanced_coarse()
    assert len(calls)==2 and calls[0]==calls[1]==(rating,expected)
    assert ev.mse_all==ev.mse_gen_all==sum((s-t)**2 for s,t in zip(expected,rating))/3200
    return np.array(expected),dict(kinds),np.asarray(explicit),float(ev.mse_all)

def avg(m):
    if not len(m):return dict(n=0)
    return dict(n=len(m),MSE=float(m[:,0].mean()),MAE=float(m[:,1].mean()),SER=float(m[:,2].mean()),severe=int(m[:,2].sum()))

def tests(loss,groups,paired):
    ids,where=np.unique(groups,return_inverse=True)
    g=len(ids);weights=np.bincount(where)
    assert g==1976
    total=np.zeros((g,4,3));np.add.at(total,where,loss)
    deltas=np.stack([total[:,i,:]-total[:,j,:] for i,j in itertools.combinations(range(4),2)],axis=1)
    obs=deltas.sum(axis=0);bs=[];extreme=np.zeros_like(obs,dtype=np.int64)
    bootstrap,flip=[np.random.default_rng(k) for k in np.random.SeedSequence(42).spawn(2)]
    steps=10000
    for start in range(0,steps,128):
        shape=(min(128,steps-start),g)
        draw=bootstrap.integers(g,size=shape)
        bs.append(deltas[draw].sum(axis=1)/weights[draw].sum(axis=1)[:,None,None])
        s=2*flip.integers(2,size=shape)-1
        h=(s@deltas.reshape(g,-1)).reshape(-1,6,3)
        extreme+=(abs(h)>=abs(obs)-1e-10).sum(axis=0)
    lo,hi=np.quantile(np.concatenate(bs),[.025,.975],axis=0)
    p=(1+extreme)/(1+steps)
    holm=np.column_stack([paired.holm(p[:,0]),np.array(paired.holm(p[:,1:].ravel())).reshape(-1,2)])
    all18=np.array(paired.holm(p.ravel())).reshape(6,3)
    result=[]
    for j,(a,b) in enumerate(PAIRS):
        z=dict(first=a,second=b,n=len(groups),clusters=g)
        for i,k in enumerate(OUTCOMES):
            z[k]=dict(delta=float(obs[j,i]/len(groups)),ci95=[float(lo[j,i]),float(hi[j,i])],
                      p=float(p[j,i]),adjusted=float(holm[j,i]),holm18=float(all18[j,i]))
        result.append(z)
    return result

def run(tags,rows):
    sys.path[:0]=[str(B/'enhanced378'),str(B/'paired385')]
    import parse377,paired
    assert parse377.selftest()
    loader=SourceFileLoader('official_eval',str(U))
    mod=module_from_spec(spec_from_loader(loader.name,loader));loader.exec_module(mod)
    mask={(r['source'],r['prompt_sha256']):r['index'] for r in tags}
    y=[None]*3200
    for l in lines(Y):
        if l['source']=='stackoverflow':continue
        j=mask[l['source'],l['prompt_sha256']]
        assert y[j] is None and type(l['rating']) is int and 0<=l['rating']<=10
        y[j]=l['rating']
    assert None not in y
    groups=np.array([r['group'] for r in rows])
    split=np.array([r['split'] for r in rows])
    src=np.array([t['source'] for t in tags])
    ok=np.ones(3200,dtype=bool);loss=[];out={};pred={}
    for a in ARMS:
        p,diag,yes,mse=predictions(a,tags,y,mod,parse377)
        pred[a]=p;ok &= yes
        err=abs(p-np.asarray(y))
        m=np.stack([err**2,err,err>=4],axis=1)
        loss.append(m)
        assert avg(m)['MSE']==mse
        out[a]=dict(full=avg(m),parse=diag,by_split={s:avg(m[split==s]) for s in sorted(set(split))},
                    source={s:avg(m[src==s]) for s in sorted(set(src))})
    for a,m in zip(ARMS,loss):out[a]['explicit_common']=avg(m[ok])
    results=tests(np.stack(loss,axis=1),groups,paired)
    return dict(plan=sha(W/'plan.json'),metrics=out,paired=results,common_n=3200,
          reference_zero_count=y.count(0),matched_groups=len(set(groups)),explicit_common=int(ok.sum())),pred,y,groups

def main():
    plan,tags,rows=prepare()
    mode=sys.argv[1]
    assert mode in ('plan','run','verify')
    if mode=='plan':
        assert len(sys.argv)==2
        save('plan.json',plan)
        print('R98_ONLY',sha(W/'plan.json'),len(tags),plan['clusters'])
        return
    assert sys.argv[2:]==[sha(W/'plan.json')] and dump(data(W/'plan.json'))==dump(plan)
    assert not (W/'receipt.json').exists()
    assert (W/'results.json').exists()==(mode=='verify')
    a,p,y,g=run(tags,rows)
    stopped()
    if mode=='run':
        save('results.json',a)
        print('aggregate',sha(W/'results.json'),a['common_n'])
        return
    assert dump(data(W/'results.json'))==dump(a)
    import paired
    group=dict(enumerate(g.tolist()))
    ref=dict(enumerate(y))
    for r in a['paired']:
        z=paired.compare(list(group),group,ref,dict(enumerate(p[r['first']].tolist())),dict(enumerate(p[r['second']].tolist())))
        assert z['primary_p']==r['MSE']['p'] and z['count']['paired']==3200
        for i,k in enumerate(OUTCOMES):
            assert z['delta'][i]==r[k]['delta'] and np.allclose(z['ci95'][i],r[k]['ci95'])
    stopped()
    save('receipt.json',dict(results=sha(W/'results.json'),plan=sha(W/'plan.json'),matched=3200,clusters=1976,verified_comparisons=6,model_calls=0,paused_pid=2761495))
    print('VERIFIED',sha(W/'receipt.json'))
if __name__=='__main__':main()
