from domain import *
import subprocess,tempfile,time,concurrent.futures,signal
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert sha(Path('/usr/bin/bwrap'))=='f99bf784b864f142683940b140b6444728b99accd1815768dc0b70298c40da38'
assert sha(Path('/usr/bin/python3.8'))=='2e833afd6114ff314d879486c01ec19d3d94ef6f8c808d193fb329c98c674097'
def run(code,r):
    assert not safety(code,'fn') and not list(W.glob('STOP*')) and shutil.disk_usage(W).free>3*2**30
    cmd=['/usr/bin/bwrap','--unshare-all','--new-session','--die-with-parent','--cap-drop','ALL']
    for p in ['/usr/bin/python3.8','/usr/lib/python3.8','/lib','/lib64']:
        cmd+=['--ro-bind',p,p]
    cmd+=['--ro-bind',str(W/'worker.py'),'/worker.py','--dev','/dev','--dir','/work','--chdir','/work',
         '--setenv','LC_ALL','C.UTF-8','--','/usr/bin/python3.8','-I','-S','-B','/worker.py']
    packet=dump(dict(code=code,fn=r['fn'],xs=r['xs'])).encode()
    with tempfile.TemporaryFile(dir=W) as fp:
        try:
            rc=subprocess.run(cmd,input=packet,env={},cwd='/',close_fds=True,timeout=4,stdout=fp,stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:return 'timeout'
        if rc in (137,152,-9,-24,153,-25):return 'resource'
        if rc:return 'worker_error_'+str(rc)
        fp.seek(0);z=json.loads(fp.read(65537))
        assert isinstance(z,list) and len(z)==len(r['xs'])
        for v in z:
            if v is not None:
                a,l=v
                assert isinstance(a,str) and len(a)<=150 and l and all(1<=i<=len(code.splitlines()) for i in l)
        return z
def eq(x,y,tol):
    if type(x)!=type(y):return False
    if type(x)==float:return math.isclose(x,y,rel_tol=1e-6,abs_tol=max(1e-6,tol))
    if type(x) in (tuple,list):return len(x)==len(y) and all(eq(a,b,tol) for a,b in zip(x,y))
    return x==y
def compare(a,b,tol):
    return eq(ast.literal_eval(a[0]),ast.literal_eval(b[0]),tol)
def job(r):
    records=[]
    def two(code):
        with (out/(r['task'].replace('/','_')+'.jsonl')).open('a') as f:
            k=dig([code,r['fn'],r['xs']])
            z=[]
            for j in range(2):
                emit(f,dict(intent=k,j=j))
                v=run(code,r)
                emit(f,dict(done=k,j=j,outcome=v));z.append(v)
        records.append([k,(z[0] if type(z[0])==str else 'result') if z[0]==z[1] else 'unstable'])
        if z[0]==z[1] and type(z[0])==list and all(z[0]):return z[0]
    base=two(r['code'])
    if not base:return records,'base'
    for cat,c in mutations(r):
        bad=two(c)
        if not bad:continue
        diff=[not compare(a,b,r['atol']) for a,b in zip(base,bad)]
        if 0<sum(diff)<=len(diff)*.80:
            return records,dict(**r,kind=cat,mutant=c,good=base,bad=bad,fail=diff)
    return records,'no_local_mutation'
if __name__=='__main__':
    lease=lock('build.lock');out=W/'screen'
    data=[];filtered={};seen=set()
    for t in inputs():
        r=prepare(t);key=norm(t['question'])
        if key in seen:r='duplicate'
        seen.add(key)
        if type(r)==str:filtered[t['task_id']]=r
        else:data.append(r)
    plan=dict(code={p:sha(W/p) for p in ['source.py','domain.py','make.py','worker.py']},seeds=389,sources=PINS,projected=dig(data),excluded=filtered,n=len(data),max_workers=5,max_processes=len(data)*26,timeout=4,max_inputs=28,selection='first reproducibly non-equivalent single mutation with >=1 failure and >=20% passing; no scorer used')
    assert len(data)<=326
    if sys.argv[1]=='check':
        assert run('def f(a):\n return a+1',dict(fn='f',xs=['[1]']))==[['2',[2]]]
        print('CHECK',dig(plan),len(data));sys.exit()
    assert sys.argv[1:]==['run',dig(plan)]
    out.mkdir(mode=0o700);save(out/'plan.json',plan)
    os.nice(8)
    stats=Counter();tot=Counter();keep=[]
    with (out/'screen.jsonl').open('x') as f,concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for i,(r,(calls,res)) in enumerate(zip(data,pool.map(job,data),strict=True)):
            emit(f,dict(task=r['task'],runs=calls,result=res))
            stats.update([res if type(res)==str else res['kind']]);tot.update([t for k,t in calls])
            if type(res)!=str:keep.append(res)
            if i%10==0:print(i+1,len(keep),dict(stats),dict(tot))
    assert sum(tot.values())*2<=plan['max_processes']
    for r in data:
        a=(out/(r['task'].replace('/','_')+'.jsonl')).read_text().splitlines()
        assert len(a)%4==0 and all(json.loads(x)['intent']==json.loads(y)['done'] for x,y in zip(a[::2],a[1::2]))
    save(out/'receipt.json',dict(plan=dig(plan),stats=stats,processes=sum(tot.values())*2,status=tot,n=len(keep),files={p.name:sha(p) for p in out.iterdir()}))
    print('SEALED',len(keep),dict(stats),dict(tot))
