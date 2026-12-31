from more import *
from collections import defaultdict
def level(z):
    if type(z)==int:
        for d in (-1,1,2,-2):
            if abs(z+d)<2000 and (z<=0 or z+d>0):yield z+d
    if type(z) in (tuple,list,str):
        t=type(z)
        if len(z)>=2:
            yield z[::-1]
            yield z[1:]+z[:1]
            yield z[-1:]+z[:-1]
            for i in range(len(z)-1):yield z[:i]+z[i:i+2][::-1]+z[i+2:]
        if t in (tuple,list):
            for i,v in enumerate(z):
                if type(v)==int:
                    for w in level(v):yield z[:i]+t([w])+z[i+1:]
def amplify(r):
    base=[ast.literal_eval(x) for x in r['xs']]
    aug=set()
    for x in base:
        for j,a in enumerate(x):
            if all(len(y)==len(x) and type(y[j])==type(a) for y in base):
                vals=[y[j] for y in base]
                for v in itertools.chain(vals,level(a)):
                    if type(v)==int and not (min(vals)<=v<=max(vals)):continue
                    row=x[:j]+[v]+x[j+1:]
                    if valid(row) and len(repr(row))<=112:aug.add(repr(row))
    return r['xs']+sorted(aug-set(r['xs']),key=lambda x:dig([390,r['task'],x]))[:24]
def variants(r):
    yield from mutations(r)
    tree=ast.parse(r['code'])
    fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==r['fn']),None)
    if not fn:return
    x=[ast.literal_eval(s) for s in r['xs']]
    options=[]
    for i,arg in enumerate(fn.args.args):
        a=arg.arg
        if not all(len(row)>i for row in x):continue
        vs=[row[i] for row in x]
        def op(cat,e):
            old=list(fn.body);fn.body.insert(0,ast.parse(a+' = '+e).body[0])
            options.append((cat,ast.unparse(tree)));fn.body=old
        if all(type(z)==int for z in vs):
            op('arithmetic',a+' // 2 * 2');op('boundary','max(1, '+a+')');op('arithmetic','abs('+a+')')
        if all(type(z)==str for z in vs):
            for mode in ('lower','upper','strip','rstrip'):op('format',a+'.'+mode+'()')
        if all(type(z) in (tuple,list,str) for z in vs):op('ordering',a+'[::-1]')
        if all(type(z)==list for z in vs):
            op('ordering','sorted('+a+')');op('multiplicity','list(dict.fromkeys('+a+'))')
    yield from sorted(options,key=lambda z:dig([390,r['task'],z]))
def job2(ri):
    r=dict(ri);calls=[];secondary='expected' in r
    f=out/(r['task'].replace('/','_')+'.jsonl')
    def twice(c):
        k=dig([c,r['fn'],r['xs']]);res=[]
        with f.open('a') as log:
            for j in range(2):
                emit(log,dict(intent=k,j=j));v=run(c,r);emit(log,dict(done=k,j=j,outcome=v));res.append(v)
        calls.append([k,'unstable' if res[0]!=res[1] else (res[0] if type(res[0])==str else 'result')])
        if res[0]==res[1] and type(res[0])==list:return res[0]
    prior=set()
    if secondary:
        n0=len(r['xs']);r['xs']=amplify(r)
        if len(set(r['xs']))<9:return calls,'domain'
        base=twice(r['code'])
        if not base or not all(base[:n0]) or not all(compare(v,[y],0) for v,y in zip(base[:n0],r.pop('expected'),strict=True)):return calls,'base'
        ix=[j for j,v in enumerate(base) if v]
        if len(set(r['xs'][j] for j in ix))<9 or len(set(r['xs'][:n0]))!=n0:return calls,'domain_after_check'
        r['xs']=[r['xs'][j] for j in ix];base=[base[j] for j in ix]
        r['published']=n0
    else:
        n0=0
        history=[json.loads(z) for z in (W/'screen'/f.name).read_text().splitlines()]
        assert history[0]['intent']==dig([r['code'],r['fn'],r['xs']]) and history[1]['outcome']==history[3]['outcome']
        base=history[1]['outcome'];assert type(base)==list and all(base)
        prior={u['intent'] for u in history[::2]}
    for cat,c in variants(r):
        k=dig([c,r['fn'],r['xs']])
        if k in prior:continue
        prior.add(k)
        if len(calls)>=22:break
        bad=twice(c)
        if not bad or not all(bad):continue
        diff=[not compare(a,b,r['atol']) for a,b in zip(base,bad)]
        if 0<sum(diff)<=len(diff)*.8 and (not n0 or any(diff[:n0])):
            return calls,dict(**r,kind=cat,mutant=c,good=base,bad=bad,fail=diff)
    return calls,'no_local_mutation'
if __name__=='__main__':
    assert sha(W/'screen/receipt.json')=='0a8046c3d391a7943e57e5ee36c77d9684d557e4985a0c801728bc8700b3d8de'
    assert all(sha(W/'screen'/p)==v for p,v in read(W/'screen/receipt.json')['files'].items())
    out=W/'extra';lease=lock('extra.lock')
    left={z['task'] for z in map(json.loads,(W/'screen/screen.jsonl').open()) if z['result']=='no_local_mutation'}
    data=[prepare(t) for t in inputs() if t['task_id'] in left]+list(pool())
    plan=dict(n=len(data),v=390,src={p:sha(W/p) for p in ['source.py','domain.py','make.py','worker.py','more.py','augment.py']},projection=dig(data),max_processes=44*len(data),max_workers=5,source_match='no duplicate programs from screen; new local input transformations only. Supplemental MBPP original: pass all original assertions, mutant fails a published assertion, differential extended cases separate.')
    assert len(data)==437
    if sys.argv[1]=='check':print(dig(plan));sys.exit()
    assert sys.argv[1:]==['run',dig(plan)]
    os.nice(8);out.mkdir(mode=0o700);save(out/'plan.json',plan)
    stats=Counter();tot=Counter();ok=Counter()
    with (out/'screen.jsonl').open('x') as f,concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for i,(r,(calls,res)) in enumerate(zip(data,pool.map(job2,data),strict=True)):
            emit(f,dict(task=r['task'],runs=calls,result=res))
            stats.update([res if type(res)==str else res['kind']]);tot.update([t for k,t in calls])
            if type(res)==dict:ok[r['task'].split('/')[0]]+=1
            if i%20==0:print(i+1,dict(ok),dict(stats),dict(tot))
    assert sum(tot.values())*2<=plan['max_processes']
    save(out/'receipt.json',dict(plan=dig(plan),stats=stats,processes=sum(tot.values())*2,status=tot,sources=ok,files={p.name:sha(p) for p in out.iterdir()}))
    print('SEALED',dict(ok),dict(stats),dict(tot))
