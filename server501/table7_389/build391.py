from scope_key import *
from make import run,compare
import concurrent.futures
out=W/'corpus'
def raw():
    for d,h in [('screen','0a8046c3d391a7943e57e5ee36c77d9684d557e4985a0c801728bc8700b3d8de'),('extra','4540c947bc000d075020e56bad1bdf662b7b334afebe9d4a420e1c70893d3026')]:
        o=W/d
        assert sha(o/'receipt.json')==h
        rec=read(o/'receipt.json')
        assert all(sha(o/k)==v for k,v in rec['files'].items())
        n=0
        for z in map(json.loads,(o/'screen.jsonl').open()):
            r=z['result'];f=z['task'].replace('/','_')+'.jsonl'
            if z['runs']:
                a=list(map(json.loads,(o/f).open()))
                assert len(a)==len(z['runs'])*4
                for k,j in enumerate(z['runs']):
                    for l in (0,1):
                        assert a[4*k+l*2]==dict(intent=j[0],j=l) and a[4*k+2*l+1]['done']==j[0]
                        n+=1
            if not isinstance(r,dict):continue
            assert a[-3]['outcome']==a[-1]['outcome']==r['bad']
            assert a[-1]['done']==dig([r['mutant'],r['fn'],r['xs']])
            base=a
            if d=='extra' and 'published' not in r:base=list(map(json.loads,(W/'screen'/f).open()))
            assert base[1]['outcome']==base[3]['outcome']
            assert [a for a in base[1]['outcome'] if a]==r['good']
            assert r['fail']==[not compare(x,y,r['atol']) for x,y in zip(r['good'],r['bad'],strict=True)]
            yield r
        assert rec['processes']==n
def rename(r):
    fn=r['fn'];new='candidate_fn'
    tree=ast.parse(r['code'])
    for a in ast.walk(tree):
        if isinstance(a,ast.FunctionDef) and a.name==fn:a.name=new
        elif isinstance(a,ast.Name) and a.id==fn:a.id=new
    code=ast.unparse(tree)
    if code==r['code']:return None
    key=dig([code,new,r['xs']]);z=[]
    with (out/(r['task'].replace('/','_')+'.jsonl')).open('x') as f:
        for i in range(2):
            emit(f,dict(intent=key,j=i));v=run(code,dict(r,fn=new));emit(f,dict(done=key,j=i,outcome=v));z.append(v)
    return code if z[0]==z[1]==r['good'] else None
def pre():
    rows=list(raw());assert len(rows)==458
    eligible=[];excluded={};codes=set()
    for r in rows:
        if len(r['question'])+len(r['code'])>2450 or len(r['xs'])>28:excluded[r['task']]='size';continue
        if not questions(r):excluded[r['task']]='conditions';continue
        if r['code'] in codes:excluded[r['task']]='duplicate';continue
        codes.add(r['code']);eligible.append(r)
    return eligible,excluded
if __name__=='__main__':
    hold=lock('build391.lock')
    data,excluded=pre()
    plan=dict(n=len(data),projection=dig(data),excluded=excluded,cap=2*len(data),seed=391,src={p:sha(W/p) for p in ['source.py','make.py','domain.py','scope_key.py','worker.py','build391.py']})
    if sys.argv[1]=='check':
        print('CHECK',dig(plan),len(data),Counter(excluded.values()),Counter(x['task'].split('/')[0] for x in data));sys.exit()
    assert sys.argv[1:]==['run',dig(plan)]
    out.mkdir(mode=0o700);save(out/'plan.json',plan)
    bank={};sealed={};challenge={};pub=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for r,ren in zip(data,pool.map(rename,data),strict=True):
            if not ren:excluded[r['task']]='rename_not_equivalent';continue
            q,key=questions(r);xs=r['xs']
            order=sorted(range(len(xs)),key=lambda j:dig([391,r['task'],xs[j]]))
            i=next(j for j in order if r['fail'][j])
            ids={}
            for tag,c in [('clean',r['code']),('bug',r['mutant']),('rename',ren)]:
                pid=dig([c,r['question'],q]);ids[tag]=pid
                assert pid not in bank
                bank[pid]=[dict(x=xs[j],expected=r['good'][j][0],actual=(r['bad'] if tag=='bug' else r['good'])[j][0],lines=(r['bad'] if tag=='bug' else r['good'])[j][1],failed=(tag=='bug' and r['fail'][j])) for j in order]
                pub.append(dict(pid=pid,question=r['question'],code=c,checks=q,domain=[xs[j] for j in order]))
                challenge[pid]=order.index(i)
            sealed[r['task']]=dict(ids=ids,source=r['task'].split('/')[0],kind=r['kind'],labels=[key[j] for j in order],defects=[r['fail'][j] for j in order],published=[j<r.get('published',0) for j in order])
    save(out/'sealed.json',sealed);save(out/'blind.json',sorted(pub,key=lambda a:a['pid']));save(out/'lookup.json',bank);save(out/'challenge.json',challenge);save(out/'excluded.json',excluded)
    save(out/'receipt.json',dict(n=len(sealed),processed=len(data),plan=dig(read(out/'plan.json')),files={f.name:sha(f) for f in out.iterdir()}))
    print('SEALED',sha(out/'receipt.json'),len(sealed),Counter(excluded.values()),Counter(s['source'] for s in sealed.values()))
