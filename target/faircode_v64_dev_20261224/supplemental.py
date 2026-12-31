"""Development-only corrections and two separate, problem-specific tests of scope."""
from scoring import *
import ast
path=D/'supplement01'
src=source_files+' supplemental.py supplemental_box.py'
MED='796870f68bf83cc63e9ab737d37c7967cd4cf994e21948041c70f31f0f83b258'
PREFIX='19ed3f3a9346d65680a88cddc37a059c5486ec825d86dc0e15eab961b823e431'

def nonunique(r):
    return bool(re.search(r'\b(?:print|output|return|give)\s+(?:any|one of)\b',r['question'],re.I))
def escaped(t):
    return t['mode']=='stdin' and re.search(r'&(?:lt|gt);',t['input']) is not None
def oracle(q,args):
    if q==MED:
        v,=args
        assert 1<=len(v)<=16 and all(1<=x<=100000 for x in v)
        counts=sorted(len(set(v[i:j])) for i in range(len(v)) for j in range(i+1,len(v)+1))
        return counts[(len(counts)-1)//2]
    assert q==PREFIX
    v,n=args
    assert len(v)==n>0 and all(isinstance(x,str) for x in v)
    return ''.join(next(iter(set(p))) for p in __import__('itertools').takewhile(lambda p:len(set(p))==1,zip(*v)))
def catalog(r):
    ts=probe.catalog(r)
    if not ts or nonunique(r):return []
    more=[]
    def put(t,inp,y,src):
        v=dict(mode=t['mode'],input=inp,expected=y,source=src,owner=None)
        v['test_ref']=digest([r['fact_package_sha256'],v])
        more.append(v)
    for t in ts:
        if escaped(t):
            x=t['input'].replace('&lt;','<').replace('&gt;','>')
            put(t,x,t['expected'],'decoded_statement_stdio')
    q=digest(r['question'])
    if q in (MED,PREFIX):
        assert len(ts)==3 and all(t['mode']==('solution' if q==MED else 'assert') for t in ts)
        for t in ts:
            assert oracle(q,ast.literal_eval(t['input'][1]))==ast.literal_eval(t['expected'])
        singleton=any('length 1' in i['checklist'] for i in r['items'] if i['dimension']==CV)
        vs=[[[1,1,2,3]],[[1] if singleton else [1,1,1,1]]] if q==MED else [[['ab','abc'],2],[['','abc'],2]]
        for args in vs:put(ts[0],[ts[0]['input'][0],repr(args)],repr(oracle(q,args)),'case_study')
    assert len(ts)-sum(map(escaped,ts))+len(more)<=5
    return more

def plan():
    assert sha256(cpu/'complete.json')==cpu_hash
    verify(cpu)
    jobs=[(cid,t) for cid,(r,_) in rows.items() for t in catalog(r)]
    spec=dict(stage='development',source=sources(src),parent=sha256(p/'complete.json'),targets_read=False,
        input=cpu_hash,model_limit=0,sandbox_limit=2*len(jobs),jobs=digest(jobs),timeout=4,
        policy='Replace HTML entities lt/gt in statement I/O, quarantine nonunique output. Two task-specific oracle studies excluded from pooled outcomes.')
    assert len(jobs)<=24
    return jobs,spec
def review(jobs,spec):
    import supplemental_box as box
    verify(path)
    assert read(path/'protocol.json')==spec
    check_pairs(path,2*len(jobs))
    ev=[x for x in entries(path/'ledger.jsonl') if x['status']=='done']
    out=[]
    for n,(cid,t) in enumerate(jobs):
        pair=[ev[2*n+i]['result'] for i in range(2)]
        assert all(ev[2*n+i]['key']==digest([cid,t,i]) for i in range(2))
        state=box.validate_pair(rows[cid][0],t,pair)
        out.append(dict(cid=cid,test=t,pair=pair,state=state))
    assert read(path/'checks.json')==out
    return out
def execute(jobs,spec):
    import supplemental_box as box
    path.mkdir(mode=0o700);save(path/'protocol.json',spec)
    out=[]
    with (path/'ledger.jsonl').open('x') as f:
        for n,(cid,t) in enumerate(jobs):
            r=rows[cid][0];pair=[]
            for i in range(2):
                tag=dict(ordinal=2*n+i+1,key=digest([cid,t,i]))
                log(f,dict(**tag,status='intent'))
                pair.append(box.once(r,t))
                log(f,dict(**tag,status='done',result=pair[-1]))
            out.append(dict(cid=cid,test=t,pair=pair,state=box.validate_pair(r,t,pair)))
    check_pairs(path,2*len(out))
    assert spec==plan()[1]
    save(path/'checks.json',out)
    seal(path,'ledger.jsonl checks.json protocol.json',calls=2*len(out),confirmed=sum(v['worker_confirmed'] for c in out for v in c['pair']),states=Counter(c['state'] for c in out))
    for k in review(jobs,spec):print(k['cid'],k['test']['source'],k['state'])
if __name__=='__main__':
    jobs,spec=plan()
    print(digest(spec),len(jobs),Counter(t['source'] for cid,t in jobs))
    if sys.argv[1]=='run':
        assert sys.argv[2]==digest(spec)
        execute(jobs,spec)
