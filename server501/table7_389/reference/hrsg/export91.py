"""R91-95 transport. Only on original host. No GT, scoring or candidate execution."""
from collections import Counter, defaultdict
from pathlib import Path
import sys, hashlib, os, re, json
D=Path(__file__).resolve().parent
B=D.parent
assert __debug__ and str(D)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/faircode_r91_95_dev_20261228'
assert os.getuid()==D.stat().st_uid and D.owner()=='jh'
os.umask(0o077)
R=B/'rq2_r90_native_codegen_20261228'
Z=B/'faircode_r90_ccb_advanced_20261228'
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def key(x):return hashlib.sha256(x.encode()).hexdigest()
def norm(s):return re.sub(r'\s+','',s.removeprefix('\ufeff'))
def section(s,n):
    l,r='--- Start of '+n+' ---','--- End of '+n+' ---'
    assert s.count(l)==s.count(r)==1
    return s.split(l)[1].split(r)[0].strip()
def official():
    assert sha(Z/'data_blind.jsonl')=='3149ff97689fb380791479a8f84a82fb6f91ddcc7697a9bfe3f0e94eae6c30bb'
    assert sha(R/'codegen_blind.jsonl')=='ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365'
    assert sha(R/'inputs_manifest.json')=='a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef'
    lookup=defaultdict(list)
    for l in (Z/'data_blind.jsonl').open():
        x=json.loads(l)
        assert set(x)=={'question','answer','checklists','source','subset'}
        if x['source']=='stackoverflow':continue
        x['checks']=[f for f in x.pop('checklists') if f.strip()]
        assert len(x['checks'])==10
        lookup[x['source'],norm(x['question']),norm(x['answer'])].append(x)
    used=set(); out=defaultdict(list)
    for i,(line,tag) in enumerate(zip((R/'codegen_blind.jsonl').open(),read(R/'inputs_manifest.json'),strict=True)):
        p=json.loads(line);s=p['question'];src=p['source']
        assert tag['source']==src and tag['index']==i and tag['prompt_sha256']==key(s)
        q,a,c=[section(s,n) for n in ('Question','Code','Evaluation Problems')]
        z=[x for x in lookup[src,norm(q),norm(a)] if all(norm(f) in norm(c) for f in x['checks'])]
        if len(z)>1:z=[x for x in z if x['answer'] in s]
        x,=z
        assert id(x) not in used
        used.add(id(x))
        out[src,norm(q),x['answer']].append((tag,s,x))
    assert len(used)==3200
    return out

def pack():
    sys.path.insert(0,str(B/'faircode_r87_dev_20261226'))
    import pilot87 as v
    ds=v.data86()
    assert v.digest(v.config(ds))=='a0080102d866c7b6be7bb8df27c2385c8587416c436892ed2652f68ecc818ed3'
    assert sha(v.OUT/'receipt.json')=='3e435e1cb5c31a86098a8eefcd2e449e3c1007535448db5ebde87a4259f3f004'
    v.require(v.OUT,v.digest(v.config(ds)))
    patch,parents=v.prerequisites(ds)
    st,menus,gs=v.init86(ds,patch)
    idx,bank,tasks,ctx,opts,_,_=ds
    off=official();out=[];tags=set(); agg=Counter()
    # No model sees the outcome store. Public task fields and cached events are separate.
    events={}; ledger=[]
    for k in sorted(tasks):
        t=tasks[k];r=v.j.row(k)
        assert r['split']=='development' and r['case_id']==k
        (tag,p,x),=off[r['source'],norm(r['question']),r['submitted_answer']]
        assert tag['index'] not in tags and norm(t['code'])==norm(x['answer'])
        tags.add(tag['index'])
        for it in r['items']:
            assert norm(x['checks'][it['item_index']])==norm(it['checklist'])
        agg['verified_checklists']+=len(r['items'])
        row=dict(pid=key(k),prompt=p,tag=tag,group=key(norm(x['question'])),source=r['source'],
                 problem=x['question'],answer=x['answer'],checks=x['checks'],active=k in menus,
                 cv=[it['item_index'] for it in ctx[k]['items']] if k in ctx else [],
                 anchor=[],graph=[],options=[])
        out.append(row)
        if k not in st:continue
        row['anchor']=st[k]['facts']
        if k not in menus:continue
        d=ctx[k]
        row['graph']=[(n,sorted(tags0),sorted(nb),w,mean) for n,tags0,nb,w,mean in gs[k]]
        private={}
        for h,o in sorted(menus[k].items()):
            if h in {f['input_key'] for f in row['anchor']}:continue
            u=o['u'];ev=bank[k][u]
            assert v.a.exact(k,o['spec'],o['input'])==ev['test'] and v.legal(k,o)
            fact=v.resolve(k,d,dict(o,input_key=h),ev)
            assert fact['input_key']==h and (v.good(fact) or not v.hit([fact]))
            private[h]=fact
            row['options'].append(dict(id=h,input=o['input'],features=list(v.signal(k,o)),
                 condition=o['condition'],affinity=[float(m[0]) for m in d['mt'][u]['aff']]))
        assert len(private)==len(row['options'])>=5
        events[row['pid']]=private
        ledger.append(dict(pid=row['pid'],choices=len(private),events=key(dump(private)),row=key(dump(row))))
    out.sort(key=lambda x:x['tag']['index'])
    assert len(tags)==len(out)==547 and len(events)==233 and sum(len(row['cv']) for row in out)==594
    assert sum(len(x) for x in events.values())==5617
    summary=dict(**agg,programs=len(out),CV_programs=len(st),CV_items=594,active=len(menus),
                 input_only_candidates=5617,corrected_anchors=len(patch),extra_executions=0,model_calls=0,
                 targets_read=False,graph_hint_digest=v.r.old.plan(ds)['hrsg'],parents=parents,
                 legacy_origin='R82 hints, checkpoint identity not established; development only',
                 private_outcomes='Controller only after commitment; no official ratings',script=sha(Path(__file__)))
    return {'dev.json':out,'controller.json':events,'ledger.json':ledger,'summary.json':summary}

def main():
    mode=sys.argv[1];assert mode in ('check','export','verify')
    out=D/'blind01'
    assert mode=='verify' or not out.exists()
    data=pack()
    print('preflight',key(dump(data['summary.json'])),data['summary.json'])
    if mode=='check':return
    expected=key(dump(data['summary.json']))
    assert expected==sys.argv[2]
    hashes={n:key(dump(d)+'\n') for n,d in data.items()}
    data['receipt.json']=dict(files=hashes,source=expected)
    if mode=='export':
        out.mkdir(mode=0o700)
        for n,z in data.items():
            with (out/n).open('x',encoding='utf8') as f:
                f.write(dump(z)+'\n');f.flush();os.fsync(f.fileno())
    for n,z in data.items():assert sha(out/n)==key(dump(z)+'\n')
    print('verified',sha(out/'receipt.json'),hashes)
if __name__=='__main__':main()
