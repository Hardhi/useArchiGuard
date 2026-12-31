"""Target only. Build public input-to-route crosswalk, never load ratings or model output."""
from pathlib import Path
import os,sys,hashlib,json,fcntl
from collections import Counter
D=Path(__file__).resolve().parent
B=D.parent
assert __debug__ and D.owner()=='jh' and str(D)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219/faircode_cpu99_20261228'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['PYTHONHASHSEED']=='42'
os.umask(0o077)
A=B/'faircode_r91_95_dev_20261228'
src=B.parent/'data/v4/inputs.jsonl'
routes=B/'quarantine_routes_matched_01/routes_pcr.jsonl'
def sha(p):
    assert p.resolve()==p
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(A/'export91.py')=='fb202e80bfbda88b05cafc724d92e38b25ab63318d90a627a32a093494929295'
sys.path.insert(0,str(A))
from export91 import official,key,norm,section,dump,read
def save(p,z):
    with p.open('x',encoding='utf8') as f:
        f.write(dump(z)+'\n');f.flush();os.fsync(f.fileno())
def config():
    a=D/'align112'
    assert sha(a/'receipt.json')=='b45c2df5520e55840c43ee6936c89194d2adb094221f4b0d2f9b1c9faced5817'
    assert read(a/'receipt.json')['complete']==sha(a/'complete.json')
    c=read(a/'complete.json');assert not c['targets_read']
    assert all(sha(a/k)==v for k,v in c['files'].items())
    assert sha(src)=='dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0'
    assert sha(routes)=='61fb481b68fe21b7fe4397ca199b8bb7467bda96c128a30d5249988e4e51c730'
    binding=B/'quarantine_route_binding_01/binding.json'
    assert sha(binding)=='77c431f7b4c490bd93f374f7548c51bea5fc338351f37386f986d72613881943'
    b=read(binding);assert b['routes']['matched']==sha(routes)
    m=routes.parent/'route_manifest.json'
    assert sha(m)==b['manifests']['matched']
    assert not read(m)['targets_read'] and not read(m)['codehacks_included']
    assert read(m)['checkpoint_sha256']==b['checkpoint']=='e84596cb7245b5b1c1d8c33c28d6b824116026829ffd9d7acb9f90c7cef74a21'
    return dict(code=sha(Path(__file__)),source=sha(src),parser=sha(A/'export91.py'),
        routes=sha(routes),prior=sha(a/'receipt.json'),blind=True,scope='Crosswalk only. Retain every official input; fallback only when absent. Not inference admission.')

def join():
    lookup=official();table={};eligible={};split=Counter();n_items=Counter();seen=set();groups={}
    align=read(D/'align112/ledger.json')
    for bucket in lookup.values():
        for tag,text,x in bucket:
            i=tag['index'];assert align[i]['prompt_sha256']==key(text)==tag['prompt_sha256']
            assert i not in table and x['source']==align[i]['source']
            table[i]=dict(index=i,source=x['source'],prompt=key(text),group=key(norm(section(text,'Question'))),
                          split='fallback',matched=False,items=0,cv=0)
    assert set(table)==set(range(3200))
    with src.open() as inputs,routes.open() as graph:
        for rownum,(ln,rg) in enumerate(zip(inputs,graph,strict=True)):
            a=json.loads(ln);g=json.loads(rg);cid=a['case_id'];s=a['split']
            assert cid not in seen and g['case_id']==cid
            assert not g['no_v76_matched_weight_spec']['target_labels_read']
            seen.add(cid)
            assert groups.setdefault(a['problem_id'],s)==s
            assert key(a['submitted_answer'])==a['submitted_answer_sha256']
            candidates=lookup[a['source'],norm(a['question']),a['submitted_answer']]
            matched=[(t,x) for t,_,x in candidates if all(
                norm(x['checks'][it['item_index']])==norm(it['checklist']) for it in a['items'])]
            assert len(matched)==1,('ambiguous',rownum,len(candidates),len(matched))
            tag,x=matched[0];i=tag['index'];item=table[i]
            assert not item['matched'] and item['source']==a['source']
            cv=sum(it['dimension']=='Correctness Verification' for it in a['items'])
            split[s]+=1;n_items[s]+=len(a['items']);n_items[s+'_cv']+=cv
            item.update(matched=True,case=key(cid),row=rownum,route=key(rg),split=s,
                        cv=cv,items=len(a['items']),supported=bool(g['encoder_supported']))
    assert split=={'development':547,'evaluation':2511} and len(seen)==3058
    assert n_items=={'development':1063,'evaluation':4880,'development_cv':594,'evaluation_cv':2717}
    rows=[table[i] for i in range(3200)]
    fallback=Counter(t['source'] for t in rows if not t['matched'])
    assert sum(fallback.values())==142 and len({t['group'] for t in rows})==1976
    dev={t['group'] for t in rows if t['split']=='development'}
    return rows,dict(total=3200,split=split,items=n_items,fallback_by_source=fallback,groups=1976,
            route_supported=sum(t.get('supported',False) for t in rows),
            same_question_as_dev=Counter(t['split'] for t in rows if t['group'] in dev))

if __name__=='__main__':
    os.nice(10)
    lease=(D/'cpu.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=sys.argv[1];assert m in ('check','run','verify')
    out=D/'match134'
    if m!='verify':assert not os.path.lexists(out)
    cfg=config();ph=key(dump(cfg))
    if m!='check':assert ph==sys.argv[2]
    rows,summary=join()
    assert cfg==config()
    if m=='check':print('CHECK',ph,summary);sys.exit()
    data={'protocol.json':cfg,'ledger.json':rows,'summary.json':summary}
    if m=='run':
        out.mkdir(mode=0o700)
        for k,v in data.items():save(out/k,v)
    assert all(read(out/k)==v for k,v in data.items())
    cc=dict(protocol=ph,files={k:sha(out/k) for k in data},targets_read=False,calls=0,executions=0)
    if m=='run':save(out/'complete.json',cc)
    assert read(out/'complete.json')==cc
    receipt=dict(complete=sha(out/'complete.json'))
    if m=='run':save(out/'receipt.json',receipt)
    assert read(out/'receipt.json')==receipt
    print(m,sha(out/'receipt.json'),summary)
