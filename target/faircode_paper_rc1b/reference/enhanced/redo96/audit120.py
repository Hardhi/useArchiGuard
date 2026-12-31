"""R108s locked developer outputs: what information can the next decision actually use?"""
from runner100 import *
import after108s,flat107
from policy100 import link
from contract99 import eligible
from targets105 import predicates

J='af11aca26b374b4eb413c50c3fa4afb9480c206255b5555b168af213ff585e7a'
A='76e492b9597490bc3a995dc340db9344aa85fad135843dcf2c33b7bb9ca7aa97'
def one_change(left,right):
    x,y=left.split(),right.split()
    return len(x)==len(y) and sum(a!=b for a,b in zip(x,y))==1

def tests():
    assert one_change('4 2','4 3') and not one_change('4 2','3 1')
    assert not one_change('4','4 0') and not one_change('4','4')
    for q in ('Does the code handle all inputs?','Can the program correctly handle all valid inputs?'):
        assert link(q,'EXCEPTION')=='VIOLATION'
        for state in ('PASS','UNKNOWN','domain','duplicate'):
            assert link(q,state)!='VIOLATION'
    for q in ('Does the solution handle empty lists?', 'Does the program handle all inputs efficiently?',
              'Does the solution handle all inputs without errors?', 'Does the code handle all inputs only for primes?'):
        assert link(q,'OUTPUT_MISMATCH')=='UNATTRIBUTED_FAILURE'
    return True

def parents(h):
    assert h==J
    root=ROOT/'after108s'
    assert sha(root/'receipt.json')==A
    cfg=read(root/'protocol.json')
    assert cfg['parent']==J and all(sha(ROOT/k)==v for k,v in cfg['code'].items())
    assert verify(root,dig(cfg))['cost']==dict(calls=0,executions=0)
    return after108s.source(h)[0]

def describe(r,h):
    f=eligible(r)
    active={(p['line'],p['entry']) for p in predicates(r)}
    c=Counter(n=1,can_target=int(bool(active)),universal=int(any(link(r['checks'][i],'EXCEPTION')=='VIOLATION' for i in r['cv'])))
    batch=[];values=[];failures=set();mapped=set();seen=set()
    for i,a in enumerate(h,1):
        e=a['event'];state=e['state'];item=a['item']
        assert i==a['round'] and i<=5 and item-1 in r['cv']
        assert a['link']==link(r['checks'][item-1],state)
        valid='key' in e and state in FAIL|{'PASS'}
        bad=state in FAIL
        scope={k+1 for k in r['cv'] if link(r['checks'][k],state)=='VIOLATION'}
        arc=set(map(tuple,e.get('edges',[])))&active if valid else set()
        assert arc==set(map(tuple,a['arcs'] or []))
        late=i>1
        x=flat107.encode(f,a['input']) if valid else None
        opp=[v for v in values if v[1]!=bad] if valid else []
        bound=a['link']=='VIOLATION'
        step=dict(round=i,kind=a['kind'],item=item,status=state,ref=e.get('key'),prior=len(values),
            exposed=a['exposed'],planned=a['planned'],verified=valid,bound=bound,repair=a['repair'],
            failure=bad,new_branch=bool(arc-seen),pair=bool(opp),single_field=any(one_change(z[0],x) for z in opp),
            same_arcs=any(z[2]==set(map(tuple,e['edges'])) for z in opp),other_scope=bool(scope-{item}),
            first_bound=bound and not mapped,first_failure=bad and not failures)
        if bad:
            assert valid
            failures.add(e['key'])
            c['failed_inputs']+=1
            if bound:
                mapped.add(item)
                c['linked_inputs']+=1
            else:
                c['unbound_inputs']+=1
                c['could_redirect' if scope else 'no_strict_item']+=1
        if valid:values.append((x,bad,set(map(tuple,e['edges']))))
        seen.update(arc)
        batch.append(step)
        c['late_duplicate']+=int(late and state=='duplicate')
        c['late_rounds']+=int(late)
        c['late_no_fact']+=int(late and not step['prior'])
    c.update(failed=int(bool(failures)),bound=int(bool(mapped)),only_unbound=int(bool(failures and not mapped)),
             failed_items=len(mapped),verified=int(bool(values)),fresh_edges=len(seen))
    for k in ('first_failure','first_bound','single_field','new_branch','same_arcs','pair','other_scope'):
        c['late_'+k+'_program']=int(any(z[k] for z in batch[1:]))
    return batch,c
def audit(pred):
    by=defaultdict(Counter);records=[]
    for r in data()[0]:
        if not r['active'] or not eligible(r):continue
        k=r['pid'];v=pred[k];rec=dict(pid=k,group=r['group'],lead=v['lead_valid'],arms={})
        for arm,h in v['arms'].items():
            z,c=describe(r,h)
            for tag in (arm,arm+'_lead'+str(int(v['lead_valid']))):by[tag].update(c)
            rec['arms'][arm]=dict(stages=z,totals=c)
        records.append(rec)
    assert len(records)==len(pred)==109 and len({r['group'] for r in records})==44
    return records,dict(by)

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1' and tests()
    os.nice(8);lease=lock('cpu.lock')
    mode=sys.argv[1]
    if mode=='test':
        print('PASS contrast, binding negative controls');return
    pred=parents(sys.argv[-1]);out=ROOT/'audit120'
    cfg=dict(parent=J,after=A,blind=RECEIPT,code={k:sha(ROOT/k) for k in
        ('audit120.py','after108s.py','loop108s.py','policy100.py','targets105.py','flat107.py')},
        design='No new submissions, model calls or ratings. R108s four arms, all programs; compare observed failures, strict item reachability and contrasting passing/failing tests. Same arcs is set, not order. A field is a flat token, not a semantic feature or cause.')
    ph=dig(cfg)
    if mode=='check':print('CHECK',ph);return
    assert mode in ('run','verify') and sys.argv[2]==ph and shutil.disk_usage(ROOT).free>MINFREE+64*1024**2
    ledger,totals=audit(pred)
    blobs={'protocol.json':cfg,'summary.json':totals,'ledger.json':ledger}
    if mode=='run':
        assert not os.path.lexists(out)
        out.mkdir(mode=0o700)
        for k,v in blobs.items():save(out/k,v)
        bind(out,ph,list(blobs),dict(calls=0,executions=0))
    assert verify(out,ph)['cost']==dict(calls=0,executions=0)
    assert all(read(out/k)==json.loads(dump(v)) for k,v in blobs.items())
    print(mode,sha(out/'receipt.json'),dict(totals['Full']))
if __name__=='__main__':main()
