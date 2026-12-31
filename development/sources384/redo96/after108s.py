"""Post-verify paired analysis. No ratings, prompts, models or submissions executed."""
from runner100 import *
from exec109 import safe_prefix
from contract99 import eligible
from interface99 import signature
import paired110 as p
import loop108s as v

def source(h):
    root=ROOT/v.NAME;plan=read(ROOT/(v.NAME+'.plan.json'))
    assert plan['gate']==v.GATE and plan['arms']==['TypedFirst',*v.ARMS]
    assert all(sha(D/k)==val for k,val in plan['code'].items())
    assert not list(root.rglob('STOP.json')) and sha(root/'receipt.json')==h
    assert not any(Path('/proc',str(read(f)['pid'])).exists() for f in root.glob('part_*/admission.json'))
    c=verify(root,dig(plan))['cost']
    assert c['calls']==chain(root,dig(plan))[2]<=2289 and c['processes']==safe_prefix(root)<=4360
    return read(root/'predictions.json'),read(root/'summary.json')

def analyze(rows,pred,summary):
    pairs=[];by=defaultdict(Counter);details=[];totals=defaultdict(Counter)
    for r in rows:
        if not r['active'] or not eligible(r):continue
        k=r['pid'];z=pred[k];v.metrics(r,z,totals)
        group=r['group'];x=p.endpoints108(z);typ=signature(r)['kind']
        pairs.append((group,x))
        record=dict(pid=k,group=group,interface=typ,common=z['common'] is not None,paired=x,arms={})
        for arm,h in z['arms'].items():
            inputs=set();edges=set();failed=set();bound=set();stages=[]
            for i,a in enumerate(h,1):
                assert a['round']==i<=5
                e=a['event'];key=e.get('key');state=e['state']
                fresh=set(map(tuple,a['arcs'] or []))-edges
                c=Counter(tries=1,invalid=int(a['status'] not in ('ok','stop','duplicate')),
                    cut=int(a['cut']),stop=int(state=='stop'),duplicate=int(state=='duplicate'),
                    exposed=int(a['exposed']),measured=int(a['hit'] is not None),hit=int(a['hit'] is True),
                    new_arc=int(bool(fresh)),new_input=int(bool(key) and key not in inputs),
                    unknown=int(state=='UNKNOWN'),new_failure_input=int(state in FAIL and key not in failed),
                    unbound=int(a['link']=='UNATTRIBUTED_FAILURE'),
                    new_bound_item=int(a['link']=='VIOLATION' and a['item'] not in bound))
                if key:inputs.add(key)
                edges.update(fresh)
                if state in FAIL:failed.add(key)
                if a['link']=='VIOLATION':bound.add(a['item'])
                for lab in (arm,arm+'_'+typ,arm+'_r'+str(i)):by[lab].update(c)
                stages.append(dict(c))
            record['arms'][arm]=stages
        details.append(record)
    assert len(pairs)==len(pred)==109 and len({g for g,x in pairs})==44
    assert summary['arms']==dict(totals)
    return details,dict(paired=p.paired(pairs),funnel=dict(by))

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and p.test()
    os.nice(8);lease=lock('cpu.lock')
    assert sha(ROOT/'paired110.py')=='ba4cc0e982d1991480b58dcb9e0f36e132afc2ee51ba0b36f3cff13d4ed4ac63'
    m=sys.argv[1]
    if m=='test':
        v.pins();print('paired controls passed; no results read');return
    assert m in ('check','run','verify')
    h=sys.argv[-1];pred,summary=source(h)
    cfg=dict(parent=h,data=RECEIPT,code={n:sha(ROOT/n) for n in ('paired110.py','after108s.py')},
        primary='109 programs / 44 questions paired; flat first vs typed; common edge by 5 tied vs old and prompt vs tied; any verified run repair vs no repair. All 109 retained. Family four, 10000 question bootstrap + signflip Holm. No formal score.',
        warning='Additional failing input is not a distinct defect. No opportunity or missing execution is not successful discovery.')
    ph=dig(cfg);out=ROOT/'after108s'
    if m=='check':print('CHECK',ph);return
    assert sys.argv[2]==ph and shutil.disk_usage(ROOT).free>MINFREE+64*1024**2
    ledger,metrics=analyze(data()[0],pred,summary)
    blobs={'protocol.json':cfg,'summary.json':metrics,'ledger.json':ledger}
    if m=='run':
        assert not os.path.lexists(out)
        out.mkdir(mode=0o700)
        for k,vv in blobs.items():save(out/k,vv)
        bind(out,ph,list(blobs),dict(calls=0,executions=0))
    assert verify(out,ph)['cost']==dict(calls=0,executions=0)
    assert all(read(out/k)==json.loads(dump(vv)) for k,vv in blobs.items())
    print(m,sha(out/'receipt.json'),metrics['paired'])
if __name__=='__main__':main()
