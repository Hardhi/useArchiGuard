"""CPU analyses of sealed development trajectories. No submission, weights, or rating calls."""
from runner96 import *
import cards121 as cards
from contract99 import eligible
import audit120

def frozen(parent):
    assert parent==cards.G
    pred=cards.source(parent)
    ledger=read(ROOT/'audit120/ledger.json')
    assert json.loads(dump(audit120.audit(pred)[0]))==ledger
    rows=[r for r in data()[0] if r['active'] and eligible(r)]
    assert len(rows)==len(pred)==109 and len({r['group'] for r in rows})==44
    assert [r['pid'] for r in rows]==[z['pid'] for z in ledger]
    return rows,pred

def job(name,design,analyze,controls,extra=(),parent=cards.G,obtain=frozen):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and __debug__
    os.nice(10)
    lease=lock('cpu.lock')
    assert shutil.disk_usage(ROOT).free>MINFREE+128*1024**2
    assert controls()
    if sys.argv[1:]==['test']:
        print('PASS',name,'synthetic controls only')
        return
    m=sys.argv[1]
    assert m in ('check','run','verify') and sys.argv[-1]==parent
    assert len(sys.argv)==(3 if m=='check' else 4)
    out=ROOT/name
    if m!='verify':assert not os.path.lexists(out)
    else:assert out.resolve()==out and not list(out.rglob('STOP.json'))
    names=set(extra)|{name,'cpu127','cards121','loop108s','audit120','after108s','policy100',
        'contract99','targets105','flat107','runner96','../common91','../runtime91','../journal91'}
    def config():
        return dict(data=RECEIPT,parent=parent,analysis=name,code={n:sha(ROOT/(n+'.py')) for n in sorted(names)},
            design=design,scope='Blind development. CPU only. No GT, no new model calls or candidate executions. Descriptive only.')
    cfg=config();ph=dig(cfg)
    if m!='check':assert ph==sys.argv[2]
    rows,pred=obtain(parent)
    if m=='check':
        print('CHECK',ph,len(rows))
        return
    ledger,summary=analyze(rows,pred)
    assert [x['pid'] for x in ledger]==[r['pid'] for r in rows]
    assert config()==cfg
    blocks={'protocol.json':cfg,'ledger.json':ledger,'summary.json':summary}
    if m=='run':
        out.mkdir(mode=0o700)
        for k,v in blocks.items():save(out/k,v)
        bind(out,ph,list(blocks),dict(calls=0,executions=0))
    assert verify(out,ph)['cost']==dict(calls=0,executions=0)
    assert set(f.name for f in out.iterdir())==set(blocks)|{'complete.json','receipt.json'}
    assert all(read(out/k)==json.loads(dump(v)) for k,v in blocks.items())
    print(m,name,sha(out/'receipt.json'),dig(summary))
