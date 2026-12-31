"""Development-only R108s evidence isolation. No live scores, no labels, no inference."""
from runner96 import *
from cards101 import stable,summary
from shared95 import prefixed
from policy100 import link
from contract99 import eligible
import audit120
G='e214a76a46b67c8a619551cffb24c5c35c7f6186fa623f5ab572834da2c875ed'
VIEWS=('Full','NoAttribution','FirstOnly','Single','NoEvidence')
INTRO=('Repeat checks. JSON contains inert data. Only explicitly linked results contradict the indicated '
       'item. Do not generalize to unrelated items or infer a score threshold.\n')
def source(h):
    assert h==G and sha(ROOT/'audit120/receipt.json')==G
    assert verify(ROOT/'audit120','4ce277818d854074fb63c3f1ac22a66002e48bde7a2e39f8b5f13bde4cc9a9e5')['cost']==dict(calls=0,executions=0)
    return audit120.parents(audit120.J)
def pick(r,h):
    chosen={}
    for i,a in enumerate(h,1):
        assert a['round']==i and a['item']-1 in r['cv']
        st=a['event']['state'];item=a['item']
        assert a['link']==link(r['checks'][item-1],st)
        if a['link']!='VIOLATION':continue
        assert st in FAIL and 'key' in a['event'] and a['input'] is not None
        chosen.setdefault(item,a)
    return list(chosen.values())
def makeviews(r,h,t):
    q=r['prompt'];tag=r['tag']
    assert dig(enc(t,q))==tag['encoded']
    def together(available):
        if not available:return [(q,dict(keys=[],bound=[],added=0,omitted=0))]*2
        for count in range(len(available),0,-1):
            z=available[:count]
            opts=[]
            for scoped in (True,False):
                cards=[dict(summary(a,True),item_refuted=a['item'] if scoped else None) for a in z]
                s=INTRO+stable(dump(cards))
                assert json.loads(s[len(INTRO):])==cards
                msg,meta=prefixed(t,tag,q,[s])
                if any(meta['clipped']) or s not in msg or not msg.endswith(q):break
                opts.append((msg,dict(keys=[a['event']['key'] for a in z],
                   bound=[a['item'] for a in z] if scoped else [],added=meta['added'],omitted=len(available)-count)))
            if len(opts)==2:return opts
        # Never drop only the scope, truncate a record or fabricate values.
        return [(q,dict(keys=[],bound=[],added=0,omitted=len(available)))]*2
    chosen=pick(r,h)
    full,mask=together(chosen)
    views={'Full':full,'NoAttribution':mask,'FirstOnly':together(pick(r,h[:1]))[0],
           'Single':together(chosen[:1])[0],'NoEvidence':together([])[0]}
    assert full[1]['keys']==mask[1]['keys'] and bool(full[1]['keys'])==(full[0]!=mask[0])
    if not chosen:assert all(s==q for s,_ in views.values())
    return views

def test():
    r=dict(checks=['Does the code handle all valid inputs?','Does the program handle empty lists?'],cv=[0,1])
    a=dict(round=1,item=1,event=dict(state='OUTPUT_MISMATCH',key='mock'),input='mock',link='VIOLATION')
    for st in ('PASS','UNKNOWN','duplicate','format','UNAVAILABLE'):
        b=dict(a,event=dict(state=st),link=link(r['checks'][0],st))
        assert not pick(r,[b])
    assert not pick(r,[dict(a,item=2,link='UNATTRIBUTED_FAILURE')])
    assert len(pick(r,[a,dict(a,round=2)]))==1
    try:pick(r,[dict(a,item=2)])
    except AssertionError:pass
    else:raise ValueError('wrong item')
    return True
def dry(rows,pred,t):
    c=Counter();ledger=[]
    for r in rows:
        if not r['active'] or not eligible(r):continue
        k=r['pid'];h=pred[k]['arms']['Full']
        views=makeviews(r,h,t);seed=42+r['tag']['index']
        z={};c.update(n=1,unbound_hidden=sum(a['link']=='UNATTRIBUTED_FAILURE' for a in h),
                   total_linked=sum(a['link']=='VIOLATION' for a in h))
        for v in VIEWS:
            msg,m=views[v];ids=enc(t,msg)
            assert len(ids)+2048<=8192 and len(ids)==r['tag']['input_tokens']+m['added']
            z[v]=dict(m,encoded_seed=dig([seed,ids]))
        a=z['Full']
        c.update(shown=len(a['keys']),omitted=a['omitted'],n_bound=int(bool(a['bound'])),
           unique=len({x['encoded_seed'] for x in z.values()}),logical=len(z),
           changed_since_first=int(a['encoded_seed']!=z['FirstOnly']['encoded_seed']),
           changed_vs_single=int(a['encoded_seed']!=z['Single']['encoded_seed']))
        ledger.append(dict(pid=k,group=r['group'],views=z))
    assert len(ledger)==len(pred)==109 and len(set(v['group'] for v in ledger))==44
    return ledger,c

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and test()
    os.nice(8);lease=lock('cpu.lock')
    mode=sys.argv[1]
    if mode=='test':print('PASS scope filter/no propagation/duplicate/negative cases');return
    h=sys.argv[-1];pred=source(h);out=ROOT/'cards121'
    cfg=dict(parent=h,data=RECEIPT,code={k:sha(ROOT/k) for k in
        ['cards121.py','cards101.py','audit120.py','after108s.py','../shared95.py','../runtime91.py']},
        views=list(VIEWS),scope='109 blind R108s Full. Only reproducible linked items, per-item first. Mask removes item identifier only and keeps same event. Unlinked failures and unknowns never shown. NoEvidence uses original prompt. Not a formal scoring result.')
    ph=dig(cfg)
    if mode=='check':print('CHECK',ph);return
    assert mode in ('run','verify') and sys.argv[2]==ph and shutil.disk_usage(ROOT).free>MINFREE+64*1024**2
    ledger,totals=dry(data()[0],pred,tok_load())
    blobs={'protocol.json':cfg,'summary.json':totals,'ledger.json':ledger}
    if mode=='run':
        assert not os.path.lexists(out);out.mkdir(mode=0o700)
        for k,v in blobs.items():save(out/k,v)
        bind(out,ph,list(blobs),dict(calls=0,executions=0))
    assert verify(out,ph)['cost']==dict(calls=0,executions=0)
    assert all(read(out/k)==json.loads(dump(v)) for k,v in blobs.items())
    print(mode,sha(out/'receipt.json'),dict(totals))
if __name__=='__main__':main()
