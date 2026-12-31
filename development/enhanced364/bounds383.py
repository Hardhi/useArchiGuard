"""R383. Offline bounds for how much the frozen predictions could alter errors, no labels."""
from parse377 import coarse, selftest
from verify_local import verify,N,sha,read
from collections import Counter
import sys,json
def analysis(k):
    verify(k)
    assert selftest() and read(N/'check378.json')['parser']==sha(N/'parse377.py')
    o=N/k
    views=read(o/'views.json');outputs=read(o/'outputs.json')
    report={}
    for left,right in [('paired','hidden'),('hidden','scope'),('paired','scope'),('scope','integrated'),('paired','integrated'),('zero','integrated')]:
        c=Counter()
        for row in views:
            a,b=[row['views'][n] for n in (left,right)]
            u,v=[outputs[r['ptr']] for r in (a,b)]
            assert u['seed']==v['seed'] and u['pid']==v['pid']==row['pid']
            if right=='hidden' and not a['controls']:
                assert a['ptr']==b['ptr']
                continue
            c['n']+=1
            s,p=coarse(u['generated']);t,q=coarse(v['generated'])
            c['new_minus_old']+=t-s;c['sum_abs_shift']+=abs(t-s)
            c['changed_requests']+=a['ptr']!=b['ptr']
            c['score_change']+=s!=t
            if a['ptr']==b['ptr']:continue
            c['both_title']+=p==q=='comprehensive'
            c['changed_both_title']+=p==q=='comprehensive' and s!=t
            for i,(x,y) in enumerate(zip(u['blocks'],v['blocks'],strict=True),1):
                if x is None or y is None:continue
                key='bound' if i in a['bound'] or i in b['bound'] else 'other'
                c[key+'_readable']+=1;c[key+'_change']+=x!=y
                if key=='bound' and left=='paired' and right=='hidden' and x!=y:
                    c['specific_%s_to_%s'%(x,y)]+=1
        assert c['n']==(7 if right=='hidden' else 109)
        report[left+'->'+right]=dict(c,max_abs_mae_change=c['sum_abs_shift']/c['n'],
            max_abs_ser_change=c['score_change']/c['n'])
    out=N/('bounds383_'+k+'.json')
    r=dict(code=sha(N/'bounds383.py'),receipt=sha(o/'receipt.json'),comparisons=report,targets_read=False)
    if out.exists():assert read(out)==r
    else:
        with out.open('x',encoding='utf-8') as f:json.dump(r,f,sort_keys=True,indent=2)
    print(json.dumps(report))
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[1:]:
        assert k in ('score377','score382')
        analysis(k)
