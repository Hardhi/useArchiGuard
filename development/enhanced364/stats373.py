"""Response to fixed facts, not agreement with a ground truth."""
from stats368 import *
def compare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    safety()
    d=N/'score373'
    p=dig(read(N/'score373.plan.json'));receipt=checked('score373',p)
    assert p==sys.argv[1]
    data=read(d/'outputs.json');views=read(d/'views.json')
    report={}
    for left,right in [('zero','route'),('zero','deep'),('zero','route_compact'),('zero','deep_compact'),('route','route_compact'),('deep','deep_compact')]:
        c=Counter()
        for row in views:
            a,b=(row['views'][k] for k in (left,right))
            u,v=(data[x['ptr']] for x in (a,b))
            assert u['pid']==v['pid']==row['pid'] and u['seed']==v['seed']
            if left!='zero':assert all(a[k]==b[k] for k in ('shown','controls','bound','omitted'))
            if not b['bound']:
                assert a['ptr']==b['ptr']
                continue
            c['exposed']+=1;c['controls']+=len(b['controls']);c['same_request']+=a['ptr']==b['ptr']
            for f in ['diagnostic_items','blocks']:
                for i,(s,t) in enumerate(zip(u[f],v[f],strict=True),1):
                    name=f+('_target_' if i in b['bound'] else '_other_')
                    c[name+('missing' if None in (s,t) else 'up' if t>s else 'down' if t<s else 'same')]+=1
                    c[name+'ten']+=t==10
        report[left+'->'+right]=dict(c)
    result=dict(receipt=receipt,code=sha(Path(__file__)),comparisons=report,targets_read=False)
    path=N/'stats373.json'
    if path.exists():assert read(path)==result
    else:save(path,result)
    print(dump(result))
if __name__=='__main__':compare()
