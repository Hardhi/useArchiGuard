"""Paper masks select reporting populations. They are never included in prompts."""
from .ledger import read, sha

def select(scope,source,masks):
    assert scope in ('development','tables','table3')
    assert sha(masks)=='81e8e0c1fff2795d53d024944e5ea0c91c6717f628fc099a1bf563cffc907499'
    register={v['index']:v for v in read(masks)}
    assert len(register)==3056
    rows=[]
    for i,(t,x,v) in enumerate(source):
        assert i==t['index']==v['index'] and t['prompt_sha256']==v['prompt']
        meta=register.get(i)
        if meta:
            assert meta['prompt']==v['prompt'] and meta['split']==v['split']
        r=dict(index=i,prompt=v['prompt'],split=v['split'])
        if scope=='table3':
            r.update(main=v['eight'],paper_a=bool(meta and meta['eight']))
        else:
            if not meta or not (meta['five'] or meta['six']):continue
            if (v['split']=='development')!=(scope=='development'):continue
            for name in ('five','six'):
                if meta[name]:r[name]=v[name]
        rows.append((t,x['question'],r))
    assert i==3199
    five=sum('five' in v for _,_,v in rows)
    six=sum('six' in v for _,_,v in rows)
    depth=sum(v.get('paper_a',False) for _,_,v in rows)
    assert (len(rows),five,six,depth)==dict(development=(290,188,148,0),
        tables=(1480,1126,652,0),table3=(3200,0,0,3054))[scope]
    drafts=6*(3*six+(len(rows) if scope=='table3' else 0))
    final=7*five+3*six+(len(rows)+2*depth if scope=='table3' else 0)
    return rows,drafts,final
