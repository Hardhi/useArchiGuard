from controls import *
prerequisites()
rows,b,probe=corpus();t=tok_load()
assert len({t.encode(str(n),add_special_tokens=False)[0] for n in range(1,111) if len(t.encode(str(n),add_special_tokens=False))==1})==110
maxima=Counter()
for r in rows:
    k=r['pid'];events=b[k]
    # conservative upper bound on all optional fields/token lengths, overestimates each event.
    row=rv.d(dict(**rv.info(r),region_lines=r['focus']))
    def size(s):return len(t.encode(s,add_special_tokens=False))
    top=sum(sorted([size(rv.d(rv.card(x))) for x in events],reverse=True)[:5])
    shapes=[size(rv.d(rv.options(rv.ast.literal_eval(x),y))) for x in r['domain'][:1] for y in r['checks']]
    value=size(row)+size(rv.d(r['domain']))+top+900
    maxima['context_bound']=max(maxima['context_bound'],value)
    maxima['schema']=max(maxima['schema'],max(shapes))
    maxima['arity']=max(maxima['arity'],max(len(rv.ast.literal_eval(x)) for x in r['domain']))
    assert value<8192 and max(shapes)<7000
print('CHECK',maxima,ready(gpu))
