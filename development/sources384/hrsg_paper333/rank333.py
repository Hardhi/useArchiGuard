"""No model labels. Same region IDs as the artifact; change only HRSG ranking."""
import ast,math,re
TERMS={
 'boundary':r'\b(?:bound\w*|robustness|empty|zero|negative|index|range|length|edge|limit\w*|out.of.bounds|overflow)\b',
 'tie':r'\b(?:equal\w*|same|duplicate\w*|tie\w*|distinct|unique\w*)\b',
 'order':r'\b(?:order\w*|first|last|sort\w*|reverse\w*)\b',
 'value':r'\b(?:sum|total|product|modulo|divis\w*|comput\w*|calculat\w*|count\w*)\b',
 'output':r'\b(?:output|return\w*|print\w*|format\w*)\b',
 'control':r'\b(?:loop\w*|repeat\w*|recurs\w*|iterat\w*|travers\w*)\b'}
def conditions(text):
    return {k for k,rx in TERMS.items() if re.search(rx,text.lower().replace('_',' '))}
def operations(code):
    try:nodes=ast.walk(ast.parse(code))
    except (SyntaxError,RecursionError,ValueError):return {}
    rows={}
    for n in nodes:
        if not hasattr(n,'lineno'):continue
        fs=rows.setdefault(n.lineno,set())
        fn=getattr(n.func,'id',getattr(n.func,'attr','')) if isinstance(n,ast.Call) else ''
        if isinstance(n,(ast.If,ast.IfExp,ast.Subscript,ast.Slice,ast.Try,ast.Assert,ast.Raise,ast.ExceptHandler)) or fn in ('range','len','min','max'):fs.add('boundary')
        if isinstance(n,ast.Compare):
            fs.add('boundary')
            if any(isinstance(k,(ast.Eq,ast.NotEq,ast.LtE,ast.GtE,ast.In,ast.NotIn)) for k in n.ops):fs.add('tie')
        if fn in ('set','count','index'):fs.add('tie')
        if fn in ('sorted','sort','reversed','reverse','index'):fs.add('order')
        if isinstance(n,(ast.BinOp,ast.AugAssign)) or fn in ('sum','abs','count','pow'):fs.add('value')
        if isinstance(n,ast.Return) or fn in ('print','format','join'):fs.add('output')
        if isinstance(n,(ast.While,ast.For,ast.ListComp,ast.GeneratorExp)):fs.add('control')
    return rows
def order(regions,ops,query):
    # Preserve original influence ranking when no behavior signal is available.
    target=conditions(query)
    ranked=[]
    for r in regions:
        active=set().union(*(ops.get(i,set()) for i in range(r['start_line'],r['end_line']+1)))
        hit=sorted(active&target)
        score=float(r['route_score'])
        assert math.isfinite(score)
        if target:score=0.8*score+0.2*len(hit)/len(target)
        ranked.append(dict(region=r['region_id'],base=r['route_score'],score=score,signals=hit))
    return sorted(ranked,key=lambda x:-x['score'])
def test():
    ops=operations('def f(x):\n if not x: return 0\n return sum(x)')
    r=[dict(region_id=str(i),start_line=i,end_line=i,route_score=.5) for i in (1,2,3)]
    assert [order(r,ops,s)[0]['region'] for s in ('boundary','sum','unknown')]==['2','3','1']
    assert not operations('def :')
    assert conditions('Robustness Validation O_BOUNDARY')=={'boundary'}
