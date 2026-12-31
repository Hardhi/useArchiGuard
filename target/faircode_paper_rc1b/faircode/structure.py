"""Preserve printed identifiers and exact locations; no execution of submissions."""
import ast, json
import re
PREFIX=re.compile(r'^[ \t]*([1-9][0-9]?)\.[ \t]*(.*)$')
def parse(s):
    lines=[t.strip() for t in s.splitlines() if t.strip()]
    assert len(lines) in (10,19)
    entries=[];nested=[]
    for j,line in enumerate(lines,1):
        m=PREFIX.fullmatch(line)
        assert m and int(m[1])==j
        body=m[2].strip()
        assert bool(body)==(len(lines)==10 or j%2==1)
        if body:
            entries.append((j,body))
            nested.append(PREFIX.fullmatch(body))
    assert len(entries)==10
    assert not any(nested) or all(a and int(a[1])==k+1 and a[2].strip() for k,a in enumerate(nested))
    ids=[v[0] for v in entries]
    return dict(numbers=ids,double=bool(nested[0]),texts=[v[1] for v in entries])
def controls():
    for n in (10,19):
        for depth in (0,1):
            v=range(1,n+1) if n==10 else range(1,n+1,2)
            lines=[str(i)+'. '+((str(v.index(i)+1)+'. ')*depth+'Text' if i in v else '') for i in range(1,n+1)]
            a=parse('\r\n'.join(lines))
            assert a['numbers']==list(v) and len(a['texts'])==10 and a['double']==bool(depth)
            for wrong in [lines[:-1],lines[:1]+lines,lines[:2]+['3. ']+lines[3:],lines[:2]+['3. 15. Wrong']+lines[3:]]:
                try:parse('\n'.join(wrong))
                except AssertionError:continue
                raise AssertionError('accepted malformed index')
    return True
def facts(code):
    try:t=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):return None
    types={ast.If:'if',ast.Compare:'comparison',ast.Return:'return',ast.For:'for',ast.While:'while',
           ast.Subscript:'indexing',ast.BinOp:'binary operation',ast.Call:'call',ast.Raise:'raise',ast.AugAssign:'update'}
    return sorted({(a.lineno,types[type(a)]) for a in ast.walk(t) if type(a) in types})
def slot(i):
    assert type(i) is int and 1 <= i <= 10
    return 'S%02d' % i


def choices(regions, nodes):
    """One first pointer per ordered region, then fill with unused lines from
    those same regions. No cross-item removal; no dependence on display order."""
    per = [[(n, k) for n, k in nodes or () if lo <= n <= hi] for lo, hi in regions]
    lines = {}
    for run in per:
        for n, kind in run:
            if n not in lines:
                lines[n] = kind
                break
    for run in per:
        for n, kind in run:
            lines.setdefault(n, kind)
    return [[n, lines[n]] for n in list(lines)[:max(3,len(regions))]]


def cards(parsed, spans, nodes):
    assert len(spans) == len(parsed['numbers']) == len(parsed['texts']) == 10
    assert parsed['numbers'] in (list(range(1, 11)), list(range(1, 20, 2)))
    result = {}
    for i, (printed, text, ranges) in enumerate(zip(parsed['numbers'], parsed['texts'], spans, strict=True), 1):
        opts = choices(ranges, nodes)
        if opts:
            result[slot(i)] = dict(printed=printed, text=text,
                                   choices={'A%d' % j: v for j, v in enumerate(opts, 1)})
    return result


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


KINDS = ('boundary', 'equality', 'order', 'format', 'update', 'parity', 'contrast')


def legal(menu, history):
    left = set(menu)
    assert len(history) <= 5
    for s, anchor, kind in history:
        assert s in left and anchor in menu[s]['choices'] and kind in KINDS
        left.remove(s)
    return left



def section(s,n):
    l,r='--- Start of '+n+' ---','--- End of '+n+' ---'
    assert s.count(l)==s.count(r)==1
    return s.split(l)[1].split(r)[0].strip()
