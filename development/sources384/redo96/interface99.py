"""Data only. Do not infer positional arity from the two-field transport envelope."""
import ast, json, re, math
from collections import Counter

def unpack(x):
    if type(x)==str:return x
    assert type(x)==list and len(x)==2 and isinstance(x[0],str) and isinstance(x[1],str)
    args=ast.literal_eval(x[1])
    assert type(args)==list
    return args

def signature(r):
    rows=[o['input'] for o in r['options']]
    if type(rows[0])==str:
        assert all(type(x)==str for x in rows)
        return dict(kind='stdin')
    assert len({x[0] for x in rows})==1
    args=[unpack(x) for x in rows]
    assert len(set(map(len,args)))==1
    poss=[sorted({type(z).__name__ for z in xs}) for xs in zip(*args)]
    return dict(kind='function',name=rows[0][0],arity=len(poss),types=poss)

def wire(x,sig):
    if sig['kind']=='stdin':
        return x if type(x)==str else '\n'.join(x)+'\n'
    return [sig['name'],repr(x)]

def valid(x,level=0):
    if level>6:return False
    if type(x)==str:return len(x)<=384 and '\0' not in x and '<|' not in x
    if type(x)==int:return abs(x)<=10**12
    if type(x)==float:return math.isfinite(x) and abs(x)<=10**12
    if type(x)==list:return len(x)<=64 and all(valid(v,level+1) for v in x)
    return type(x)==bool

def decode(raw,cut,sig):
    if cut:return 'cut',None
    s=raw.strip()
    if s=='STOP':return 'stop',None
    if not s or '<|' in s or len(s)>1024:return 'format',None
    if s.startswith(chr(96)*3) and s.endswith(chr(96)*3):
        s=re.sub(r'^\x60{3}(?:json)?\s*','',s[:-3],flags=re.I).strip()
    # A single array or a single labelled array. No guessing among multiple objects.
    s=re.sub(r'^(?:INPUT|ARGS|STDIN)\s*:\s*','',s,flags=re.I)
    try:
        x=json.loads(s)
        if not valid(x) or len(json.dumps(x,ensure_ascii=False).encode())>512:return 'bounds',None
    except (ValueError,TypeError,RecursionError,OverflowError):return 'format',None
    if sig['kind']=='stdin':
        if type(x)==str and x.strip():return 'ok',x
        if type(x)!=list or not x or any(type(q)!=str or '\n' in q or '\r' in q for q in x) or not any(q.strip() for q in x):return 'interface',None
    else:
        if type(x)!=list or len(x)!=sig['arity']:return 'arity',None
        for i,p in enumerate(sig['types']):
            if p==['tuple'] and type(x[i])==list:x[i]=tuple(x[i])
        if any(type(v).__name__ not in p for v,p in zip(x,sig['types'])):return 'types',None
    return 'ok',wire(x,sig)

def instruction(sig):
    if sig['kind']=='stdin':
        return 'One JSON array of strings, one string per stdin line, including counts. Example shape: ["2","5 7"].'
    return ('A single JSON array of %d arguments to %s. Required positional types: %s. A list argument needs a nested array. Do not include the function name.'%
         (sig['arity'],sig['name'],', '.join('/'.join(p).replace('tuple','array for tuple') for p in sig['types'])))

def selftest():
    ss=signature({'options':[{'input':'7\n'}]})
    ff=signature({'options':[{'input':['f','[[1,2]]']}]})
    assert ff['arity']==1 and decode('[[1,2]]',False,ff)==('ok',['f','[[1, 2]]'])
    assert decode('["2","3 1"]',False,ss)==('ok','2\n3 1\n')
    for s in ['[1,2]', '[[1]] [[2]]','[1]', '[[NaN]]','[[1e400]]','[[null]]','{"x":2}','[[1]]\nUntrusted','[["<|"]]']:
        assert decode(s,False,ff)[1] is None
    assert decode('[[1]]',True,ff)==('cut',None)
    assert decode('STOP',False,ff)==('stop',None)
    return True
