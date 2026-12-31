"""R288: partition the blind development input codecs without interpreting model text.
Typed reconstruction only, no submission execution or scoring. Tokens are NOT characters.
"""
import re
from interface99 import unpack
from flat107 import encode,PAIR
from contract99 import cx

def schema(f):
    if f in ('word','hello','qaq','abba','insert','lucky'):return 'stdin_word'
    if f in ('reverse','strings'):return 'stdin_two_words'
    if f in ('paintings','cards'):return 'stdin_counted'
    if f in ('clearDigits','findLatestTime','minimizeStringValue'):return 'function_word'
    if f=='accountBalanceAfterPurchase':return 'scalar'
    if f=='numberOfPowerfulInt':return 'scalars_suffix'
    if f=='shortestDistanceAfterQueries':return 'node_queries'
    if f in PAIR:return 'vector_scalar'
    if f in cx.METHODS or f=='minGroupsForValidAssignment':return 'vector'
    raise AssertionError('unregistered codec')

def describe(f,x):
    k=schema(f);args=unpack(x)
    fields=[];types=[]
    def val(u,category):
        if category in ('text','suffix'):
            assert type(u)==str and re.fullmatch('[a-zA-Z0-9?:-]{1,32}',u)
        else:assert type(u)==int
        fields.append(str(u));types.append(category)
    if k.startswith('stdin'):
        assert type(x)==str and x.endswith('\n') and f in cx.STD_MAPPING.values()
        lines=x.splitlines()
        if k=='stdin_counted':
            assert len(lines)==2 and lines[0]==str(len(lines[1].split()))
            for a in lines[1].split():val(int(a),'element')
        else:
            assert len(lines)==(1 if k=='stdin_word' else 2)
            for a in lines:val(a,'text')
    else:
        assert type(x)==list and x[0]==f
        if k in ('vector','vector_scalar'):
            assert type(args[0])==list and len(args)==1+int(k=='vector_scalar')
            for a in args[0]:val(a,'element')
            if len(args)==2:val(args[1],'parameter')
        elif k=='scalars_suffix':
            assert len(args)==4
            for a in args[:3]:val(a,'parameter')
            val(args[3],'suffix')
        elif k=='node_queries':
            assert len(args)==2 and type(args[1])==list
            val(args[0],'nodes')
            for a,b in args[1]:val(a,'from');val(b,'to')
        else:
            assert len(args)==1 and k in ('scalar','function_word')
            val(args[0],'scalar' if k=='scalar' else 'text')
    assert fields and ' '.join(fields)==encode(f,x)
    return tuple(fields),tuple(types)

def distance(a,b):
    # Character-level distance is a descriptive property, not semantic equivalence.
    assert type(a)==type(b)==str and max(len(a),len(b))<=32
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+int(x!=y)))
        row=new
    return row[-1]

def change(f,base,child):
    a,u=describe(f,base);b,v=describe(f,child)
    assert a!=b
    if len(a)!=len(b):return 'resize',None,None,None
    assert u==v
    diff=[i for i in range(len(a)) if a[i]!=b[i]]
    if len(diff)!=1:return 'many',None,None,None
    i=diff[0];w=u[i]
    d=distance(a[i],b[i]) if w in ('text','suffix') else None
    delta=len(str(i+1))+1+len(b[i])-len(' '.join(b))
    return w,i+1,d,delta

def controls():
    from itertools import product
    def brute(x,y):
        if not x or not y:return len(x)+len(y)
        if x[0]==y[0]:return brute(x[1:],y[1:])
        return 1+min(brute(x[1:],y),brute(x,y[1:]),brute(x[1:],y[1:]))
    inputs=[''.join(a) for i in range(5) for a in product('ab',repeat=i)]
    for a in inputs:
        for b in inputs:assert distance(a,b)==brute(a,b)
    assert change('word','ab\n','cc\n')==('text',1,2,2)
    assert change('strings','aa\nac\n','aa\ncc\n')==('text',2,1,-1)
    assert change('cards','2\n1 2\n','2\n1 3\n')==('element',2,None,0)
    assert change('cards','2\n1 2\n','3\n1 2 3\n')[0]=='resize'
    assert change('cards','2\n1 2\n','2\n2 1\n')[0]=='many'
    f='maximumJumps'
    assert change(f,[f,'[[2, 3], 0]'],[f,'[[2, 3], 1]'])==('parameter',3,None,-2)
    f='numberOfPowerfulInt'
    assert change(f,[f,"[1, 99, 9, '3']"],[f,"[1, 99, 9, '4']"])==('suffix',4,1,-5)
    f='shortestDistanceAfterQueries'
    assert change(f,[f,'[5, [[0, 3]]]'],[f,'[5, [[0, 4]]]'])==('to',3,None,-2)
    invalid=[('cards','1\n1 2\n'),('word','a b\n'),('strings','a\n'),('cards','2\n01 3\n'),
             ('word','a'),('word',''),('word','x'*33+'\n'),('missing','z\n'),
             ('maximumJumps',['maximumJumps','[[1, 2]]']),('maxSum',['maxSum','[[True]]']),
             ('maxSum',['maximumJumps','[[1, 2]]']),('clearDigits',['clearDigits','[3]'])]
    for f,x in invalid:
        try:describe(f,x)
        except AssertionError:continue
        raise AssertionError('negative control accepted')
    return dict(negative=len(invalid),distance=len(inputs)**2,changes=8)
