"""Restricted scoring key generator. No imports by the GPU driver."""
from source import *
import random
def questions(r):
    inputs=[ast.literal_eval(a) for a in r['xs']]
    pool=[]
    def register(a,b,v):
        if 0<sum(v)<len(v):
            pool.append(((a,v),(b,[not i for i in v])))
    for j,args in enumerate(zip(*inputs),1):
        name=f'argument {j}'
        if all(type(a) in (float,int) for a in args):
            scale=name;vals=args
            if all(type(a)==int for a in args):
                register(name+' is even',name+' is odd',[a%2==0 for a in args])
            register(name+' is negative',name+' is nonnegative',[a<0 for a in args])
            register(name+' equals zero',name+' differs from zero',[a==0 for a in args])
        elif all(type(a) in (str,list,tuple) for a in args):
            scale='the length of '+name;vals=list(map(len,args))
            register(name+' contains repeated elements',name+' has no repetitions',[any(v in a[:i] for i,v in enumerate(a)) for a in args])
            register(name+' has even length',name+' has odd length',[not (len(a)%2) for a in args])
            register(name+' is empty',name+' is not empty',[not a for a in args])
            if all(type(a)==str for a in args):
                register(name+' contains a digit',name+' contains no digits',[any(z.isdigit() for z in a) for a in args])
                register(name+' contains an uppercase character',name+' has no capital letters',[any(z.isupper() for z in a) for a in args])
                register(name+' includes whitespace',name+' is free of whitespace',[any(z.isspace() for z in a) for a in args])
            if all(type(a)!=str and all(type(z) in (float,int) for z in a) for a in args):
                register(name+' contains a negative number',name+' contains no negative numbers',[min(a,default=0)<0 for a in args])
                register(name+' contains zero',name+' contains no zero',[0 in a for a in args])
                register(name+' is nondecreasing',name+' has a descending step',[list(a)==sorted(a) for a in args])
        else:continue
        seq=sorted(set(vals))
        for i in sorted({len(seq)//2,len(seq)//3,2*len(seq)//3}):
            k=seq[i]
            register(f'{scale} is below {k}',f'{scale} is at least {k}',[x<k for x in vals])
    if not pool:return None
    rng=random.Random(dig([391,r['task']]))
    rng.shuffle(pool)
    chosen=list(pool[0])
    extra=[a for pair in pool[1:] for a in pair]
    rng.shuffle(extra)
    for a in extra:
        if a[1] not in [v for _,v in chosen]:chosen.append(a)
        if len(chosen)==4:break
    if len(chosen)<4:return None
    rng.shuffle(chosen)
    checklist=[rng.choice(['Does the function return the required result when {}?','For calls where {}, is the answer correct?','If {}, does the implementation meet the specification?']).format(a) for a,v in chosen]
    key=[[int(z) for z in f] for f in zip(*(v for a,v in chosen))]
    assert all(0<sum(o)<4 for o in key)
    return checklist,key
