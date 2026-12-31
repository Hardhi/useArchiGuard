"""Blind development only. Typed input generator, independent of the program and oracle."""
import string, functools
from domain109 import parse
from flat107 import PAIR
import wire288 as wire, edit331 as edit
letters=string.ascii_letters
lower=string.ascii_lowercase
digits=string.digits
def seq(f,a):
    # Next literal and whether the current RAW string can legally end.
    import itertools
    if f in ('reverse','strings','word','hello','insert','abba','qaq','clearDigits','minimizeStringValue','lucky'):
        v=a.split(' ');s=v[-1];n=len(s)
        alphabet={'word':letters,'strings':letters,'qaq':letters[26:],'abba':letters[26:],'lucky':'47'}.get(f,lower)
        if f=='clearDigits' and sum(1 if c.isalpha() else -1 for c in s)>0:alphabet+=digits
        if f=='minimizeStringValue' and s.count('?')<2:alphabet+='?'
        two=f in ('reverse','strings')
        limit=9 if f=='lucky' else 16 if two or f=='minimizeStringValue' else 20
        if f=='strings' and len(v)==2:limit=len(v[0])
        extra=' ' if two and len(v)==1 and n else ''
        return list((alphabet if n<limit else '')+extra),bool(n and (not two or len(v)==2 and (f!='strings' or n==limit)))
    if f=='findLatestTime':
        opts=['0?1','0123456789?' if a[:1]!='1' else '01?',':','012345?','0123456789?']
        return (list(opts[len(a)]),False) if len(a)<5 else ([],True)
    fields=a.split(' ') if a else []
    if a.endswith(' '):fields.pop()
    # One integer literal at a time. Each step appends one field including the separator.
    u=list(map(int,fields));j=len(u)
    stop=False;opts=[]
    if f=='accountBalanceAfterPurchase':opts=range(101) if not j else [];stop=j==1
    elif f=='numberOfPowerfulInt':
        if j==0:opts=range(1,10000)
        if j==1:opts=range(u[0],10000)
        if j==2:opts=range(1,10)
        if j==3:opts=(z for z in range(1,10**len(str(u[1]))) if int(max(str(z)))<=u[2])
        stop=j==4
    elif f=='shortestDistanceAfterQueries':
        if not j:opts=range(3,13)
        else:
            edges=set(zip(u[1::2],u[2::2]));end=lambda i:[y for y in range(i+2,u[0]) if (i,y) not in edges]
            if j%2 and j<9:opts=[i for i in range(u[0]-2) if end(i)]
            elif j%2==0:opts=end(u[-1])
            stop=j>=3 and j%2==1
    else:
        possible=set()
        top=10 if f=='minGroupsForValidAssignment' else 7
        if j<top:
            if f in ('cards','paintings'):possible.update(range(1,1000))
            elif f=='maximumJumps':possible.update(range(-99,100))
            elif f=='numberOfGoodSubarraySplits':possible.update((0,1))
            else:possible.update(range(1,100))
        if f=='cards':possible.difference_update(u)
        if f in PAIR and j<=top and j>=(2 if f=='maximumJumps' else 1):
            if f=='maximumJumps':possible.update(range(100))
            elif f=='minAbsoluteDifference':possible.update(range(j))
            elif f=='maximumHappinessSum':possible.update(range(1,j+1))
            else:possible.update(range(1,100))
        if j and f=='minAbsoluteDifference' and u[-1]==0:possible.clear()
        opts=sorted(possible)
        stop=bool(j and parse(f,None,a,False,'flat')[0]=='ok')
    return [(' ' if j else '')+str(i) for i in opts],stop

def edits(f,x):
    if x is None:return []
    fields,types=wire.describe(f,x);out=[]
    for i,(s,tag) in enumerate(zip(fields,types),1):
        if tag in ('suffix','text'):
            for k in range(1,len(s)+2):
                out.append('DEL %s %s'%(i,k))
                for c in letters+digits+'?:':
                    out.extend('%s %s %s %s'%(op,i,k,c) for op in ('INS','SUB'))
        else:
            hi=999 if f in ('cards','paintings') else 9999 if f=='numberOfPowerfulInt' else 100
            out.extend('SET %s %s'%(i,z) for z in range(-99 if f=='maximumJumps' else 0,hi+1))
    return [s for s in out if edit.decode(s,False,([],(fields,types)),f,wire,parse)[0]=='edit']

class Language:
    def __init__(self,t):
        self.t=t
        self.enc=functools.lru_cache(40000)(lambda s:tuple(t.encode(s,add_special_tokens=False)))
        self.next=functools.lru_cache(256)(self.literals)
        self.nl,=self.enc('\n')
    def literals(self,f,s):
        opts,stop=seq(f,s)
        root={}
        for v in opts:
            branch=root
            for tok in self.enc(v):branch=branch.setdefault(tok,{})
            branch[None]=v
        assert root or stop,(f,len(s))
        return root,stop
    def grammar(self,f,x,single=False):
        root={}
        for v in (['RAW '] if single else ['RAW ','STOP']+edits(f,x)):
            b=root
            for tok in self.enc(v):b=b.setdefault(tok,{})
            b[None]=v
        @functools.lru_cache(256)
        def allowed(tokens):
            states=[(root,None)];rows=0;done=False
            for tok in tokens:
                if tok==self.nl and single:
                    assert done and rows<4
                    rows+=1;states=[(root,None)];done=False;continue
                new=[];done=False
                for b,s in states:
                    if tok not in b:continue
                    branch=b[tok]
                    if len(branch)>int(None in branch):new.append((branch,s))
                    if None in branch:
                        if s is None and branch[None]!='RAW ':
                            done=True;continue
                        value='' if s is None else s+branch[None]
                        more,stop=self.next(f,value)
                        done=done or stop
                        if more:new.append((more,value))
                states=new
            opts={i for b,_ in states for i in b if i is not None}
            if done:
                opts.add(128009)
                if single and rows<4:opts.add(self.nl)
            assert opts
            return sorted(opts)
        return allowed
