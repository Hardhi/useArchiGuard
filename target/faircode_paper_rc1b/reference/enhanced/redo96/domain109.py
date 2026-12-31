"""R108 model pilot: value-only interface. No reference evaluation in this module."""
import re, json
from contract99 import cx
from interface99 import decode as original
from flat107 import ONE, PAIR

def flat_value(f,s):
    if f in ONE or f in ('lucky','findLatestTime','clearDigits'):
        if ' ' in s:return
        return s+'\n' if f in cx.STD_MAPPING.values() else [s]
    if f in ('strings','reverse'):
        v=s.split()
        if len(v)==2:return '\n'.join(v)+'\n'
        return
    fields=s.split()
    if not fields or len(fields)>12 or any(not re.fullmatch(r'0|-?[1-9][0-9]{0,5}',w) for w in fields):return
    a=list(map(int,fields))
    if f in ('cards','paintings'):return str(len(a))+'\n'+' '.join(fields)+'\n'
    if f=='numberOfPowerfulInt':return a[:-1]+fields[-1:]
    if f=='shortestDistanceAfterQueries':
        if len(a)%2:return [a[0],[a[i:i+2] for i in range(1,len(a),2)]]
        return
    if f=='accountBalanceAfterPurchase':return a
    if f in PAIR:return [a[:-1],a[-1]]
    return [a]

def integers(a,lo,hi,small,big):
    return type(a)==list and small<=len(a)<=big and all(type(i)==int and lo<=i<=hi for i in a)
def in_scope(f,a):
    if f in cx.STD_MAPPING.values():
        if type(a)!=str or not a.isascii():return False
        lines=a.splitlines()
        if f in ('cards','paintings'):
            if len(lines)!=2:return False
            v=lines[1].split()
            return (1<=len(v)<=7 and lines[0]==str(len(v)) and
                    all(re.fullmatch(r'[1-9][0-9]{0,2}',w) for w in v) and
                    (f!='cards' or len(set(v))==len(v)))
        if f in ('reverse','strings'):
            pattern=r'[a-z]{1,16}' if f=='reverse' else r'[A-Za-z]{1,16}'
            return len(lines)==2 and all(re.fullmatch(pattern,x) for x in lines) and (f=='reverse' or len(lines[0])==len(lines[1]))
        patterns={'word':'[a-zA-Z]{1,20}','insert':'[a-z]{1,20}','hello':'[a-z]{1,20}',
                  'qaq':'[A-Z]{1,20}','abba':'[A-Z]{1,20}','lucky':'[47]{1,9}'}
        return len(lines)==1 and bool(re.fullmatch(patterns[f],lines[0]))
    if type(a)!=list or not a:return False
    x=a[0]
    if f=='accountBalanceAfterPurchase':return integers(a,0,100,1,1)
    if f=='numberOfPowerfulInt':
        return (len(a)==4 and integers(a[:3],1,9999,3,3) and a[0]<=a[1] and a[2]<=9 and
            type(a[3])==str and bool(re.fullmatch('[1-9][0-9]*',a[3])) and len(a[3])<=len(str(a[1])) and int(max(a[3]))<=a[2])
    if f=='shortestDistanceAfterQueries':
        return (len(a)==2 and type(x)==int and 3<=x<=12 and type(a[1])==list and 1<=len(a[1])<=4
            and all(integers(v,0,x-1,2,2) and v[0]+1<v[1] for v in a[1]) and len(set(map(tuple,a[1])))==len(a[1]))
    if f in ('findLatestTime','clearDigits','minimizeStringValue'):
        if len(a)!=1 or type(x)!=str:return False
        if f=='minimizeStringValue':return bool(re.fullmatch('[a-z?]{1,16}',x)) and x.count('?')<=2
        if f=='findLatestTime':
            return bool(re.fullmatch('[0-9?]{2}:[0-9?]{2}',x)) and x.replace('?','0')<='11:59' and x[3] in '?012345'
        if not re.fullmatch('[a-z0-9]{1,20}',x):return False
        n=0
        for ch in x:
            n+=-1 if ch.isdigit() else 1
            if n<0:return False
        return True
    if f=='minGroupsForValidAssignment':return len(a)==1 and integers(x,1,99,1,10)
    assert f in cx.METHODS
    lo,hi=(-99,99) if f=='maximumJumps' else (0,1) if f=='numberOfGoodSubarraySplits' else (1,99)
    if not integers(x,lo,hi,2 if f in ('maximumJumps','maxSum') else 1,7):return False
    if f not in PAIR:return len(a)==1
    if len(a)!=2 or type(a[1])!=int:return False
    k=a[1]
    return {'maximumJumps':0<=k<=99,'maximumHappinessSum':1<=k<=len(x),
        'minAbsoluteDifference':0<=k<len(x),'countSubarrays':1<=k<=99}[f]

def parse(f,sig,raw,limited,mode):
    if limited:return 'cut',None
    text=raw.strip(' \t\r\n')
    if text=='<STOP>':return 'stop',None
    if not text or len(text)>1024 or not text.isascii():return 'format',None
    if mode=='typed':
        try:v=json.loads(text)
        except (ValueError, RecursionError):return 'format',None
        if type(v)!=list:return 'format',None
        status,x=original(text,False,sig)
        if status!='ok':return status,None
        a=x if type(x)==str else v
        if type(x)==str and any(not p.isascii() or any(ord(ch)<32 for ch in p) for p in v):
            return 'format',None
    elif mode=='flat':
        if not re.fullmatch('[a-zA-Z0-9? :\\-]{1,100}',text):return 'format',None
        a=flat_value(f,text)
        if a is None:return 'format',None
    else:raise ValueError(mode)
    if not in_scope(f,a):return 'domain',None
    if type(a)==str:
        if f in ('cards','paintings'):
            n,line=a.splitlines()
            a=n+'\n'+' '.join(line.split())+'\n'
        return 'ok',a
    return 'ok',[f,repr(a)]
