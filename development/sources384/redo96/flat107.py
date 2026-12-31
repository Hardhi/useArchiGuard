"""Bounded flat transport; values only, never infer or substitute a missing argument."""
import re
from contract99 import cx, expected
from interface99 import unpack

ONE={'qaq':'1..20 uppercase letters','hello':'1..20 lowercase letters',
     'abba':'1..20 uppercase letters','word':'1..20 English letters',
     'insert':'1..20 lowercase letters','minimizeStringValue':'1..16 lowercase letters or ?, at most two ?'}
PAIR={'countSubarrays','maximumJumps','maximumHappinessSum','minAbsoluteDifference'}
def describe(f):
    if f in cx.SCHEMAS:return cx.SCHEMAS[f]
    if f in ONE:return ONE[f]+'. One unquoted word.'
    if f=='accountBalanceAfterPurchase':return 'One integer from 0 through 100.'
    if f not in cx.METHODS:raise ValueError('unsupported')
    start=2 if f in ('maxSum','maximumJumps') else 1
    values=('0 or 1' if f=='numberOfGoodSubarraySplits' else '-99..99' if f=='maximumJumps' else '1..99')
    rule='First write %d..7 space-separated integers (%s), without a count.'%(start,values)
    if f in PAIR:
        limit={'countSubarrays':'k 1..99','maximumJumps':'target 0..99',
               'maximumHappinessSum':'k 1..length','minAbsoluteDifference':'x 0..(length minus one)'}[f]
        rule+=' Append one more integer as the last field: '+limit+'.'
    return rule

def encode(f,x):
    u=unpack(x)
    if f in cx.SCHEMAS:return cx.wire(f,u)
    if type(u)==str:return u.strip()
    if f=='accountBalanceAfterPurchase' or f in ONE:return str(u[0])
    return ' '.join(map(str,u[0]+u[1:]))

def decode(f,raw,cut=False):
    if cut:return 'cut',None
    if not raw.isascii() or len(raw)>256:return 'format',None
    text=raw.strip(' \r\n')
    if text=='<STOP>':return 'stop',None
    if not text or not re.fullmatch(r'[a-zA-Z0-9? :\-]{1,100}',text):return 'format',None
    if f in cx.SCHEMAS:
        item=cx.parse(f,text)
        if item is None:return 'domain',None
        a=item[0]
    elif f in ONE:
        a=text+'\n' if f in cx.STD_MAPPING.values() else [text]
    elif f in cx.METHODS:
        fields=text.split()
        if not fields or len(fields)>8 or any(not re.fullmatch(r'0|-?[1-9][0-9]{0,2}',w) for w in fields):
            return 'format',None
        nums=list(map(int,fields))
        if f=='accountBalanceAfterPurchase':a=nums
        elif f in PAIR:a=[nums[:-1],nums[-1]]
        else:a=[nums]
    else:return 'unsupported',None
    x=a if type(a)==str else [f,repr(a)]
    if expected(f,x) is None:return 'domain',None
    return 'ok',x

def test():
    for name,v in cx.EXAMPLES.items():
        status,x=decode(name,v)
        assert status=='ok' and decode(name,encode(name,x))==(status,x)
    assert decode('maximumJumps','-2 1 3')==('ok',['maximumJumps','[[-2, 1], 3]'])
    assert decode('cards','3 1 2')==('ok','3\n3 1 2\n')
    assert decode('word','STOP')==('ok','STOP\n')
    assert decode('word','<STOP>')==('stop',None)
    for v in ('', '0 3', '1 [2]', '1 1\n2 2', '1 two', '-1', '1 0', '1 1 2 STOP'):
        assert decode('countSubarrays',v)[1] is None
    assert decode('countSubarrays','1 2',True)==('cut',None)
    return True
