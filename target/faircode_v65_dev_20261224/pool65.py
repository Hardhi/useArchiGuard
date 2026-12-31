"""Closed test pool: models cannot supply executable code or expected answers."""
from inputs65 import *
import probe, supplemental as supp
import ast, re, itertools, math
WORD='2f9d99a703ec57b615401bd675e48a2f4eaa925f303da871cdd90c3400467369'
CHAT='99d42d01ff6e1d9cc602376dba8f3a8e8d41d65675545fbc998e40d2b324ea0a'
QAQ='2e17919135dd74243654a6ee921a3e15ce3181330e0a33d81d98e90630fbe808'
SUB='731b14ada8c7efdc76455d603aba8325245657275adc61542162793d37ce63b2'
DIGIT='94ae0b96e8865269188c6440c70370579419e4eb7f6160d22bb69134e8e56095'
BANK={WORD:['Aa','Z','abC','Z'*51+'b'*49,'aBBA'],
      CHAT:['h','hello','hxlxhello','a'*95+'hello','hlole','heellllo'],
      QAQ:['QQAQQ','AQAQA','Q','AQAAQ','Q'*49+'AA'+'Q'*49],
      SUB:['ABBA','BAB','BAAB','ABABA','A'],
      DIGIT:['1\n1\n0','1\n2\n0 0','1\n3\n1 9 8','1\n1\n9']}
def oracle(key,x):
    x=x.strip()
    if key==DIGIT:
        it=iter(map(int,x.split())); t=next(it); res=[]
        assert 1<=t<=10000
        for _ in range(t):
            n=next(it); assert 1<=n<=9
            v=[next(it) for _ in range(n)]
            assert all(0<=a<=9 for a in v)
            res.append(str(max(math.prod(v[:i]+[a+1]+v[i+1:]) for i,a in enumerate(v))))
        assert next(it,None) is None
        return '\n'.join(res)
    assert 1<=len(x)<=100 and x.isascii() and x.isalpha()
    if key==WORD:return x.upper() if sum(map(str.isupper,x))*2>len(x) else x.lower()
    if key==CHAT:
        assert x.islower()
        seq=iter(x)
        return 'YES' if all(c in seq for c in 'hello') else 'NO'
    assert x.isupper()
    if key==SUB:
        return 'YES' if any('AB' in x[:k] and 'BA' in x[k:] or 'BA' in x[:k] and 'AB' in x[k:] for k in range(2,len(x)-1)) else 'NO'
    assert key==QAQ
    return str(sum(''.join(v)=='QAQ' for v in itertools.combinations(x,3)))

def outcome(t,status,actual):
    if status=='RETURNED' and t['source']=='word_exact':
        return 'PASS' if actual.split()==t['expected'].split() else 'OUTPUT_MISMATCH'
    if status=='RETURNED' and t['mode']=='stdin' and not actual.strip():
        return 'UNKNOWN'
    return probe.outcome(t,status,actual)

def examples(q):
    q=re.sub(r'(?im)^[ \t]*\x60{3}[a-z]*[ \t]*$', '', q).replace('**','')
    lines=[s.strip() for s in q.splitlines()]
    for j,s in enumerate(lines):
        if not re.fullmatch(r'[-# ]*(?:sample )?(?:examples?|samples?|sample cases?|sample tests?)\s*:?',s,re.I):continue
        body='\n'.join(lines[j+1:])
        for m in re.finditer(r'(?im)^(?:- )?input:?[ \t\n]+([0-9+ \t\n-]{1,4096}?)^output:?[ \t\n]+((?:[+-]?\d{1,60}(?:[ \t]+[+-]?\d{1,60})*[ \t]*(?:\n|$))+)(?=\n|$|[a-z#])',body):
            x,y=m.groups()
            if x.strip() and '\n\n' not in x.strip() and all(re.fullmatch(r'[+-]?\d{1,60}',v) for v in x.split()):
                yield x.strip()+'\n',y.strip()
        break

def fp(t):
    return digest([t['mode'],t['input']])

def catalog(r):
    q=r['question']; key=digest(q)
    if r['split']!='development' or r['language']!='python' or not any(i['dimension']==CV for i in r['items']):return []
    if supp.nonunique(r) or (probe.unsafe_spec(q) and key!=SUB):return []
    tests=[]
    def add(mode,x,y,src,owner=None):
        if len(str(x))+len(str(y))>4096:return
        t=dict(mode=mode,input=x,expected=y,source=src,owner=owner)
        t['test_ref']=digest([r['fact_package_sha256'],t])
        tests.append(t)
    for t in probe.catalog(r):
        if not supp.escaped(t):tests.append(t)
    if tests:tests.extend(supp.catalog(r))
    if r['source']=='live-code-bench' and not tests and 'class Solution' in r['code'] and chr(96) in q:
        for x,y in probe.solution(dict(r,question=q.replace(chr(96),''))):
            add('solution',x,y,'markdown_method')
    if not safety(r['code'],'stdin') and r['source']!='mbpp':
        if key in BANK:
            if key==DIGIT:
                x,y=q.split('Sample Input 1:')[1].split('Sample Output 1:')
                pairs=[('\n'.join(s.strip() for s in x.splitlines() if s.strip()),y)]
            else:pairs=probe.demo(q)
            assert len(pairs)>0
            for x,y in pairs:
                assert oracle(key,x).split()==y.split()
                if not any(t['input']==x.strip()+'\n' for t in tests):
                    add('stdin',x.strip()+'\n',y.strip(),'word_exact' if key==WORD else 'checked_example')
            for x in BANK[key]:add('stdin',x+'\n',oracle(key,x),'word_exact' if key==WORD else 'derived_oracle')
        elif not tests:
            for x,y in examples(q):add('stdin',x,y,'markdown_numbers')
    unique={}
    for t in tests:
        if fp(t) in unique and unique[fp(t)]['expected']!=t['expected']:return []
        unique.setdefault(fp(t),t)
    return list(unique.values())[:10]

def test():
    assert oracle(CHAT,'h')=='NO' and oracle(CHAT,'hoelllo')=='YES'
    assert oracle(QAQ,'QQAQQ')=='4' and oracle(QAQ,'AQAQA')=='1'
    assert oracle(WORD,'ABcd')=='abcd' and oracle(SUB,'ABA')=='NO' and oracle(SUB,'ABBA')=='YES'
    assert oracle(DIGIT,'1\n2\n0 2')=='2'
    assert list(examples('**Example:**\nInput:\n3\n1 2 3\nOutput:\n6\n'))==[('3\n1 2 3\n','6')]
    assert not list(examples('Input:\n1\nOutput:\n2\n'))
    assert outcome(dict(source='word_exact',expected='VIP'),'RETURNED','vip')=='OUTPUT_MISMATCH'
