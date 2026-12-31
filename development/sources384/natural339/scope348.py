"""R348-349 blind development. Only independently attested observations may enter this policy."""
import re,ast
F={'OUTPUT_MISMATCH','EXCEPTION'}
ALL=r'(?:(?:does|can|will) (?:the|this) (?:program|code|solution|function|implementation|algorithm) correctly handle|is (?:the|this) (?:program|code|solution|function|implementation|algorithm) capable of correctly handling) (?:all|every) (?:(?:possible|valid|legal) )?(?:inputs?|input cases?|input scenarios?|test cases?)'
def scope(q,e):
    """An example does not restrict an explicit universal. Reject qualifiers, cause and compound claims."""
    if e.get('state') not in F or not e.get('key') or not e.get('lines'):return
    a=e.get('actual');b=e.get('expected')
    if not isinstance(a,str) or not isinstance(b,str):return
    if e['state']=='OUTPUT_MISMATCH' and a.split()==b.split():return
    if e['state']=='EXCEPTION' and a not in ('IndexError','AttributeError','KeyError','ZeroDivisionError','NameError','ValueError','TypeError','AssertionError'):return
    t=' '.join(q.casefold().split())
    if not t.endswith('?'):return
    first,_,tail=t.partition('?')
    if tail.strip() not in ('',"is there a way to verify the code's correctness?"):return
    main=re.split(r', (?:including|especially|for example)\b',first,1)
    if not re.fullmatch(ALL,main[0]):return
    if len(main)>1:
        if not re.fullmatch(r'(?:edge cases(?: and (?:extreme cases|boundary conditions|special characters))?|boundary values|when the frequency distribution of elements in the input array is uneven|when there are multiple elements with different values in the array|edge cases \(such as strings of length 1 or strings consisting entirely of .\?.\))',main[1].strip()) or re.search(r'\b(?:if|or else|assuming|assume|only|excluding|unless|where|except|within|restricted|under|provided|given|time|space|memory|efficiently|without|avoid|does|is|should|will|can|ensure|return|produce|when given)\b|[;!?]',main[1]):return
    return 'universal_counterexample_only'
def decide(r,a):
    if a['state'] not in F:return {}
    e=a['event']
    assert e['state']==a['state'] and e['key'] and e['lines']
    if type(a['input'])==str and e['state']=='OUTPUT_MISMATCH' and e['actual'].casefold().split()==e['expected'].casefold().split():return {}
    out=dict(a['links'])
    for i in r['cv']:
        kind=scope(r['checks'][i],e)
        if kind:out.setdefault(str(i+1),[kind,'no_claim_about_example_or_cause',None])
    assert all(int(j)-1 in r['cv'] for j in out)
    return out
def fields(x):
    if type(x)==str:
        return ('stdin',tuple(tuple(row.split()) for row in x.splitlines()))
    return (x[0],ast.literal_eval(x[1]))
def distance(a,b):
    if type(a)!=type(b):return 99
    if type(a) in (tuple,list):
        if len(a)!=len(b):return 99
        return sum(distance(x,y) for x,y in zip(a,b))
    if type(a)==str:
        if a==b:return 0
        if re.fullmatch('-?[0-9]+',a) and re.fullmatch('-?[0-9]+',b):return 1
        if len(a)!=len(b):return 99
        return sum(x!=y for x,y in zip(a,b))
    return int(a!=b)
def control(a,h):
    for b in h:
        if b['state']=='PASS' and fields(b['input'])[0]==fields(a['input'])[0] and distance(fields(b['input']),fields(a['input']))==1:
            return b
def tests():
    e=dict(key='mock',state='OUTPUT_MISMATCH',lines=[3],actual='2',expected='1')
    s='Does the code correctly handle all valid inputs'
    assert scope(s+'?',e) and scope(s+', including boundary values?',e)
    for bad in (' if k is positive?',', including only sorted lists?',', including values under 10?',', including duplicates, without using extra space?','? Does it run quickly?', ' and handle time limits?', ' unless empty?'):
        assert not scope(s+bad,e)
    for bad in ('Does the code raise a syntax error?','Does the code return a sorted list?','Does the code use linear time?'):
        assert not scope(bad,e)
    for field,value in [('lines',[]),('state','UNKNOWN'),('state','PASS'),('actual','1'),('key','')]:
        assert not scope(s+'?',dict(e,**{field:value}))
    assert distance(fields('1 2\n'),fields('1 5\n'))==1 and distance(fields('1 2\n'),fields('2 1\n'))==2
    assert distance(fields('abc'),fields('abb'))==1 and distance(fields('abc'),fields('ab'))>1
    assert not decide(dict(cv=[0],checks=[s+'?']),dict(state=e['state'],input='x',event=dict(e,actual='No',expected='NO'),links={}))
    return True
