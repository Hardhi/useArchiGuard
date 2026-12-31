"""Shadow controller: verify the claim before relaying an attributed event. No scores."""
from cpu127 import *
from policy100 import link
import scope128, scope126, secure109
import re
from contract99 import expected

DESIGN="""R108s all 109 blind programs x all arms. Test whether a universal-claim prefix
is sufficient. Require a full, unqualified universal correctness statement and independent
domain, oracle and two matching witnesses. Treat an unqualified 'handle' without correctness
as ambiguous for value errors. Record uncertain assignments only; never rewrite a frozen arm.
Separate synthetic contrast tests from real data; neither estimates precision."""
SUB=r'(?:the|this) (?:code|program|solution|algorithm|implementation|function)'
UNIV=r'(?:all|every) (?:possible |valid |legal )?(?:inputs?|input cases?|test cases?|input values?|input scenarios?)'
PREFIX=r'(?:can|does|will|is) '+SUB+r' (?:correctly handle|capable of (?:correctly )?handling|handle) (?:all (?:possible |valid |given )?(?:input (?:scenarios|values|cases)|inputs|test cases))\b'
QUAL=r'\b(?:when|if|where|except|only|excluding|provided|assuming|unless|which|whose|specific|under|within|satisfying|in case)\b'
def norm(s):
    return ' '.join(s.casefold().split())
def shape(s):
    t=norm(s);m=re.match(PREFIX,t)
    if m:
        tail=t[m.end():].strip(' ?.!')
        if not tail:return 'bare_correct' if 'correctly' in t else 'bare_handle'
        if re.search(QUAL,tail):return 'qualified'
        if re.search(r'\b(?:and|or|without|while)\b',tail):return 'compound'
        return 'other_suffix'
    return 'nonprefix'
def scoped(t,e):
    if not e.get('key') or not e.get('lines') or e['state'] not in FAIL:return None
    if e.get('expected') is None or e.get('actual') is None:return None
    if e['state']=='EXCEPTION' and e['actual'] not in scope126.ALLOWED:return None
    q=norm(t)
    if scope128.atom(q)=='standalone':return 'universal_correct'
    if re.fullmatch(r'(?:will '+SUB+r' correctly handle |is '+SUB+r' capable of correctly handling )'+UNIV+r'\?',q):
        return 'universal_correct'
    if e['state']=='EXCEPTION' and re.fullmatch(r'(?:(?:does|can|will) '+SUB+r' handle |is '+SUB+r' capable of handling )'+UNIV+r'\?',q):
        return 'unhandled_exception'
    return None

def controls():
    e=dict(state='OUTPUT_MISMATCH',key='ok',lines=[1],expected='1',actual='2')
    ex=dict(e,state='EXCEPTION',actual='IndexError')
    stems=['Does the program correctly handle all inputs','Can this code correctly handle all valid inputs']
    suffix=[' when sorted?', ' except duplicate values?', ' under a memory constraint?',
            ' if nonnegative?', ' while preserving the old list?', ' in constant time?',
            ' that meet a second condition?', ' and use constant space?', ' without integer overflow?']
    c=Counter()
    for s in stems:
        for event in (e,ex):
            assert scoped(s+'?',event)
            c['positive']+=1
            for end in suffix:
                q=s+end
                c['qualified_controls']+=1
                c['prefix_accepts']+=int(link(q,event['state'])=='VIOLATION')
                assert not scoped(q,event)
    for patch in (dict(state='PASS'),dict(state='UNKNOWN'),dict(lines=[]),dict(key=''),dict(expected=None),dict(state='EXCEPTION',actual='TimeoutError')):
        assert not scoped(stems[0]+'?',dict(e,**patch))
        c['bad_event_controls']+=1
    assert not scoped('Does this code handle all inputs?',e)
    assert scoped('Does this code handle all inputs?',ex)
    return c
def analyze(rows,pred):
    replicas=scope128.replicas();stats=defaultdict(Counter);ledger=[]
    for r in rows:
        k=r['pid'];qs={i+1:r['checks'][i] for i in r['cv']}
        record=dict(pid=k,group=r['group'],arms={})
        for name,h in pred[k]['arms'].items():
            before=set();after=set();events=[];c=Counter(n=1)
            for a in h:
                i=a['item'];e=a['event'];state=e['state']
                assert a['link']==link(qs[i],state)
                if state not in FAIL:
                    assert not any(scoped(q,e) for q in qs.values())
                    continue
                x=a['input'];packet,y=secure109.compile_probe(r,x)
                assert y==e['expected']==expected(eligible(r),x) and e['key']==dig([packet,y])
                p=replicas[e['key']]
                assert p[0]==p[1] and secure109.compare(x,y,p)==state
                assert p[0]['actual']==e['actual'] and p[0]['lines']==e['lines']
                old=a['link']=='VIOLATION'
                matches={str(j):scoped(q,e) for j,q in qs.items()}
                kind=matches[str(i)]
                if old:before.add(i)
                if kind:after.add(i)
                tag=('kept' if kind else 'hold') if old else ('new' if kind else 'neither')
                c.update(fail=1,prior=int(old),shadow=int(bool(kind)),other=sum(bool(v) and j!=str(i) for j,v in matches.items()))
                c[tag]+=1;c[tag+'_'+shape(qs[i])]+=1;c[tag+'_'+state]+=1
                events.append(dict(key=e['key'],item=i,round=a['round'],state=state,
                      old=old,shape=shape(qs[i]),shadow=matches,category=tag))
            c.update(prior_program=int(bool(before)),shadow_program=int(bool(after)),
                     lost_program=int(bool(before) and not after),new_program=int(bool(after) and not before))
            stats[name].update(c);record['arms'][name]=events
        ledger.append(record)
    assert stats['Full']['fail']==48 and stats['Full']['prior']==16
    return ledger,dict(arms=dict(stats),synthetic=controls())
if __name__=='__main__':
    job('guard141',DESIGN,analyze,controls,('scope126','scope128','secure109','guard99','domains99','interface99','exec109','runner100','review108','paired110'))
