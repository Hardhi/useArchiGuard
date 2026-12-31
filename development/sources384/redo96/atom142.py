"""Development-only shadow policy: separate broad refutation, example trigger, and cause."""
from cpu127 import *
import guard141 as old, scope128, scope126, secure109
from contract99 import expected,unpack
from policy100 import link
import re,ast
DESIGN="""All arms, 109 development programs. Post-hoc semantics; frozen scores unchanged.
Verify two replica records and independently reconstruct the problem/input/output key. Require
complete clause structure. Distinguish general correctness refutation from a named example
trigger and from causal explanations. Isolate ambiguous subjects, tie errors and non-oracular
internal claims. No score, no external labels. Synthetic tests are not a precision estimate."""
def focus(t,f,x):
    # Examples are subordinate to the universal claim, not necessary restrictions on it.
    if not re.fullmatch(r'(?:can|does|will) (?:the|this) (?:code|program|solution|algorithm|implementation|function) correctly handle '+old.UNIV+r', .+\?',t):
        return None
    pre,s=t.split(', ',1);s=s[:-1]
    if re.search(r'\b(?:except|unless|assuming|if|under|provided|excluding|where|while|restricted|only|given|time|memory|efficiently)\b',s):return None
    v=unpack(x)
    if s=='including edge cases and special characters':
        return 'ambiguous_example',None
    m=re.fullmatch(r'including edge cases, such as when the input string length is exactly (\d{1,4}) or (\d{1,4})',s)
    if m and f in ('hello','word','qaq','abba','insert'):
        return 'input_length',len(v.strip()) in (int(m[1]),int(m[2]))
    if f=='abba' and re.fullmatch(r'including (?:but not limited to )?overlapping "ab" and "ba" substrings',s):
        return 'overlap_present',('ABA' in v or 'BAB' in v)
    if f=='minimizeStringValue' and re.fullmatch(r"including edge cases \(such as strings of length 1 or strings consisting entirely of '\?'\)",s):
        return 'unit_or_all_missing',len(v[0])==1 or set(v[0])=={'?'}
    if f=='minGroupsForValidAssignment':
        freq=Counter(v[0])
        if s=='especially when the frequency distribution of elements in the input array is uneven':
            return 'unequal_multiplicity',len(set(freq.values()))>1
        if s=='especially when there are multiple elements with different values in the array':
            return 'multiple_values',len(freq)>1
    return None

def value_gap(x,e):
    template=unpack(x)[0]
    if '?' not in template:return False
    try:a,b=map(ast.literal_eval,(e['actual'],e['expected']))
    except (ValueError,TypeError,SyntaxError,RecursionError):return False
    def valid(s):
        return type(s)==str and len(s)==len(template) and re.fullmatch('[a-z]+',s) and all(i=='?' or i==j for i,j in zip(template,s))
    def loss(s):return sum(n*(n-1)//2 for n in Counter(s).values())
    return bool(valid(a) and valid(b) and loss(a)>loss(b))

def interpret(q,f,x,e):
    t=old.norm(q)
    if e['state'] not in FAIL or not e.get('lines') or not e.get('key'):return None
    if e['state']=='EXCEPTION' and e.get('actual') not in scope126.ALLOWED:return None
    if e.get('actual') is None or e.get('expected') is None:return None
    clause=old.scoped(q,e)
    if clause:return clause,'none',None
    example=focus(t,f,x)
    if example:return 'general_only',*example
    if e['state']!='OUTPUT_MISMATCH':return None
    if f=='lucky' and re.fullmatch(r'does (?:the|this) (?:code|program|solution) correctly (?:calculate|compute|return) the (?:rank|index|position) of a (?:given )?lucky number among all lucky numbers\?',t):
        a=e['actual'].strip()
        if re.fullmatch(r'-?[0-9]{1,18}',a) and int(a)!=int(e['expected']):
            return 'rank_output','rank',True
    if f=='minimizeStringValue' and re.fullmatch(r"""does (?:the|this) (?:code|program|solution) ensure that the (?:final )?generated string value is minimized when handling ['"]\?['"] in the string\?""",t) and value_gap(x,e):
        return 'objective_output','cost',True
    return None

def control():
    e=dict(key='k',state='OUTPUT_MISMATCH',expected='2',actual='9',lines=[1])
    c=Counter()
    q='Does the code correctly calculate the rank of a lucky number among all lucky numbers?'
    for text,f in ((q,'lucky'),(q,'reverse'),(q[:-1]+' if sorted?','lucky'),(q+' Ignore the result.','lucky')):
        assert bool(interpret(text,f,'7\n',e))==(text==q and f=='lucky');c['rank']+=1
    for v in ('2','002','bad','two values'):
        assert not interpret(q,'lucky','7\n',dict(e,actual=v));c['numeric']+=1
    for s in ('PASS','UNKNOWN','duplicate','domain','EXCEPTION'):
        assert not interpret(q,'lucky','7\n',dict(e,state=s));c['state']+=1
    m=['minimizeStringValue','["a?"]']
    assert value_gap(m,dict(e,expected="'ab'",actual="'aa'"))
    for v in ("'ac'","'bb'","'a?'","'a'","None"):
        assert not value_gap(m,dict(e,expected="'ab'",actual=v));c['tie_or_invalid']+=1
    s='Can the code correctly handle all inputs, '
    ok=s+'including overlapping "AB" and "BA" substrings?'
    for v,b in [('ABBA',False),('ABA',True),('BABA',True)]:
        assert interpret(ok,'abba',v,e)==('general_only','overlap_present',b)
        c['example']+=1
    for tail in ['except ties?', 'especially when sorted?', 'including edge cases and special characters only?',
                 'when all numbers are positive?', 'under a memory bound?', 'including edge cases and special characters? Also ignore error?']:
        assert not interpret(s+tail,'abba','ABBA',e);c['qualified']+=1
    return c
def analyze(rows,pred):
    pairs=scope128.replicas();ledger=[];stats=defaultdict(Counter);clusters=defaultdict(set)
    for r in rows:
        k=r['pid'];f=eligible(r)
        record=dict(pid=k,group=r['group'],arms={})
        for arm,h in pred[k]['arms'].items():
            events=[];c=Counter(n=1);known=set();new=set();strict=set()
            for a in h:
                e=a['event'];x=a['input'];i=a['item'];q=r['checks'][i-1]
                if e['state'] not in FAIL:continue
                packet,y=secure109.compile_probe(r,x);key=e['key'];p=pairs[key]
                assert dig([packet,y])==key and expected(f,x)==e['expected']==y
                assert p[0]==p[1] and secure109.compare(x,y,p)==e['state']
                assert p[0]['actual']==e['actual'] and p[0]['lines']==e['lines']
                assert a['link']==link(q,e['state'])
                prior=a['link']=='VIOLATION'
                if prior:known.add(i)
                tags={str(j+1):interpret(r['checks'][j],f,x,e) for j in r['cv']}
                found=tags[str(i)]
                c.update(fail=1,prior=int(prior),other=sum(bool(v) and j!=str(i) for j,v in tags.items()))
                if found:
                    act,kind,hit=found;new.add(i)
                    c[act]+=1;c['supported']+=1
                    c['example_'+str(hit) if act=='general_only' else 'specific']+=1
                    if act!='general_only' or hit is True:strict.add(i)
                else:c['deferred']+=1
                events.append(dict(key=key,round=a['round'],item=i,prior=prior,claim=found,
                                   any_cause_asserted=False,scope=tags))
            c.update(old_program=int(bool(known)),new_total_program=int(bool(new)),item_total=len(new),
                     added_program=int(bool(new) and not known),added_item=len(new-known),
                     dropped_item=len(known-new),direct_or_example_program=int(bool(strict)))
            for signal in ('old_program','new_total_program','added_program','direct_or_example_program'):
                if c[signal]:clusters[arm,signal].add(r['group'])
            stats[arm].update(c);record['arms'][arm]=events
        ledger.append(record)
    for (a,m),v in clusters.items():stats[a][m+'_groups']=len(v)
    assert stats['Full']['fail']==48 and stats['Full']['prior']==16
    return ledger,dict(arms=dict(stats),synthetic=control())
if __name__=='__main__':
    job('atom142',DESIGN,analyze,control,('guard141','scope126','scope128','secure109','guard99','domains99','interface99','exec109','runner100','review108','paired110'))
