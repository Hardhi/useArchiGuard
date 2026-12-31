"""Shadow only. Prove atomic scope, not an explanation. Never rewrite ratings or bindings."""
from cpu127 import *
import re
from policy100 import link
import scope126 as old
import secure109
import flat107
from contract99 import expected

DESIGN="""Independent shadow experiment. Split complete public questions and identify an
explicit, unqualified universal output clause, including a terminal standalone clause after
a preamble. Ignore preamble as evidence; conditional, qualified or compound claims abstain.
Even a supported atom is not an attribution to a composite item. Exact input/contract, double
run, matching exception identity or observed mismatch required. Within-program, same-item
pass/fail pairs, distinct keys and one changed lexical field are diagnostics only. All CV
items crossed with all failures. No new judge, propagation, execution, imputation or rescoring."""
SUB=r'(?:the|this) (?:code|function|algorithm|program|solution|implementation)'
UNIV=r'(?:all|every) (?:possible |valid |legal )?(?:inputs?|input cases?|test cases?|input values?|input scenarios?)'
GOOD=r'(?:(?:can|does) '+SUB+r' correctly (?:handle|process) '+UNIV+r'|is '+SUB+r' capable of correctly handling '+UNIV+r'|(?:does|will) '+SUB+r' (?:always )?(?:return|produce|compute) (?:the )?correct (?:answers?|outputs?|results?) (?:for|on) '+UNIV+r')'
BAD=r'\b(?:if|assuming|suppose|unless|except|excluding|only|hypothetical|hypothetically|imagine|instead|ignore|pretend|patched|fixed|modified|replaced|alternative|revised|corrected|after|before|would|consider|under|constraint|without|provided|restricted|given|within|notwithstanding)\b'
def atom(text):
    s=' '.join(text.casefold().split())
    if re.fullmatch(GOOD+r'\?',s):return 'standalone'
    clauses=re.split(r'(?<=[.?!]) +',s)
    if len(clauses)<2 or not re.fullmatch(GOOD+r'\?',clauses[-1]):return
    if re.search(BAD,' '.join(clauses[:-1])):return
    return 'terminal'

def criterion(text,e):
    if not e.get('key') or not e.get('lines') or e['state'] not in FAIL:return
    if e['state']=='EXCEPTION' and e['actual'] not in old.ALLOWED:return
    if e.get('expected') is None or e.get('actual') is None:return
    return atom(text)

def test():
    q='Can the code correctly handle all valid test cases?'
    ex=dict(key='k',lines=[3],state='EXCEPTION',actual='IndexError',expected='0')
    mismatch=dict(ex,state='OUTPUT_MISMATCH',actual='2')
    for e in (ex,mismatch):
        assert criterion(q,e)=='standalone'
        assert criterion('A potential issue was raised. '+q,e)=='terminal'
        for s in ['Assuming a modified routine. '+q,'If sorted. '+q,'Use a fixed version. '+q,
                  q[:-1]+' when reversed?',q[:-1]+' in linear time?',q[:-1]+' except ties?',
                  'Does the program check boundaries?',q+' Does it run fast?',
                  'Will this algorithm always handle some inputs?',''+q[:-1]+' without indexing errors?',
                  'Does the solution correctly handle all given test cases?']:
            assert not criterion(s,e)
    for m in [dict(state='PASS'),dict(state='UNKNOWN'),dict(lines=[]),dict(actual='TimeoutError'),
              dict(key=None),dict(expected=None),dict(state='domain'),dict(state='duplicate')]:
        assert not criterion(q,dict(ex,**m))
    return True

def replicas():
    pairs=defaultdict(list)
    for p in sorted((ROOT/'loop108s').glob('part_*/verified.jsonl')):
        with p.open() as f:
            for line in f:
                z=json.loads(line)
                if z['status']!='done':continue
                xs=pairs[z['key']]
                assert z['replica']==len(xs)
                xs.append(z['result'])
    assert len(pairs)==372 and all(len(xs)==2 for xs in pairs.values())
    return pairs

def analyze(rows,pred):
    ledger=[];agg=defaultdict(Counter);pairs=replicas()
    for r in rows:
        k=r['pid'];f=eligible(r)
        checks={i+1:r['checks'][i] for i in r['cv']}
        record=dict(pid=k,group=r['group'],arms={})
        for arm,h in pred[k]['arms'].items():
            events=[];counts=Counter(programs=1);added=set();base=set()
            passes=[a for a in h if a['event']['state']=='PASS']
            for a in h:
                e=a['event'];x=a['input']
                if e['state'] not in FAIL|{'PASS'}:continue
                packet,y=secure109.compile_probe(r,x)
                assert y==e['expected']==expected(f,x) and e['key']==dig([packet,y])
                pair=pairs[e['key']]
                assert pair[0]==pair[1] and secure109.compare(x,y,pair)==e['state']
                assert pair[0]['actual']==e['actual'] and pair[0]['lines']==e['lines']
                if e['state']=='PASS':continue
                i=a['item'];q=checks[i];prior=a['link']=='VIOLATION'
                assert prior==(link(q,e['state'])=='VIOLATION')
                if prior:base.add(i)
                results={str(j):criterion(t,e) for j,t in checks.items()}
                cls=results[str(i)]
                matched=[b for b in passes if b['item']==i and b['event']['key']!=e['key']]
                single=[b for b in matched if audit120.one_change(flat107.encode(f,x),flat107.encode(f,b['input']))]
                if not prior and cls:added.add(i)
                stage='prior' if prior else cls or 'abstain'
                counts.update(fail=1)
                counts[stage]+=1
                counts[stage+'_pair']+=int(bool(matched))
                counts[stage+'_single']+=int(bool(single))
                counts[stage+'_direct_hit']+=int(a['hit'] is True)
                counts[stage+'_'+e['state']]+=1
                counts['other_item_atom']+=sum(bool(v) and int(j)!=i for j,v in results.items())
                counts['old_exact']+=int(prior and cls=='standalone')
                events.append(dict(event=e['key'],item=i,round=a['round'],prior=prior,
                    atoms=results,state=e['state'],matched=[b['event']['key'] for b in matched],
                    one_field=[b['event']['key'] for b in single],hit=a['hit']))
            counts.update(existing_program=int(bool(base)),candidate_program=int(bool(added-base)),
                isolated_program=int(bool(added-base) and not base),
                lost_without_atomic_proof=int(bool(base) and not counts['old_exact']))
            agg[arm].update(counts)
            record['arms'][arm]=dict(events=events,counts=counts)
        ledger.append(record)
    assert agg['Full']['fail']==48 and agg['Full']['prior']==16
    return ledger,dict(agg)
if __name__=='__main__':
    job('scope128',DESIGN,analyze,test,('secure109','scope126','guard99','domains99','interface99'))
