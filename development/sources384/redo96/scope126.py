"""Independent shadow-only scope policy. Replay sealed observations; never change old bindings."""
from runner96 import *
from contract99 import eligible
from cards121 import source,G
from policy100 import link
import re
SUB=r'(?:the|this) (?:code|program|solution|algorithm|implementation|function)'
ALL=r'(?:all|every|any) (?:possible |valid |legal )?(?:inputs?|input cases?|test cases?|input values?|input scenarios?)'
SAFE=r'(?:runtime errors?|run-time errors?|exceptions?|uncaught exceptions?|crashes|division by zero|index errors?)'
A=r'(?:is '+SUB+r' free (?:of|from) |does '+SUB+r' (?:avoid |run without |execute without ))(?:any )?('+SAFE+r')(?: (?:for|on|with) '+ALL+r')?'
B=r'(?:does|can|will) '+SUB+r' (?:handle|process) '+ALL+r' without (?:any )?('+SAFE+r')'
C=r'(?:does|will|can) '+SUB+r' (?:always )?(?:produce|return|compute|give) (?:the )?correct (?:results?|outputs?|answers?) (?:for|on) '+ALL
DOUT=r'(?:is|are) (?:the )?(?:results?|outputs?|answers?) (?:of|from|produced by|returned by) '+SUB+r' (?:always )?correct (?:for|on) '+ALL
ALLOWED={'ZeroDivisionError','IndexError','KeyError','ValueError','TypeError','AttributeError','AssertionError','NameError'}
def rule(item,e):
    if e.get('state') not in FAIL or not e.get('key') or not e.get('lines'):return None
    text=' '.join(item.casefold().split()).rstrip('?.')
    st=e['state'];actual=e.get('actual')
    if st=='EXCEPTION' and actual not in ALLOWED:return None
    if re.fullmatch(C,text) or re.fullmatch(DOUT,text):return 'all_output'
    if st!='EXCEPTION':return None
    m=re.fullmatch(A,text) or re.fullmatch(B,text)
    if not m:return None
    if m[1]=='division by zero' and actual!='ZeroDivisionError':return None
    if m[1].startswith('index error') and actual!='IndexError':return None
    return 'execution_safety'

def test():
    x={'key':'synthetic','state':'EXCEPTION','actual':'IndexError','lines':[4]}
    y=dict(x,state='OUTPUT_MISMATCH',actual='0')
    n=0
    for t in ('Is this code free of runtime errors?', 'Does the function avoid index errors?',
              'Does the solution handle all valid inputs without exceptions?'):
        assert rule(t,x)=='execution_safety' and rule(t,y) is None;n+=2
    for t in ('Does this program produce the correct output for all inputs?',
              'Is the output of this function correct for every valid input?'):
        assert all(rule(t,e)=='all_output' for e in (x,y));n+=2
    for t in ('Is the algorithm efficient?', 'Does the program avoid division by zero?',
              'Is the function free of runtime errors for empty arrays?',
              'Does this solution handle all invalid inputs without exceptions?',
              'Does this code return the correct answer for all inputs with distinct values?',
              'Is the code free of exceptions and slow paths?', 'Does this solution process negative values?',
              'Does the function run without errors if sorted?'):
        assert not rule(t,x) and not rule(t,y);n+=2
    for e in (dict(x,key=None),dict(x,lines=[]),dict(x,state='PASS'),dict(x,state='UNKNOWN'),
              dict(x,actual='TimeoutError'),dict(x,state='domain'),dict(x,state='duplicate')):
        assert not rule('Does the function run without exceptions?',e);n+=1
    return n

def audit(rows,pred):
    ledger=[];tot=defaultdict(Counter)
    for r in rows:
        if not r['active'] or not eligible(r):continue
        k=r['pid'];rec=dict(pid=k,group=r['group'],arms={})
        for arm,h in pred[k]['arms'].items():
            c=tot[arm];c['programs']+=1
            before=set();after=set();audit=[]
            for a in h:
                e=a['event'];old=a['link']
                assert old==link(r['checks'][a['item']-1],e['state'])
                new={str(i+1):rule(r['checks'][i],e) for i in r['cv']}
                new={i:v for i,v in new.items() if v}
                if e['state'] not in FAIL:assert not new;continue
                target=str(a['item']);base=old=='VIOLATION'
                if base:before.add(target)
                if target in new:after.add(target)
                c[e['state']]+=1;c['already_bound']+=int(base)
                c['candidate_extension']+=int(not base and target in new)
                c['unresolved_both']+=int(not base and target not in new)
                c['new_other_item']+=int(bool(set(new)-{target}))
                if target in new:c[new[target]]+=1
                audit.append(dict(key=e['key'],target=target,old=old,round=a['round'],state=e['state'],shadow=new))
            c['program_extension']+=int(bool(after-before))
            c['new_program']+=int(bool(after) and not before)
            rec['arms'][arm]=audit
        ledger.append(rec)
    assert len(ledger)==109 and len({r['group'] for r in ledger})==44
    return ledger,dict(tot)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    os.nice(8);lease=lock('cpu.lock')
    mode=sys.argv[1];n=test()
    if mode=='test':print('PASS synthetic distinctions',n);return
    h=sys.argv[-1];pred=source(h);out=ROOT/'scope126'
    cfg=dict(parent=h,code={k:sha(ROOT/k) for k in ('scope126.py','cards121.py','audit120.py','after108s.py','policy100.py')},
        controls=n,blind=RECEIPT,design='Post-hoc developer diagnosis. Only unqualified safety or explicitly universal outputs. Distinct exception semantics; no model or new submission, no score effects. Additional matches are candidates, not precision or accuracy.')
    ph=dig(cfg)
    if mode=='check':print('CHECK',ph);return
    assert mode in ('run','verify') and sys.argv[2]==ph and shutil.disk_usage(ROOT).free>MINFREE+64*1024**2
    ledger,totals=audit(data()[0],pred)
    blobs={'protocol.json':cfg,'summary.json':totals,'ledger.json':ledger}
    if mode=='run':
        assert not os.path.lexists(out);out.mkdir(mode=0o700)
        for k,v in blobs.items():save(out/k,v)
        bind(out,ph,list(blobs),dict(calls=0,executions=0))
    assert verify(out,ph)['cost']==dict(calls=0,executions=0)
    assert all(read(out/k)==json.loads(dump(v)) for k,v in blobs.items())
    print(mode,sha(out/'receipt.json'),dict(totals['Full']))
if __name__=='__main__':main()
