"""Blind methods. No data access. Numeric decisions use the frozen Llama tokenizer."""
import ast,itertools,json,math,re
from collections import Counter
ARMS=('Single','Coverage','NoHistory','FAIR')
def d(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def one(x,y):
    if x==y:return False
    if type(x)==type(y) and type(x) in (str,tuple,list):
        if len(x)==len(y):
            changed=[(a,b) for a,b in zip(x,y) if a!=b]
            if len(changed)!=1:return False
            return True if type(x)==str else one(*changed[0])
        a,b=sorted((x,y),key=len)
        return len(a)+1==len(b) and any(b[:i]+b[i+1:]==a for i in range(len(b)))
    return type(x)==type(y) and type(x) in (int,float,bool)
def near(a,b):return one(ast.literal_eval(a),ast.literal_eval(b))
def options(args,text):
    # General typed attributes. Build alternatives without reading any test results.
    numbers=sorted({float(x) for x in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?',re.sub(r'argument \d+','',text)) if math.isfinite(float(x))})
    opts={}
    for j,a in enumerate(args,1):
        label='arg'+str(j)
        if type(a) in (int,float):
            z=a;key=label
            opts.update({key+' < 0':z<0,key+' >= 0':z>=0,key+' == 0':z==0,key+' != 0':z!=0})
        elif type(a) in (list,str,tuple):
            z=len(a);key='len('+label+')'
            opts[key+' == 0']=not a;opts[key+' > 0']=bool(a)
            vals=[repr(v) for v in a]
            opts['duplicate in '+label]=len(set(vals))<len(vals)
            opts['all unique in '+label]=len(set(vals))==len(vals)
            if type(a)==str:
                for name,test in [('digit',str.isdigit),('uppercase',str.isupper),('space',str.isspace)]:
                    u=any(map(test,a))
                    opts[name+' in '+label]=u;opts['no '+name+' in '+label]=not u
            elif all(type(v) in (float,int) for v in a):
                neg=any(v<0 for v in a);inv=any(x>y for x,y in zip(a,a[1:]))
                opts['any negative in '+label]=neg;opts['all nonnegative in '+label]=not neg
                opts['0 in '+label]=0 in a;opts['0 not in '+label]=0 not in a
                opts[label+' sorted ascending (ties allowed)']=not inv;opts[label+' has inversion']=inv
        else:continue
        if type(z)==int:
            opts[key+' % 2 == 0']=z%2==0;opts[key+' % 2 == 1']=z%2!=0
        for k in numbers:
            value=str(int(k)) if k.is_integer() else str(k)
            opts[key+' < '+value]=z<k;opts[key+' >= '+value]=z>=k
    return opts
def symbols(r,ask):
    # Fixed before seeing a witness. Llama receives text + type signature, no values or applicability bits.
    def sig(x):return [type(a).__name__ for a in ast.literal_eval(x)]
    schema=list(map(sig,r['domain']))
    result=[]
    for j,item in enumerate(r['checks']):
        keys=sorted(set().union(*(set(options(ast.literal_eval(x),item)) for x in r['domain'])))
        keys=['unknown']+keys
        if len(keys)>110:result.append('unknown');continue
        q='Translate the applicability condition in the specification to a predicate on the function arguments. Positions start at 1. Select the equivalent predicate, not its negation. Choose 1 for unknown. Reply with the number only.\n'+d(dict(signature=schema[0],criterion=item,predicates=dict(enumerate(keys,1))))
        result.append(keys[ask('translate',q,len(keys))[0]])
    return result
def verifiable(e):
    return e['failed'] and e['lines'] and e['actual']!=e['expected']
def scope(r,e,rules):
    if not verifiable(e):return []
    args=ast.literal_eval(e['x'])
    return [j+1 for j,(t,key) in enumerate(zip(r['checks'],rules)) if options(args,t).get(key) is True]
def lexical(r,e):
    if not verifiable(e):return []
    def toks(s):return set(re.findall(r'[a-z]+|\d+',s.lower()))
    words=toks(' '.join(k for k,v in options(ast.literal_eval(e['x']),' '.join(r['checks'])).items() if v)+' '+e['x'])
    scores=[len(toks(t)&words)/math.sqrt(len(toks(t))*max(1,len(words))) for t in r['checks']]
    return [scores.index(max(scores))+1] if max(scores)>0 else []
def card(e):
    return dict(arguments=e['x'],required=e['expected'],observed=e['actual'],visited=e['lines'])
def info(r):
    return dict(task=r['question'],python=r['code'],criteria=dict(enumerate(r['checks'],1)))
def judge(r,e,ask):
    if not verifiable(e):return []
    out=[]
    for j in range(4):
        q='Does the observed failure contradict the requested criterion on this input? Answer 1 for yes, 2 for no or unknown. Distinguish the scope of each requirement.\n'+d(dict(**info(r),observation=card(e),requested=j+1))
        if ask('attribute',q,2)[0]==0:out.append(j+1)
    return out
def cards(r,history,rules):
    return [dict(**card(e),applies_to=scope(r,e,rules)) for e in history if verifiable(e)]
def score(r,cards,ask):
    scores=[]
    # Every criterion sees the complete common evidence and the same four-item rubric.
    for j in range(1,5):
        q=('Grade the requested criterion, 1 (fully incorrect) to 10 (fully satisfied). Read the code. '
           'A failed trial bears on the indicated criteria only. An empty attribution means uncertain. '
           'A local pass never cancels a counterexample. Return an integer only.\n'+d(dict(**info(r),observations=cards,requested=j))+'\nScore:')
        first=ask('grade',q,10)[0]+1
        final=first
        if cards and first==10:
            final=ask('check10',q[:-7]+'\nCheck independently if the observation contradicts this exact criterion. The first rating was 10. Regrade this criterion only.\nScore:',10)[0]+1
        scores.append([first,final])
    return scores
def construct(spec,hypothesis,pool,available,obs,mode,ask):
    # Construct a call one argument at a time. Each prefix must have an admissible
    # completion; no reference implementation, test label or expected value here.
    args=[ast.literal_eval(pool[k]) for k in available]
    prefix=[];keep=list(range(len(args)))
    while len(keep)>1:
        pos=len(prefix)
        values=list(dict.fromkeys(repr(args[k][pos]) if len(args[k])>pos else '<end>' for k in keep))
        if len(values)==1:v=values[0]
        else:
            q=('You are an independent reviewer. Construct a diagnostic call by filling in its next argument. '+mode+
               ' Claims are provisional. Choose a value from the valid grammar by its number. Reply with its number only.\n'+
               d(dict(**spec,lead=hypothesis,history=obs,previous_arguments=prefix,next_argument=pos+1,choices=dict(enumerate(values,1)))))
            v=values[ask('review',q,len(values))[0]]
        keep=[k for k in keep if (repr(args[k][pos]) if len(args[k])>pos else '<end>')==v]
        if v=='<end>':break
        prefix.append(v)
    assert len(keep)==1
    return available[keep[0]]
def first_stage(r,get,ask):
    rules=symbols(r,ask)
    spec=dict(**info(r),region_lines=r['focus'])
    pool=r['domain']
    # Single model, one noninteractive ranking, no access to feedback.
    head='The arguments for each admissible test are numbered. Select by number only. '
    allq=dict(**spec,tests=dict(enumerate(pool,1)))
    single=ask('single',head+'Rank the most diagnostic inputs for bugs in one plan without feedback.\n'+d(allq),len(pool))[:5]
    hypothesis=ask('lead','Give one concise hypothesis about a possible difference between required and implemented behavior, with its trigger. Use at most 25 words. Do not score.\n'+d(spec),0)
    paths={}
    for arm in ARMS:
        seen=[];history=[]
        for i in range(5):
            if arm=='Single':idx=single[i]
            else:
                available=[k for k in range(len(pool)) if k not in seen]
                mode=('Target a different code region or condition, maximizing coverage.' if arm=='Coverage' else
                      'Seek a counterexample to the implementation. Prefer a minimal change from a prior test that could switch pass to fail. If a failure is known seek a nearby passing control.')
                obs=[] if arm=='NoHistory' else [dict(**card(e),failed=e['failed'],affected=scope(r,e,rules)) for e in history]
                idx=construct(spec,hypothesis,pool,available,obs,mode,ask)
            seen.append(idx);e=get(idx);history.append(e)
            if arm!='Single' and any(x['failed'] for x in history) and any(not x['failed'] for x in history):break
        assert len(seen)==len(set(seen))<=5
        paths[arm]=dict(indices=seen,bindings=[scope(r,x,rules) for x in history],scores=score(r,cards(r,history,rules),ask))
    return dict(pid=r['pid'],rules=rules,paths=paths,lead=hypothesis,direct=score(r,[],ask))
def probe(r,e,rules,ask):
    binds={'All':[1,2,3,4] if verifiable(e) else [],'Lexical':lexical(r,e),'LLM':judge(r,e,ask),'Controller':scope(r,e,rules)}
    binds['Rotated']=sorted(j%4+1 for j in binds['Controller'])
    return {k:dict(binding=v,scores=score(r,[dict(**card(e),applies_to=v)] if verifiable(e) else [],ask)) for k,v in binds.items()}
