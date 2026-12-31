"""Post-hoc, development only. Attribute observations, not diagnoses or penalties."""
from trace374 import *
import ast,builtins
from contract99 import unpack,equivalent
from scope348 import ALL
from collections import Counter
def norm(s):return ' '.join(s.casefold().split())
def checked_failure(x,e):
    if e.get('state') not in FAILS or not e.get('key') or not e.get('lines'):return False
    a,b=e.get('actual'),e.get('expected')
    if type(a)!=str or type(b)!=str or not b.strip():return False
    if e['state']=='EXCEPTION':
        return a in ('IndexError','AttributeError','KeyError','ZeroDivisionError','NameError','ValueError','TypeError','AssertionError')
    if equivalent(x,a,b) or a.casefold().split()==b.casefold().split():return False
    if type(x)==str and re.fullmatch('[+-]?[0-9]+',b.strip()) and re.fullmatch('[+-]?[0-9]+',a.strip()):
        if int(a)==int(b):return False
    return True
def universal(q):
    # No free suffix and no arbitrary removal of conditionals. Only a subordinate list of examples.
    t=norm(q)
    if not t.endswith('?'):return False
    core,sep,rest=t[:-1].partition(', including edge cases')
    if not sep or not re.fullmatch(ALL,core):return False
    atom=r"(?:strings consisting entirely of ['\"]\?['\"]|strings of length [0-9]+|an array of length [0-9]+|empty arrays|k=(?:[0-9]+|array length))"
    return bool(re.fullmatch(r" \(such as "+atom+"(?:(?: or |, )"+atom+r")*(?:, etc\.)?\)",rest) or
        re.fullmatch(r', such as when the input string length is exactly [0-9]+ or [0-9]+',rest))
def discount(q,f,x,e,tree):
    # A separating mutant: omitting per-step discount has to predict the observed wrong result.
    if f!='maximumHappinessSum' or e['state']!='OUTPUT_MISMATCH':return
    t=norm(q)
    if not re.search(r'\b(?:decreas(?:ing|es)|reduction of|decrement)\b',t):return
    if not all(s in t for s in ('happiness','by 1','unselected children','after each selection')):return
    if re.search(r'\b(?:if|unless|only|except|assuming|provided|time|memory|excluding|when k|whether to sort|sorting|syntax|before|instead)\b',t):return
    if t.count('?')!=1 or not t.endswith('?'):return
    vals,k=unpack(x)
    if k<2 or k>len(vals):return
    top=sorted(vals,reverse=True)[:k]
    if str(sum(top))!=e['actual'] or str(sum(max(0,v-i) for i,v in enumerate(top)))!=e['expected']:return
    # Trace must corroborate a raw accumulation, not merely a matching numerical answer.
    hits=[n for n in ast.walk(tree) if isinstance(n,ast.AugAssign) and isinstance(n.op,ast.Add)
          and isinstance(n.value,ast.Subscript) and isinstance(n.value.value,ast.Name)
          and n.value.value.id=='happiness' and n.lineno in e['lines']]
    if len(hits)==1:return ('decrement_contrast',hits[0].lineno)
def exception_site(q,e,x,tree):
    if e['state']!='EXCEPTION' or type(x)!=str:return
    q=norm(q);reached=set(e['lines']);a=e['actual']
    if re.search(r'\b(?:unless|except|only|assuming|provided|excluding|if|syntax|time|memory|space)\b',q):return
    if a=='NameError' and re.search(r'\bundefined variable\b',q):
        names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        if any(isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)) for n in ast.walk(tree)):return
        unknown=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.lineno in reached
                 and n.id not in names and not hasattr(builtins,n.id)]
        if len(unknown)==1 and ('\x60'+unknown[0].id.casefold()+'\x60') in q:return 'unbound_read',unknown[0].lineno
    def assigned(name):
        return [n for n in ast.walk(tree) if isinstance(n,ast.Assign) and n.lineno in reached and
                len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
    if a=='AttributeError' and ('null pointer' in q or 'invalid reference' in q):
        found=[]
        for n in ast.walk(tree):
            if not isinstance(n,ast.Attribute) or n.lineno not in reached or not isinstance(n.value,ast.Name):continue
            name=n.value.id;ls=assigned(name)
            if not ls:continue
            last=max(ls,key=lambda v:v.lineno)
            if last.lineno<n.lineno and isinstance(last.value,ast.Constant) and last.value.value is None and last in tree.body:
                if re.search(r'\b'+re.escape(name.casefold())+r'\s*=\s*none\b',q) and name.casefold()+'.'+n.attr.casefold()+'(' in q:found.append(n)
        if len(found)==1:return 'null_member_access',found[0].lineno
    if a!='IndexError' or not re.search(r'\bout[- ]of[- ]bounds\b',q):return
    parts=x.splitlines()
    if len(parts)!=2 or not parts[0].isdigit() or int(parts[0])!=len(parts[1].split(' ')):return
    # Strict straight-line prefix, sized input list, single unconditional indexed read, observed loop backedge.
    for loop in tree.body:
        if not isinstance(loop,ast.For) or loop.lineno not in reached or not isinstance(loop.target,ast.Name):continue
        m=re.fullmatch(r'range\((\w+) \+ 1\)',ast.unparse(loop.iter))
        if not m or re.sub(r'\s','',ast.unparse(loop.iter).casefold()) not in re.sub(r'\s','',q):continue
        n=assigned(m[1])
        if len(n)!=1 or ast.unparse(n[0].value)!='int(input())' or n[0] not in tree.body:continue
        sub=[s for s in ast.walk(tree) if isinstance(s,ast.Subscript) and s.lineno in reached]
        if len(sub)!=1 or not isinstance(sub[0].value,ast.Name) or ast.unparse(sub[0].slice)!=loop.target.id:continue
        ls=assigned(sub[0].value.id)
        if len(ls)!=1 or ls[0] not in tree.body or ast.unparse(ls[0].value)!="input().split(' ')":continue
        if not n[0].lineno<ls[0].lineno<loop.lineno:continue
        if len(loop.body)!=1 or not isinstance(loop.body[0],ast.Expr) or sub[0] not in list(ast.walk(loop.body[0])):continue
        if [sub[0].lineno,loop.lineno] in e['edges']:return 'index_upper_bound',sub[0].lineno

def additional(q,f,x,e,code):
    if not checked_failure(x,e):return
    if universal(q):return 'universal_only',None
    tree=ast.parse(code)
    return discount(q,f,x,e,tree) or exception_site(q,e,x,tree)

def bind(r,a):
    if a['state'] not in FAILS:return {}
    e=a['event'];x=a['input'];pkt,y=ex.box.compile_probe(r,x)
    assert e['state']==a['state'] and dig([pkt,y])==e['key'] and e['expected']==y
    assert a['links']==interpret(r,x,e) and a['scope']==decide(r,a)
    if not checked_failure(x,e):return {}
    out={i:('original',None) for i in a['scope']}
    for i in r['cv']:
        proof=additional(r['checks'][i],r['fn'],x,e,r['answer'])
        if proof:out.setdefault(str(i+1),proof)
    return out

def freeze(r,h):
    # Only verified records in a sealed upstream history. A different passing input never retracts a failure.
    keys={};proofs=[]
    for a in attested(h):
        v=a['event'];pkt,y=ex.box.compile_probe(r,a['input'])
        assert v['key']==dig([pkt,y]) and v['expected']==y and v['state']==a['state']
        assert v['key'] not in keys
        keys[v['key']]=a
        links=bind(r,a)
        if links:
            b=control(a,attested(h))
            if b:assert b['event']['key']!=v['key']
            proofs.append((a,links,b))
    return proofs
def negatives():
    assert tests() and atom.control()
    c=Counter()
    def check(q,f,x,e,code,result):
        assert bool(additional(q,f,x,e,code))==bool(result),(q,e)
        c['positive' if result else 'negative']+=1
    q='Does the code correctly handle all possible input scenarios, including edge cases (such as an array of length 1)?'
    e=dict(state='OUTPUT_MISMATCH',key='test',expected='2',actual='3',lines=[1],edges=[])
    check(q,'unknown','a',e,'',1)
    for v in [q+' What is its cost?',q.replace('all possible','only valid sorted'),q.replace('length 1','length 1 if sorted'),q.replace('including','excluding'),'Is the runtime linear?']:
        check(v,'unknown','a',e,'',0)
    for other in [dict(e,state='PASS'),dict(e,state='UNKNOWN'),dict(e,lines=[]),dict(e,key=''),dict(e,actual='002'),dict(e,actual='No',expected='NO')]:
        check(q,'unknown','a',other,'',0)
    q='Does the code correctly handle the logic of decreasing the happiness value of unselected children by 1 after each selection?'
    x=['maximumHappinessSum','[[2,3],2]'];v=dict(e,expected='4',actual='5')
    code='total += happiness[i]'
    check(q,x[0],x,v,code,1)
    for rest in [(q,'other',x,v,code),(q,x[0],x,v,'total += happiness[i]-i'),(q,x[0],x,dict(v,actual='3'),code),(q[:-1]+' if sorted?',x[0],x,v,code)]:
        check(*rest,0)
    e=dict(e,state='EXCEPTION',actual='IndexError',lines=[1,2,3,4],edges=[[4,3]])
    q='Could range(n+1) cause an out-of-bounds error?'
    src="n=int(input())\na=input().split(' ')\nfor i in range(n+1):\n print(a[i])";x='2\n2 3\n'
    check(q,'sample',x,e,src,1)
    for other in [dict(e,actual='NameError'),dict(e,edges=[]),dict(e,lines=[1,2,3])]:
        check(q,'sample',x,other,src,0)
    check(q,'sample',x,e,src.replace('n+1','n'),0)
    check(q,'sample','3\n2 3\n',e,src,0)
    for s,ex1,a1 in [('Undefined variable `wrong`?', 'NameError','print(wrong)'),('Null pointer `a = None` at `a.count(1)`?','AttributeError','a=None\na.count(1)')]:
        check(s,'sample',x,dict(e,actual=ex1),a1,1)
        check(s,'sample',x,dict(e,actual=ex1,lines=[7]),a1,0)
        check(s+' Syntax error?','sample',x,dict(e,actual=ex1),a1,0)
    return c
def audit(data):
    family=Counter();total=Counter();items=[];obs=[]
    for r,z in data:
        h=z['arms']['deep'];facts=facts366(r,h);proofs=freeze(r,h)
        total.update(development=1,old=facts['attributed'],new=int(bool(proofs)),strict_failure=int(any(checked_failure(a['input'],a['event']) for a in h if a['state'] in FAILS)))
        ops=set()
        for a,claims,b in proofs:
            for i,(kind,line) in claims.items():
                if kind!='original':ops.add(kind)
                items.append([r['pid'],i,kind,line,a['event']['key'],b['event']['key'] if b else None])
        if not facts['attributed'] and proofs:family.update(sorted(ops))
        total['paired']+=any(b for a,c,b in proofs)
        obs.append((r['group'],int(bool(proofs))-facts['attributed']))
    assert len(obs)==109
    return dict(counts=total,new_types=family,units=items,exploratory=test(obs))
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    archive()
    report=dict(parent=R372,code=sha(Path(__file__)),tests=negatives(),targets_read=False,**audit(loaded()))
    out=N/'scope376.json'
    if out.exists():assert read(out)==report
    else:save(out,report)
    print(sha(out),dump({k:v for k,v in report.items() if k!='units'}))
