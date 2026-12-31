"""Public, deterministic proposal compiler. No answers from private tests, GT or LLM."""
import ast, re, json
from checks import CV, catalog as old, safety, digest, public_examples
from controller import item_id

BAD=r'\b(interactive|arbitrary|any (?:valid |possible |suitable )?(?:answer|solution|order|permutation|combination|of them)|multiple (?:valid )?(?:solutions|answers)|print any|in any order|absolute error|relative error|tolerance|precision|modulo a permutation)\b'
def unsafe_spec(q):
    return re.search(BAD,q,re.I) is not None

def bounded(x):
    if type(x) in (int,str,bool):return len(str(x))<2049
    return type(x) in (list,tuple) and len(x)<=500 and all(bounded(v) for v in x)

def demo(q):
    """Only statement-origin paired examples. Never combine a statement with a foreign oracle."""
    m=re.search(r'(?ims)^Demo Input:\s*(\[.*?\])\s*^Demo Output:\s*(\[.*?\])\s*(?=^Note:|\Z)',q)
    if m:
        if len(m[0])>32768:return []
        xs,ys=[ast.literal_eval(v) for v in m.groups()]
        if not (type(xs)==type(ys)==list and len(xs)==len(ys) and all(type(v)==str for v in xs+ys)):return []
        return list(zip(xs,ys))
    return [('\n'.join(k), ' '.join(v)) for k,v in public_examples(q).items()]

def solution(row):
    code=row['code']
    if safety(code,'assert'):return []
    cls=[n for n in ast.parse(code).body if isinstance(n,ast.ClassDef) and n.name=='Solution']
    if len(cls)!=1 or cls[0].bases or cls[0].decorator_list:return []
    fs=[n for n in cls[0].body if isinstance(n,ast.FunctionDef) and not n.name.startswith('_')]
    if len(fs)!=1 or fs[0].decorator_list:return []
    f=fs[0]; sig=f.args
    if sig.kwonlyargs or sig.posonlyargs or sig.kwarg or sig.vararg or not sig.args or sig.args[0].arg!='self':return []
    keys=[v.arg for v in sig.args[1:]]
    pairs=[]
    for x,y in re.findall(r'(?im)^[ \t]*Input:[ \t]*([^\r\n]+)[\r\n]+[ \t]*Output:[ \t]*([^\r\n]+)',row['question']):
        if len(x)+len(y)>4096:continue
        try:
            arg=ast.parse('f('+x.strip()+')',mode='eval').body
            if not isinstance(arg,ast.Call) or not isinstance(arg.func,ast.Name) or arg.func.id!='f' or arg.args or [v.arg for v in arg.keywords]!=keys:continue
            args=[ast.literal_eval(v.value) for v in arg.keywords]
            expected=json.loads(y.strip())
            if bounded(args) and bounded(expected):pairs.append(([f.name,repr(args)],repr(expected)))
        except (ValueError,SyntaxError,RecursionError,TypeError):pass
    return pairs

def edges(item,args):
    """Generate only explicitly named input types. No oracle for an unspecified return."""
    c=item['checklist'].lower()
    if len(args)!=1:return []
    v=args[0]
    if re.search(r'\bempty (list|array)\b',c) and type(v)==list:return [('empty_list',[[]])]
    extra=[('empty_tuple',[()])] if 'empty tuple' in c and type(v)==tuple else []
    if 'empty string' in c and type(v)==str:return [('empty_string',[''])]
    if 'empty sublist' in c and isinstance(v,list) and v and type(v[0])==list:return [('empty_sublist',[[[]]])]
    if re.search(r'(?:beginning|leading|start|end|trailing)',c) and 'underscore' in c and type(v)==str and v.strip('_'):
        return [('edge_underscore',['_'+v.strip('_')]),('edge_underscore',[v.strip('_')+'_'])]
    if re.search(r'non[- ]?(?:numeric|floating.point) string',c) and type(v)==tuple and v and type(v[0])==tuple and v[0] and type(v[0][0])==str:
        extra.append(('nonnumeric_string',[(('abc',)+v[0][1:],)+v[1:]]))
    return extra

def catalog(row):
    if row['split']!='development' or row['language']!='python':return []
    items=[i for i in row['items'] if i['dimension']==CV]
    if not items:return []
    q=row['question']; checks=[]
    if unsafe_spec(q):return []
    def add(mode,inp,expected,source,item=None):
        if len(str(inp))>4096 or len(str(expected))>4096:return
        test=dict(mode=mode,input=inp,expected=expected,source=source,owner=item)
        test['test_ref']=digest([row['fact_package_sha256'],test])
        checks.append(test)
    try:
        if row['source']=='mbpp':
            base=old(row)[0]
            if base and all(t['mode']=='assert' for t in base):
                name,args=base[0]['input']
                for item in items:
                    for kind,values in edges(item,ast.literal_eval(args)):
                        add('assert',[name,repr(values)],None,kind,item_id(row,item))
                for t in base:add('assert',t['input'],t['expected'],'public_assert')
        elif row['source']=='live-code-bench' and 'class Solution' in row['code']:
            for inp,y in solution(row):add('solution',inp,y,'statement_method')
        elif not safety(row['code'],'stdin'):
            for x,y in demo(q):
                if not x.strip() or not y.strip() or '\r' in x or len(x)+len(y)>4096:continue
                if not all(re.fullmatch(r'[+-]?\d{1,60}|yes|no',v,re.I) for v in y.split()):continue
                add('stdin',x if x.endswith('\n') else x+'\n',y,'statement_stdio')
    except (ValueError,TypeError,SyntaxError,RecursionError):return []
    unique={}
    for t in checks:
        k=digest([t['mode'],t['input']])
        if k in unique:
            if unique[k]['expected']!=t['expected']:return []
            continue
        unique[k]=t
    return list(unique.values())[:5]

def outcome(test,status,actual):
    edge=test['expected'] is None
    if status=='EXCEPTION' and actual in ('IndexError','KeyError','TypeError','NameError','ZeroDivisionError','ValueError','AttributeError','AssertionError'):
        return 'EDGE_EXCEPTION' if edge else 'EXCEPTION'
    if status!='RETURNED':return 'UNKNOWN'
    if edge:return 'EDGE_RETURNED'
    expected=test['expected']
    if test['mode']=='stdin':
        def tokens(s):
            return [str(int(v)) if re.fullmatch(r'[+-]?\d{1,60}',v) else v.lower() for v in s.split()]
        same=tokens(actual)==tokens(expected)
    else:
        try:
            got=ast.literal_eval(actual); want=ast.literal_eval(expected)
            if isinstance(want,float) and got!=want:return 'UNKNOWN'
            same=got==want
        except (ValueError,SyntaxError,RecursionError,TypeError):return 'UNKNOWN'
    return 'PASS' if same else 'OUTPUT_MISMATCH'

FAIL={'OUTPUT_MISMATCH','EXCEPTION','EDGE_EXCEPTION'}

def scope(row,item,test,state):
    """Conservative sufficiency rules, NOT an oracle for causal localization."""
    if item['dimension']!=CV or state not in FAIL:return 'NO_REFUTATION'
    c=item['checklist'].lower()
    if test['expected'] is None:
        if item_id(row,item)!=test['owner']:return 'OTHER_ITEM'
        if re.search(r'raises? (?:an? )?(?:error|exception)|should (?:raise|throw)',c):return 'AMBIGUOUS_EXCEPTION'
        return 'EDGE_BEHAVIOR' if state=='EDGE_EXCEPTION' else 'UNRESOLVED'
    if re.search(r'\b(precision|radians?|degrees?|tolerance|rounding|complexity|efficiency|memory)\b',c):return 'SCOPE_UNPROVEN'
    if re.search(r'\b(empty|sublists?|negative|duplicates?|boundary|leading|trailing|underscores?|non.numeric|overflow|maximum input|single element|zero)\b',c):
        return 'CONDITION_UNPROVEN'
    if re.search(r'\b(all (?:the |possible |given |sample |test |provided |public )*(?:cases|inputs?|scenarios|examples|tests?)|example output|sample (?:inputs?|outputs?)|test cases|output (?:match|of the code match)|pass(?:es)? all)\b',c):
        return 'PUBLIC_REQUIREMENT'
    return 'PROGRAM_ONLY'
