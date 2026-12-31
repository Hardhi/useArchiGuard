from source import *
import copy
sys.path.insert(0,str(B/'redo96'))
assert sha(B/'redo96/guard99.py')=='4d1577d03309da6d2c1f4b5d0d2605a1af8215906c4515151b5728f0180a0c4c'
from guard99 import safety
def cast(t,x):
    if t['source']!='MBPP':return x
    i=int(t['task_id'].split('/')[-1])
    if i in (2,116,132,143,222,261,273,394,399,421,424,429,470,560,579,596,616,630,726,740,744,809):return list(map(tuple,x))
    if i in (63,64,70,94,120,237,272,299,400,409,417,438,473,614,780):return [list(map(tuple,a)) for a in x]
    if i in (75,413,444,753):return [list(map(tuple,x[0]))]+x[1:]
    if i in (106,750):return [x[0]]+list(map(tuple,x[1:]))
    if i in (250,405,446,617,720,763,808):return [tuple(x[0])]+x[1:]
    if i in (259,401,445):return [tuple(map(tuple,a)) for a in x]
    if i==278:return [[list(map(tuple,a)) for a in x[0]]]+x[1:]
    if i==307:return [tuple(x[0])]+x[1:]
    if i==722:return [{k:tuple(a) for k,a in x[0].items()}]
    if i in (580,615,791):
        def tp(z):return tuple(map(tp,z)) if isinstance(z,list) else z
        return [tp(z) for z in x]
    return x
def valid(x,d=0):
    return d<7 and (type(x) in (bool,type(None),str) or type(x) in (int,float) and abs(x)<=10000 or type(x) in (tuple,list) and all(valid(a,d+1) for a in x))
def prepare(t):
    if t['overlap']:return 'ccb_overlap'
    if t['task_id'] in ('HumanEval/32','Mbpp/115','Mbpp/124','Mbpp/252','Mbpp/581','Mbpp/558','Mbpp/793') or t['entry_point'] in 'check_str text_match_three text_starta_endb similar_elements find_char_long common_in_nested_lists extract_singly larg_nnum intersection_array find_dissimilar Diff'.split():return 'special_oracle'
    tree=ast.parse(t['prompt']+t['canonical_solution'])
    for a in ast.walk(tree):
        if isinstance(a,(ast.Module,ast.FunctionDef)) and a.body and isinstance(a.body[0],ast.Expr) and isinstance(a.body[0].value,ast.Constant) and type(a.body[0].value.value)==str:
            a.body.pop(0)
    code=ast.unparse(tree)
    if not t['question'] or len(t['question'])>1800 or len(code)>2000:return 'length'
    if safety(code,'fn'):return 'guard'
    xs=set()
    for x in t['base_input']+t['plus_input']:
        if not isinstance(x,list) or not x or len(repr(x))>112:continue
        try:y=cast(t,x)
        except (IndexError,TypeError,AttributeError):continue
        if valid(y) and len(repr(y))<=112:xs.add(repr(y))
    xs=sorted(xs,key=lambda x:dig([389,t['task_id'],x]))[:28]
    if len(xs)<9:return 'domain'
    return dict(task=t['task_id'],question=t['question'],code=code,fn=t['entry_point'],xs=xs,atol=t.get('atol',0))
def mutations(r):
    tree=ast.parse(r['code']);ans={}
    def put(cat):
        c=ast.unparse(tree)
        if c!=r['code'] and not safety(c,'fn'):ans.setdefault(c,cat)
    for a in list(ast.walk(tree)):
        if isinstance(a,ast.Compare):
            for j,v in enumerate(a.ops):
                typ={ast.Eq:ast.NotEq,ast.NotEq:ast.Eq,ast.Lt:ast.LtE,ast.LtE:ast.Lt,ast.Gt:ast.GtE,ast.GtE:ast.Gt,ast.In:ast.NotIn,ast.NotIn:ast.In}.get(type(v))
                if typ:
                    a.ops[j]=typ();put('boundary' if type(v) in (ast.Lt,ast.LtE,ast.Gt,ast.GtE) else 'condition');a.ops[j]=v
        if isinstance(a,(ast.If,ast.IfExp)):
            old=a.test;a.test=ast.UnaryOp(op=ast.Not(),operand=old);put('control');a.test=old
        if isinstance(a,ast.BoolOp):
            v=a.op;a.op=ast.Or() if type(v)==ast.And else ast.And();put('multi_condition');a.op=v
        if isinstance(a,ast.BinOp) and type(a.op) in (ast.Add,ast.Sub,ast.Mult,ast.Mod,ast.FloorDiv):
            v=a.op;a.op={ast.Add:ast.Sub,ast.Sub:ast.Add,ast.Mult:ast.Add,ast.Mod:ast.FloorDiv,ast.FloorDiv:ast.Mod}[type(v)]();put('arithmetic');a.op=v
        if isinstance(a,ast.Call) and isinstance(a.func,ast.Name) and a.func.id in ('min','max','any','all'):
            v=a.func.id;a.func.id={'min':'max','max':'min','any':'all','all':'any'}[v];put('condition');a.func.id=v
        if isinstance(a,ast.Return) and a.value is not None:
            old=a.value
            for cat,e in [('ordering','z[::-1]'),('multiplicity','list(dict.fromkeys(z))'),('format','z.strip()'),('boundary','z[:-1]'),('arithmetic','abs(z)')]:
                a.value=ast.parse(e.replace('z','('+ast.unparse(old)+')'),mode='eval').body;put(cat);a.value=old
        if isinstance(a,ast.Constant) and type(a.value)==int and a.value in (0,1,2):
            v=a.value;a.value=v+1;put('boundary');a.value=v
    return sorted([(v,k) for k,v in ans.items()],key=lambda z:(z[0] in ('ordering','multiplicity','format'),dig([389,r['task'],z])))[:12]
if __name__=='__main__':
    z=[prepare(t) for t in inputs()]
    print(Counter(x if isinstance(x,str) else 'ok' for x in z))
    print(Counter(x['task'].split('/')[0] for x in z if type(x)==dict))
