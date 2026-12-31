"""E2/E4: strict domain and oracle checks, never execute user/model text here."""
import ast,re,json
import domains99 as cx
from interface99 import unpack,signature
from guard99 import safety,digest

def domain(r):
    h=digest(r['problem'])[:12];s=signature(r)
    if s['kind']=='stdin':
        f=cx.STD_MAPPING.get(h)
        if f in cx.STD or f in {'qaq','hello','abba','word','insert'}:return f
        return
    f=s['name']
    if f in cx.METHODS and h in cx.METHODS[f][0].split():return f
    if cx.FUN.get(h)==f and (f in cx.SCHEMAS or f=='minimizeStringValue'):return f

def expected(f,x):
    if f is None:return
    try:
        u=unpack(x)
        if type(u)==list and x[0]!=f:return
        if f in cx.SCHEMAS:
            val=cx.parse(f,cx.wire(f,u))
            if val is None:return
            args,y=val
            if type(args)==str:
                if type(u)!=str or args.splitlines()!=u.splitlines():return
            elif repr(args)!=repr(u):return
        elif type(u)==str:
            if len(u.splitlines())!=1:return
            y=cx.new_args(f,u.splitlines())
        else:y=cx.new_args(f,u)
        if y is None:return
        return str(y) if type(u)==str else repr(y)
    except (ValueError,TypeError,IndexError,OverflowError,KeyError,AttributeError):return

def equivalent(x,a,b):
    if a is None or b is None:return False
    if type(x)==str:return a.split()==b.split()
    try:return repr(ast.literal_eval(a))==repr(ast.literal_eval(b))
    except (SyntaxError,ValueError,RecursionError,OverflowError,TypeError):return False

def eligible(r):
    f=domain(r)
    if not f:return
    if safety(r['answer'],'stdin' if f in cx.STD_MAPPING.values() else 'assert'):return
    if f not in cx.STD_MAPPING.values() and not ('class Solution' in r['answer'] and
        re.search(r'\bdef\s+'+f+r'\s*\(',r['answer'])):return
    return f
