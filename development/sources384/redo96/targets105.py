"""Static branch targets, exact evidence from observed basic-block entry only.
No evaluation of submitted expressions. Never equate predicate reach with a bug.
"""
import ast
from guard99 import digest

REL={ast.Lt:'<',ast.LtE:'<=',ast.Eq:'==',ast.NotEq:'!=',ast.GtE:'>=',ast.Gt:'>',
     ast.In:'in',ast.NotIn:'not in',ast.Is:'is',ast.IsNot:'is not'}
def predicates(r, graph=True):
    tree=ast.parse(r['answer'])
    lines={n:w for n,_,_,w,_ in r['graph']} if graph else {}
    candidates=[]
    for z in ast.walk(tree):
        if not isinstance(z,ast.If) or not isinstance(z.test,ast.Compare):continue
        t=z.test
        if len(t.ops)!=1 or type(t.ops[0]) not in REL:continue
        if z.lineno!=t.end_lineno:continue
        op=REL[type(t.ops[0])]
        # Bind to a real selected line and a separate, observable block entry.
        for polarity,block in ((True,z.body),(False,z.orelse)):
            if not block:continue
            entry=block[0].lineno
            if entry<=z.lineno:continue
            probe=('Reach the if at line %d (operator %s) and make its condition %s. '
                   'Look for a legal input that distinguishes this path.')%(z.lineno,op,polarity)
            for item in r['cv']:
                goal=dict(item=item+1,line=z.lineno,entry=entry,side=polarity,op=op,probe=probe,
                          region=digest([item,z.lineno,t.col_offset,op]),weight=lines.get(z.lineno,0.))
                candidates.append(goal)
    return candidates

def observed(p,event):
    if event['state'] not in ('EXCEPTION','OUTPUT_MISMATCH','PASS') or 'key' not in event:
        return False
    return {p['line'],p['entry']}<=set(event.get('lines',[]))

def select(options,history):
    # Unobserved conditions remain open. Prefer untried probes to single repairs.
    completed={};attempts={}
    for a in history:
        if 'region' not in a:continue
        k=(a['region'],a['side'])
        attempts[k]=attempts.get(k,0)+1
    for p in options:
        completed[(p['region'],p['side'])]=any(observed(p,a['event']) for a in history)
    def rank(p):
        k=p['region'],p['side']
        return (int(k not in attempts),p['weight'],digest([42,*k]))
    return max((p for p in options if not completed[p['region'],p['side']]
        and attempts.get((p['region'],p['side']),0)<2),key=rank,default=None)

def test():
    r=dict(answer="def f(x):\n if x == 1:\n  return 1\n else:\n  return 2",cv=[0],graph=[[2,[],[],1,1]])
    a,b=predicates(r)
    assert a['side'] and not b['side'] and a['region']==b['region']
    e=dict(state='PASS',key='synthetic',lines=[2,3])
    assert observed(a,e) and not observed(b,e)
    assert not observed(a,dict(e,state='UNKNOWN')) and not observed(a,dict(e,lines=[2]))
    assert select([a,b],[dict(a,event=e)])==b
    assert select([a],[dict(a,event=dict(state='format'))])==a
    assert not predicates(dict(r,answer="if x==1: x+=1"))
    assert not predicates(dict(r,answer="if 1<x<5:\n pass"))
    return True
