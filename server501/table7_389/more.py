from domain import *
from make import run,compare
import concurrent.futures,itertools
# Disjoint supplement. Take *only* the original MBPP tests, and type-preserving
# small input neighborhoods. Differential correctness against the checked reference;
# this stratum is not an EvalPlus measurement.
def pool():
    ts=list(inputs());seen={norm(t['question']) for t in ts}
    previous={int(t['task_id'].split('/')[1]) for t in ts if t['source']=='MBPP'}
    ccb={norm(r['question'].split('--- Start of Question ---',1)[-1].split('--- End of Question ---')[0]) for r in map(json.loads,(B/'official_inputs/codegen_blind.jsonl').open())}
    for r in map(json.loads,(W/'original.jsonl').open()):
        if r['task_id'] in previous or norm(r['text']) in ccb|seen:continue
        seen.add(norm(r['text']))
        try:
            code=ast.unparse(ast.parse(r['code']))
            if safety(code,'fn') or r.get('test_setup_code','').strip() or len(code)>1800:continue
            cases=[]
            for s in r['test_list']:
                a=ast.parse(s).body[0].test;fun=a.left
                if len(a.ops)!=1 or not isinstance(a.ops[0],ast.Eq) or fun.keywords:raise ValueError
                x=[ast.literal_eval(z) for z in fun.args];y=ast.literal_eval(a.comparators[0])
                if not valid(x) or not valid(y) or not x or len(repr(x))>112:raise ValueError
                cases.append((fun.func.id,repr(x),repr(y)))
            if len(set(n for n,x,y in cases))!=1 or len(cases)<3:continue
        except Exception:continue
        yield dict(task='Original/'+str(r['task_id']),fn=cases[0][0],question=r['text'],code=code,atol=0,xs=[x for n,x,y in cases],expected=[y for n,x,y in cases])
if __name__=='__main__':print('original',len(list(pool())))
