"""R378 target CPU. Invoke only three pinned pure parsing methods on synthetic strings. No predictions, no reference data."""
from pathlib import Path
import re,math,ast,os,hashlib,json
from parse377 import coarse,UPSTREAM,selftest
N=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1' and selftest()
assert N.name=='enhanced378' and not list(N.glob('STOP*')) and not (N/'CANCEL').exists()
up=N.parent/'faircode_r90_ccb_advanced_20261228/eval_all_end_to_end.py.upstream'
assert sha(up)==UPSTREAM
tree=ast.parse(up.read_bytes())
names={'_extract_checklist_ratings','_extract_final_rating','_eval_advanced_coarse'}
methods=[x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name in names]
assert len(methods)==3 and {x.name for x in methods}==names
for x in methods:x.decorator_list=[]
ns={'re':re,'math':math}
exec(compile(ast.Module(body=methods,type_ignores=[]),str(up),'exec'),ns)
class Dummy:
    _extract_checklist_ratings=staticmethod(ns['_extract_checklist_ratings'])
    _extract_final_rating=staticmethod(ns['_extract_final_rating'])
    output_key_name='synthetic'
    def _cal_mse(self,g,p):return p
d=Dummy()
cases=['','n/a','comprehensive score: 4', 'Score: text\nScore: 9', 'No score here 31.','Score: 1 then score: 2']
for n in (0,1,4,9,10,11,19,20,21,86,99,100,101,111,199,1000,12345):
    for prefix in ('Score:', 'Comprehensive Score: ', 'comprehensive score: ','Score: 0\ncomprehensive score: ','Score: 8\nscore: ','x'*22):
        for ext in ('','.5','/10','\nScore: 7','\ncomprehensive score: 4'):
            cases.append(prefix+str(n)+ext)
d.advanced_data=[dict(rating=0,source='synthetic',synthetic=s) for s in cases]
ns['_eval_advanced_coarse'](d)
assert [coarse(s)[0] for s in cases]==d.mse_all
report=dict(count=len(cases),parser=sha(N/'parse377.py'),upstream=UPSTREAM,script=sha(Path(__file__)),missing=0,model_calls=0,targets_read=False)
with (N/'check378.json').open('x') as out:json.dump(report,out,sort_keys=True)
print(report,sha(N/'check378.json'))
