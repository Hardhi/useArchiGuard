import sys,os,gzip,json,re,ast,hashlib,unicodedata,math,shutil,fcntl
from collections import Counter
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
os.umask(0o077)
assert __debug__ and W==Path('/home/user50101/jh/FAIRCode_R91_95_20261228/table7_389') and W.owner()=='user50101' and W.stat().st_mode&63==0
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,sort_keys=True,allow_nan=False)
def dig(x):return hashlib.sha256(dump(x).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def emit(f,x):
    f.write(dump(x)+'\n');f.flush();os.fsync(f.fileno())
def save(p,x):
    with p.open('x') as f:emit(f,x)
def lock(name):
    f=(W/name).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def norm(t):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',t.lower())))
PINS={'HumanEval.jsonl.gz':'272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101','MBPP.jsonl.gz':'af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63','original.jsonl':'ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f'}
def inputs():
    assert all(sha(W/n)==h for n,h in PINS.items())
    ref=B/'official_inputs/codegen_blind.jsonl'
    assert sha(ref)=='ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365'
    qset=set()
    for line in ref.open():
        r=json.loads(line)
        qset.add(norm(r['question'].split('--- Start of Question ---',1)[-1].split('--- End of Question ---')[0]))
    originals={v['task_id']:v['text'] for v in map(json.loads,(W/'original.jsonl').open())}
    for name in ['MBPP','HumanEval']:
        for t in map(json.loads,gzip.open(W/(name+'.jsonl.gz'))):
            i=int(t['task_id'].split('/')[-1]);p=t['prompt'];q=p
            if name=='MBPP':q=p.strip().strip('"').split('assert ')[0].strip()
            else:
                f=next(n for n in ast.parse(p+t['canonical_solution']).body if type(n)==ast.FunctionDef and n.name==t['entry_point'])
                q=(ast.get_docstring(f) or p).split('>>>')[0].strip()
            t['question']=q
            t['overlap']=norm(q) in qset or (name=='MBPP' and norm(originals.get(i,'')) in qset)
            t['source']=name
            yield t
if __name__=='__main__':
    ts=list(inputs());print(Counter((t['source'],t['overlap']) for t in ts))
    print([(t['task_id'],type(t['plus_input']).__name__) for t in ts if not isinstance(t['plus_input'],list)])
    for n in [6,9,12,16]:
        print(n,Counter((t['source'],t['overlap']) for t in ts if len({repr(x) for x in list(t['base_input'])+list(t['plus_input']) if len(repr(x))<=110})>=n))
