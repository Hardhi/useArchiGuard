"""Read-only, aggregate-only monitoring for R98."""
import os,subprocess,time,json,hashlib,shutil,sys
from pathlib import Path
D=Path(__file__).resolve().parent;root=D/'live'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def out(*args):return subprocess.check_output(args,text=True)
pr=read(D/'protocol.json');ph=digest(pr);assert ph==sys.argv[1]
assert all(sha(D/k)==v for k,v in pr['source'].items())
print('host',time.strftime('%F %T %z'),'disk_GiB',shutil.disk_usage(D).free//1024**3)
print(out('nvidia-smi','--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.free,memory.used','--format=csv,noheader').strip())
print('apps',out('nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader').strip())
print('locks',[l.strip() for l in out('lslocks','-n','-o','PID,TYPE,MODE,PATH','--notruncate').splitlines() if 'advisory_execution.lock' in l or 'strict_pipeline.lock' in l])
procs=[]
for f in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        if f.stat().st_uid!=os.getuid():continue
        arg=f.read_bytes().split(b'\0')
        if str(D/'run98.py').encode() in arg and b'run' in arg:procs.append(int(f.parent.name))
    except (OSError,PermissionError):pass
print('live PIDs',procs,'stop',list(root.rglob('STOP.json')),'receipt',(root/'receipt.json').exists())
for path in sorted(D.glob('run*.log')):
    data=path.read_text(errors='replace').splitlines()
    print(path.name,path.stat().st_size,'trace',any(l.startswith('Traceback') for l in data),
        [s.split()[0] for s in data if s.startswith(('READY ','ROWS ','WAIT_MEMORY_OR_DISK ','RESUMED ','GENERATED ','VERIFIED '))][-2:])
if not root.exists():sys.exit(0)
adm=sorted(root.glob('admission_*.json'))
if adm:
    v=read(adm[-1]);assert v['protocol']==ph and v['gpu']==pr['methods'][pr['order'][0]]['gpu']
    print('admitted PID',v['pid'],'running',v['pid'] in procs)
links={};pending=[]
for arm in pr['order']:
    d=root/arm;rules=pr['methods'][arm];calls=answers=inp=gen=0;intent=None;state=None
    if not (d/'ledger.jsonl').exists():continue
    with (d/'ledger.jsonl').open() as f:
        for s in f:
            if not s.endswith('\n'):print('partial last write');break
            row=json.loads(s);status=row.pop('status')
            assert row['protocol']==ph and row['arm']==arm and row['ordinal']==calls and row['index']==answers
            if status=='intent':
                assert intent is None and row['stream']==digest(state)
                intent=row;continue
            assert status=='done'
            checksum=row.pop('checksum');assert checksum==digest(dict(row,status='done'))
            state=row.pop('rng');z=row.pop('event');assert row==intent
            assert row['step'] not in links
            links[row['step']]=(row['previous'],checksum)
            calls+=1;answers+=int(row['stage']=='final');inp+=row['input_tokens'];gen+=z['output_tokens'];intent=None
    if intent:pending.append((arm,intent['step'],intent['stage']))
    assert calls+int(bool(intent))<=rules['max_calls'] and inp<=rules['max_input_tokens'] and gen<=rules['max_generated_tokens']
    print(arm,answers,'/3200',calls,'calls',inp,'in',gen,'out', 'seal',(d/'receipt.json').exists())
chain=ph
for i in range(len(links)):
    if i not in links:print('live read advanced; recheck');break
    prev,chain2=links[i];assert prev==chain;chain=chain2
print('checked',len(links),'tail',pending)
