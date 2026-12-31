"""Private FAIR-Code development package, no evaluation references."""
import os,json,hashlib,sys,math,re,time,shutil,subprocess,fcntl
from collections import Counter,defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
M=Path('/home/user50101/jh/results/Llama3/data/models/Meta-Llama-3-8B-Instruct')
GPU=['GPU-b051bc62-f311-38c7-123b-4c101ad79bb1','GPU-ab1fdadd-28e9-44e3-8350-0989fd8ff200']
PINS={"config.json":"61f3de03a16ca8046b05dc777bce72717022bc8522152eee61a69072272ef54b","generation_config.json":"d1af74d8ba49428ab2faa65f7948165cc6bf52b740e57e840f8af772587c894c","model-00001-of-00004.safetensors":"d8cf9c4d0dd972e1a2131bfe656235ee98221679711a3beef6d46dadf0f20b5c","model-00002-of-00004.safetensors":"8d4782b4a69ef03845159ce1a15e272aadaaf134dc138d68f616098e8531729c","model-00003-of-00004.safetensors":"3acdd690e65c24f42a24581b8467af98bd3ca357444580f8012aacd2bd607921","model-00004-of-00004.safetensors":"67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46","model.safetensors.index.json":"146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b","special_tokens_map.json":"462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc","tokenizer.json":"e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7","tokenizer_config.json":"da0e3a7cce6e4d787e85eb1c24d548420e0d7fe2c7a214e192795c46e40d75bb"}
RECEIPT='9b3c7b443da473da29f8b65b52550ec48161d29800b87f74026f6bc99a4d2894'
assert __debug__ and str(D)=='/home/user50101/jh/FAIRCode_R91_95_20261228' and D.owner()=='user50101' and D.stat().st_uid==os.getuid()
assert os.environ['PYTHONHASHSEED']=='42' and os.environ['HF_HUB_OFFLINE']=='1'
os.umask(0o077)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**22),b''):h.update(x)
    return h.hexdigest()
def dump(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def dig(x):return hashlib.sha256(dump(x).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def log(f,x):
    f.write(dump(x)+'\n');f.flush();os.fsync(f.fileno())
def save(p,x):
    with p.open('x',encoding='utf8') as f:log(f,x)
def data():
    root=D/'blind01'
    assert sha(root/'receipt.json')==RECEIPT
    for n,h in read(root/'receipt.json')['files'].items():assert sha(root/n)==h
    rows=read(root/'dev.json');e=read(root/'controller.json')
    assert len(rows)==547 and len(e)==233 and sum(map(len,e.values()))==5617
    assert {r['pid'] for r in rows if r['active']}==set(e)
    for r in rows:
        assert len(r['checks'])==10 and len(r['cv'])==len(set(r['cv']))
        assert all(set(p)=={'id','input','features','affinity','condition'} for p in r['options'])
        assert {p['id'] for p in r['options']}==set(e.get(r['pid'],{}))
        for p in r['options']:
            f=e[r['pid']][p['id']]
            assert f['input_key']==p['id'] and f['input']==p['input'] and len(f['decisions'])==len(r['cv'])
    return rows,e
FAIL={'EXCEPTION','OUTPUT_MISMATCH'}
def hit(facts):
    return {i for f in facts if f['state'] in FAIL for i,d in enumerate(f['decisions']) if d['status']=='VIOLATION'}
def checks(r):return {str(i+1):r['checks'][i] for i in r['cv']}
def event(r,f,scope=True):
    z={'input':f['input'],'state':f['state']}
    if f['state'] not in FAIL|{'PASS'}:return dict(z,state='UNKNOWN')
    z.update(observed_excerpt=f['observed'],required_excerpt=f['required'])
    if scope:
        z['item_scope']={str(i+1):d['status'] for i,d in zip(r['cv'],f['decisions'],strict=True)
                         if d['status'] in ('VIOLATION','SUPPORTED_EXAMPLE')}
    return z
def bind(o,ph,files,cost):
    assert not (o/'STOP.json').exists()
    save(o/'complete.json',dict(protocol=ph,files={n:sha(o/n) for n in files},cost=cost,targets_read=False))
    save(o/'receipt.json',dict(complete=sha(o/'complete.json')))
def verify(o,ph):
    assert not (o/'STOP.json').exists() and read(o/'receipt.json')==dict(complete=sha(o/'complete.json'))
    cc=read(o/'complete.json')
    assert cc['protocol']==ph and not cc['targets_read'] and dig(read(o/'protocol.json'))==ph
    assert all(sha(o/n)==h for n,h in cc['files'].items())
    return cc
def lock(name):
    f=(D/name).open('a+')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
