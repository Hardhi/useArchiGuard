"""Independent local hash and intent/closure check. No labels or code execution."""
from pathlib import Path
import json,hashlib,sys
N=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(a):return hashlib.sha256(json.dumps(a,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def closed(p):
    n=0
    with p.open('rb') as stream:
        for line in stream:
            a=json.loads(line);b=json.loads(next(stream))
            assert a.pop('status')=='intent' and b.pop('status')=='done'
            assert a['ordinal']==n and all(a[k]==b[k] for k in a)
            n+=1
    return n
def verify(k):
    d=N/k;plan=read(d/'protocol.json');p=digest(plan);s=sha(d/'receipt.json')
    assert not list(d.rglob('STOP*')) and read(N/(k+'.plan.json'))==plan
    assert read(N/(k+'.approval.json'))['protocol']==read(d/'admission.json')['protocol']==p
    assert (N/(k+'.log')).read_text(encoding='utf8').strip().splitlines()[-1]=='FINISHED '+p+' '+s
    assert read(d/'receipt.json')==dict(complete=sha(d/'complete.json'),protocol=p)
    c=read(d/'complete.json');z=c['cost']
    assert c['protocol']==p and not c['targets_read'] and all(sha(d/n)==h for n,h in c['files'].items())
    assert closed(d/'ledger.jsonl')==z['calls']<=plan['max_calls']
    assert z['generated']<=plan['max_generated'] and z['input_tokens']<=plan['max_input_tokens']
    if k.startswith('review'):
        assert closed(d/'verified.jsonl')==z['processes']<=plan['max_processes']
        assert z['processes']%2==0 and z['probes']<=plan['max_probes']
    if k!='score364':assert read(N/('stats'+k[-3:]+'.json'))['receipt']==s
    print(k,s[:12],z['calls'],z['input_tokens'],z['generated'],z.get('processes',0))
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[1:]:verify(k)
