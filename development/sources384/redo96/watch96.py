"""Read-only metadata/ledger snapshot. Never print predictions or prompt text."""
from runner96 import *
from review96 import usable
P={'review96':'43353010b7f1a549a360da705919510185e66bc75ad5df1b21457d3c05555216',
   'score96':'263aa325da90b0d094ff67fa0d2789b6eec633110f7bdffc11464296d218c53f'}
def inspect_run(name,ph,t):
    o=ROOT/name;p=read(o/'protocol.json')
    assert dig(p)==ph and p==read(ROOT/(name+'.plan.json'))
    assert all(sha(D/k)==v for k,v in p['code'].items())
    gpu=p['gpu'];lf=ROOT/(name+'.log')
    cases=set();seeds=set();count=inp=gen=0;stats=Counter();limits=Counter()
    keys=set();parents=[];active=[];pending=None;partial=False
    parts=sorted(o.glob('part_*'))
    for i,s in enumerate(parts):
        assert s==o/('part_%03d'%i)
        a=read(s/'admission.json');pid=a['pid']
        assert a['protocol']==ph and a['gpu']==gpu and a['start']==count and a['parents']==parents
        proc=Path('/proc',str(pid));live=proc.exists()
        if live:
            args=(proc/'cmdline').read_text().split(chr(0))
            assert proc.stat().st_uid==os.getuid() and str(ROOT/(name+'.py')) in args and ph in args
            assert i==len(parts)-1 and any(' '+str(pid)+' ' in line and 'FLOCK' in line and line.split()[5].endswith(':'+str((D/(gpu+'.lock')).stat().st_ino)) for line in Path('/proc/locks').read_text().splitlines())
            active.append(pid)
        path=s/'ledger.jsonl'
        if not path.exists():
            assert live
            continue
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    assert live
                    partial=True;break
                z=json.loads(line);status=z.pop('status')
                assert z['ordinal']==count and z['input_tokens']+z['limit']<=8192
                if status=='intent':
                    assert pending is None and tuple(z['key']) not in keys
                    keys.add(tuple(z['key']));pending=z
                    continue
                y=z.pop('output')
                assert status=='done' and pending==z
                pending=None;count+=1;inp+=z['input_tokens'];cases.add(z['key'][0])
                if z['choice']:
                    assert len(y)==2 and all(math.isfinite(v) for v in y)
                    stats['choice']+=1;continue
                stage=z['key'][-1];gen+=len(y);stats[stage]+=1
                eos=(128001,128009);cut=y[-1] not in eos
                assert 0<len(y)<=z['limit'] and not set(y[:-1]).intersection(eos) and (not cut or len(y)==z['limit'])
                limits[stage]+=int(cut)
                if stage in ['lead','review'] and t is not None:
                    stats[stage+'_'+usable(t.decode(y,skip_special_tokens=True),cut,stage)]+=1
        if not live:
            assert pending is None
            parents.append(dict(ledger=sha(path),admission=sha(s/'admission.json'),end=count))
    assert count+int(bool(pending))<=p['max_calls'] and inp<=p['max_input_tokens'] and gen<=p['max_generated']
    assert not pending or active
    log=lf.read_text()
    print(name,dict(active=active,done=count,started_programs=len(cases),intent=bool(pending),partial=partial,
      counts=dict(stats),length_limited=dict(limits),input_tokens=inp,generated=gen,thermal_waits=log.count('cooling'),
      log_warnings=[x for x in ['Traceback','Error'] if x in log],stop=bool(list(o.rglob('STOP.json'))),
      receipt=(o/'receipt.json').exists(),complete=(o/'complete.json').exists()))
    if (o/'receipt.json').exists():
        assert verify(o,ph)['cost']['calls']==count
    assert not list(o.rglob('STOP.json')) and (active or (o/'receipt.json').exists())
if __name__=='__main__':
    t=tok_load() if '--format' in sys.argv else None
    print(time.strftime('%Y-%m-%d %H:%M:%S %z'),shutil.disk_usage(ROOT).free)
    for gpu in GPU:print(card(gpu),thermal(gpu))
    for name,ph in P.items():inspect_run(name,ph,t)
