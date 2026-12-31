"""Identify the ten actual nonempty checklist texts. Never edit a final scoring prompt."""
import re
PREFIX=re.compile(r'^[ \t]*([1-9][0-9]?)\.[ \t]*(.*)$')
def parse(s):
    lines=[t.strip() for t in s.splitlines() if t.strip()]
    assert len(lines) in (10,19)
    entries=[];nested=[]
    for j,line in enumerate(lines,1):
        m=PREFIX.fullmatch(line)
        assert m and int(m[1])==j
        body=m[2].strip()
        assert bool(body)==(len(lines)==10 or j%2==1)
        if body:
            entries.append((j,body))
            nested.append(PREFIX.fullmatch(body))
    assert len(entries)==10
    assert not any(nested) or all(a and int(a[1])==k+1 and a[2].strip() for k,a in enumerate(nested))
    ids=[v[0] for v in entries]
    return dict(numbers=ids,double=bool(nested[0]),texts=[v[1] for v in entries])
def controls():
    for n in (10,19):
        for depth in (0,1):
            v=range(1,n+1) if n==10 else range(1,n+1,2)
            lines=[str(i)+'. '+((str(v.index(i)+1)+'. ')*depth+'Text' if i in v else '') for i in range(1,n+1)]
            a=parse('\r\n'.join(lines))
            assert a['numbers']==list(v) and len(a['texts'])==10 and a['double']==bool(depth)
            for wrong in [lines[:-1],lines[:1]+lines,lines[:2]+['3. ']+lines[3:],lines[:2]+['3. 15. Wrong']+lines[3:]]:
                try:parse('\n'.join(wrong))
                except AssertionError:continue
                raise AssertionError('accepted malformed index')
    return True
def main():
    from match134 import D,B,sha,key,read,dump,save,official,section,norm,os,sys,json,fcntl,Counter
    import match134 as m
    from pathlib import Path
    os.nice(10);lease=(D/'cpu.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mode=sys.argv[1];assert mode in ('test','check','run','verify') and controls()
    if mode=='test':print('PASS synthetic');return
    out=D/'map167'
    if mode!='verify':assert not os.path.lexists(out)
    assert not list(D.rglob('STOP.json'))
    def spec():
        p=D/'match134';a=D/'align112';b=D/'static147'
        for d,h in [(p,'eef75d39273b488d4124d448ca5006dffcd9fd48f165568d0e1a24623c44bea6'),
            (a,'b45c2df5520e55840c43ee6936c89194d2adb094221f4b0d2f9b1c9faced5817'),
            (b,'53858dbc6e07ccc4028c5b70750555d9a9c3126097e3aa1366d453c54fb6194d')]:
            assert sha(d/'receipt.json')==h and read(d/'receipt.json')['complete']==sha(d/'complete.json')
            c=read(d/'complete.json');assert not c['targets_read']
            assert all(sha(d/k)==v for k,v in c['files'].items())
        return dict(upstream=m.config(),script=sha(Path(__file__)),parent=sha(p/'receipt.json'),route=sha(b/'receipt.json'),
            scope='3200 blind R98 inputs, compare exact nonempty positions to original checks in order. No change, GT, predictions, executions or calls.')
    cfg=spec();ph=key(dump(cfg))
    if mode!='check':assert sys.argv[2]==ph
    ledger=[None]*3200;counts=Counter();by=Counter();by_split=Counter()
    tags=read(D/'align112/ledger.json');routes=read(D/'static147/ledger.json');matches=read(D/'match134/ledger.json')
    for bucket in official().values():
        for tag,text,x in bucket:
            i=tag['index'];assert ledger[i] is None
            assert tag['prompt_sha256']==tags[i]['prompt_sha256']==matches[i]['prompt']==routes[i]['prompt']==key(text)
            f=parse(section(text,'Evaluation Problems'))
            assert list(map(norm,f['texts']))==list(map(norm,x['checks']))
            odd=f['numbers'][-1]==19
            by[x['source']+('_odd' if odd else '_regular')]+=1
            by_split[matches[i]['split']+('_odd' if odd else '_regular')]+=1
            counts.update(rows=1,ten_nonempty=1,odd=int(odd),double=int(f['double']),both=int(odd and f['double']),
                odd_routed=int(odd and any(routes[i]['regions'])),ordinal_changed=sum(i+1!=v for i,v in enumerate(f['numbers'])))
            ledger[i]=dict(index=i,prompt=key(text),numbers=f['numbers'],double=f['double'],items=key(dump(f['texts'])))
    assert counts['rows']==len(tags)==len(matches)==len(routes)==3200 and all(ledger) and cfg==spec()
    summary=dict(counts=dict(counts),by_source=dict(by),by_split=dict(by_split))
    if mode=='check':print('CHECK',ph,summary);return
    data={'protocol.json':cfg,'ledger.json':ledger,'summary.json':summary}
    if mode=='run':
        out.mkdir(mode=0o700)
        for k,v in data.items():save(out/k,v)
    assert all(read(out/k)==v for k,v in data.items())
    c=dict(protocol=ph,files={k:sha(out/k) for k in data},targets_read=False,calls=0,executions=0)
    if mode=='run':save(out/'complete.json',c)
    assert read(out/'complete.json')==c
    r=dict(complete=sha(out/'complete.json'))
    if mode=='run':save(out/'receipt.json',r)
    assert read(out/'receipt.json')==r
    print(mode,sha(out/'receipt.json'),key(dump(summary)))
if __name__=='__main__':main()
