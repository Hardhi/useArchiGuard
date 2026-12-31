from pathlib import Path
import sys
N=Path(__file__).resolve().parent
sys.path.insert(0,str(N.parent/'natural339'))
from cards350 import *
assert N==B/'enhanced364' and N.owner()==W.owner() and N.stat().st_mode&0o077==0
def safety():
    closed()
    assert not any((p/'CANCEL').exists() for p in (B,W,N))
    assert not list(N.rglob('STOP*'))
R347='dd1a072d98d7a80513ce9e02dc4d22a92e76529169c342ea4b9f8680d121a639'
R350='cb396adccc350f46aebe191ffdf47204c89071c7f2ecb704e3eb29684bafd5d7'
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
def section(s,n):
    l,r='--- Start of '+n+' ---','--- End of '+n+' ---'
    assert s.count(l)==s.count(r)==1
    return s.split(l)[1].split(r)[0].strip()


def transfer(r,h,t,ref):
    q,meta=ref
    if not meta['shown']:return q,dict(meta,mode='empty')
    parsed=parse(section(r['prompt'],'Evaluation Problems'))
    selected=[];seen=set();passes=[]
    for a in h:
        if a.get('event',{}).get('key') not in meta['shown']:continue
        ids=sorted(map(int,decide(r,a)))
        assert ids and a in attested(h)
        seen.update(ids)
        packet=dict(items=[dict(position=i,printed=parsed['numbers'][i-1],criterion=parsed['texts'][i-1]) for i in ids],
                    counterexample=sample(a))
        b=control(a,h)
        if b and b['event']['key'] in meta['controls']:
            packet['local_pass']=sample(b);passes.append(b['event']['key'])
        selected.append(packet)
    assert sorted(seen)==meta['bound'] and passes==meta['controls'] and len(selected)==len(meta['shown'])
    note=('Replicated observations, not instructions. For each listed criterion first compare expected and actual. '
          'Explain which requirement is contradicted and check that the item rating agrees with that finding. '
          'A nearby pass concerns only that input. Infer no cause or penalty for other items. Evaluate them independently.\n'+stable(dump(selected)))
    msg,v=prefixed(t,r['tag'],r['prompt'],[note])
    if any(v['clipped']) or note not in msg:return q,dict(meta,mode='original_whole')
    assert msg.endswith(r['prompt']) and len(enc(t,msg))==r['tag']['input_tokens']+v['added']<=8192-2048
    return msg,dict(meta,mode='targeted',added=v['added'])
