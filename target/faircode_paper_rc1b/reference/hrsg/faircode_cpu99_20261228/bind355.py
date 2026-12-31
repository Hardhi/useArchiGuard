"""Join R339 to official adapted R98 slots and source lines. No run or score admission."""
from match134 import D,B,key,read,sha,dump,section,official,norm,Counter
import frame189 as frame, map167, static311 as src, json
N=B/'natural339'/'frozen'
H='ae443eddcd406e811fce1944dee0f0619c24bed2de20a26aafa80a6c2e9c3a0f'
def config():
    assert sha(N/'receipt.json')==H and read(N/'receipt.json')['complete']==sha(N/'complete.json')
    c=read(N/'complete.json')
    assert sha(N/'ledger.jsonl')==c['ledger'] and c['protocol']=='bd8b7fa2b45f317e814357d6a19df52909dfef34c19866f429f9d7a9f703c4e9'
    assert c['llm']==c['executions']==0 and not c['targets_read'] and c['programs']==3200
    assert sha(D/'map167.py')==read(D/'map167/protocol.json')['script']
    return dict(version=355,source=sha(D/'bind355.py'),base=src.config(),routes=H,calls=0,executions=0,
        scope='Official static RQ2 preparation only. Do not admit or evaluate. No public execution, labels, prior scores, or extra inputs. R339 full only; all ten checks, explicit ordinal and outer numbering. No excerpt may be attributed if coordinates are ambiguous.')
def lines(raw,shown):
    original=raw.splitlines();target=shown.splitlines()
    if raw.strip()!=shown:return None
    n=len(raw)-len(raw.lstrip())
    delta=len(raw[:n].splitlines())-int(n>0 and not raw[n-1] in '\r\n')
    if not target or delta<0 or len(original)<len(target)+delta:return None
    if any(a.strip()!=b.strip() for a,b in zip(original[delta:delta+len(target)],target,strict=True)):return None
    return delta
def build():
    assert map167.controls() and src.align.selftest()
    assert lines('  a\n b\n','a\n b')==0 and lines('\r\n b\n','b')==1 and lines('a\nb','a b') is None
    cases={t['index']:(t,q,u) for bucket in official().values() for t,q,u in bucket}
    a,s,r=[read(D/z/'ledger.json') for z in ('frame189','map167','align112')]
    assert len(a)==len(s)==len(r)==len(cases)==3200
    hist=Counter();rows=[]
    with (N/'ledger.jsonl').open() as fp:
        for i,(fr,slot,ref) in enumerate(zip(a,s,r,strict=True)):
            z=json.loads(next(fp));v=json.loads(next(fp))
            t,q,u=cases[i]
            assert z['state']=='intent' and i==z['index']==v['index']==fr['index']==slot['index']==ref['index']
            assert key(q)==z['pid']==v['pid']==slot['prompt']==fr['prompt']==ref['prompt_sha256']==t['prompt_sha256']
            assert src.align.contract(t)==ref
            p=map167.parse(section(q,'Evaluation Problems'))
            assert p['numbers']==slot['numbers'] and p['double']==slot['double']
            assert key(dump(p['texts']))==fr['slots']==slot['items']
            assert list(map(norm,p['texts']))==list(map(norm,u['checks']))
            spans=v['views']['full'];assert len(spans)==10
            code=section(q,'Code');offset=lines(u['answer'],code)
            bindings=[];n=len(code.splitlines())
            for j,(printed,txt,ranges) in enumerate(zip(p['numbers'],p['texts'],spans,strict=True),1):
                loc=[]
                if offset is not None:
                    loc=[[l-offset,h-offset] for l,h in ranges if 1<=l-offset<=h-offset<=n]
                hist['ranges']+=len(ranges);hist['withheld']+=len(ranges)-len(loc)
                bindings.append([j,printed,key(txt),loc])
            usable=any(vv[-1] for vv in bindings)
            short=src.align.check_request(ref,src.align.contract(t),q,q,t['input_tokens'])
            hist.update(rows=1,slots=10,routed=int(usable),fallback=int(not usable),odd=int(p['numbers'][-1]==19),nested=int(p['double']),different=int(offset is None),offset=int(bool(offset)),short_raw=int(short))
            rows.append(dict(index=i,prompt=key(q),source_sha=key(code),bindings=bindings,score_contract=key(dump(ref)),raw_context_risk=short))
        assert not fp.read()
    return rows,dict(counts=dict(hist),raw_context_risk=[v['index'] for v in rows if v['raw_context_risk']],admitted=False)
if __name__=='__main__':frame.job('bind355',config,build)
