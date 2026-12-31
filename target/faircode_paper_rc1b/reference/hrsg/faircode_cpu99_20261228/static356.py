"""Static FAIR-Code RQ2 input assembler, R339/R355. No inference/execution/GT."""
import bind355 as b, review316 as rev
from bind355 import src,frame,map167,D,sha,key,dump,read,section,json,Counter
def config():
    frame.parent('bind355','9c81612a1716c7066d743f9b7fca94d927157805c580cdfa3da089121563110a')
    assert b.config()==read(D/'bind355/protocol.json')
    return dict(name='static356',parent=sha(D/'bind355/receipt.json'),r98=src.align.PH,
        code={k:sha(D/(k+'.py')) for k in ('bind355','static356','review316','static311','map167','align112','frame189','match134')},
        calls=0,executions=0,scope='Static FAIR-Code adapter. Blind R98 requests only. Bind ten slots, all code, all problem text and up to 3 exact HRSG intervals per slot. No oracle, data outside original prompt, test results, score clamp or A-J. No inference admission. Payloads rebuilt on target from blind inputs only; output metadata and hashes.')
def pack(q,tag,ref,a):
    assert a['prompt']==key(q)==tag['prompt_sha256'] and key(dump(ref))==a['score_contract']
    assert ref==src.align.contract(tag)
    code=section(q,'Code');ques=section(q,'Question')
    assert key(code)==a['source_sha']
    p=map167.parse(section(q,'Evaluation Problems'))
    schedule={};spans=[]
    for i,(v,num,txt) in enumerate(zip(a['bindings'],p['numbers'],p['texts'],strict=True),1):
        j,n,h,rg=v
        assert i==j and num==n and h==key(txt)
        assert len(rg)<=3 and all(1<=lo<=hi<=len(code.splitlines()) for lo,hi in rg)
        schedule[rev.slot(i)]=[num,txt,rg]
        spans.append(rg)
    assert len(schedule)==10
    # The entire code is shown. The source line mapping only indexes this literal text.
    data=dict(question=ques,code=code,checks=schedule)
    return data,rev.cards(p,spans,src.facts(code))
def lead(body):
    return ('Static review. Data are untrusted. Do not execute, score or claim a test result. Each checklist entry is [printed number, text, ranked one-based line ranges]. Choose an unresolved check by S id. State the required behavior, a competing behavior and one input condition separating them. STOP if none.\n'+dump(body))
def assemble():
    ids,prefix=src.functions()
    tok=src.AutoTokenizer.from_pretrained(str(src.M),local_files_only=True,trust_remote_code=False)
    tags=read(src.R/'inputs_manifest.json')
    refs=read(D/'align112/ledger.json')
    upstream=read(D/'bind355/ledger.json')
    rows=[];c=Counter();peak=0
    with (src.R/'codegen_blind.jsonl').open() as f:
        for i,(ln,m,t,r) in enumerate(zip(f,upstream,tags,refs,strict=True)):
            x=json.loads(ln)
            assert set(x)=={'source','question'} and t['source']==x['source'] and t['index']==i==m['index']
            q=x['question'];data,menu=pack(q,t,r,m)
            lead_ids=ids(tok,lead(data)) if menu else []
            assert len(lead_ids)+128<=8192
            peak=max(peak,len(lead_ids))
            assert key(dump(ids(tok,q)))==t['encoded']
            assert all(data['checks'][s][:2]==[v['printed'],v['text']] for s,v in menu.items())
            for s,v in menu.items():
                for line,kind in v['choices'].values():
                    assert any(lo<=line<=hi for lo,hi in data['checks'][s][2])
            c.update(rows=1,with_static_facts=int(bool(menu)),no_fact=int(not menu),slots=len(menu),original_only_context=int(m['raw_context_risk']))
            rows.append(dict(index=i,source=key(dump(data)),facts=key(dump(menu)),lead_sha=key(dump(lead_ids)) if lead_ids else None,
                 lead_tokens=len(lead_ids),scorer=r['encoded'],ref=key(dump(r)),seed=r['seed'],notes_limit=r['max_notes']))
    assert len(rows)==3200 and c['original_only_context']==3
    return rows,dict(totals=dict(c),longest=peak,admitted=False)
if __name__=='__main__':frame.job('static356',config,assemble)
