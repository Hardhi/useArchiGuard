"""R311: CPU-only static request builder. Bind original Advanced requests, HRSG
spans, literal facts and matched route controls. No generated text, labels or executions."""
from match134 import D,B,sha,read,key,dump,section,sys
from collections import Counter
import ast,json
import frame189 as frame,align112 as align
from transformers import AutoTokenizer
F=B/'rq2_r90_adapted_20261228'
R=B/'rq2_r90_native_codegen_20261228'
M=B.parent/'model/Meta-Llama-3-8B-Instruct'
pins={F/'shared95.py':'2c6b6d5bab8019641eaf74748d39e89c97a32a8da0eb9295ed453cbe04debf76',
      F/'adapt90.py':'e16454476de3b8b35bfeccccd084e1f2c7936ad42d77d4d4f8231a55f3c48188',
      R/'native90.py':'ef49777c2336d57a8f2d383ad64e6034de55e78298b6d4aa4bb79d59359fd25c',
      R/'inputs_manifest.json':'a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef',
      R/'codegen_blind.jsonl':'ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365',
      D/'align112.py':'d8681fac3711bd10bcfdf0379831e3f817f0d816071dcffdfbd4747fa2d6f705'}
def config():
    for p,h in pins.items(): assert sha(p)==h
    for n,h in [('frame189','a989aef847b52bfe6b2971a808430cc76b9139694378c2d27dfb37376fe0f27c'),
                ('static147',frame.UP['static147']),('align112','b45c2df5520e55840c43ee6936c89194d2adb094221f4b0d2f9b1c9faced5817')]:
        frame.parent(n,h)
    assert align.protocol()==read(D/'align112/protocol.json')
    return dict(name='static311',calls=0,executions=0,r98=align.PH,
        code={n:sha(D/(n+'.py')) for n in ['static311','match134','frame189','align112']},
        pins={str(p):h for p,h in pins.items()},
        design='All 3200 locked official inputs, no formal or development results. Compute source-grounded '
        'review opportunities before scoring. First non-repeated exact Python syntax anchor from each routed '
        'item, maximum five, no route => no synthetic claim. Original scope, order, tokenizer, supplementary '
        'budget and 2048 final allowance. Compare matched rank, log unchanged/empty. Static rendering is a '
        'stress test, not actual Lead/Reviewer choices or admission. Unsupported precision and clipping abstain.')
def functions():
    # Load only the pinned pure encoding and rendering functions. Never import an inference runner.
    env={}
    for path,names in [(R/'native90.py',['messages','encode']),(F/'shared95.py',['allowance','prefixed'])]:
        assert sha(path)==pins[path]
        fs=[k for k in ast.parse(path.read_bytes()).body if isinstance(k,ast.FunctionDef) and k.name in names]
        assert [k.name for k in fs]==names
        exec(compile(ast.Module(body=fs,type_ignores=[]),str(path),'exec'),env)
        if 'encode' in names:env['ids']=lambda t,s:env['encode'](t,s).input_ids[0].tolist()
    return env['ids'],env['prefixed']
def facts(code):
    try:t=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):return None
    types={ast.If:'if',ast.Compare:'comparison',ast.Return:'return',ast.For:'for',ast.While:'while',
           ast.Subscript:'indexing',ast.BinOp:'binary operation',ast.Call:'call',ast.Raise:'raise',ast.AugAssign:'update'}
    return sorted({(a.lineno,types[type(a)]) for a in ast.walk(t) if type(a) in types})
def choose(spans,nodes):
    assert len(spans)==10
    used=set();items=[]
    for slot,blocks in enumerate(spans,1):
        options=[(line,kind) for lo,hi in blocks for line,kind in nodes or []
                 if lo<=line<=hi and line not in used]
        if not options:continue
        line,kind=options[0];used.add(line);items.append([slot,line,kind])
        if len(items)==5:break
    return items
def notes(items):
    return 'Static pointers only, not test results or verdicts. '+ '; '.join(
        'item %d: line %d contains %s'%tuple(v) for v in items)
def render(t,ids,prefix,tag,q,items):
    for end in range(len(items),0,-1):
        note=notes(items[:end])
        msg,extra=prefix(t,tag,q,[note])
        if any(extra['clipped']):continue
        assert msg.endswith(q) and note in msg[:-len(q)]
        return msg,end
    return q,0
def analyze():
    ids,prefix=functions();t=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False)
    data=read(D/'frame189/ledger.json');meta=read(D/'static147/ledger.json')
    tags=read(R/'inputs_manifest.json');ref=read(D/'align112/ledger.json')
    tally=Counter();out=[];risk=[];by=Counter()
    with (R/'codegen_blind.jsonl').open() as f:
        for i,(ln,a,g,tag,spec) in enumerate(zip(f,data,meta,tags,ref,strict=True)):
            z=json.loads(ln);q=z['question']
            assert set(z)=={'source','question'} and z['source']==tag['source']
            assert i==a['index']==g['index']==tag['index']==spec['index']
            assert key(q)==a['prompt']==g['prompt']==tag['prompt_sha256']
            raw=ids(t,q);assert len(raw)==tag['input_tokens'] and key(dump(raw))==tag['encoded']
            nodes=facts(section(q,'Code'))
            cues=choose(g['regions'],nodes);control=choose(g['matched'],nodes)
            msg,end=render(t,ids,prefix,tag,q,cues);enc=ids(t,msg) if end else raw
            contract=align.contract(tag)
            danger=align.check_request(spec,contract,q,msg,len(enc))
            if danger:risk.append(i)
            if a['split']=='fallback':assert not cues and not control
            for slot,line,kind in cues[:end]:
                assert (line,kind) in nodes and any(lo<=line<=hi for lo,hi in g['regions'][slot-1])
            out.append(dict(index=i,split=a['split'],base=tag['encoded'],request=key(dump(enc)),note=key(msg[:-len(q)]),
               graph=key(dump(g)),offered=cues,control=control,shown=end,added=len(enc)-len(raw),risk=danger))
            tally.update(rows=1,parsed=int(nodes is not None),with_spans=int(any(g['regions'])),offered=len(cues),
                changed_routes=int(g['regions']!=g['matched']),changed_facts=int(cues!=control),grounded=int(bool(cues)),
                shown=end,retained=int(end>0),dropped=len(cues)-end,unchanged=int(not end),
                clipped_inputs=int(end<len(cues)),fallback=int(a['split']=='fallback'))
            by[a['split']+'_rows']+=1
            by[a['split']+'_shown']+=int(end>0)
    assert len(out)==3200 and tally['fallback']==142
    return out,dict(counts=dict(tally),strata=dict(by),risk=risk,negative_controls=align.selftest())
if __name__=='__main__':frame.job('static311',config,analyze)
