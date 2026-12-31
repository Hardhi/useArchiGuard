"""Read-only comparison with R98 source, frozen blind manifest and RC1. No model or rating reader."""
import ast,os,hashlib,json
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(p,n):
    methods={node.name:node for node in ast.parse(p.read_bytes()).body if isinstance(node,ast.FunctionDef)}
    return ast.dump(methods[n],include_attributes=False)

def parity(B,R,F,rows,cfg,r98):
    N=B/'rq2_r90_native_codegen_20261228'
    A=B/'rq2_r90_adapted_20261228'
    q=R/'faircode/r98.py'
    assert sha(F/'run98.py')=='5083459a17f23c53a28cd46c5ac88277704062d00b4e777fb678dac0f5439c39'
    assert sha(F/'protocol.json')=='a8e18893c55293b183e3fe5ef061c104b4b047dfa47137875fa2b79298e2388e'
    assert sha(B/'faircode_r90_ccb_advanced_20261228/eval_all_end_to_end.py.upstream')==r98.UP
    assert sha(N/'native90.py')==cfg['script']=='ef49777c2336d57a8f2d383ad64e6034de55e78298b6d4aa4bb79d59359fd25c'
    assert sha(A/'adapt90.py')=='e16454476de3b8b35bfeccccd084e1f2c7936ad42d77d4d4f8231a55f3c48188'
    spec=json.loads((F/'protocol.json').read_bytes())
    assert spec['order']==['AdvancedCritique','CodeJudge','CheckEval','MAD']
    assert r98.dig(spec)==r98.PH and spec['methods']['AdvancedCritique']==cfg
    assert r98.dig([tag for tag,_,_ in rows])==cfg['manifest']
    assert cfg['single_sample'] and cfg['no_retries'] and not cfg['extra_execution']
    assert r98.MAX_CTX==cfg['max_context']==8192 and r98.MAX_NEW==cfg['max_new_tokens']==2048
    assert cfg['seed']==42 and cfg['short_room']==[2889,2931,3000]
    for name in ['messages','encode','validate','generate']:
        assert canon(q,name)==canon(N/'native90.py',name),name
    for name in ['allowance','prefixed']:
        assert canon(q,name)==canon(A/'adapt90.py',name),name
    for arm in spec['order'][1:]:
        a=spec['methods'][arm]
        assert a['model']==cfg['model_manifest'] and a['defaults']==cfg['generation_defaults']
        assert a['versions']==cfg['versions'] and a['gpu']==cfg['gpu'] and a['max_executions']==0
        assert a['no_retries'] and not a['targets_read'] and a['runner']==sha(A/'adapt90.py')
    for i,(t,s,v) in enumerate(rows):
        ref=r98.contract(t)
        assert set(v)=={'index','prompt','main','paper_a'} and v['paper_a'] is False
        assert ref['seed']==42+i and ref['batch']==ref['final_calls']==1
        assert not ref['extra_executions'] and ref['retries']==0 and ref['postprocess']=='none'
        assert ref['max_notes']==(128 if t['input_tokens']>5888 else 256)
        assert ref['parser_sha256']==r98.UP and ref['output']=='raw_advanced'
        assert r98.messages(s)==[{'role':'system','content':cfg['instruction']},{'role':'user','content':s}]
        assert all(cfg['generation_defaults'][k]==ref[k] for k in ('do_sample','temperature','top_p','eos_token_id'))
    return dict(manifest=cfg['manifest'], rows=len(rows),r98=r98.PH,adapter='42+index',native='separate continuous',
                parser=r98.UP,model=cfg['model_manifest'],extra_execution=0,targets_read=False,code=sha(Path(__file__)))
