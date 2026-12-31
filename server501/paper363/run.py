"""Target integration; explicit approval file required. No label reader."""
from pathlib import Path
import os, sys, json, time
ROOT=Path(__file__).resolve().parent
B=ROOT.parent
from faircode import r98
from inference.ledger import read,sha,save,replay

def project_files():
    return {str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'run.py',*sorted((ROOT/'faircode').glob('*.py')),
        *sorted((ROOT/'inference').glob('*.py'))]}

def prepare(scope):
    assert scope in ('development','tables','table3')
    assert str(B)=='/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219'
    assert ROOT.owner()=='jh' and ROOT.name=='faircode_paper_rc1b'
    src=B/'rq2_r90_native_codegen_20261228'
    inputs=B/'faircode_cpu99_20261228/bind359/ledger.json'
    assert sha(inputs)=='cf36d8ced58036a4e616d4915e3983cb939a62d4791c5f092d5de22bbf285ca9'
    assert sha(src/'inputs_manifest.json')=='a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef'
    assert sha(src/'codegen_blind.jsonl')=='ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365'
    p=read(B/'rq2_r98_baselines_20261228/protocol.json')
    assert r98.dig(p)==r98.PH
    cfg=p['methods']['AdvancedCritique']
    with (src/'codegen_blind.jsonl').open() as f:
        from inference.cohorts import select
        mask=B/'faircode_cpu99_20261228/paper361/ledger.json'
        rows,drafts,final=select(scope,zip(read(src/'inputs_manifest.json'),map(json.loads,f),read(inputs),strict=True),mask)
    n=len(rows)
    spec=dict(membership=sha(mask),scope=scope,r98=r98.PH,programs=n,logical=final,max_calls=drafts+final,max_input=(drafts+final)*8192,
              max_output=drafts*128+final*2048,peak_limit=cfg['peak_limit'],code=project_files(),
              routes=sha(inputs),targets_read=False,executions=0,model=cfg['model_manifest'],
              evaluator=r98.UP,scoring='R98 adapted; Direct=T5/NO_ROUTING; T8/5=T3; no stand-alone T8')
    return spec,rows,cfg

def main():
    os.umask(0o077)
    mode,scope,*args=sys.argv[1:]
    assert mode in ('plan','generate','verify')
    spec,rows,cfg=prepare(scope)
    ph=r98.dig(spec)
    if mode=='plan':
        print(r98.dump(spec),ph)
        return
    assert args==[ph]
    out=ROOT/('results_'+scope)
    assert not list(ROOT.rglob('STOP*')) and not out.is_symlink()
    if mode=='verify':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(str(B.parent/'model/Meta-Llama-3-8B-Instruct'),
                                         trust_remote_code=False,local_files_only=True)
        assert read(out/'protocol.json')==spec and not (out/'receipt.json').exists()
        assert replay(out,tok,rows,spec)==read(out/'complete.json')
        save(out/'receipt.json',dict(protocol=ph,complete=sha(out/'complete.json')))
        return
    assert not os.path.lexists(out)
    approval=read(ROOT/('admission_'+scope+'.json'))
    assert approval['protocol']==ph and approval['scope']==scope and approval['enabled'] is True
    assert sha(B/'faircode_cpu99_20261228/preflight360/receipt.json')==approval['preflight']
    assert sha(B/'rq2_r98_baselines_20261228/live/receipt.json')==approval['r98_verified_return']
    if scope in ('tables','table3'):
        dev=ROOT/'results_development'
        assert sha(dev/'receipt.json')==approval['development']
        assert read(dev/'receipt.json')['complete']==sha(dev/'complete.json')
        assert read(dev/'protocol.json')['code']==spec['code']
        assert approval['development_accepted'] is True
    if scope=='table3':
        assert sha(ROOT/'results_tables/receipt.json')==approval['tables']
        assert read(ROOT/'results_tables/protocol.json')['code']==spec['code']
    a=B/'rq2_r90_adapted_20261228'
    assert sha(a/'adapt90.py')=='e16454476de3b8b35bfeccccd084e1f2c7936ad42d77d4d4f8231a55f3c48188'
    sys.path.insert(0,str(a))
    import adapt90 as adapted
    n=adapted.n
    t,_,base=adapted.setup()
    assert base==cfg
    n.g.idle()
    locks,factory,adm=n.engine.admit()
    assert locks and adm['model']==n.MODEL==cfg['model_manifest'] and adm['pid']==os.getpid()
    out.mkdir(mode=0o700)
    save(out/'protocol.json',spec)
    save(out/'admission.json',dict(protocol=ph,pid=os.getpid(),time=time.time(),approval=approval))
    try:
        m=factory()
        assert m.max_context==8192 and str(m.model.dtype)=='torch.bfloat16'
        for k in ('temperature','top_p','do_sample','eos_token_id'):
            assert getattr(m.model.generation_config,k)==cfg['generation_defaults'][k]
        result=replay(out,t,rows,spec,m)
        n.integrity()
        assert project_files()==spec['code']
        save(out/'complete.json',result)
    except BaseException as exc:
        save(out/'STOP.json',dict(error=type(exc).__name__,time=time.time()))
        raise
if __name__=='__main__':
    main()
