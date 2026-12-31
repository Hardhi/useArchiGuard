"""R388 read-only audit and prerequisites for one separately bound recovery."""
import json,os,sys,shutil
from pathlib import Path
W=Path(__file__).resolve().parent
B=W.parent
H=B/'paper501'
P=H/'heldout'
O=W/'heldout'
sys.path.insert(0,str(H))
from pre501 import S,D,hw,sha,read,save,dig,ledger,rc,r98,tables,structure,REF,EXPECTED,KNOWN
import prefix388
from direct501 import files
assert __debug__ and W==hw.D/'paper501_continue388' and W.owner()=='user50101' and not W.stat().st_mode&0o077
PH='ddeb504b47edb0b670b9e2ba81e0cfb263dbfa4aacfd37d84527aa483356f566'
PLAN='1b1869d1e94eded371e489971759549d1d20b486eba069a57836f308980fbf1c'
G=hw.GPU[0]
STOPS={**KNOWN,
 'paper501/heldout/STOP.json':'434efb1f77bfef00cd2a0ad5be47d2d03fee5c743e0240321bb6705593b9fe8b',
 'table8_386/depth/STOP.json':'2dba81ef5a0d747dd3272d0a5b6983d3ad38795037f08d76434cc345d1337392'}
PARENT={'heldout/STOP.json':STOPS['paper501/heldout/STOP.json'],'heldout/plan.json':PLAN,
 'heldout/admission.json':'4a6481d31c15994ec96994650673155b611cd5260453471649c4a8103f5a37dd',
 'heldout/events.jsonl':'655c70966a98d1f4b9d776b501e9fa64e6d9f9f8170e077fc37e7a1bd56f1884',
 'heldout/views.jsonl':'967aaa119a6bf4f2cb9fcea35c31853792a2007aca1d3682ef9874f6f40f9eec',
 'launch.log':'f8f48a0ccc1ae858037fc50583c346bfeec9626ffa80007c528b90944173b0bb',
 'approval.json':'97bf79a44d103b97026aa0c0a7002a531e15c642950c15189cba0494e42d404a',
 'formal.plan.json':PLAN}
def safe():
    assert {str(p.relative_to(B)):sha(p) for p in B.rglob('STOP*')}==STOPS
    assert not any(os.path.lexists(p/'CANCEL') for p in (B,H,P,W,O))
    assert shutil.disk_usage(W).free>5*2**30
def incident():
    safe()
    assert all((H/n).resolve()==H/n and sha(H/n)==h for n,h in PARENT.items())
    assert {'heldout/'+p.name for p in P.iterdir()}=={n for n in PARENT if n.startswith('heldout/')}
    plan=read(P/'plan.json')
    assert dig(plan)==PH and plan['known']==KNOWN and files()==plan['files']
    a=read(P/'admission.json')
    assert a['ph']==PH and a['approval']==read(H/'approval.json') and a['pid']==2338284
    assert a['approval']['device']==plan['device']==hw.GPU[1]
    assert not any(Path('/proc',str(pid)).exists() for pid in (2338283,2338284))
    assert read(P/'STOP.json')['error']=='RuntimeError'
    log=(H/'launch.log').read_text()
    assert log.startswith('ONCE 2338283 '+PH) and log.count('RuntimeError: thermal hold')==1
    assert 'direct501.py", line 43, in generate' in log and 'runner100.py", line 30, in cool' in log
    assert sha(B/'table8_386/launch.log')=='6befe27d22e7cbf23802178731917ae8260fbff5e870b3f1af5caefa713d0eac'
    assert plan['retry']==plan['targets_allowed']==plan['targets_read']==False
    assert plan['weights']==hw.PINS and plan['versions']==hw.versions()
    assert plan['logical']==9838 and plan['programs']==1480 and plan['max_calls']==21574
    assert plan['executions']==plan['development']==0
    cap=B/'capacity0'
    assert sha(cap/'receipt.json')==hw.CAP[0]
    cfg=read(cap/'protocol.json')
    hw.verify(cap,dig(cfg))
    assert cfg['model']==hw.PINS and cfg['versions']==hw.versions() and cfg['gpu']==G and cfg['tokens']==8192
    assert all(sha(B/n)==h for n,h in cfg['files'].items())
    assert read(cap/'summary.json')['peak']<plan['peak_limit']==22000*2**20
    return plan

def inputs():
    safe()
    assert sha(D)==EXPECTED
    pack=read(D);ref=pack['reference']
    assert dig(ref)==REF and sha(H/'export501.py')==pack['exporter']
    assert pack['cancel']=='14790233b966933bacd7b730177e9c298fc2b338df9268a7191cdb48c5f608bc'
    assert rc.project_files()==ref['code'] and structure.controls() and r98.selftest()==12
    assert sha(S/'blind.plan.json')=='f13e6c61adfae5d947ecc1dcee33370e9f348e3a21dcdd3bc0d6769c73b159c5'
    parent=read(S/'blind.plan.json')
    assert all(sha(B/n)==h for n,h in parent['files'].items())
    assert hw.PINS==parent['weights'] and hw.versions()==parent['versions']
    assert parent['device']==hw.GPU[1] and sha(B/'capacity1/receipt.json')==hw.CAP[1]
    cap=B/'capacity1';cfg=read(cap/'protocol.json')
    hw.verify(cap,dig(cfg))
    assert cfg['model']==hw.PINS and cfg['versions']==hw.versions() and cfg['tokens']==8192 and cfg['gpu']==hw.GPU[1]
    assert all(sha(B/n)==h for n,h in cfg['files'].items()) and read(cap/'summary.json')['peak']<22000*2**20
    assert dig(read(S/'protocol.json'))==ref['r98']==r98.PH
    params=read(S/'protocol.json')['methods']['AdvancedCritique']
    assert params['model_manifest']==ref['model'] and params['generation_defaults']==read(hw.M/'generation_config.json')
    assert all(sha(hw.M/n)==h for n,h in hw.PINS.items() if not n.endswith('safetensors'))
    root=B/'official_inputs'
    assert sha(root/'inputs_manifest.json')=='a993f778b5f053186631c5741aef988f1e1ba4319ca9d2f17fe0b3730ebc45ef'
    assert sha(root/'codegen_blind.jsonl')=='ca1dd3b1342b3fc50d960f89e2f97a68a2f39831bc6b4e8ce183cdca30621365'
    tags=read(root/'inputs_manifest.json')
    idx=[x['route']['index'] for x in pack['rows']]
    assert len(tags)==3200 and idx==sorted(set(idx)) and len(idx)==1480 and dig(idx)==ref['ordered']
    assert not set(idx).intersection(x['route']['index'] for x in read(S/'dev_routes.json')['rows'])
    wanted=set(idx);rows=[]
    with (root/'codegen_blind.jsonl').open() as f:
        for i,(t,ln) in enumerate(zip(tags,f,strict=True)):
            if i not in wanted:continue
            x=json.loads(ln);q=x['question'];v=pack['rows'][len(rows)]['route']
            assert t['index']==v['index']==i and x['source']==t['source'] and v['split']=='evaluation'
            assert r98.raw(q.encode())==t['prompt_sha256']==v['prompt'] and set(v)<={'index','prompt','five','six','split'}
            rows.append((t,q,v))
    assert [sum(k in v for t,q,v in rows) for k in ['five','six']]==[1126,652]
    return rows,pack

def prepare():
    plan=incident()
    rows,pack=inputs()
    assert dig([[t,v] for t,q,v in rows])==plan['cohort'] and plan['code']==rc.project_files()
    assert [sum(k in v for t,q,v in rows[:157]) for k in ('five','six')]==[157,52]
    return plan,rows

def precheck(tok,rows,plan):
    try:prefix388.extend(P,W,tok,rows,plan)
    except prefix388.Checked as exc:return exc.args[0]
    raise AssertionError('did not reach the designated unsent request')
if __name__=='__main__':
    assert sys.argv[1:]==['audit'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    with hw.lock('cpu.lock'):
        plan,rows=prepare()
        print('BINDINGS OK',len(rows),PH,flush=True)
        print('CPU CHECKED',precheck(hw.tok_load(),rows,plan),flush=True)
        incident()
