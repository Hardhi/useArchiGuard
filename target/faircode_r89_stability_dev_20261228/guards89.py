"""Read-only upstream and idle checks reused from the completed R84 chain."""
import base64, hashlib, json, os, subprocess as sp, sys, time
from collections import Counter
from pathlib import Path

BASE = '/home/jh/p1_recovery_20261019/faircode_v13_iterative_20261219'
GPU = 'GPU-16b75f33-4575-6608-9365-ed95ecc8b08e'
PY = BASE + '/../environment/runtime/bin/python'
ENV = 'env CUDA_VISIBLE_DEVICES=' + GPU + ' PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
FORMAL = '3b0d991aefc85c67750d3d2e80fc90bd92deba219f8ceb508fe3e28c550999e9'
CENTERS = 'b2cd6a86a8b08b0a57d4bba6388575c0e688e6d43628161019d2e05fb865de69'
STAGES = [
    ('C1', 'faircode_r84_controller_c1_20261226', 'FAIRCode_R84_20261226/controller_c1', 'score01',
     'score_c1.py', 'score_protocol.json', '6fac25732ecd271b45128e0f89402b663798be0694b31abbf7f337dff32186df', 24, 0),
    ('RC2', 'faircode_r84_rc2_dev_20261226', 'FAIRCode_R84_20261226/rc2_dev', 'live01',
     'run_rc.py', 'protocol.json', 'a815252c10d76eeeb7c58877a6b02d44bcfde79ce03be710372c4bca0c0d2e72', 3068, 2360),
    ('H1b', 'faircode_r84_h1_behavior_20261226', 'FAIRCode_R84_20261226/h1_behavior', 'fill01',
     'fill_h1.py', 'fill_protocol.json', 'e4945f51b3bb019fa20edad27f9e5bcbf173a2bb5a85cf6d4fe212f7598747de', 6, 0),
    ('R86_probe', 'faircode_r86_dev_20261226', 'FAIRCode_R86_20261226', 'probe01',
     'probe86.py', 'probe_protocol.json', '2cdae0e56e6abef73c7f1b3cbb3911a71606e9995286074fef18963939d5af27', 0, 30),
    ('R86_live', 'faircode_r86_dev_20261226', 'FAIRCode_R86_20261226', 'live01',
     'live86.py', 'live_protocol.json', '3949c2548987638942cf4fe67e11d9759693e007b419463d37300103071bbdb1', 21666, 4130),
    ('R86_control', 'faircode_r86_dev_20261226', 'FAIRCode_R86_20261226', 'control01',
     'control86.py', 'control_protocol.json', 'a8e72f186ed8d3f0a52df456b75b2749960317827b7eed0e0dee37802ac4db30', 1218, 0),
    ('R87', 'faircode_r87_dev_20261226', 'FAIRCode_R87_20261226', 'live01',
     'pilot87.py', 'live_protocol.json', 'a0080102d866c7b6be7bb8df27c2385c8587416c436892ed2652f68ecc818ed3', 26838, 9390),
    ('R88_probe', 'faircode_r88_cpu_20261226', 'FAIRCode_R88_20261226', 'probe01',
     'probe88.py', 'probe_protocol.json', '1d640905ed1b731658a23f778ff4358a573b193a05393c1c7620327b67ec2002', 0, 752),
    ('R88_live', 'faircode_r88_live_dev_20261227', 'FAIRCode_R88_20261226/live_dev', 'live01',
     'run_live88.py', 'protocol.json', '4996e77612c575bbc48a714df95db5d373f691be996df97048b1254c185d7409', 4240, 1760),
]
NAMES = ['RQ2'] + [p[0] for p in STAGES]
ROOT = Path(BASE)
W = ROOT / 'rq2_r84c_20261226'
F = W / 'formal01'
A = W / 'incident84_01'
R = ROOT / 'faircode_r84b_dev_20261226'
Q = ROOT / 'handoff_chain84_20261228'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def write(p, v):
    with p.open('x', encoding='utf-8') as f:
        json.dump(v, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())

def check_sources(pins):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == GPU
    assert os.getuid() == ROOT.stat().st_uid and ROOT.owner() == 'jh'
    for name, expected in pins.items():
        p = ROOT / name
        assert p.resolve() == p and sha(p) == expected, name
    for name, folder, _, out, script, cfg, ph, m, n in STAGES:
        d = ROOT / folder
        pr = read(d / cfg)
        assert digest(pr) == ph and pr.get('max_calls', 0) == m and pr.get('max_processes', 0) == n, name
        assert pr.get('gpu', GPU) == GPU and not pr.get('formal_labels')
        for key in ('source', 'sources', 'code', 'files'):
            src = pr.get(key, {})
            if isinstance(src, dict):
                for rel, h in src.items():
                    assert sha((ROOT if '/' in rel else d) / rel) == h, rel
            else:
                assert sha(d / script) == src
    assert sha(ROOT / STAGES[0][1] / 'pilot01/receipt.json') == '56638a0ec5b8623ed3972467aee3cebbacb96e105fd068367a07184bbf057c49'
    assert sha(ROOT / STAGES[2][1] / 'recovery01/receipt.json') == '0074b9d61003a01763612d1ba555dd5df81eff186d3ef7798429e48ea195e74e'
    assert digest(read(R/'protocol.json')) == '7562d84df3de83b8042d9d5e43a406f5e268491a89aa43ce8a43c366d13803b2'
    assert digest(read(R/'calibration.json')) == 'be21d1a295d984e5014300a6160c3336d38a130559ffc6f1e53cf01d172e519a'
    assert digest(read(W/'protocol.json')) == FORMAL and sha(W/'centers.json') == CENTERS
    assert read(W/'freeze.json') == dict(protocol=FORMAL,manifest=sha(W/'manifest.json'))
    assert all(sha(R/k)==v for k,v in read(W/'protocol.json')['source'].items())
    assert sha(W/'continue84safe.py') == 'e1cc7c5ea1afcdfc99b02db070c2591df072e8a282a5894151325a8ed2ba61a6'

def ledger(p, process=False):
    count = batches = 0
    with p.open() as fp:
        for line in fp:
            intent = json.loads(line)
            done = json.loads(next(fp))
            assert intent['status']=='intent' and done['status']=='done'
            assert all(done[k]==v for k,v in intent.items() if k!='status'), p
            if process:
                assert intent['index']==batches+1 and intent['leg']==batches%2 and 'result' in done
                count += 1
            else:
                assert intent['batch']==batches and len(intent['keys'])==len(done['events'])
                count += len(intent['keys'])
            batches += 1
    return count, batches

def rq2(full):
    assert not list(F.rglob('STOP.json')) and not (A/'STOP.json').exists()
    plan = read(A/'plan.json')
    assert digest(plan)=='2e2074b79063c2ac90566d35fed941d3f72df5fa1acbc4019d2063b10b173ec9'
    old = A/'interrupted'/plan['first']
    new = F/plan['first']
    assert {p.name:sha(p) for p in old.iterdir()} == plan['pins']
    assert sha(W/'formal01.log')==plan['prior_log'] and sha(A/'progress_before.json')==plan['progress']
    assert (new/'ledger.jsonl').read_bytes().startswith((old/'ledger.jsonl').read_bytes())
    assert ledger(old/'ledger.jsonl')==(350,10) and ledger(new/'ledger.jsonl')[0]==512
    assert sha(A/'splice.json')=='18b7bc1e1d1ed9cb5035838baee0d8942fd3b3756df8e86ea9d2d0f32a361d6b'
    assert sha(new/'complete.json') == read(A/'splice.json')['new']
    segs, cost, counts = {}, Counter(), Counter()
    cs = digest(read(W/'centers.json'))
    for p in sorted(F.glob('*/complete.json')):
        d = p.parent
        cc = read(p)
        spec = read(d/'spec.json')
        assert spec['protocol']==FORMAL and spec['calibration']==cs and cc['targets_read'] is False
        assert cc['n']==len(spec['keys']) and cc['cost']['calls']<=spec['limit']
        assert all(sha(d/k)==v for k,v in cc['files'].items()), d.name
        if full or not segs or d.name.startswith('VB_05'):
            assert ledger(d/'ledger.jsonl')==(cc['cost']['calls'],cc['cost']['batches']), d.name
        segs[d.name]=sha(p)
        cost.update(cc['cost'])
        counts[spec['method']]+=cc['n']
    assert cost['calls']<=read(W/'protocol.json')['max_calls']
    if not full:
        return dict(segments=len(segs), slots=sum(counts.values()),cost=cost)
    assert len(segs)==192 and counts=={m:11886 for m in read(W/'protocol.json')['methods']}
    assert set(segs)=={p.name for p in F.iterdir() if p.is_dir()}
    assert read(F/'complete.json')==dict(protocol=FORMAL,calibration=CENTERS,segments=segs,counts=counts,cost=cost,targets_read=False)
    h=sha(F/'complete.json')
    assert read(W/'verified01.json')==dict(complete=h,targets_read=False)
    assert b'BASELINES_ONLY' in (W/'verify84.log').read_bytes()
    assert read(A/'receipt.json')==dict(total=cost['calls'],before=386300,new=cost['calls']-386300,complete=h,archive=plan['pins'],splice=sha(A/'splice.json'),plan=sha(A/'plan.json'),targets_read=False)
    return [W/'protocol.json',W/'freeze.json',W/'centers.json',F/'complete.json',W/'verified01.json',A/'plan.json',A/'splice.json',A/'receipt.json']

def idle():
    import fcntl
    def query(flag):
        return sp.check_output(['nvidia-smi',flag,'--format=csv,noheader,nounits'],text=True).strip()
    for _ in range(2):
        card, used, free, util = [v.strip() for v in query('--query-gpu=uuid,memory.used,memory.free,utilization.gpu').split(',')]
        assert card==GPU and int(used)<1024 and int(free)>=40000 and int(util)<=5, 'GPU not idle'
        assert not query('--query-compute-apps=pid,used_memory'), 'GPU process present'
        time.sleep(1)
    others=[]
    for p in Path('/proc').glob('[0-9]*/comm'):
        pid=int(p.parent.name)
        if pid==os.getpid():continue
        try:
            comm=p.read_text().strip()
            if p.stat().st_uid==os.getuid() and comm.startswith(('python','torchrun','accelerate','vllm')):
                others.append((pid,comm))
        except FileNotFoundError:
            continue
    assert not others, others
    for lock in (ROOT/'v12_to_strict_pipeline.lock',ROOT.parent/'.a1_advisory_execution.lock'):
        with lock.open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return [card,used,free,util]

def check_result(i):
    name, folder, _, out, script, cfg, ph, m, n = STAGES[i-1]
    d = ROOT / folder / out
    assert d.resolve()==d and not list(d.rglob('STOP.json'))
    cc=read(d/'complete.json')
    assert cc['protocol']==ph==digest(read(d/'protocol.json')) and cc['targets_read'] is False
    assert sha(d/'protocol.json')==sha(d.parent/cfg)
    assert all(sha(d/k)==v for k,v in cc['files'].items())
    assert read(d/'receipt.json')==dict(complete=sha(d/'complete.json'),summary=sha(d/'summary.json'))
    summary=read(d/'summary.json')
    assert not summary.get('formal_labels',False) and not summary.get('targets_read',False)
    c=cc['cost']
    calls, batches = ledger(d/'ledger.jsonl') if (d/'ledger.jsonl').exists() else (0,0)
    procs = ledger(d/'process.jsonl',True)[0] if (d/'process.jsonl').exists() else 0
    assert calls==c.get('calls',0)<=m and batches==c.get('batches',0)
    assert procs==c.get('actual_processes',0)==2*c.get('unique_pairs',0)<=n
    if name=='C1':assert calls==24 and c['decisions']==12
    if name=='R86_probe':
        assert procs==30
        obs=[e['ob'] for row in read(d/'predictions.json')['ledger'].values() for e in row]
        assert len(obs)==15 and all(o['state'] in ('PASS','OUTPUT_MISMATCH','EXCEPTION') for o in obs), 'Inspect R86 probe'
    if name=='R88_probe':assert c['logical_checks']+c['links_to_prior']==376
    mark=Q/name/'verified.json'
    assert read(mark)==dict(protocol=ph,receipt=sha(d/'receipt.json'),run=0,verify=0)
    return [d/k for k in ('protocol.json','complete.json','summary.json','receipt.json')]+[mark]
