"""One-shot GPU stages over the verified semantic-quarantine derivative chain."""

import argparse
import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


B = Path('/home/jh/p1_recovery_20261019')
V = B / 'faircode_v13_iterative_20261219'
S = V / 'quarantine_training_src_01'
W = V / 'hrsg_quarantine_model_01'
P = V / 'hrsg_quarantine_graphs_01'
R = V / 'quarantine_training_evidence_01'
PY = B / 'environment/runtime/bin/python'
MAIN = B / 'faircode_v12_run_20261218_schema4c/analysis'
POST = MAIN / 'postfreeze_v12_20261218'
PKG = B / 'hrsg_cleanroom_20261217/source_rebuild_20261217/reproducibility/rq2_hgt_v76'
OLD_CHAIN = V / 'strict_binding_src_01/strict_chain.py'
STAGED = PKG / 'scripts/staged_training.py'
TRAINERS = {'v50': W / 'v50_build/trainer.py', 'v76': PKG / 'historical/v76_trainer.py'}
GRAPHS = {'v50': W / 'v50_build/graphs', 'v76': W / 'v75_build'}
COUNTS = {'train': 14234, 'val': 1662, 'test': 1664}
PINS = {
    'delivery': '2287e9d4863525947e5859ff05f1a2fed18ba08ada793a295befb5d627906866',
    'decision': 'faf8897f5d384b7aa606d827306e30a41cfd544c68b8a7ecffe745e95a634a09',
    'v48': '5d35b2cbceabe28dac1de186587d30502ad85e61e4dec14ed312eaeafa0b7598',
    'v50': '835f11e94429f965e7c20aed546c6859c554eadb1bed615eaae856edd196d64d',
    'v75': '5ac0a4d6c4da9379ebe94ca381c64ce6547eb359b1f5c51edb14c0f0a177d609',
    'schema': '51f2bf3bb5e12341df831b32a219ba0dfaf4bc52ccc34b9dc1c512270678996d',
    'chain': '6920d0aa79bd091eca601645170aca1378141392fd7b227769c490d9e7c1ca16',
    'staged': '6d8febce2873f780a7f4883f6e1ad3e9c3a7b7505f006cd3ba206ff4b0a2aa5e',
}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(name, path, pin):
    import hashlib
    need(path.resolve() == path and path.is_file(), f'bad source path: {path.name}')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, f'bad source hash: {path.name}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
    return module


def verifier():
    sc = load('pinned_stage_verifier', OLD_CHAIN, PINS['chain'])
    sc.MODEL, sc.GRAPH, sc.SPLITS = W, GRAPHS, COUNTS
    return sc


def staged():
    return load('pinned_staged_training', STAGED, PINS['staged'])


def transform(source):
    old = b'    spec = GraphSpec(train_graphs + val_graphs + test_graphs)'
    need(source.count(old) == 1, 'ambiguous V50 GraphSpec')
    result = source.replace(old, b'    spec = GraphSpec(train_graphs)')
    tree = ast.parse(source)
    func, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_all']
    call, = [n for n in ast.walk(func) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Name) and n.func.id == 'GraphSpec']
    need(len(call.args) == 1 and not call.keywords, 'unexpected V50 GraphSpec arguments')
    call.args = [ast.Name(id='train_graphs', ctx=ast.Load())]
    need(ast.dump(tree) == ast.dump(ast.parse(result)), 'unexpected V50 trainer change')
    return result


def gpu_id(sc, require_idle):
    ref = sc.read(MAIN / 'no_v76_preflight_source_v1_20261218/reference_runtime_observed.json',
                  'df8cf52a5685be2a361a3b31bcdff7640a30549cab7e62aad25434335ac5f9b8')
    gpu = ref['gpu_uuid']

    def query(flag):
        return subprocess.check_output(['nvidia-smi', flag, '--format=csv,noheader,nounits'],
                                       text=True, timeout=10).splitlines()

    need(query('--query-gpu=uuid').count(gpu) == 1, 'expected target GPU unavailable')
    if require_idle:
        need(gpu not in query('--query-compute-apps=gpu_uuid'), 'target GPU already busy')
    return gpu


def ancestry(sc):
    delivery = sc.read(POST / 'aggregate_delivery_receipt_v2.json', PINS['delivery'])
    need(delivery['status'] == 'VERIFIED_AGGREGATE_REPORT_SET', 'unverified predecessor delivery')
    seal = sc.read(POST / 'joint_prelabel_seal.json', delivery['joint_seal_sha256'])
    need(seal['status'] == 'PASSED_PRELABEL_SEAL' and
         seal['no_v76']['status'] == 'PASSED_JOINT_PRELABEL_GATE', 'unverified predecessor freeze')
    q = sc.read(V / 'semantic_quarantine_01/decision.json', PINS['decision'])
    need(q['status'] == 'QUARANTINE_DECISION_RECORDED_REBUILD_REQUIRED' and
         q['strict_old_training_input_approved'] is False and q['ccb_target_labels_opened'] is False and
         q['proposed_retained_graphs_by_split'] == COUNTS, 'unexpected quarantine decision')
    v48 = sc.read(P / 'preparation.complete.json', PINS['v48'])
    need(v48['status'] == 'QUARANTINED_V48_REBUILD_VERIFIED' and v48['splits'] == COUNTS and
         v48['quarantine_decision_sha256'] == PINS['decision'] and
         v48['source_rows'] == q['proposed_retained_source_rows'] == 19657 and
         v48['kept_pairs'] == sum(COUNTS.values()) and not v48['checkpoint_loaded'] and
         not v48['ccb_score_targets_read'], 'quarantine rebuild chain')
    for name, key in [('assignment_private.json', 'assignment_sha256'), ('source_records.jsonl', 'source_subset'),
                      ('runtime_manifest.jsonl', 'runtime'), ('preparation.intent.json', 'intent')]:
        sc.check(P / name, v48[key])
    for split, pin in v48['v48'].items():
        sc.check(P / 'v48_rebuilt' / f'step5d_patch_merged_graphs_{split}.pt', pin)
    shape = sc.read(W / 'train_only_schema.json', PINS['schema'])
    need(shape['status'] == 'TRAIN_ONLY_GRAPH_SPEC_VERIFIED_NO_TRAINING' and
         all(shape[f'{s}_receipt_sha256'] == PINS[s] for s in ('v48', 'v50', 'v75')) and
         shape['training_performed'] is False and shape['checkpoint_opened'] is False and
         shape['ccb_score_targets_read'] is False, 'train-only schema provenance')
    for stage, d in [('v50', 'v50'), ('v76', 'v75')]:
        v = sc.read(W / f'{d}.verified.json', PINS[d])
        sc.check(W / f'{d}.intent.json', v['intent_sha256'])
        upstream = W / ('v50_build/input_manifest.json' if d == 'v50' else 'v75_build/reconstruction.json')
        meta = sc.read(upstream, v['upstream_metadata_sha256'])
        s = shape['stages'][stage]
        counts = COUNTS if stage == 'v50' else {**COUNTS, 'train': 15657}
        need(v['stage'] == d and v['status'] == 'CPU_GRAPH_DERIVATIVE_VERIFIED' and
             v['v48_receipt_sha256'] == PINS['v48'] and v['base_splits'] == COUNTS and
             v['prior_v50_receipt_sha256'] == (PINS['v50'] if d == 'v75' else None) and
             v['epochs'] == v['model_calls'] == 0 and v['ccb_score_labels_read'] is False and
             s['n'] == counts and s['inputs'] == v['graph_sha256'] and
             set(s['inputs']) == set(COUNTS) and s['authorized_graphspec_call'] == 'GraphSpec(train_graphs)',
             f'{stage} derivative ancestry')
        if stage == 'v50':
            need(meta['input_graphs'] == v48['v48'] and meta['runtime_manifest_sha256'] == v48['runtime'] and
                 meta['generated_trainer_sha256'] == v['trainer_sha256'] == s['trainer_sha256'], 'V50 build provenance')
        for split, n in counts.items():
            check = v['checks'][split]
            need(check['original_graphs'] == COUNTS[split] and check['total_graphs'] == n and
                 check['augmentation_copies'] == n - COUNTS[split], 'only recorded train augmentation is allowed')
            sc.check(GRAPHS[stage] / f'step5d_patch_merged_graphs_{split}.pt', s['inputs'][split])
        sc.check(TRAINERS[stage], s['trainer_sha256'])
    return shape['stages']


def effective(sc, source):
    import hashlib
    path = sc.check(TRAINERS['v50'], source['trainer_sha256'])
    raw = transform(path.read_bytes())
    need(hashlib.sha256(raw).hexdigest() == source['effective_trainer_sha256'], 'V50 transformation pin')
    return compile(raw, str(path), 'exec', dont_inherit=True)


def completed(sc, stage, shapes):
    receipt = sc.read(R / stage / 'complete.json')
    intent = sc.read(R / stage / 'intent.json', receipt['intent_sha256'])
    sc.check(R / stage / 'worker.json', receipt['worker_sha256'])
    proof = verify_stage(sc, stage, shapes)
    need(receipt['status'] == 'TRAINING_STAGE_COMPLETE' and receipt['stage'] == stage and
         receipt['proof'] == proof and intent['plan']['pins'] == PINS and
         intent['plan']['stage'] == stage and intent['plan']['shape'] == shapes[stage], 'stage receipt mismatch')
    return proof


def verify_stage(sc, stage, shapes):
    proof = sc.verify_stage(stage, {s: shape['inputs'] for s, shape in shapes.items()})
    observed = sc.read(W / f'{stage}_train/step5g_b_hgt_graph_spec.json')
    need(sc.digest(observed) == shapes[stage]['train_only_sha256'], 'trained GraphSpec differs')
    return proof


def settings(st, stage):
    result = {**st.PARAMETERS['common'], **st.PARAMETERS[stage], 'FORCE_CPU': 'false'}
    return result if stage == 'v50' else {**result, 'STEP5SC_ENABLE_WARM_START': 'true'}


def plan(sc, st, stage, shapes):
    params = settings(st, stage)
    need(sc.digest(params) == sc.PARAM[stage], 'training parameters changed')
    if stage == 'v50':
        effective(sc, shapes['v50'])
    parent = completed(sc, 'v50', shapes) if stage == 'v76' else None
    return dict(stage=stage, pins=PINS, shape=shapes[stage], parameters=params,
                gpu=gpu_id(sc, True), source=sc.sha(S / 'quarantine_training.py'),
                v50_receipt=sc.sha(R / 'v50/complete.json') if parent else None, v50=parent)


def clean(stage):
    for path in (R / stage, W / f'{stage}_train', W / f'logs/{stage}_train.log'):
        need(not os.path.lexists(path), f'existing stage path: {path.name}')


def worker(sc, st, stage):
    r = R / stage
    intent = sc.read(r / 'intent.json')
    p = intent['plan']
    need(p['stage'] == stage and os.getppid() == intent['pid'] and Path.cwd() == W and
         sc.sha(S / 'quarantine_training.py') == p['source'], 'wrong worker or parent')
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == p['gpu'] == gpu_id(sc, True) and
         all(os.environ.get(k) == v for k, v in p['parameters'].items()) and
         os.environ.get('PYTHONHASHSEED') == '42' and os.environ.get('OMP_NUM_THREADS') == '1' and
         os.environ.get('MKL_NUM_THREADS') == '1' and os.environ.get('BASE_DIR') == str(W) and
         os.environ.get('MERGED_GRAPH_DIR') == str(GRAPHS[stage]) and
         os.environ.get('OUT_DIR') == str(W / f'{stage}_train'), 'worker settings mismatch')
    if stage == 'v76':
        ck = sc.checkpoint('v50')
        need(os.environ.get('STEP5SC_WARM_START_MODEL') == str(ck), 'V76 warm-start path mismatch')
        sc.check(ck, p['v50']['checkpoint_sha256'])
        sc.check(TRAINERS[stage], p['shape']['trainer_sha256'])
    sc.save(r / 'worker.json', dict(pid=os.getpid(), parent=os.getppid(), stage=stage,
                                  intent_sha256=sc.sha(r / 'intent.json')))
    if stage == 'v50':
        ns = dict(__name__='historical_training_stage', __file__=str(TRAINERS[stage]))
        exec(effective(sc, p['shape']), ns)
        need(str(ns['DEVICE']).startswith('cuda') and ns['MERGED_GRAPH_DIR'] == GRAPHS[stage] and
             ns['OUT_DIR'] == W / 'v50_train' and not ns['CLEAN_OUTPUT_ON_RUN'] and
             not ns['RESUME_EPOCH_CHECKPOINT'], 'effective V50 settings mismatch')
        ns['main']()
    else:
        st.worker(stage, W)


def start(sc, st, stage, checked, p):
    need(sc.digest(p) == checked, 'independently checked preview required')
    clean(stage)
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == p['gpu'] == gpu_id(sc, True), 'GPU launch mismatch')
    R.mkdir(mode=0o700, exist_ok=True)
    r = R / stage
    r.mkdir(mode=0o700)
    sc.save(r / 'intent.json', dict(plan=p, checked=checked, pid=os.getpid()))

    def run(command, workspace, name, env):
        need(command == [str(PY), str(STAGED), '--workspace', str(W), '--worker', stage] and
             workspace == W and name == f'{stage}_train', 'unexpected historical dispatch')
        expected = dict(p['parameters'], MERGED_GRAPH_DIR=GRAPHS[stage], OUT_DIR=W / name)
        if stage == 'v76':
            expected['STEP5SC_WARM_START_MODEL'] = sc.checkpoint('v50')
        need(env == expected and sc.read(W / name / 'requested_parameters.json') == dict(
             stage=stage, smoke=False, from_raw_datasets=False, parameters=p['parameters'],
             graph_sha256=p['shape']['inputs']), 'historical trainer parameters or inputs differ')
        with (W / 'logs' / f'{name}.log').open('xb') as log:
            subprocess.run([str(PY), '-B', str(S / 'quarantine_training.py'), 'worker', stage],
                           cwd=W, env=st.stage_env(W, env), stdout=log, stderr=subprocess.STDOUT, check=True)

    st.run = run
    st.train(SimpleNamespace(workspace=W, cpu=False, smoke=False, v75_graphs=GRAPHS['v76']), stage)
    shapes = ancestry(sc)
    need(shapes[stage] == p['shape'], 'training ancestry drift')
    proof = verify_stage(sc, stage, shapes)
    if stage == 'v76':
        need(completed(sc, 'v50', shapes) == p['v50'], 'V50 stage drift')
        sc.warm_start(sc.read(W / 'v76_train/warm_start.json'), p['v50'])
    else:
        need(not os.path.lexists(W / 'v50_train/warm_start.json'), 'V50 must start fresh')
    sc.save(r / 'complete.json', dict(status='TRAINING_STAGE_COMPLETE', stage=stage, proof=proof,
            intent_sha256=sc.sha(r / 'intent.json'), worker_sha256=sc.sha(r / 'worker.json')))
    print('TRAINING_STAGE_COMPLETE', stage, sc.sha(r / 'complete.json'), flush=True)


def main():
    import json
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['preview', 'start', 'worker', 'verify'])
    p.add_argument('stage', choices=['v50', 'v76'])
    p.add_argument('--checked')
    a = p.parse_args()
    need(__debug__ and sys.dont_write_bytecode and Path(sys.executable) == PY and
         Path(__file__).resolve().parent == S and all(x.resolve() == x for x in (V, W, W / 'logs', R)),
         'use the bound target runtime')
    sc, st = verifier(), staged()
    if a.mode == 'worker':
        worker(sc, st, a.stage)
        return
    need(sys.flags.isolated, 'supervisor must use -B -I')
    shapes = ancestry(sc)
    if a.mode == 'verify':
        proof = completed(sc, a.stage, shapes)
        if a.stage == 'v76':
            sc.warm_start(sc.read(W / 'v76_train/warm_start.json'), completed(sc, 'v50', shapes))
        print('VERIFIED', a.stage, proof['checkpoint_sha256'], proof['epoch'], proof['training_epochs'])
        return
    clean(a.stage)
    if a.stage == 'v50':
        clean('v76')
    checked = plan(sc, st, a.stage, shapes)
    if a.mode == 'preview':
        print(sc.digest(checked), json.dumps(checked, sort_keys=True))
    else:
        start(sc, st, a.stage, a.checked, checked)


if __name__ == '__main__':
    main()
