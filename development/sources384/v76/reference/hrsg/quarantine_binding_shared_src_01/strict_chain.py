"""Bind only verified semantic-quarantine training to the V13 route input."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys


BASE = Path('/home/jh/p1_recovery_20261019')
ROOT = BASE / 'faircode_v13_iterative_20261219'
SOURCE = ROOT / 'quarantine_binding_shared_src_01'
DEST = ROOT / 'quarantine_training_binding_01'
TRAINING_SOURCE = ROOT / 'quarantine_training_src_01/quarantine_training.py'
TRAINING_PIN = '88b868d94fbbe4724492fe3c15640120ed20e4f0560ac64918832e0bbb9ed984'

SHARED_SOURCE = ROOT / 'quarantine_training_shared_src_01/quarantine_training.py'
SHARED_PIN = '8524baea7247dcca9007eda905070035b5a8666ebb0995abc14e860cf626394f'
BASE_V76_PLAN = 'bf63204ebaa6b4e58cc0a2c95a9f462033ba20267badf245f7884201fe6397a7'


def load_training(path, pin):
    raw = path.read_bytes()
    if path.resolve() != path or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('quarantine training source changed')
    s = importlib.util.spec_from_file_location('quarantined_training', path)
    m = importlib.util.module_from_spec(s)
    exec(compile(raw, str(path), 'exec', dont_inherit=True), m.__dict__)
    return m


qt = load_training(TRAINING_SOURCE, TRAINING_PIN)
shared = load_training(SHARED_SOURCE, SHARED_PIN)
if shared.ORIGINAL_PIN != TRAINING_PIN or shared.R != qt.R or shared.W != qt.W or shared.PINS != qt.PINS:
    raise ValueError('shared launch must use the original training and evidence paths')
sc = qt.verifier()
MODEL, INPUT, CF_INPUT, VARIANT = qt.W, sc.INPUT, sc.CF_INPUT, sc.VARIANT
check, read, save, require = sc.check, sc.read, sc.save, sc.require
sha, digest, unique, checkpoint = sc.sha, sc.digest, sc.unique, sc.checkpoint


def on_target():
    os.umask(0o077)
    require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode and
            Path(sys.executable) == qt.PY and Path(__file__).resolve().parent == SOURCE,
            'use the bound target runtime')


def graph_checks():
    shapes = qt.ancestry(sc)
    prep = read(qt.P / 'preparation.complete.json', qt.PINS['v48'])
    return dict(graph_audit=qt.PINS['decision'], graph_audit_scope='confirmed_task_semantic_quarantine',
                receipts={k: qt.PINS[k] for k in ('decision', 'v48', 'v50', 'v75', 'schema', 'delivery')},
                graphs={stage: shape['inputs'] for stage, shape in shapes.items()},
                graph_specs={stage: shape['train_only_sha256'] for stage, shape in shapes.items()},
                source=prep['source_subset'], runtime=prep['runtime'],
                preparation=qt.PINS['v48'], splits=qt.COUNTS, augmented_train=shapes['v76']['n']['train'])


def check_shared_telemetry(blob, policy, pid):
    records = [json.loads(line) for line in blob.splitlines()]
    require(len(records) >= 4 and
            [r.get('event') for r in records] ==
            ['admitted', 'spawned'] + ['sample'] * (len(records) - 3) + ['exited'],
            'shared GPU run did not finish under monitoring')
    first, second, last = records[0], records[1], records[-1]
    require(first['policy'] == policy and second['pid'] == pid and last['returncode'] == 0,
            'GPU policy or worker mismatch')
    timestamps = [r['time_unix'] for r in records]
    require(all(type(t) in (int, float) and math.isfinite(t) for t in timestamps) and
            all(a <= b for a, b in zip(timestamps, timestamps[1:])), 'invalid GPU monitor clock')
    require(first['free_mib'] >= policy['minimum_start_free_mib'], 'invalid GPU start reserve')
    for row in [first, *records[2:-1]]:
        require(type(row['total_mib']) is int and type(row['free_mib']) is int and
                row['total_mib'] == first['total_mib'] and
                row['total_mib'] >= row['free_mib'] >= policy['minimum_running_free_mib'],
                'invalid GPU running reserve')
    return dict(samples=len(records) - 3,
                min_free_mib=min(r['free_mib'] for r in records[2:-1]),
                total_mib=first['total_mib'])


def bind():
    info = graph_checks()
    shapes = read(qt.W / 'train_only_schema.json', qt.PINS['schema'])['stages']
    receipts = {stage: sha(qt.R / stage / 'complete.json') for stage in VARIANT}
    stages = {stage: qt.completed(sc, stage, shapes) for stage in VARIANT}
    require(receipts == {stage: sha(qt.R / stage / 'complete.json') for stage in VARIANT}, 'training receipt drift')
    for stage in VARIANT:
        intent = read(qt.R / stage / 'intent.json')
        worker = read(qt.R / stage / 'worker.json')
        driver, source_path = (TRAINING_PIN, TRAINING_SOURCE) if stage == 'v50' else (SHARED_PIN, SHARED_SOURCE)
        require(intent['plan']['source'] == driver and worker['stage'] == stage and
                worker['parent'] == intent['pid'] and worker['intent_sha256'] == sha(qt.R / stage / 'intent.json'),
                'trainer identity or worker intent mismatch')
        for pid in (intent['pid'], worker['pid']):
            proc = Path('/proc') / str(pid) / 'cmdline'
            try:
                cmd = proc.read_bytes().split(b'\0')
            except FileNotFoundError:
                cmd = []
            require(os.fsencode(source_path) not in cmd, 'trainer still live')
    complete = read(qt.R / 'v76/complete.json', receipts['v76'])
    launch = read(qt.R / 'v76/intent.json', complete['intent_sha256'])
    worker = read(qt.R / 'v76/worker.json', complete['worker_sha256'])
    i76 = launch['plan']
    require(i76['v50'] == stages['v50'] and i76['v50_receipt'] == receipts['v50'], 'unbound V50 predecessor')
    require(i76['launch_policy'] == worker['launch_policy'] == shared.SHARED and
            launch['checked'] == digest(i76), 'shared V76 launch intent not checked')
    base_plan = {k: v for k, v in i76.items() if k != 'launch_policy'}
    base_plan['source'] = TRAINING_PIN
    require(digest(base_plan) == BASE_V76_PLAN, 'frozen V76 scientific plan drift')
    monitor_pin = complete['gpu_monitor_sha256']
    monitor_path = check(qt.R / 'v76/gpu_monitor.jsonl', monitor_pin)
    monitor_blob = monitor_path.read_bytes()
    require(hashlib.sha256(monitor_blob).hexdigest() == monitor_pin, 'GPU monitor drift')
    monitoring = check_shared_telemetry(monitor_blob, shared.SHARED, worker['pid'])
    warm = MODEL / 'v76_train/warm_start.json'
    sc.warm_start(read(warm), stages['v50'])
    require(not (MODEL / 'v50_train/warm_start.json').exists(), 'unexpected V50 warm start')
    return dict(schema='semantic-quarantine-training-route-binding-v1',
                status='TRAINING_COMPLETE_AND_SOURCE_BOUND',
                source_datasets=['APPS', 'CodeContests', 'FixEval'], codehacks_included=False,
                stage_verification_checks_passed=True, checkpoint_sha256=stages['v76']['checkpoint_sha256'],
                selected_checkpoint=stages['v76'], v50=stages['v50'], warm_start=sha(warm),
                preparation=info, checker=sha(Path(__file__).resolve()), ccb_targets_read=False,
                training_driver=SHARED_PIN, training_drivers={'v50': TRAINING_PIN, 'v76': SHARED_PIN},
                gpu_policy=shared.SHARED, gpu_monitor_sha256=monitor_pin, gpu_monitor=monitoring,
                training_receipts=receipts)


def main():
    on_target()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['check-graphs', 'check-stages', 'seal'])
    p.add_argument('--checked-digest')
    a = p.parse_args()
    if a.mode == 'check-graphs':
        data = graph_checks()
        print('QUARANTINE_GRAPH_BINDING_VERIFIED', data['splits'], digest(data))
        return
    result = bind()
    if a.mode == 'check-stages':
        print('CHECKED', digest(result), result['selected_checkpoint']['epoch'], result['checkpoint_sha256'])
    else:
        require(a.checked_digest == digest(result), 'independent check required before seal')
        DEST.mkdir(mode=0o700)
        save(DEST / 'training.json', result)
        print('SEALED', sha(DEST / 'training.json'))


if __name__ == '__main__':
    main()
