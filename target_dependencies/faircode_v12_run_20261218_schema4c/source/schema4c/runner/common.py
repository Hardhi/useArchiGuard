"""Shared, candidate-only graph contract for training and inference."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(x) for x in f if x.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n')


def setup_bridge(release, run, device='cuda:0'):
    rq3 = release/'experiments/rq3_routing'
    build = rq3/'data/initial/hgt_runtime/build'
    runtime = next((rq3/'data/initial/experiments').glob('V133C*/runtime'))
    bridge_path = runtime/'v130c_exact_v76_runtime_bundle_recovery/recovered_runtime/v126b_r5_models.py'
    os.environ.update(V126B_R5_BUILD_DIR=str(build), WRSG_BASE_DIR=str(rq3/'data/initial/hgt_runtime/base'),
        V126B_R5_OUTPUT_DIR=str(run/'runtime'), V126B_R5_DEVICE=device,
        V148A_R1_ROOT=str(run/'structural_runtime'), FAIR_CODE_CANDIDATE_ONLY='1')
    sys.path.insert(0, str(bridge_path.parent))
    bridge = load('revision_graph_bridge', bridge_path).ExactV76Bridge()
    bridge.restore()
    e1 = load('e1_graph_contract', release/'experiments/review_e1/experiment.py')
    return bridge, e1


def prepare_payload(bridge, e1, raw):
    import torch
    canonical = bridge.canonical_input(dict(sample_id='candidate', question=raw['problem_text'],
        answer=raw['candidate_code'], language=raw['language'], reference='',
        public_tests=raw['public_tests'], time_limit=raw.get('time_limit'), memory_limit=raw.get('memory_limit')))
    graph = bridge.builder.build_graph_from_model_input(canonical, bridge.profile_feature_names)
    payload = bridge.v100a.exact_prepare_graph(bridge.trainer, graph, bridge.graph_spec,
                                             bridge.runtime_mode, bridge.profile_mode)
    return e1.isolate(payload, torch)
