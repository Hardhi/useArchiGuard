"""Shared, candidate-only graph contract for training and inference."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import sys
from collections import Counter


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


def validate_clean_route_inputs(rows):
    """Validate only target-free benchmark inputs and preserve the frozen split."""
    if not rows:
        raise ValueError('Clean-HRSG route inputs are empty')
    forbidden = {
        'gold', 'gold_label', 'gold_score', 'gold_scores', 'ground_truth',
        'ground_truth_score', 'ground_truth_scores', 'label', 'labels',
        'target', 'target_score', 'target_scores',
    }
    split_counts = Counter()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Clean-HRSG route row must be an object')
        split = row.get('split')
        if split not in {'development', 'evaluation'}:
            raise ValueError('Clean-HRSG route input has an unknown or missing split')
        split_counts[split] += 1
        items = row.get('items')
        if not isinstance(items, list) or not items or any(not isinstance(item, dict) for item in items):
            raise ValueError('Clean-HRSG route score items are missing or malformed')
        row_keys = set(row)
        item_keys = {key for item in items for key in item}
        if forbidden & (row_keys | item_keys):
            raise ValueError('Clean-HRSG route input contains target/label fields')
    return dict(sorted(split_counts.items()))


def checkpoint_graph_spec(graph_spec):
    """Convert the restored runtime graph spec to the checkpoint JSON schema.

    The runtime represents each edge as a 3-tuple and uses tuple keys in
    ``edge_to_name``; the training checkpoint serializes those same edges as
    ``source|relation|target`` strings.  Normalize only this representation
    difference, then compare the complete schema at the call site.
    """
    required = (
        'node_types', 'node_dims', 'edge_types', 'num_edge_types',
        'edge_to_name', 'dropped_suspicious_node_keys',
    )
    missing = [name for name in required if not hasattr(graph_spec, name)]
    if missing:
        raise ValueError('Restored graph spec is missing fields: ' + ','.join(missing))

    def edge_name(edge):
        if not isinstance(edge, (tuple, list)) or len(edge) != 3:
            raise ValueError('Graph edge must contain exactly source, relation, and target')
        parts = tuple(str(part) for part in edge)
        if any('|' in part for part in parts):
            raise ValueError('Graph edge component contains the checkpoint separator')
        return '|'.join(parts)

    edge_types = [edge_name(edge) for edge in graph_spec.edge_types]
    if len(edge_types) != len(set(edge_types)):
        raise ValueError('Restored graph spec contains duplicate edges')
    edge_to_name = {
        edge_name(edge): name for edge, name in graph_spec.edge_to_name.items()
    }
    if len(edge_to_name) != len(graph_spec.edge_to_name):
        raise ValueError('Restored graph spec contains duplicate normalized edge keys')
    if set(edge_to_name) != set(edge_types):
        raise ValueError('Graph edge-name mapping does not cover the edge list exactly')
    if type(graph_spec.num_edge_types) is not int or graph_spec.num_edge_types != len(edge_types):
        raise ValueError('Graph edge count does not match its edge list')

    node_types = list(graph_spec.node_types)
    node_dims = dict(graph_spec.node_dims)
    if len(node_types) != len(set(node_types)) or set(node_dims) != set(node_types):
        raise ValueError('Graph node types and dimensions do not match exactly')

    return {
        'node_types': node_types,
        'node_dims': node_dims,
        'edge_types': edge_types,
        'num_edge_types': graph_spec.num_edge_types,
        'edge_to_name': edge_to_name,
        'dropped_suspicious_node_keys': list(graph_spec.dropped_suspicious_node_keys),
    }


def setup_bridge(release, run, device='cuda:0'):
    rq3 = release/'experiments/rq3_routing'
    build = rq3/'data/initial/hgt_runtime/build'
    runtime = next((rq3/'data/initial/experiments').glob('V133C*/runtime'))
    bridge_path = runtime/'v130c_exact_v76_runtime_bundle_recovery/recovered_runtime/v126b_r5_models.py'
    os.environ.update(V126B_R5_BUILD_DIR=str(build),
        V102A1_BUILD_DIR=str(build),
        V102A1_OUTPUT_DIR=str(run/'runtime'/'v102a1'),
        V102A1_RESUME='0',
        V102A1_DEVICE=device,
        WRSG_BASE_DIR=str(rq3/'data/initial/hgt_runtime/base'),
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
