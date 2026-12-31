"""E1: candidate-only input isolation with real frozen-HGT inference.

Run inside the supplied FAIR-Code server repository. This is an input-contract
experiment, not training, a fault-localization benchmark, or a scoring result.
Only the preparation process reads historical artifacts. The worker receives a
new allowlisted JSONL and rebuilds regions, model tensors and routing from code.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

MARKER = 'E1_FORBIDDEN_REFERENCE_CANARY_824719'
FORBIDDEN = ('reference', 'reference_code', 'reference_score', 'ground_truth',
             'oracle_regions', 'wrsg_ranking', 'hrsg_ranking', 'semantic_delta',
             'difference_summary', 'candidate_reference_correspondence', 'hidden_tests')
# Mixed channels are removed conservatively as well as explicit reference nodes.
# Fixed zero placeholders preserve the old checkpoint schema; this is NOT a
# newly trained candidate-only encoder or an architecture with these types deleted.
MIXED = {'evidence', 'fg_control', 'step5s_runtime_profile'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def write_rows(path, values):
    with Path(path).open('w', encoding='utf-8') as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def only_path(root, pattern):
    matches = sorted(root.glob(pattern))
    require(len(matches) == 1, f'Expected one resource matching {pattern}; found {len(matches)}')
    return matches[0]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def public_contract(value):
    """Preserve declared public tests; do not import stored execution outcomes."""
    require(isinstance(value, dict), 'Expected declared public-test dictionary')
    require(isinstance(value.get('is_assert'), bool), 'Missing public-test format')
    clean = {k: copy.deepcopy(value.get(k)) for k in ('input', 'output', 'is_assert')}
    # Tests here consist of strings or lists of strings, not arbitrary nested metadata.
    for key in ('input', 'output'):
        v = clean[key]
        require(v is None or isinstance(v, str) or
                (isinstance(v, list) and all(isinstance(x, str) for x in v)),
                f'Unsupported public-test {key} structure')
    return clean


def graph_tests(test):
    """Encode public assertions as conditions, not invented program stdout.

    These strings are graph features only. E1 does not execute the programs.
    """
    inputs = test['input']
    inputs = [] if inputs is None else inputs if isinstance(inputs, list) else [inputs]
    if test['is_assert']:
        return [{'input': f'PUBLIC ASSERTION:\n{x}',
                 'output': 'Required condition: this assertion completes without AssertionError.'}
                for x in inputs if x.strip()]
    outputs = test['output']
    outputs = [] if outputs is None else outputs if isinstance(outputs, list) else [outputs]
    require(len(inputs) == len(outputs), 'Public stdin/stdout lists have different lengths')
    return [{'input': i, 'output': o} for i, o in zip(inputs, outputs)]


def project(artifact, scoring, case_id):
    """Explicit allowlist: no denylist-based serialization of raw records."""
    items = [{k: item[k] for k in ('dimension', 'checklist', 'item_index')}
             for item in scoring['target_items']]
    require(all(isinstance(x['dimension'], str) and isinstance(x['checklist'], str)
                and isinstance(x['item_index'], int) for x in items), 'Invalid checklist')
    return dict(case_id=case_id, question=artifact['question'], code=artifact['code'],
                language=artifact['language'], public_test=public_contract(artifact['public_test']),
                items=items)


def poisoned(value):
    value = copy.deepcopy(value)
    for key in FORBIDDEN:
        value[key] = MARKER
    if isinstance(value.get('public_test'), dict):
        value['public_test']['reference_code'] = MARKER
    for item in value.get('target_items', []):
        item['reference_score'] = MARKER
    return value


def prepare(args):
    exp = args.release / 'experiments/rq3_routing/data/initial/experiments'
    artifact_path = only_path(exp, 'V148A*/preparation/code_artifacts_no_target.jsonl')
    case_path = only_path(exp, 'V150F_R2_2*/output/*router_cases.jsonl')
    scoring_path = only_path(exp, 'V148W*/preparation/four_dimension_scoring_inputs_no_target.jsonl')
    artifacts = read_rows(artifact_path)
    by_id = {r['source_id']: r for r in artifacts}
    require(len(by_id) == len(artifacts), 'Duplicate artifact IDs')
    cases = read_rows(case_path)
    cohort = sorted(r['source_id'] for r in cases)
    require(len(cohort) == len(set(cohort)), 'Duplicate cohort IDs')
    scoring = read_rows(scoring_path)
    score_map = {r['base_sample_id']: r for r in scoring}
    require(len(scoring) == len(score_map), 'Ambiguous scoring-input join')
    clean, binding, languages = [], [], Counter()
    for index, source_id in enumerate(cohort):
        art, score = by_id[source_id], score_map[source_id]
        require(art['question'] == score['question'], 'Task mismatch between artifacts and rubric')
        require(public_contract(art['public_test']) == public_contract(score['public_test']),
                'Public-test mismatch between artifacts and rubric')
        require(art['code'].strip(), 'Empty candidate')
        case_id = f'case_{index:05d}'
        row = project(art, score, case_id)
        require(row == project(poisoned(art), poisoned(score), case_id),
                'Forbidden metadata changes evaluator input')
        require(MARKER not in json.dumps(row), 'Canary reached clean input')
        graph_tests(row['public_test'])
        clean.append(row)
        binding.append({'case_id': case_id, 'source_id': source_id})
        languages[row['language']] += 1
    # Full cohort is frozen before optional sampling; selection never uses outcomes.
    write_rows(args.out / 'clean_inputs.jsonl', clean)
    write_rows(args.out / 'source_binding.jsonl', binding)
    write_json(args.out / 'preparation.json', {
        'artifact_rows_inspected': len(artifacts), 'cohort_rows': len(clean),
        'languages': dict(languages), 'projection_interventions_passed': len(clean),
        'projection_fields': sorted(clean[0]),
        'raw_artifact_fields': sorted(set().union(*(r.keys() for r in artifacts))),
        'historical_cohort_fields_not_used_as_features': sorted(set().union(*(r.keys() for r in cases)) - {'source_id'}),
        'historical_regions_reused': False, 'historical_routes_reused': False,
        'historical_cohort_membership_reused': True,
        'public_test_provenance_independently_verified': False,
        'source_text_semantic_leakage_independently_verified': False,
        'task_disjoint_training_overlap_audit_completed': False,
    })


def blocked_node(name):
    name = str(name).lower()
    return 'reference' in name or 'diff' in name or 'semantic_delta' in name or name in MIXED


def isolate(payload, torch):
    """Apply at the actual model boundary, after the legacy preprocessor."""
    payload = copy.deepcopy(payload)
    blocked = {k for k in payload['node_features'] if blocked_node(k)}
    for key in blocked:
        payload['node_features'][key] = torch.zeros_like(payload['node_features'][key])
    for key, value in payload['edge_index'].items():
        parts = key.split('|') if isinstance(key, str) else key
        require(len(parts) == 3, 'Unknown edge-key format')
        if parts[0] in blocked or parts[2] in blocked or any(
                x in str(parts[1]).lower() for x in ('reference', 'diff', 'correspond', 'contrast')):
            payload['edge_index'][key] = value[:, :0].clone()
    # Legacy global numeric channels may mix candidate/reference summaries.
    payload['numeric_features'] = torch.zeros_like(payload['numeric_features'])
    assert_isolated(payload, torch)
    return payload


def assert_isolated(payload, torch):
    for key, value in payload['node_features'].items():
        require(bool(torch.isfinite(value).all()), 'Nonfinite node feature')
        if blocked_node(key):
            require(not bool(torch.count_nonzero(value)), 'Forbidden graph channel is active')
    for key, value in payload['edge_index'].items():
        parts = key.split('|') if isinstance(key, str) else key
        if blocked_node(parts[0]) or blocked_node(parts[2]) or any(
                x in str(parts[1]).lower() for x in ('reference', 'diff', 'correspond', 'contrast')):
            require(value.shape[1] == 0, 'Forbidden graph edge is active')
    require(not bool(torch.count_nonzero(payload['numeric_features'])), 'Mixed numeric features active')


def worker(args):
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rq3 = args.release / 'experiments/rq3_routing'
    exp = rq3 / 'data/initial/experiments'
    build = rq3 / 'data/initial/hgt_runtime/build'
    runtime = only_path(exp, 'V133C*/runtime')
    bridge_path = runtime / 'v130c_exact_v76_runtime_bundle_recovery/recovered_runtime/v126b_r5_models.py'
    os.environ.update(V126B_R5_BUILD_DIR=str(build), WRSG_BASE_DIR=str(rq3 / 'data/initial/hgt_runtime/base'),
                      V126B_R5_OUTPUT_DIR=str(args.out / 'runtime'), V126B_R5_DEVICE=args.device,
                      V148A_R1_ROOT=str(args.out / 'structural_runtime'), FAIR_CODE_CANDIDATE_ONLY='1')
    sys.path.insert(0, str(bridge_path.parent))
    bridge = module('e1_bridge', bridge_path).ExactV76Bridge()
    bridge.restore()
    bridge.model.eval()
    routing = module('e1_regions', only_path(exp, 'V148A*/runtime/v148a_r1_*.py'))
    masking = module('e1_masking', runtime / 'v130a_base.py')
    # After checkpoint restore, deny all historical JSON/JSONL/PT dataset reads.
    # Python runtime sources remain available. This is an auditable application
    # boundary, not an OS-level sandbox for adversarial native extensions.
    reads = Counter()
    def audit_open(event, values):
        if event != 'open' or not isinstance(values[0], (str, bytes)):
            return
        path = Path(os.fsdecode(values[0])).resolve()
        mode = values[1]
        is_read = mode is None or 'r' in mode or '+' in mode
        if is_read and path.is_relative_to(exp) and path.suffix.lower() not in ('.py', '.pyc'):
            raise PermissionError('E1 worker attempted to read historical data')
        if is_read and path.is_relative_to(args.out):
            require(path.name != 'source_binding.jsonl', 'Worker opened private source join')
            reads[path.name] += 1
    sys.addaudithook(audit_open)
    cohort = read_rows(args.out / 'clean_inputs.jsonl')
    if args.limit:
        cohort = random.Random(args.seed).sample(cohort, min(args.limit, len(cohort)))
    unsupported = [r['case_id'] for r in cohort if r['language'] not in bridge.SUPPORTED_LANGUAGES]
    require(not unsupported, f'Unsupported HGT languages in {len(unsupported)} cases; no silent exclusion')
    head = bridge.v101a.locate_binary_head(bridge.model)
    captured = []
    calls = 0
    def capture(_m, inputs, output):
        captured.append((inputs[0].detach().float().cpu().clone(), output.detach().float().cpu().clone()))
    hook = head.register_forward_hook(capture)

    def forward(payload):
        nonlocal calls
        captured.clear()
        assert_isolated(payload, torch)
        with torch.inference_mode():
            bridge.model([bridge.v101a.move_to_device(copy.deepcopy(payload), bridge.device)])
        require(len(captured) == 1, 'Expected one real HGT head invocation')
        emb, logits = captured[0]
        require(emb.shape == (1, 128) and logits.shape == (1, 2), 'Unexpected output dimensions')
        require(bool(torch.isfinite(emb).all() and torch.isfinite(logits).all()), 'Nonfinite inference')
        calls += 1
        return emb, logits

    def build_payload(row, code):
        tests = graph_tests(row['public_test'])
        raw = dict(sample_id=row['case_id'], answer=code, question=row['question'],
                   language=row['language'], reference='', public_tests=tests)
        canon = bridge.canonical_input(raw)
        retained = min(len(tests), bridge.builder.MAX_TESTS)
        require(len(canon['public_tests']) == retained, 'Declared public tests disappeared')
        graph = bridge.builder.build_graph_from_model_input(canon, bridge.profile_feature_names)
        payload = bridge.v100a.exact_prepare_graph(bridge.trainer, graph, bridge.graph_spec,
                                                 bridge.runtime_mode, bridge.profile_mode)
        return isolate(payload, torch), len(tests), retained

    rows_out, routes_out = [], []
    started = time.perf_counter()
    try:
        for index, row in enumerate(cohort, 1):
            start = time.perf_counter()
            payload, declared, retained = build_payload(row, row['code'])
            full = forward(payload)
            # Inject at the actual tensor boundary. A nonzero intervention must
            # be observed before removal, and must not change candidate channels.
            attacked = copy.deepcopy(payload)
            changed = 0
            for key, tensor in attacked['node_features'].items():
                if blocked_node(key) and tensor.numel():
                    tensor.fill_(137.0)
                    changed += tensor.numel()
            attacked['numeric_features'].fill_(137.0)
            require(changed > 0, 'Vacuous tensor intervention')
            isolated_again = isolate(attacked, torch)
            for key, tensor in payload['node_features'].items():
                require(torch.equal(tensor, isolated_again['node_features'][key]), 'Input changed after intervention')
            cf = forward(isolated_again)
            max_delta = max(float((a-b).abs().max()) for a, b in zip(full, cf))
            # CUDA scatter reductions can differ in rounding order. The input
            # tensors must agree exactly; outputs use this predeclared tolerance.
            require(all(torch.allclose(a, b, atol=1e-5, rtol=1e-5) for a, b in zip(full, cf)),
                    'Forbidden-channel intervention changed model output')
            # Reject a nonempty reference at the bridge before graph construction.
            try:
                bridge.canonical_input(dict(sample_id=row['case_id'], answer=row['code'],
                    question=row['question'], language=row['language'], reference=MARKER, public_tests=[]))
            except RuntimeError as exc:
                require('non-empty reference' in str(exc), 'Unexpected reference-guard exception')
            else:
                raise ValueError('Reference-code guard did not reject canary')
            structure = routing.structural_wrsg(row['code'], row['case_id'], row['language'])
            regions = structure['regions']
            require(regions, 'No candidate regions')
            changed_candidate_tensors = 0
            for region in regions:
                region['indentation'] = row['code'].splitlines()[region['start_line']-1][:
                    len(row['code'].splitlines()[region['start_line']-1])-
                    len(row['code'].splitlines()[region['start_line']-1].lstrip())]
                masked_code = masking.neutralize(row['code'], region, language=row['language'])
                require(masked_code != row['code'], 'Region intervention did not change code')
                masked_payload, _, _ = build_payload(row, masked_code)
                changed_candidate_tensors += int(any(not torch.equal(t, masked_payload['node_features'][k])
                    for k, t in payload['node_features'].items() if not blocked_node(k)))
                masked = forward(masked_payload)
                region['v76_embedding_l2'] = float(torch.linalg.vector_norm(full[0]-masked[0]))
                region['v76_logit_l2'] = float(torch.linalg.vector_norm(full[1]-masked[1]))
                region['v76_margin_delta'] = abs(float((full[1][0,1]-full[1][0,0]) -
                                                       (masked[1][0,1]-masked[1][0,0])))
                region['v76_combined'] = sum(region[k] for k in
                    ('v76_embedding_l2', 'v76_logit_l2', 'v76_margin_delta'))
            routes = routing.obligation_routes(row['case_id'], row['question'], regions, True)
            routes_out.append(dict(case_id=row['case_id'], routes=routes,
                verified_program_evidence=False, experiment='E1_SCHEMA_COMPATIBLE_CANDIDATE_ONLY'))
            rows_out.append(dict(case_id=row['case_id'], language=row['language'],
                declared_public_checks=declared, graph_public_checks=retained,
                graph_public_checks_truncated=declared-retained,
                new_region_n=len(regions), tensor_intervention_elements=changed,
                positive_control_changed_graphs=changed_candidate_tensors,
                max_output_delta=max_delta, embedding=full[0][0].tolist(), logits=full[1][0].tolist(),
                latency_seconds=time.perf_counter()-start, reference_guard_passed=True))
            if index % 10 == 0 or index == len(cohort):
                print(json.dumps({'completed': index, 'total': len(cohort), 'real_forward_calls': calls,
                                  'elapsed_seconds': round(time.perf_counter()-started, 1)}), flush=True)
    finally:
        hook.remove()
    require(sum(r['positive_control_changed_graphs'] for r in rows_out) > 0,
            'Positive controls failed: changing candidate code never changes model inputs')
    # Write only completed experiment results. No fallback to archived predictions.
    write_rows(args.out / 'case_results.jsonl', rows_out)
    write_rows(args.out / 'fresh_routes.jsonl', routes_out)
    report = dict(status='E1_INPUT_ISOLATION_PASS', evaluated_cases=len(rows_out),
        full_cohort_run=args.limit == 0, real_hgt_forward_calls=calls,
        fresh_regions=sum(r['new_region_n'] for r in rows_out),
        positive_control_changed_graphs=sum(r['positive_control_changed_graphs'] for r in rows_out),
        declared_public_checks=sum(r['declared_public_checks'] for r in rows_out),
        graph_public_checks=sum(r['graph_public_checks'] for r in rows_out),
        max_counterfactual_output_delta=max(r['max_output_delta'] for r in rows_out),
        counterfactual_atol=1e-5, counterfactual_rtol=1e-5,
        reference_guard_passed=all(r['reference_guard_passed'] for r in rows_out),
        worker_output_directory_reads=dict(reads), forbidden_graph_channels='zeroed and disconnected',
        public_tests_executed=False, scorer_inference_executed=False, pcr_admission_executed=False,
        checkpoint_retrained=False, original_table4_reproduced=False,
        source_text_semantic_leakage_independently_verified=False,
        public_check_catalog_provenance_verified=False,
        gpu=torch.cuda.get_device_name(bridge.device) if bridge.device.type == 'cuda' else 'CPU',
        torch_version=torch.__version__, seed=args.seed,
        elapsed_seconds=time.perf_counter()-started,
        interpretation='Input-isolation diagnostic using old frozen weights and zero placeholders; not a performance claim.')
    write_json(args.out / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='0: entire 1314-case cohort; otherwise seeded subset')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.release, args.out = args.release.resolve(), args.out.resolve()
    require(args.limit >= 0, 'limit must be >= 0')
    if args.worker:
        worker(args)
    else:
        require(not args.out.exists(), 'Choose a new output directory; existing experiments are not overwritten')
        args.out.mkdir(parents=True)
        prepare(args)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', '--release', str(args.release),
                        '--out', str(args.out), '--limit', str(args.limit), '--seed', str(args.seed),
                        '--device', args.device], check=True)


if __name__ == '__main__':
    main()
