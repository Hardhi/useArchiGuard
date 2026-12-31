"""Run a label-free format and evidence-trace audit for the frozen scorer."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from common import write_json
from llama_backend import Llama, SCORE_PROTOCOL
from run_main import (compact_evidence, model_manifest_sha256, score,
                      seal_evidence_reference, sha256_file)
from runtime_support import score_item_identity


def canonical_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def load_rubric(release):
    paths = sorted((Path(release) / 'experiments/rq3_routing/data/initial/experiments').glob(
        'V148W*/model/codecriticbench_selected_dimension_contract.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected one frozen CodeCriticBench rubric, found {len(paths)}')
    raw = paths[0].read_bytes()
    return json.loads(raw.decode('utf-8')), hashlib.sha256(raw).hexdigest(), paths[0]


def build_fixtures(rubric_sha256):
    public_tests = {
        'is_assert': True,
        'input': ['assert is_even(2) is True'],
        'language': 'python',
    }
    items = [
        {
            'item_index': 0,
            'dimension': 'Correctness Verification',
            'checklist': 'Does the implementation return True exactly for even integers?',
        },
        {
            'item_index': 1,
            'dimension': 'Maintainability',
            'checklist': 'Is the implementation organized clearly and easy to maintain?',
        },
    ]
    row = {
        'case_id': 'synthetic-scorer-audit-v1',
        'sample_id': 'synthetic-scorer-audit-v1',
        'language': 'python',
        'question': 'Implement is_even(n), returning True exactly when integer n is even.',
        'code': 'def is_even(n):\n    return n % 2 == 1\n',
        'public_test': public_tests,
        'public_tests': public_tests,
    }
    fact_payload = {
        'schema': 'fair-code-immutable-fact-v1',
        'sample_id': row['sample_id'],
        'language': row['language'],
        'question': row['question'],
        'answer': row['code'],
        'public_tests': public_tests,
        'score_items': items,
        'rubric_sha256': rubric_sha256,
    }
    row['fact_package_sha256'] = canonical_sha256(fact_payload)
    return row, items


def audit_case(model, row, item, rubric, evidence, score_item_id, scope):
    model.events.clear()
    result = score(model, row, item, rubric, evidence, score_item_id, scope)
    messages = result.get('messages') or []
    validation_errors = []
    try:
        user_payload = json.loads(messages[1]['content']) if len(messages) > 1 else {}
    except (IndexError, json.JSONDecodeError):
        user_payload = {}
        validation_errors.append('SCORER_USER_PAYLOAD_MISSING_OR_INVALID_JSON')
    if user_payload.get('fact_package_sha256') != row['fact_package_sha256']:
        validation_errors.append('SCORER_PROMPT_FACT_PACKAGE_HASH_MISMATCH')
    if user_payload.get('score_item_id') != score_item_id:
        validation_errors.append('SCORER_PROMPT_SCORE_ITEM_BINDING_MISMATCH')
    primary_score = result.get('primary_score')
    if type(primary_score) is not int or not 1 <= primary_score <= 10:
        validation_errors.append('SCORER_RETURNED_NO_VALID_PRIMARY_RUBRIC_SCORE')
    if result.get('score') != primary_score or result.get('final_score') != primary_score:
        validation_errors.append('PRIMARY_RUBRIC_SCORE_WAS_CHANGED_OR_WITHHELD')
    raw_score_output = next((event.get('raw') for event in result.get('attempts', [])
                             if isinstance(event, dict) and isinstance(event.get('raw'), str)), None)
    expected_output_keys = (
        {'score', 'reason', 'evidence_relation'} if evidence is not None
        else {'score', 'reason'}
    )
    try:
        parsed_output = json.loads(raw_score_output) if raw_score_output is not None else None
    except json.JSONDecodeError:
        parsed_output = None
    if not isinstance(parsed_output, dict) or set(parsed_output) != expected_output_keys:
        validation_errors.append('SCORER_OUTPUT_SCHEMA_DOES_NOT_MATCH_EVIDENCE_MODE')
    expected_refs = [result['evidence_ref']] if evidence is not None else []
    observed_refs = [entry.get('evidence_ref')
                     for entry in result.get('evidence_assessments', [])]
    if sorted(observed_refs) != sorted(expected_refs):
        validation_errors.append('SCORER_EVIDENCE_REFERENCE_SET_MISMATCH')
    return {
        'valid': not validation_errors,
        'validation_errors': validation_errors,
        'score_item_id': score_item_id,
        'dimension': item['dimension'],
        'evidence_scope': scope,
        'fact_package_sha256': row['fact_package_sha256'],
        'prompt_sha256': canonical_sha256(messages),
        'adjudicator_prompt_sha256': canonical_sha256(
            result.get('adjudication_messages') or []),
        'primary_score': result.get('primary_score'),
        'score': result.get('score'),
        'final_score': result.get('final_score'),
        'score_status': result.get('score_status'),
        'diagnostic_flags': result.get('diagnostic_flags', []),
        'primary_reason': result.get('primary_reason'),
        'primary_output_keys': sorted(parsed_output) if isinstance(parsed_output, dict) else None,
        'primary_output_has_evidence_relation': (
            'evidence_relation' in parsed_output if isinstance(parsed_output, dict) else None),
        'final_reason': result.get('reason'),
        'evidence_ref': result.get('evidence_ref'),
        'evidence_assessments': result.get('evidence_assessments', []),
        'adjudication_trigger': result.get('adjudication_trigger'),
        'adjudication_status': result.get('adjudication_status'),
        'adjudication_model_calls': result.get('adjudication_model_calls'),
        'evidence_relation_conflict': result.get('evidence_relation_conflict'),
        'top_anchor_with_relevant_evidence': result.get(
            'top_anchor_with_relevant_evidence'),
        'conflict_resolution_status': result.get('conflict_resolution_status'),
        'unresolved_conflict': result.get('unresolved_conflict'),
        'model_calls': result.get('model_calls'),
        'primary_attempts': result.get('attempts', []),
        'adjudication_attempts': result.get('adjudication_attempts', []),
        'model_events': list(model.events),
    }


class FixedResponseModel:
    """Deterministic, zero-inference responses for a control-flow audit only."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.events = []
        self.prompts = []

    def encode(self, messages, reserve=1):
        self.prompts.append(copy.deepcopy(messages))
        return None

    def generate(self, messages, max_new_tokens=420, **kwargs):
        if not self.responses:
            raise ValueError('FixedResponseModel response queue exhausted')
        raw = self.responses.pop(0)
        event = {'model_calls': 0, 'generated_tokens': 0, 'simulated': True}
        self.events.append(event)
        return raw, event


def audit_relation_conflict_control_flow(row, item, rubric, evidence, score_item_id):
    prepared = compact_evidence(copy.deepcopy(evidence))
    prepared = dict(prepared)
    prepared['evidence_scope'] = 'EXACT_SCORE_ITEM_ONLY'
    prepared['score_item_id'] = score_item_id
    evidence_ref = seal_evidence_reference(prepared)
    relevant_assessment = [{
        'evidence_ref': evidence_ref,
        'relation': 'RELEVANT_TO_CHECKLIST',
        'rationale': 'The reproduced counterexample directly bears on the requested item.',
    }]
    irrelevant_assessment = [{
        'evidence_ref': evidence_ref,
        'relation': 'NOT_RELEVANT_TO_CHECKLIST',
        'rationale': 'The test outcome does not establish this exact checklist item.',
    }]

    def run_case(primary_score, primary_assessment):
        relation = primary_assessment[0]['relation']
        responses = [json.dumps({
            'score': primary_score,
            'reason': 'Primary rubric score; preserve it and record any evidence dispute.',
            'evidence_relation': relation,
        })]
        # The unused second response makes accidental score rerating observable.
        responses.append(json.dumps({
            'score': 2,
            'reason': 'UNEXPECTED_SECOND_SCORE_CALL',
            'evidence_relation': 'RELEVANT_TO_CHECKLIST',
        }))
        model = FixedResponseModel(responses)
        result = score(
            model, row, item, rubric, evidence, score_item_id,
            evidence_scope='EXACT_SCORE_ITEM_ONLY')
        return model, result

    conflict_model, conflict_result = run_case(10, irrelevant_assessment)
    low_conflict_model, low_conflict_result = run_case(3, irrelevant_assessment)
    concordant_model, concordant_result = run_case(10, relevant_assessment)
    checks = {
        'top_score_relation_disagreement_is_flagged_without_score_change': (
            conflict_result.get('final_score') == 10
            and conflict_result.get('score') == 10
            and conflict_result.get('primary_score') == 10
            and conflict_result.get('evidence_relation_conflict') is True
            and conflict_result.get('unresolved_conflict') is True
            and 'SCORER_CROSS_REVIEW_RELEVANCE_DISAGREEMENT'
                in conflict_result.get('diagnostic_flags', [])
            and conflict_result.get('score_status') == 'PRIMARY_RUBRIC_SCORE'
            and conflict_result.get('conflict_resolution_status') ==
                'DIAGNOSTIC_FLAGS_ONLY'),
        'low_score_relation_disagreement_is_flagged_without_score_change': (
            low_conflict_result.get('final_score') == 3
            and low_conflict_result.get('score') == 3
            and low_conflict_result.get('primary_score') == 3
            and low_conflict_result.get('evidence_relation_conflict') is True
            and 'SCORER_CROSS_REVIEW_RELEVANCE_DISAGREEMENT'
                in low_conflict_result.get('diagnostic_flags', [])
            and low_conflict_result.get('adjudication_trigger') is None),
        'concordant_score_10_with_relevant_evidence_is_preserved_and_flagged': (
            concordant_result.get('final_score') == 10
            and concordant_result.get('score') == 10
            and concordant_result.get('primary_score') == 10
            and 'SCORE_10_WITH_RELEVANT_VERIFIED_ITEM_EVIDENCE'
                in concordant_result.get('diagnostic_flags', [])
            and concordant_result.get('adjudication_trigger') is None
            and concordant_result.get('model_calls') == 1
            and concordant_result.get('evidence_relation_conflict') is False),
        'relation_conflicts_do_not_trigger_a_second_score_call': (
            conflict_result.get('model_calls') == 1
            and low_conflict_result.get('model_calls') == 1
            and concordant_result.get('model_calls') == 1
            and len(conflict_model.events) == 1
            and len(low_conflict_model.events) == 1
            and len(concordant_model.events) == 1
            and len(conflict_model.responses) == 1
            and len(low_conflict_model.responses) == 1
            and len(concordant_model.responses) == 1),
    }
    return {
        'valid': all(checks.values()),
        'checks': checks,
        'scenarios': {
            'relevance_conflict_at_10_flagged_without_score_change': {
                'primary_score': conflict_result.get('primary_score'),
                'final_score': conflict_result.get('final_score'),
                'conflict_flag': conflict_result.get('evidence_relation_conflict'),
                'diagnostic_flags': conflict_result.get('diagnostic_flags'),
                'status': conflict_result.get('conflict_resolution_status'),
            },
            'relevance_conflict_at_3_flagged_without_score_change': {
                'primary_score': low_conflict_result.get('primary_score'),
                'final_score': low_conflict_result.get('final_score'),
                'conflict_flag': low_conflict_result.get('evidence_relation_conflict'),
                'diagnostic_flags': low_conflict_result.get('diagnostic_flags'),
                'status': low_conflict_result.get('conflict_resolution_status'),
            },
            'concordant_relevant_evidence_at_10_preserved_and_flagged': {
                'final_score': concordant_result.get('final_score'),
                'conflict_flag': concordant_result.get('evidence_relation_conflict'),
                'diagnostic_flags': concordant_result.get('diagnostic_flags'),
                'model_calls': concordant_result.get('model_calls'),
            },
        },
        'actual_model_calls': 0,
        'labels_read': False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f'Audit output already exists: {args.out}')

    rubric, rubric_sha256, rubric_path = load_rubric(args.release)
    model_path = args.model.resolve()
    model_sha256 = model_manifest_sha256(model_path)
    row, items = build_fixtures(rubric_sha256)
    audit = {
        'schema': 'fair-code-scorer-audit-v4',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'RUNNING',
        'scorer': SCORE_PROTOCOL,
        'scorer_model_path': str(model_path),
        'scorer_model_manifest_sha256': model_sha256,
        'rubric_path': str(rubric_path.resolve()),
        'rubric_sha256': rubric_sha256,
        'scorer_source_sha256': {
            name: sha256_file(Path(__file__).resolve().parent / name)
            for name in ('run_main.py', 'runtime_support.py', 'llama_backend.py',
                         'common.py', 'audit_scorer.py', 'review_v12.py',
                         'score_contract.py')
        },
        'fact_package_sha256': row['fact_package_sha256'],
        'targets_read': False,
        'audit_scope': 'BINDING_SCHEMA_SCORE_RANGE_EVIDENCE_TRACE_AND_NON_GATING_DIAGNOSTICS',
        'accuracy_claim': False,
        'cases': [],
    }
    try:
        model = Llama(str(model_path))
        cv_item = items[0]
        cv_id = score_item_identity(row['sample_id'], cv_item)
        case = audit_case(model, row, cv_item, rubric, None, cv_id, 'NONE')
        audit['cases'].append(case)
        if not case['valid']:
            raise ValueError(case['validation_errors'][0])

        counterexample = {
            'evidence_status': 'MODEL_CONFIRMED_ITEM_RELEVANCE_DOUBLE_REPLAY',
            'sample_id': row['sample_id'],
            'fact_package_sha256': row['fact_package_sha256'],
            'artifact_sha256': hashlib.sha256(row['code'].encode('utf-8')).hexdigest(),
            'score_item_id': cv_id,
            'candidate_ref': 'AUDIT_C1',
            'test_ref': 'synthetic-public-test-ref-v1',
            'public_assertion': 'assert is_even(2) is True',
            'observed_failure': 'returned False; expected True',
            'execution_signature': 'audit-double-run-identical-failure',
            'both_runs_executed': True,
            'reproduced': True,
            'path_ref': 'is_even:return-expression',
            'path_quote': 'return n % 2 == 1',
            'path_quote_absolute_lines': [2],
            'path_covered_both_runs': True,
            'execution_record_sha256': 'a' * 64,
            'item_relevance_review': {
                'status': 'RELEVANT',
                'reason': 'The assertion directly tests the checklist behavior.',
                'review_mode': 'AUDIT_FIXTURE',
            },
        }
        evidence = {
            'evidence_status': 'VERIFIED_ITEM_BOUND_COUNTEREXAMPLE',
            'score_item_id': cv_id,
            'counterexamples': [counterexample],
        }
        evidence_case = audit_case(
            model, row, cv_item, rubric, evidence, cv_id, 'EXACT_SCORE_ITEM_ONLY')
        audit['cases'].append(evidence_case)
        if not evidence_case['valid']:
            raise ValueError(evidence_case['validation_errors'][0])
        relation = (evidence_case.get('evidence_assessments') or [{}])[0].get('relation')
        if (evidence_case.get('score') != evidence_case.get('primary_score')
                or evidence_case.get('final_score') != evidence_case.get('primary_score')
                or evidence_case.get('adjudication_trigger') is not None
                or evidence_case.get('adjudication_model_calls') != 0):
            raise ValueError('EVIDENCE_DIAGNOSTICS_CHANGED_OR_WITHHELD_PRIMARY_SCORE')
        if evidence_case.get('diagnostic_flags') is None:
            raise ValueError('EVIDENCE_DIAGNOSTIC_FLAGS_MISSING')
        control_flow = audit_relation_conflict_control_flow(
            row, cv_item, rubric, evidence, cv_id)
        audit['controller_logic_checks'] = [control_flow]
        if not control_flow['valid']:
            failed_checks = [name for name, passed in control_flow['checks'].items() if not passed]
            raise ValueError('RELATION_CONFLICT_CONTROL_FLOW_FAILED: ' + ','.join(failed_checks))

        maint_item = items[1]
        maint_id = score_item_identity(row['sample_id'], maint_item)
        case = audit_case(model, row, maint_item, rubric, None, maint_id, 'NONE')
        audit['cases'].append(case)
        if not case['valid']:
            raise ValueError(case['validation_errors'][0])
        audit['status'] = 'PASSED'
        audit['audit_interpretation'] = (
            'Actual-model cases check binding, schema, full score range, and evidence references. '
            'A separate zero-inference fixed-response control-flow audit verifies that scorer/reviewer '
            'relevance disagreement and a score of 10 with relevant verified evidence are recorded '
            'as diagnostic flags only. The complete primary rubric score remains the experimental '
            'outcome; no score cap, abstention, automatic downgrade, or second score call is triggered. '
            'Neither part measures score accuracy or proves that the model follows the rubric.')
    except Exception as error:
        audit['status'] = 'FAILED'
        audit['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_json(args.out, audit)
    print(json.dumps({
        'status': audit['status'],
        'scorer': audit['scorer'],
        'model_manifest_sha256': audit['scorer_model_manifest_sha256'],
        'case_n': len(audit['cases']),
        'targets_read': audit['targets_read'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
