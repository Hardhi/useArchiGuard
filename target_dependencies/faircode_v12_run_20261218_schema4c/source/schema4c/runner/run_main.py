"""New, independently executed reviews and native scoring; no test labels read."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
import time
import torch
from common import read_rows, write_json
from llama_backend import (Llama, native_score_messages, parse_native_score,
    SCORE_PROTOCOL, SCORE_TOKEN_BUDGET)
from runtime_support import (runtime, input_row, envelope, review, standardize,
    score_item_identity, bind_public_assertions, rule_only_evidence,
    verified_item_evidence)
from score_contract import validate_benchmark_row
from review_v12 import (MAX_REVIEW_INPUT_TOKENS, MAX_REVIEW_MODEL_CALLS,
                        MAX_REVIEW_OUTPUT_TOKENS, review_lead_selected_v12)


def conditions():
    yield ('Direct', 0, 'none', 'DIRECT')
    # This control is deliberately independent of HRSG routing: it gives the
    # scorer deterministic public-test outcomes without a Lead or Reviewer.
    yield ('Agentless-Rule-Only', 0, 'none', 'RULE_ONLY')
    yield ('Evidence-Gated Single-Agent', 1, 'HRSG-K5', 'EVIDENCE_GATED')
    yield ('Evidence-Gated Lead-Selected Multi-Agent', 5, 'HRSG-K5', 'EVIDENCE_GATED')
    yield ('Non-Selective Matched-Count Reviewer', 5, 'HRSG-K5', 'NONSELECTIVE_MATCHED')
    yield ('Lead-Selected Raw-Feedback Replay', 5, 'HRSG-K5', 'RAW_FEEDBACK_REPLAY')
    # RQ3 routing ablations keep the Lead-selected controller fixed.
    for router in ('HRSG-K1', 'HRSG-K3', 'Random-K3', 'No-Routing'):
        yield ('Evidence-Gated Lead-Selected Multi-Agent', 5, router, 'EVIDENCE_GATED')


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_manifest_sha256(path):
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f'Scorer model directory does not exist: {root}')
    entries = []
    for file_path in sorted(p for p in root.rglob('*') if p.is_file()):
        entries.append({
            'path': file_path.relative_to(root).as_posix(),
            'size': file_path.stat().st_size,
            'sha256': sha256_file(file_path),
        })
    if not entries:
        raise ValueError(f'Scorer model directory is empty: {root}')
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def select_routes(value, route_record, router):
    if router in route_record['methods']:
        return route_record['methods'][router]
    result=copy.deepcopy(route_record['methods']['HRSG'])
    for obligation,record in result.items():
        if router.startswith('HRSG-K'):
            k=int(router.split('K',1)[1])
            regions=copy.deepcopy(route_record['rankings'][obligation]['ranked_regions'][:k])
        elif router=='No-Routing':
            regions=[dict(region_id='whole_program',start_line=1,
                end_line=len(value['code'].splitlines()),fragment=value['code'],
                kind='whole_program',node_type='program')]
        else:
            regions=copy.deepcopy(route_record['rankings'][obligation]['ranked_regions'])
            seed=int.from_bytes(hashlib.sha256((value['case_id']+obligation+'42').encode()).digest()[:8],'big')
            random.Random(seed).shuffle(regions)
            regions=regions[:3]
        for rank,region in enumerate(regions,1):
            region.update(routing_rank=rank,routing_score=1/rank,
                fragment_sha256=hashlib.sha256(region['fragment'].encode()).hexdigest(),
                fragment_hash_verified=True)
        record.update(regions=regions,route_backend=router)
    return result


def seal_evidence_reference(evidence):
    if evidence is None:
        return ''
    payload = {key: value for key, value in evidence.items()
               if key != 'evidence_ref'}
    reference = hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    ).encode()).hexdigest()
    evidence['evidence_ref'] = reference
    return reference


def score_item_advisory_observations(review_record, score_item_id):
    """Return only same-item Lead/Reviewer observations; never promote them to facts."""
    observations = []
    for turn in (review_record or {}).get('turns', []):
        if turn.get('score_item_id') != score_item_id:
            continue
        proposals = []
        for proposal in turn.get('proposals', []):
            proposals.append({
                'obligation_id': turn.get('obligation_id') or proposal.get('obligation_id'),
                'observation': proposal.get('observation'),
                'consequence': proposal.get('consequence'),
                'source': turn.get('actor'),
                'status': 'ADVISORY_NOT_FACT',
            })
        for response in turn.get('responses', []):
            proposals.append({
                'obligation_id': turn.get('obligation_id'),
                'observation': response.get('observation'),
                'consequence': response.get('response_type'),
                'source': turn.get('actor'),
                'status': 'ADVISORY_NOT_FACT',
            })
        if proposals:
            observations.append({
                'actor': turn.get('actor'),
                'turn_type': turn.get('turn_type'),
                'score_item_id': score_item_id,
                'proposals': proposals,
            })
    return observations


def raw_feedback_replay_evidence(review_record, score_item_id):
    """Build an unadmitted same-item evidence view from the frozen primary trace."""
    observations = score_item_advisory_observations(review_record, score_item_id)
    executions = []
    for execution in (review_record or {}).get('selective_executions', []):
        if execution.get('score_item_id') != score_item_id:
            continue
        result = execution.get('result') or {}
        executions.append({
            'candidate_ref': execution.get('candidate_ref'),
            'score_item_id': score_item_id,
            'test_ref': execution.get('test_ref'),
            'public_assertion': execution.get('public_assertion'),
            'observed_failure': result.get('observed_failure'),
            'first': result.get('first') or {},
            'second': result.get('second') or {},
        })
    if not observations and not executions:
        return None
    return {
        # This label describes the payload, not the experimental arm or a
        # Controller verdict. The scorer receives the evidence and its
        # unverified status, but no admission-state field.
        'evidence_status': 'RAW_PUBLIC_TEST_FEEDBACK',
        'score_item_id': score_item_id,
        'advisory_observations': observations,
        'raw_execution_feedback': executions,
    }


def raw_replay_source_cost(source_record):
    """Validate and return only the frozen work actually reused by raw replay."""
    if not isinstance(source_record, dict):
        raise ValueError('RAW_REPLAY_SOURCE_RECORD_MISSING')
    counts = {}
    for field in ('model_calls', 'review_model_calls', 'execution_calls', 'candidate_processes'):
        value = source_record.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f'RAW_REPLAY_SOURCE_LEDGER_INVALID:{field}')
        counts[field] = value
    if counts['review_model_calls'] > counts['model_calls']:
        raise ValueError('RAW_REPLAY_SOURCE_REVIEW_CALLS_EXCEED_MODEL_CALLS')
    callbacks = source_record.get('candidate_callback_events')
    if not isinstance(callbacks, list) or len(callbacks) != counts['execution_calls']:
        raise ValueError('RAW_REPLAY_SOURCE_CALLBACK_LEDGER_MISMATCH')
    executed = sum(int(event.get('executed') is True) for event in callbacks
                   if isinstance(event, dict))
    if len([event for event in callbacks if isinstance(event, dict)]) != len(callbacks):
        raise ValueError('RAW_REPLAY_SOURCE_CALLBACK_EVENT_INVALID')
    if executed != counts['candidate_processes']:
        raise ValueError('RAW_REPLAY_SOURCE_PROCESS_LEDGER_MISMATCH')
    return {
        'shared_source_model_calls': counts['review_model_calls'],
        'shared_source_review_model_calls': counts['review_model_calls'],
        'shared_source_score_model_calls_reused': 0,
        'shared_source_execution_calls': counts['execution_calls'],
        'shared_source_candidate_processes': counts['candidate_processes'],
    }


def score(model, row, item, rubric, evidence, score_item_id='', evidence_scope='NONE'):
    # Compact whole evidence records; never truncate the submitted task or code.
    # This policy is identical for all arms and its omissions are recorded.
    evidence = compact_evidence(evidence)
    if evidence is not None:
        evidence = dict(evidence)
        evidence['evidence_scope'] = evidence_scope
        if evidence_scope == 'EXACT_SCORE_ITEM_ONLY':
            evidence['score_item_id'] = score_item_id
    evidence_ref = seal_evidence_reference(evidence)
    def build_messages(current_evidence):
        current = native_score_messages(
            row, item, rubric, current_evidence, score_item_id=score_item_id)
        current[0]['content'] += (
            '\nIMMUTABLE FACT PACKAGE SHA-256: '
            + str(row.get('fact_package_sha256', 'MISSING'))
            + '. Score only the supplied official rubric item; this hash identifies the '
            'frozen task, code, public tests, score-item text, and rubric used for this call.'
        )
        if evidence_scope == 'EXACT_SCORE_ITEM_ONLY' and score_item_id:
            current[0]['content'] += (
                ' Reproducible evidence is structurally bound to score_item_id '
                + score_item_id + ', but its semantic relevance has not been pre-decided. '
                'Judge relevance only under this checklist item and the official dimension rubric. '
                'A public-test outcome is finite evidence, not proof of all behavior.'
            )
        elif evidence_scope == 'RAW_FEEDBACK_UNVERIFIED':
            current[0]['content'] += (
                ' The attached same-item reviewer observations and public-test outputs are raw '
                'and have not passed the Controller evidence-validation gate. Independently judge '
                'whether each observation is relevant under this checklist item and the official '
                'dimension rubric; a test failure alone is not proof of overall correctness.'
            )
        elif evidence_scope == 'PROGRAM_LEVEL_UNATTRIBUTED':
            current[0]['content'] += (
                ' The attached observations are program-level public-test results, '
                'not automatically attributed to this checklist item. Judge their relevance '
                'from the official rubric; do not transfer a failure to unrelated items.'
            )
        return current
    messages = build_messages(evidence)
    while evidence and (evidence.get('checks') or evidence.get('advisory_observations')
                        or evidence.get('counterexamples')):
        try:
            model.encode(messages,SCORE_TOKEN_BUDGET)
            break
        except ValueError:
            if evidence.get('advisory_observations'):
                evidence['advisory_observations'].pop(0)
                evidence['observations_omitted']+=1
            elif evidence.get('checks'):
                evidence['checks'].pop()
                evidence['checks_omitted_for_context']+=1
            elif (evidence_scope != 'EXACT_SCORE_ITEM_ONLY'
                  and len(evidence.get('counterexamples', [])) > 1):
                evidence['counterexamples'].pop()
                evidence['counterexamples_omitted_for_context']=evidence.get(
                    'counterexamples_omitted_for_context',0)+1
            else:
                return dict(score=None, primary_score=None, final_score=None,
                    reason='required_evidence_exceeds_scorer_context', attempts=[],
                    model_calls=0, primary_model_calls=0, adjudication_model_calls=0,
                    evidence_relation_conflict=False, adjudication_trigger=None,
                    adjudication_status='NOT_TRIGGERED_CONTEXT_GATE', messages=messages,
                    evidence_ref=evidence_ref)
            evidence_ref = seal_evidence_reference(evidence)
            messages=build_messages(evidence)
    try:
        model.encode(messages,SCORE_TOKEN_BUDGET)
    except ValueError:
        return dict(score=None, primary_score=None, final_score=None,
            reason='scorer_context_budget_exhausted', attempts=[],
            model_calls=0, primary_model_calls=0, adjudication_model_calls=0,
            evidence_relation_conflict=False, adjudication_trigger=None,
            adjudication_status='NOT_TRIGGERED_CONTEXT_GATE', messages=messages,
            evidence_ref=evidence_ref)
    attempts = []
    expected_refs = ([evidence['evidence_ref']]
                     if evidence and evidence.get('evidence_ref') else [])
    raw, event = model.generate(
        messages, SCORE_TOKEN_BUDGET, stop_on_native_score=True,
        native_score_has_evidence=bool(expected_refs))
    attempts.append(event)
    parsed = parse_native_score(raw, has_evidence=bool(expected_refs))
    if parsed is None:
        # Invalid or incomplete rubric traces remain missing; never synthesize a score.
        return dict(score=None, primary_score=None, final_score=None,
                    reason='invalid_or_incomplete_primary_score_trace', attempts=attempts,
                    model_calls=1, primary_model_calls=1, adjudication_model_calls=0,
                    evidence_relation_conflict=False, adjudication_trigger=None,
                    adjudication_status='NOT_TRIGGERED_PRIMARY_INVALID', messages=messages,
                    evidence_ref=evidence_ref)

    primary_score = parsed['score']
    primary_reason = parsed['reason']
    assessments = ([{
        'evidence_ref': expected_refs[0],
        'relation': parsed['evidence_relation'],
        'rationale': primary_reason,
    }] if expected_refs else [])
    expected_relation = 'RELEVANT_TO_CHECKLIST'
    exact_ref = expected_refs[0] if expected_refs else None
    cross_reviews = (evidence or {}).get('counterexamples', [])
    cross_review_relevant = bool(cross_reviews) and all(
        (entry.get('item_relevance_review') or {}).get('status') == 'RELEVANT'
        for entry in cross_reviews
    )
    scorer_relation = parsed.get('evidence_relation') if exact_ref else None
    relation_conflict = bool(
        evidence_scope == 'EXACT_SCORE_ITEM_ONLY' and exact_ref
        and cross_review_relevant and scorer_relation != expected_relation
    )
    top_anchor_with_relevant_evidence = bool(
        evidence_scope == 'EXACT_SCORE_ITEM_ONLY' and exact_ref
        and primary_score == 10
        and scorer_relation == expected_relation
    )
    scorer_relevance_unresolved_or_rejected = bool(
        evidence_scope == 'EXACT_SCORE_ITEM_ONLY' and exact_ref
        and scorer_relation in {'NOT_RELEVANT_TO_CHECKLIST', 'UNRESOLVED'}
    )

    # Controller diagnostics never gate, replace, or withhold a rubric score.
    # Keep all valid primary scores in the outcome so MAE is not conditional on
    # the Controller's own evidence or score-triggered selection rule.
    diagnostic_flags = []
    if relation_conflict:
        diagnostic_flags.append('SCORER_CROSS_REVIEW_RELEVANCE_DISAGREEMENT')
    if scorer_relevance_unresolved_or_rejected:
        diagnostic_flags.append('SCORER_DID_NOT_ADMIT_EVIDENCE_FOR_THIS_CHECKLIST')
    if top_anchor_with_relevant_evidence:
        diagnostic_flags.append('SCORE_10_WITH_RELEVANT_VERIFIED_ITEM_EVIDENCE')
    final_score = primary_score
    conflict_resolution_status = (
        'DIAGNOSTIC_FLAGS_ONLY' if diagnostic_flags else 'NO_DIAGNOSTIC_FLAG'
    )
    return dict(score=primary_score, primary_score=primary_score, final_score=final_score,
                score_status='PRIMARY_RUBRIC_SCORE',
                reason=primary_reason, primary_reason=primary_reason,
                evidence_assessments=assessments,
                adjudication_attempts=[],
                adjudication_score=None,
                model_calls=1, primary_model_calls=1,
                adjudication_model_calls=0,
                evidence_relation_conflict=relation_conflict,
                scorer_relevance_unresolved_or_rejected=scorer_relevance_unresolved_or_rejected,
                scorer_evidence_relation=scorer_relation,
                top_anchor_with_relevant_evidence=top_anchor_with_relevant_evidence,
                diagnostic_flags=diagnostic_flags,
                adjudication_trigger=None,
                adjudication_status=(
                    'NOT_TRIGGERED_DIAGNOSTIC_ONLY'
                ),
                unresolved_conflict=relation_conflict,
                conflict_resolution_status=conflict_resolution_status,
                adjudicator_reason=None,
                adjudicator_evidence_assessments=None,
                attempts=attempts, messages=messages,
                adjudication_messages=[],
                evidence_ref=evidence_ref)


def compact_evidence(evidence):
    if evidence is None: return None
    state=evidence.get('deterministic_claim')
    checks=[]
    if state:
        admitted=state.get('admitted_evidence')
        if admitted:
            checks.append({k:admitted[k] for k in ('type','obligation_id','path_quote_absolute_lines',
                           'observed_failure','trigger','path_quote') if k in admitted})
            if admitted.get('result'):
                checks[-1]['execution_result']=admitted['result']
        if state.get('syntax_precheck',{}).get('refuted'):
            checks.append(dict(syntax_diagnostic=state['syntax_precheck']))
        for entry in (state.get('functional_claim') or {}).get('selected',[]):
            checks.append({k:entry[k] for k in ('obligation_id','first_status','second_status',
                'observed_failure','reproducible','admissible_path_grounded_refutation') if k in entry})
    for entry in evidence.get('raw_execution_feedback',[]):
        checks.append({
            'score_item_id': entry.get('score_item_id'),
            'candidate_ref': entry.get('candidate_ref'),
            'test_ref': entry.get('test_ref'),
            **{key:({k:v for k,v in (entry.get(key) or {}).items()
                if k in ('status','actual','expected','executed','executed_lines')})
               for key in ('first','second')},
        })
    for entry in evidence.get('program_level_checks', []):
        checks.append({key: entry.get(key) for key in (
            'evidence_status', 'test_ref', 'public_assertion', 'observed_failure',
            'first_status', 'second_status', 'both_runs_executed',
            'reproduced', 'execution_signature') if key in entry})
    observations=[]
    for turn in evidence.get('advisory_observations',evidence.get('observations',[])):
        turn_item_id = turn.get('score_item_id')
        observations.extend({
            **{k:p[k] for k in ('obligation_id','observation','consequence') if k in p},
            'score_item_id': turn_item_id,
        } for p in turn.get('proposals',[]))
        if turn.get('observation'):
            observations.append(dict(
                observation=turn['observation'],
                score_item_id=turn_item_id,
            ))
    compact = dict(
        checks=checks[:5],checks_omitted_for_context=max(0,len(checks)-5),
        advisory_observations=observations[-10:],observations_omitted=max(0,len(observations)-10),
        counterexamples=list(evidence.get('counterexamples', []))[:5],
        evidence_status=evidence.get('evidence_status'),
        evidence_scope=evidence.get('evidence_scope'),
        score_item_id=evidence.get('score_item_id'),
        evidence_ref=evidence.get('evidence_ref'),
        scope='Finite public checks only; no conclusion about untested behaviors.')
    # A replay packet has no deterministic Controller claim. Do not invent a
    # "no admission" verdict for the scorer; the explicit evidence_status and
    # scope carry only the factual provenance needed for independent judgment.
    if state:
        compact['claim_state'] = state.get('program_claim_state')
    return compact


def main():
    p=argparse.ArgumentParser();p.add_argument('--release',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scorer-audit',type=Path,required=True);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--split',choices=['all','development','evaluation'],default='all')
    p.add_argument('--methods',nargs='+');p.add_argument('--depths',nargs='+',type=int)
    p.add_argument('--routers',nargs='+')
    p.add_argument('--preset',choices=['V12'])
    p.add_argument('--hrsg-checkpoint',type=Path)
    p.add_argument('--training-manifest',type=Path)
    p.add_argument('--route-manifest',type=Path)
    a=p.parse_args();torch.manual_seed(42);torch.set_num_threads(4)
    audit=json.loads(a.scorer_audit.read_text())
    if audit['status']!='PASSED' or audit.get('scorer')!=SCORE_PROTOCOL:
        raise ValueError('Native scorer must pass development sanity checks')
    scorer_model_path = str(a.model.resolve())
    scorer_model_sha256 = model_manifest_sha256(a.model)
    if (audit.get('scorer_model_path') != scorer_model_path
            or audit.get('scorer_model_manifest_sha256') != scorer_model_sha256):
        raise ValueError('Scorer audit is not bound to the exact model path and file manifest')
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError('Output directory is nonempty; use a new independent run directory')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.preset=='V12':
        selected=list(conditions())
    else:
        selected=list(conditions())
        selected=[c for c in selected if (not a.methods or c[0] in a.methods)
                  and (not a.depths or c[1] in a.depths)
                  and (not a.routers or c[2] in a.routers)]
    if not selected:
        raise ValueError('No registered v12 conditions were selected')
    known_methods={c[0] for c in conditions()}
    known_depths={c[1] for c in conditions()}
    known_routers={c[2] for c in conditions()}
    if a.methods and set(a.methods)-known_methods:
        raise ValueError('Unknown v12 method requested')
    if a.depths and set(a.depths)-known_depths:
        raise ValueError('Unknown v12 depth requested')
    if a.routers and set(a.routers)-known_routers:
        raise ValueError('Unknown v12 router requested')
    if any(c[3] in ('NONSELECTIVE_MATCHED', 'RAW_FEEDBACK_REPLAY') for c in selected) and not any(
            c[0]=='Evidence-Gated Lead-Selected Multi-Agent' and c[3]=='EVIDENCE_GATED'
            for c in selected):
        raise ValueError('Trace-replay conditions require the primary Lead-selected condition in the same new run')
    if any(condition[3] in ('RULE_CAP_ONLY','LEGACY') for condition in selected):
        raise ValueError('v12 excludes legacy cap and legacy scoring arms')
    if any(c[3] in ('RULE_ONLY','EVIDENCE_GATED') for c in selected):
        if not (a.hrsg_checkpoint and a.training_manifest and a.route_manifest):
            raise ValueError('New Controller runs require explicit clean checkpoint, training manifest, and route manifest')
        checkpoint_sha=sha256_file(a.hrsg_checkpoint)
        training_sha=sha256_file(a.training_manifest)
        routes_sha=sha256_file(a.routes)
        inputs_sha=sha256_file(a.data/'inputs.jsonl')
        route_manifest=json.loads(a.route_manifest.read_text())
        if route_manifest.get('status')!='CLEAN_HRSG_ROUTES_FROZEN':
            raise ValueError('Route manifest is not a frozen clean-HRSG route release')
        if route_manifest.get('checkpoint_sha256')!=checkpoint_sha:
            raise ValueError('Route manifest checkpoint hash mismatch')
        if route_manifest.get('training_source_manifest_sha256')!=training_sha:
            raise ValueError('Route manifest training source manifest hash mismatch')
        if route_manifest.get('routes_sha256')!=routes_sha:
            raise ValueError('Route manifest routes hash mismatch')
        if route_manifest.get('inputs_sha256')!=inputs_sha:
            raise ValueError('Route manifest input rows hash mismatch')
        frozen_route_case_ids=route_manifest.get('selected_case_ids')
        if (not isinstance(frozen_route_case_ids,list)
                or len(frozen_route_case_ids)!=route_manifest.get('route_programs')
                or len(frozen_route_case_ids)!=len(set(frozen_route_case_ids))):
            raise ValueError('Route manifest case-id ledger is missing or invalid')
        if route_manifest.get('codehacks_included') is not False:
            raise ValueError('Clean-HRSG manifest must explicitly state CodeHacks excluded')
    else:
        checkpoint_sha=training_sha=routes_sha=inputs_sha=None
    rubric_candidates=sorted((a.release/'experiments/rq3_routing/data/initial/experiments').glob(
        'V148W*/model/codecriticbench_selected_dimension_contract.json'))
    if len(rubric_candidates)!=1:
        raise ValueError(f'Expected one frozen CodeCriticBench rubric, found {len(rubric_candidates)}')
    rubric_bytes=rubric_candidates[0].read_bytes()
    rubric=json.loads(rubric_bytes.decode('utf-8'))
    rubric_sha=hashlib.sha256(rubric_bytes).hexdigest()
    if audit.get('rubric_sha256') != rubric_sha:
        raise ValueError('Scorer audit rubric hash mismatch')
    runner_dir=Path(__file__).resolve().parent
    runner_hashes={name:sha256_file(runner_dir/name) for name in (
        'run_main.py','runtime_support.py','llama_backend.py','common.py',
        'audit_scorer.py','review_v12.py','score_contract.py')}
    scorer_source_names = ('run_main.py','runtime_support.py','llama_backend.py',
                           'common.py','audit_scorer.py','review_v12.py','score_contract.py')
    expected_scorer_sources = {name: runner_hashes[name] for name in scorer_source_names}
    if audit.get('scorer_source_sha256') != expected_scorer_sources:
        raise ValueError('Scorer audit source hashes do not match the current runner')
    protocol=dict(protocol_version='FAIR_CODE_CONTROLLER_V12_SCHEMA4C',conditions=selected,limit=a.limit,scorer=SCORE_PROTOCOL,
        rubric_sha256=rubric_sha,scorer_model_path=scorer_model_path,
        scorer_model_manifest_sha256=scorer_model_sha256,
        scorer_audit_sha256=sha256_file(a.scorer_audit),runner_source_sha256=runner_hashes,
        score_output_budget=[SCORE_TOKEN_BUDGET],invalid_score_policy='missing_not_default',
        input_contract='candidate_task_public_tests_only',review_history='independent_per_condition',
        max_review_calls=MAX_REVIEW_MODEL_CALLS,
        max_review_input_tokens=MAX_REVIEW_INPUT_TOKENS,
        max_review_output_tokens=MAX_REVIEW_OUTPUT_TOKENS,
        evidence_gated_max_reviewers=5,
        evidence_gated_max_distinct_reviewers=5,
        # Each accepted candidate is replayed twice; a hard cap of five reviewers
        # therefore permits at most ten executor callbacks (five complete pairs).
        evidence_gated_max_candidate_callbacks=10,
        evidence_gated_max_double_replay_attempts=5,
        max_new_executor_callbacks=10,
        max_candidate_double_replay_attempts=5,
        max_adjudications_per_score_item=0,
        scorer_relation_disagreement_policy=(
            'diagnostic_flag_only; preserve_primary_score; no_withholding; no_rerating'),
        maximum_score_with_relevant_verified_evidence_policy=(
            'diagnostic_flag_only; preserve_primary_score; no_cap; no_abstention'),
        seed=42,temperature=0,targets_read=False,
        checkpoint='clean_rebuilt_v76_required_for_rq2v2' if checkpoint_sha else 'released_frozen_v76',
        graph_contract='candidate_only_isolated',
        no_routing='whole_program_as_single_region',random_routing='seed42_independent_of_labels',
        coverage='checklist_public_test_categories; separate from executed_line_coverage',
        checkpoint_sha256=checkpoint_sha,training_source_manifest_sha256=training_sha,
        routes_sha256=routes_sha,inputs_sha256=inputs_sha,
        codehacks_included=False if checkpoint_sha else None,
        score_item_identity='codecriticbench-score-item-v1',
        test_identity='codecriticbench-public-assertion-v1',
        new_evidence_policy='EXACT_ITEM_BOUND_DOUBLE_REPLAY_RUBRIC_SCORE_NO_POSTPROCESSING',
        score_postprocessing='NONE; preserve primary 1-10 rubric score unchanged',
        multiagent_roles={
            'reviewer_n':5,
            'reviewer_ids':['REVIEW_A','REVIEW_B','REVIEW_C','REVIEW_D','REVIEW_E'],
            'role_prompts':[
                'Check task constraints, boundary cases, and the stated contract.',
                'Trace state transitions, invariants, and data flow along the assigned path.',
                'Use adversarial test design to try to falsify the assigned behavior.',
                'Inspect input validation, exceptional paths, and contract checks.',
                'Inspect interactions between branches and possible unintended side effects.',
            ],
            'single_agent_role':'REVIEW_A only; no sequential role rotation',
            'lead_hypotheses_shared_with_multiagent_reviewers':False,
            'peer_claims_shared_before_cross_review':False,
            'lead_plan_controls_reviewer_obligation_and_score_item':True,
            'same_checkpoint_role_conditioned_calls':True,
        },
        single_multi_agent_budget='same maximum review calls, token ceilings, public checks, timeout, and score prompt')
    protocol['split_filter'] = a.split
    protocol['matched_count_control'] = {
        'count_source_condition': 'Evidence-Gated Lead-Selected Multi-Agent',
        'count_source_field': 'review.reviewer_activation_count',
        'count_source_is_unlabeled_primary_output': True,
        'identity_obligation_item_schedule': 'SHA256(seed,sample_id,turn_index); sorted eligible choices',
        'labels_or_scores_used_to_construct_schedule': False,
        'shortfall_policy': 'retain_and_flag; never silently discard',
    }
    protocol['rule_only_control'] = {
        'scorer_scope': 'PROGRAM_LEVEL_UNATTRIBUTED',
        'automatic_score_item_attribution': False,
        'public_test_outcomes_are_program_level_only': True,
        'executor_invocation_ledger': 'one event per callback; executed flag; sample, artifact, fact-package and test bindings; result SHA-256',
        'maximum_executor_callbacks_per_program': 10,
        'selection_policy': 'PUBLIC_TEST_REF_SORTED_PREFIX; NO_SCORE_ITEM_MAPPING',
        'scorer_receives_all_observed_outcomes': True,
    }
    protocol['raw_feedback_replay'] = {
        'source_condition': 'Evidence-Gated Lead-Selected Multi-Agent__depth5__HRSG-K5__EVIDENCE_GATED',
        'reuses_frozen_primary_lead_reviewer_and_execution_trace': True,
        'scorer_scope': 'RAW_FEEDBACK_UNVERIFIED',
        'scorer_receives_controller_admission_verdict': False,
        'scorer_receives_only_same_score_item_observations_and_public_execution_feedback': True,
        'reused_trace_model_calls': 'lead_reviewer_calls_only; source scoring calls are not reused',
        'incremental_candidate_callbacks': 0,
        'incremental_candidate_processes': 0,
        'source_trace_cost_reported_separately_from_incremental_replay_cost': True,
    }
    protocol=json.loads(json.dumps(protocol))
    lock=a.out/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol: raise ValueError('Protocol changed; use a new run')
    write_json(lock,protocol)
    rows=read_rows(a.data/'inputs.jsonl')
    if a.split != 'all':
        rows=[row for row in rows if row.get('split')==a.split]
        if not rows:
            raise ValueError(f'No input rows exist for requested split: {a.split}')
    if a.limit:rows=random.Random(42).sample(rows,min(a.limit,len(rows)))
    case_ids=[row.get('case_id') for row in rows]
    if any(not isinstance(case_id,str) or not case_id.strip()
           or case_id in {'.','..'} or '/' in case_id or '\\' in case_id
           for case_id in case_ids):
        raise ValueError('Input case_id is missing or unsafe as a per-row output filename')
    if len(case_ids)!=len(set(case_ids)):
        raise ValueError('Input contains duplicate case_id values; refusing output collision')
    if routes_sha is not None and not set(case_ids) <= set(frozen_route_case_ids):
        raise ValueError('Route manifest does not cover the selected input case ids')
    task_family_by_case={}
    dimension_counts={}
    for value in rows:
        family=validate_benchmark_row(value,rubric)
        if family!='CODE_GENERATION':
            raise ValueError('This v12 Controller experiment is preregistered for CodeCriticBench CODE_GENERATION only')
        if value.get('task_family') not in (None,family):
            raise ValueError('Input task_family does not match its CodeCriticBench dimensions')
        value['task_family']=family
        task_family_by_case[value['case_id']]=family
        for item in value['items']:
            dimension=item['dimension']
            dimension_counts[dimension]=dimension_counts.get(dimension,0)+1
    protocol['selected_case_ids']=[r['case_id'] for r in rows]
    protocol['subsample_seed']=42 if a.limit else None
    protocol['development_only']=all(r.get('split')=='development' for r in rows)
    protocol['task_family_counts']={family:sum(1 for value in rows
        if task_family_by_case[value['case_id']]==family)
        for family in sorted(set(task_family_by_case.values()))}
    protocol['dimension_item_counts']=dict(sorted(dimension_counts.items()))
    write_json(lock,protocol)
    routes={r['case_id']:r for r in read_rows(a.routes)} if any(c[0]!='Direct' for c in selected) else {}
    if routes:
        missing_routes=sorted({r['case_id'] for r in rows}-set(routes))
        if missing_routes:
            raise ValueError(f'Frozen route file is missing {len(missing_routes)} selected cases')
    f,n,s=runtime(a.release,a.out/'controller')
    model=Llama(a.model)
    for method,depth,router,arm in selected:
        name=f'{method}__depth{depth}__{router}__{arm}'
        directory=a.out/name;directory.mkdir(exist_ok=True)
        primary_dir=a.out/'Evidence-Gated Lead-Selected Multi-Agent__depth5__HRSG-K5__EVIDENCE_GATED'
        if arm in ('NONSELECTIVE_MATCHED','RAW_FEEDBACK_REPLAY') and not (primary_dir/'complete.json').is_file():
            raise ValueError('Primary predictions must be complete before trace-based conditions start')
        for i,value in enumerate(rows):
            destination=directory/(value['case_id']+'.json')
            if destination.exists(): continue
            begin=time.perf_counter();model.events.clear()
            row=input_row(value,i,f,rubric_sha,task_family_by_case[value['case_id']]);row['route_family']=n.route_family(row)
            value['fact_package_sha256']=row['fact_package_sha256']
            raw=None;reviewable=False;execution_calls=0;compile_calls=0
            rule_audit=None
            matched_count_source_sha256=None
            matched_reviewer_target=None
            trace_source_sha256=None
            source_record=None
            item_ids={int(item['item_index']):score_item_identity(row['sample_id'],item)
                      for item in value['items']}
            if arm=='DIRECT':
                state=dict(program_claim_state='UNRESOLVED',admitted_evidence=None,
                           admitted_evidence_present=False,route_family='DIRECT')
                evidence=None
            elif arm=='RULE_ONLY':
                rr=select_routes(value,routes[value['case_id']],router) if router!='none' else {}
                pcr={(row['sample_id'],k):r for k,r in rr.items()}
                raw_public=bind_public_assertions(f.build_catalog(dict(code=row['answer'],
                    language=row['language'],question=row['question'],public_test=row['public_tests'])),row)
                reviewable=bool(raw_public.get('entries')) and any(
                    e.get('test_ref') for e in raw_public.get('entries',[]))
                rule_audit=rule_only_evidence(f,row,value['items'],max_execution_calls=10)
                execution_calls=rule_audit['execution_calls']
                state=dict(program_claim_state='RULE_ONLY_PUBLIC_TESTS',admitted_evidence=None,
                    admitted_evidence_present=False,route_family=n.route_family(row))
                evidence=None
            elif arm=='EVIDENCE_GATED':
                rr=select_routes(value,routes[value['case_id']],router)
                pcr={(row['sample_id'],k):r for k,r in rr.items()}
                catalog=bind_public_assertions(f.build_catalog(dict(code=row['answer'],
                    language=row['language'],question=row['question'],public_test=row['public_tests'])),row)
                reviewable=row['language']=='python' and any(
                    e.get('test_ref') for e in catalog.get('entries',[])) and all(r['regions'] for r in rr.values())
                reviewer_mode = (
                    'SingleAgent' if method == 'Evidence-Gated Single-Agent' else 'LeadSelected'
                )
                raw=review_lead_selected_v12(
                    f,model,row,pcr,depth,name,value['items'],method=reviewer_mode)
                state=standardize(row,raw)
                evidence=dict(deterministic_claim=state,advisory_observations=raw.get('turns',[]))
                execution_calls=raw.get('execution_calls',0)
            elif arm=='NONSELECTIVE_MATCHED':
                rr=select_routes(value,routes[value['case_id']],router)
                pcr={(row['sample_id'],k):r for k,r in rr.items()}
                catalog=bind_public_assertions(f.build_catalog(dict(code=row['answer'],
                    language=row['language'],question=row['question'],public_test=row['public_tests'])),row)
                reviewable=row['language']=='python' and any(
                    e.get('test_ref') for e in catalog.get('entries',[])) and all(r['regions'] for r in rr.values())
                source_path=primary_dir/(value['case_id']+'.json')
                if not source_path.is_file():
                    raise FileNotFoundError(f'Matched-count source prediction missing for {value["case_id"]}')
                source_record=json.loads(source_path.read_text(encoding='utf-8'))
                if (source_record.get('case_id')!=value['case_id']
                        or source_record.get('fact_package_sha256')!=row['fact_package_sha256']
                        or source_record.get('controller_arm')!='EVIDENCE_GATED'):
                    raise ValueError('Matched-count source prediction binding mismatch')
                source_review=source_record.get('review') or {}
                matched_reviewer_target=source_review.get('reviewer_activation_count')
                used=source_review.get('reviewer_activations') or []
                if (type(matched_reviewer_target) is not int
                        or matched_reviewer_target != len(used)
                        or matched_reviewer_target != len(set(used))
                        or not 0 <= matched_reviewer_target <= 5):
                    raise ValueError('Matched-count source reviewer ledger invalid')
                matched_count_source_sha256=sha256_file(source_path)
                raw=review_lead_selected_v12(
                    f,model,row,pcr,depth,name,value['items'],
                    method='NonSelectiveMatchedCount',matched_count=matched_reviewer_target,
                    schedule_seed=42)
                state=standardize(row,raw)
                evidence=dict(deterministic_claim=state,advisory_observations=raw.get('turns',[]))
                execution_calls=raw.get('execution_calls',0)
            elif arm=='RAW_FEEDBACK_REPLAY':
                source_path=primary_dir/(value['case_id']+'.json')
                if not source_path.is_file():
                    raise FileNotFoundError(f'Raw-feedback source prediction missing for {value["case_id"]}')
                source_record=json.loads(source_path.read_text(encoding='utf-8'))
                if (source_record.get('case_id')!=value['case_id']
                        or source_record.get('fact_package_sha256')!=row['fact_package_sha256']
                        or source_record.get('controller_arm')!='EVIDENCE_GATED'
                        or source_record.get('method')!='Evidence-Gated Lead-Selected Multi-Agent'
                        or source_record.get('router')!='HRSG-K5'):
                    raise ValueError('Raw-feedback source trace binding mismatch')
                raw=source_record.get('review') or {}
                state=source_record.get('state') or {}
                reviewable=bool(source_record.get('reviewable'))
                trace_source_sha256=sha256_file(source_path)
                # This condition adds only a counterfactual score call. The frozen
                # source trace's model/executor cost is recorded separately below.
                execution_calls=0
                compile_calls=0
                evidence=None
            else:
                rr=select_routes(value,routes[value['case_id']],router)
                pcr={(row['sample_id'],k):r for k,r in rr.items()}
                catalog=f.build_catalog(dict(code=row['answer'],language=row['language'],
                    question=row['question'],public_test=row['public_tests'])) if row['language']=='python' else {'entry_n':0}
                reviewable=row['language']=='python' and catalog['entry_n']>0 and all(r['regions'] for r in rr.values())
                if method=='Agentless' or not reviewable:
                    state=n.adjudicate_row(row,envelope(row,rr,f),{},'revision_current_toolchain')
                    execution_calls=(state.get('functional_claim') or {}).get('program_run_n',0)
                    compile_calls=sum(bool((state.get('compile_claim') or {}).get(k)) for k in ('first','second'))
                    evidence=dict(deterministic_claim=state)
                    if method=='ToolDebate':
                        # Keep raw outcomes but remove admission and global verdict.
                        claim=state.get('functional_claim') or {}
                        evidence=dict(raw_execution_feedback=[dict(
                            first=dict(status=x.get('first_status'),executed=x.get('executed')),
                            second=dict(status=x.get('second_status'),executed=x.get('executed')))
                            for x in claim.get('selected',[])],observations=[])
                        for diagnostic in ('parse_claim','compile_claim'):
                            d=state.get(diagnostic) or {}
                            if d:
                                evidence['raw_execution_feedback'].append(dict(
                                    first=dict(status=d.get('first',{}).get('status'),
                                        actual=d.get('diagnostic_quote',d.get('reason'))),
                                    second=dict(status=d.get('second',{}).get('status'))))
                        state=dict(program_claim_state='UNRESOLVED',admitted_evidence=None,
                            admitted_evidence_present=False,route_family='TOOL_FEEDBACK_ONLY')
                else:
                    raw=review(f,model,row,pcr,method,depth,name)
                    state=standardize(row,raw)
                    if method=='ToolDebate':
                        # The comparator sees the same real checks, but no controller verdict.
                        state=dict(program_claim_state='UNRESOLVED',admitted_evidence=None,
                            admitted_evidence_present=False,route_family='TOOL_FEEDBACK_ONLY')
                        evidence=dict(observations=raw['turns'],raw_execution_feedback=[
                            dict(first=x['result'].get('first'),second=x['result'].get('second'))
                            for x in raw['selective_executions']])
                    else:
                        evidence=dict(deterministic_claim=state,advisory_observations=raw['turns'])
            scores=[]
            program_level_checks=(rule_audit or {}).get('program_level_checks', [])
            for item in value['items']:
                score_id=item_ids[int(item['item_index'])]
                if arm=='RULE_ONLY':
                    item_evidence=(
                        {'evidence_status':'PROGRAM_LEVEL_UNATTRIBUTED',
                         'program_level_checks':program_level_checks}
                        if item['dimension']=='Correctness Verification' and program_level_checks
                        else None
                    )
                    if item_evidence:
                        item_evidence['evidence_scope']='PROGRAM_LEVEL_UNATTRIBUTED'
                        item_evidence['evidence_ref']=hashlib.sha256(json.dumps(
                            item_evidence,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    result=score(model,value,item,rubric,item_evidence,score_id,
                        'PROGRAM_LEVEL_UNATTRIBUTED' if item_evidence else 'NONE')
                    result['evidence_ref']=result.get('evidence_ref', '')
                elif arm in ('EVIDENCE_GATED','NONSELECTIVE_MATCHED'):
                    matched=verified_item_evidence(
                        row,item,raw,require_model_relevance=False)
                    item_observations=score_item_advisory_observations(raw,score_id)
                    item_evidence=({'score_item_id':score_id,'evidence_status':'STRUCTURALLY_ITEM_BOUND_DOUBLE_REPLAY_SCORER_RELEVANCE_PENDING',
                        'counterexamples':matched,
                        'advisory_observations':item_observations} if matched else None)
                    if item_evidence:
                        item_evidence['evidence_ref']=hashlib.sha256(json.dumps(
                            item_evidence,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    result=score(model,value,item,rubric,item_evidence,score_id,
                        'EXACT_SCORE_ITEM_ONLY' if item_evidence else 'NONE')
                    result['evidence_ref']=result.get('evidence_ref', '')
                elif arm=='RAW_FEEDBACK_REPLAY':
                    item_evidence=(
                        raw_feedback_replay_evidence(raw,score_id)
                        if item['dimension']=='Correctness Verification' else None
                    )
                    result=score(model,value,item,rubric,item_evidence,score_id,
                        'RAW_FEEDBACK_UNVERIFIED' if item_evidence else 'NONE')
                    result['evidence_ref']=result.get('evidence_ref', '')
                else:
                    result=score(model,value,item,rubric,evidence,score_id,
                        'PROGRAM_LEVEL_UNATTRIBUTED' if evidence else 'NONE')
                result['score_item_id']=score_id
                result['raw_score']=result.get('primary_score',result.get('score'))
                result['final_score']=result.get('final_score',result.get('score'))
                if result['final_score'] != result['raw_score']:
                    raise RuntimeError('V12_SCORE_POSTPROCESSING_DETECTED')
                coverage=s.coverage_record(dict(row,archiguard_prediction=state),item)
                scores.append(dict(item_index=item['item_index'],dimension=item['dimension'],
                                   coverage=coverage,**result))
            replayed_primary_trace = arm=='RAW_FEEDBACK_REPLAY'
            if raw and not replayed_primary_trace:execution_calls=raw.get('execution_calls',0)
            if raw and not replayed_primary_trace and len(raw.get('execution_events',[])) != execution_calls:
                raise RuntimeError('CANDIDATE_CALLBACK_LEDGER_MISMATCH')
            review_model_calls=0 if replayed_primary_trace else (raw or {}).get('review_model_calls',0)
            review_input_tokens=0 if replayed_primary_trace else (raw or {}).get('review_input_tokens',0)
            review_output_tokens=0 if replayed_primary_trace else (raw or {}).get('review_output_tokens',0)
            adjudication_model_calls=sum(
                int(score_record.get('adjudication_model_calls',0)) for score_record in scores)
            primary_score_model_calls=sum(
                int(score_record.get('primary_model_calls',0)) for score_record in scores)
            adjudication_input_tokens=sum(
                int(attempt.get('input_tokens',0))
                for score_record in scores
                for attempt in score_record.get('adjudication_attempts',[]))
            adjudication_generated_tokens=sum(
                int(attempt.get('generated_tokens',0))
                for score_record in scores
                for attempt in score_record.get('adjudication_attempts',[]))
            actual_model_calls=sum(x.get('model_calls',0) for x in model.events)
            actual_input_tokens=sum(x['input_tokens'] for x in model.events)
            actual_generated_tokens=sum(x['generated_tokens'] for x in model.events)
            if review_model_calls>actual_model_calls:
                raise RuntimeError('REVIEW_CALL_LEDGER_EXCEEDS_RUNTIME_MODEL_EVENTS')
            if actual_model_calls-review_model_calls != (
                    primary_score_model_calls+adjudication_model_calls):
                raise RuntimeError('SCORE_CALL_LEDGER_MISMATCH')
            candidate_processes=0 if replayed_primary_trace else sum(
                int(event.get('executed') is True)
                for event in (raw or {}).get('execution_events',[])
            )
            if raw and not replayed_primary_trace:
                replay_processes=sum(
                    int(((check.get('result') or {}).get(run) or {}).get('executed') is True)
                    for check in raw.get('selective_executions',[])
                    for run in ('first','second')
                )
                if candidate_processes != replay_processes:
                    raise RuntimeError('CANDIDATE_PROCESS_LEDGER_MISMATCH')
            candidate_processes += (rule_audit or {}).get('candidate_processes',0)
            replay_cost = raw_replay_source_cost(source_record) if replayed_primary_trace else {
                'shared_source_model_calls': 0,
                'shared_source_review_model_calls': 0,
                'shared_source_score_model_calls_reused': 0,
                'shared_source_execution_calls': 0,
                'shared_source_candidate_processes': 0,
            }
            record=dict(case_id=value['case_id'],sample_id=row['sample_id'],
                problem_id=value['problem_id'],split=value['split'],
                fact_package_sha256=row['fact_package_sha256'],
                artifact_sha256=row['artifact_sha256'],rubric_sha256=row['rubric_sha256'],
                method=method,depth=depth,router=router,reviewable=reviewable,
                controller_arm=arm,state=state,review=None if replayed_primary_trace else raw,
                rule_only_audit=rule_audit,scores=scores,
                score_item_ids=item_ids,elapsed_seconds=time.perf_counter()-begin,
                matched_reviewer_target=matched_reviewer_target,
                matched_count_source_sha256=matched_count_source_sha256,
                matched_count_attained=(raw or {}).get('matched_count_attained'),
                reviewer_activation_count=(
                    int((source_record.get('review') or {}).get('reviewer_activation_count',0))
                    if replayed_primary_trace and source_record else
                    int((raw or {}).get('reviewer_activation_count',0))
                ),
                replayed_from_primary_trace=replayed_primary_trace,
                trace_source_sha256=trace_source_sha256,
                **replay_cost,
                effective_model_calls_including_shared_trace=(
                    actual_model_calls + replay_cost['shared_source_model_calls']),
                model_calls=actual_model_calls,score_model_calls=actual_model_calls-review_model_calls,
                primary_score_model_calls=primary_score_model_calls,
                adjudication_model_calls=adjudication_model_calls,
                review_model_calls=review_model_calls,
                input_tokens=actual_input_tokens,generated_tokens=actual_generated_tokens,
                score_input_tokens=actual_input_tokens-review_input_tokens-adjudication_input_tokens,
                review_input_tokens=review_input_tokens,
                score_generated_tokens=actual_generated_tokens-review_output_tokens-adjudication_generated_tokens,
                adjudication_input_tokens=adjudication_input_tokens,
                adjudication_generated_tokens=adjudication_generated_tokens,
                review_generated_tokens=review_output_tokens,
                execution_calls=execution_calls,candidate_processes=candidate_processes,compile_calls=compile_calls,
                candidate_callback_events=([] if replayed_primary_trace else (raw or {}).get('execution_events',[])),
                targets_read=False,private_tests_read=False,history_replayed=False)
            temporary=destination.with_suffix('.tmp');write_json(temporary,record);temporary.replace(destination)
            if (i+1)%10==0: print(json.dumps({'condition':name,'completed':i+1,'total':len(rows)}),flush=True)
        write_json(directory/'complete.json',dict(programs=len(rows),status='PREDICTIONS_FROZEN'))
    write_json(a.out/'complete.json',dict(status='ALL_CONDITIONS_FROZEN',programs=len(rows),conditions=selected))


if __name__=='__main__':main()
