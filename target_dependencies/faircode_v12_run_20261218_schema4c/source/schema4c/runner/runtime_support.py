"""Isolated original deterministic controller; never reads archived predictions."""
import os
from pathlib import Path
import shutil
import subprocess
from common import load, write_json


def sandboxed_compile(command, cwd, timeout=20):
    """Run a syntax-only compiler command without host data or network access."""
    bwrap = "/usr/bin/bwrap"
    if not Path(bwrap).is_file():
        return {"returncode": 127, "stdout": "", "stderr": "BWRAP_UNAVAILABLE", "timeout": False}
    work = Path(cwd).resolve()
    if not work.is_dir():
        return {"returncode": 127, "stdout": "", "stderr": "WORKDIR_UNAVAILABLE", "timeout": False}
    rewritten = [str(value).replace(str(work), "/work") for value in command]
    args = [bwrap, "--die-with-parent", "--new-session", "--unshare-all",
            "--ro-bind", "/usr", "/usr"]
    for path in ("/bin", "/lib", "/lib64", "/etc"):
        if Path(path).exists():
            args.extend(["--ro-bind", path, path])
    args.extend(["--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev",
                 "--dir", "/work", "--bind", str(work), "/work", "--chdir", "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                 "--setenv", "LC_ALL", "C", "--setenv", "LANG", "C",
                 "--setenv", "HOME", "/tmp", "--", *rewritten])
    try:
        p = subprocess.run(args, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout,
                           env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"})
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timeout": False}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes): out = out.decode("utf-8", errors="replace")
        if isinstance(err, bytes): err = err.decode("utf-8", errors="replace")
        return {"returncode": None, "stdout": out, "stderr": err, "timeout": True}


def sandbox_preflight(module):
    """Compile only fixed, harmless syntax probes before any benchmark candidate runs."""
    results = {}
    probes = getattr(module.M, "PROBES", {})
    for language in module.ENABLED_NONPYTHON_LANGUAGES:
        if language not in probes:
            results[language] = {"status": "FAILED", "reason": "NO_FROZEN_PROBE"}
            continue
        valid, invalid = probes[language]
        first = module.M.execute_compile_once(language, valid)
        second = module.M.execute_compile_once(language, invalid)
        passed = first.get("status") == "PASS" and second.get("status") == "COMPILE_OR_SYNTAX_ERROR"
        results[language] = {"status": "PASSED" if passed else "FAILED",
                             "valid_probe_status": first.get("status"),
                             "invalid_probe_status": second.get("status"),
                             "sandbox": "bubblewrap_unshare_all"}
    return {"status": "PASSED" if all(x["status"] == "PASSED" for x in results.values()) else "FAILED",
            "languages": results, "network_unshared": True, "host_data_not_mounted": True}


def runtime(release, out):
    target = out / 'runtime'
    target.mkdir(parents=True, exist_ok=True)
    for path in (release / 'experiments/rq2_main/source/runtime').glob('*.py'):
        shutil.copy2(path, target / path.name)
    reference = target / 'v148f_r4_reference.py'
    source = reference.read_text(encoding='utf-8')
    old = '[sys.executable, "-I", "-S", "-c", worker]'
    new = ('["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", '
           '"--ro-bind", "/usr", "/usr", "--ro-bind", "/usr/local", "/usr/local", '
           '"--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", '
           '"--ro-bind", "/bin", "/bin", "--ro-bind", '
           '"/home/jh/.local/share/uv/python/cpython-3.11.17-linux-x86_64-gnu", "/opt/python", '
           '"--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--dir", "/work", '
           '"--chdir", "/work", "/opt/python/bin/python3.11", "-I", "-S", "-c", worker]')
    if old not in source:
        raise RuntimeError('Expected candidate subprocess command not found')
    reference.write_text(source.replace(old, new, 1), encoding='utf-8')
    (target / 'sandbox_patch.json').write_text(
        '{"sandbox":"/usr/bin/bwrap","network":"unshared","candidate_python_and_compiler_runs":"isolated",'
        '"release_unchanged":true}\n',
        encoding='utf-8')
    for name in ('V148F_R4', 'V148N_R2', 'V148M_R2', 'V148K_R1', 'V148J_R1', 'V148S_R1'):
        os.environ[name + '_ROOT'] = str(out)
    os.environ.update(V148F_R4_RESUME='0', V148F_R4_MOCK='0', V148F_R4_TIMEOUT_SECONDS='4',
                      V148N_R2_MAX_STEPS='1')
    f = load('revision_f4', target / 'v148f_r4_reference.py')
    n = load('revision_n', target / 'v148n_r2_local.py')
    n.M.run_command = sandboxed_compile
    n.ENABLED_NONPYTHON_LANGUAGES = tuple(lang for lang, exe in
        [('bash', 'bash'), ('cpp', 'g++'), ('javascript', 'node'), ('java', 'javac')]
        if shutil.which(exe))
    preflight = sandbox_preflight(n)
    write_json(target / 'sandbox_preflight.json', preflight)
    if preflight['status'] != 'PASSED':
        raise RuntimeError('Non-Python compiler sandbox preflight failed; candidate execution is disabled')
    write_json(n.CLAIM_CONTRACTS, {'claims': n.claim_contract_definitions()})
    s = load('revision_coverage', target / 'v148s_r1_checklist_specific_cv_evidence.py')
    return f, n, s


def input_row(value, index, f, rubric_sha256, task_family=None):
    score_items = [{key: item[key] for key in ('item_index', 'dimension', 'checklist')}
                   for item in value['items']]
    fact_payload = {
        'schema': 'fair-code-immutable-fact-v1',
        'sample_id': value['case_id'],
        'language': value['language'],
        'question': value['question'],
        'answer': value['code'],
        'public_tests': value['public_test'],
        'score_items': score_items,
        'task_family': task_family or value.get('task_family'),
        'rubric_sha256': rubric_sha256,
    }
    fact_package_sha256 = _canonical_sha256(fact_payload)
    return dict(row_index=index, sample_id=value['case_id'], base_sample_id=value['case_id'],
        variant='candidate_only', source=value['source'], subset=value['subset'],
        language=value['language'], answer=value['code'], question=value['question'],
        task_family=task_family or value.get('task_family'),
        public_tests=value['public_test'], public_test=value['public_test'],
        artifact_sha256=f.sha_text(value['code']), question_sha256=f.sha_text(value['question']),
        fact_package_sha256=fact_package_sha256, rubric_sha256=rubric_sha256,
        code_nonempty=bool(value['code'].strip()), code_line_n=len(value['code'].splitlines()),
        artifact_version_bound=True, targets_read=False, scores_read=False, private_tests_read=False)


def envelope(row, routes, f):
    result = dict(sample_id=row['sample_id'], artifact_sha256=row['artifact_sha256'],
                  pcr_status='ROUTED', route_n=len(routes), routes=[])
    for route in routes.values():
        record = dict(route)
        record['regions'] = [dict(r, rank=r['routing_rank'], route_score=r['routing_score'],
                                  semantic_kind=r['kind']) for r in route['regions']]
        result['routes'].append(record)
    result['pcr_sha256'] = f.sha_text(result)
    return result


def standardize(row, record):
    admitted = next((r for r in record.get('selective_executions', [])
        if r['result'].get('admissible_path_grounded_refutation')), None)
    return dict(program_claim_state=record['claim_state'], admitted_evidence=admitted,
                admitted_evidence_present=admitted is not None,
                route_family=row.get('route_family'), engine='fresh_review',
                syntax_precheck=record.get('syntax_precheck'))


def _canonical_sha256(value):
    import hashlib
    import json
    def normalize(item):
        if isinstance(item, set):
            return sorted(item, key=repr)
        if isinstance(item, tuple):
            return list(item)
        return repr(item)
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'), default=normalize)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def score_item_identity(sample_id, item):
    """Stable per-checklist identity shared with the local scorer contract."""
    canonical = {
        'schema': 'codecriticbench-score-item-v1',
        'sample_id': str(sample_id),
        'item_index': int(item['item_index']),
        'dimension': str(item['dimension']),
        'checklist': str(item['checklist']),
    }
    return 'ccb-item-v1:' + _canonical_sha256(canonical)


def declared_public_test_refs(row):
    raw = row.get('public_tests', row.get('public_test'))
    if not isinstance(raw, dict) or raw.get('is_assert') is not True:
        return set()
    assertions = raw.get('input')
    if not isinstance(assertions, list):
        return set()
    refs = set()
    for index, assertion in enumerate(assertions):
        if not isinstance(assertion, str) or not assertion.strip():
            continue
        refs.add(_canonical_sha256({
            'schema': 'codecriticbench-public-assertion-v1',
            'sample_id': str(row['sample_id']),
            'public_test': raw,
            'assertion_index': index,
            'assertion': assertion,
        }))
    return refs


def bind_public_assertions(catalog, row):
    """Attach stable test references only to declared executable assertions."""
    raw = row.get('public_tests', row.get('public_test'))
    if not isinstance(raw, dict) or raw.get('is_assert') is not True:
        return catalog
    assertions = raw.get('input')
    if not isinstance(assertions, list):
        return catalog
    refs = {}
    for index, assertion in enumerate(assertions):
        if not isinstance(assertion, str) or not assertion.strip():
            continue
        refs[assertion] = _canonical_sha256({
            'schema': 'codecriticbench-public-assertion-v1',
            'sample_id': str(row['sample_id']),
            'public_test': raw,
            'assertion_index': index,
            'assertion': assertion,
        })
    for entry in catalog.get('entries', []):
        assertion = entry.get('assertion')
        if entry.get('catalog_source') == 'DECLARED_PUBLIC_ASSERTION' and assertion in refs:
            entry['test_ref'] = refs[assertion]
            entry['test_ref_source'] = 'EXACT_DECLARED_PUBLIC_ASSERTION'
    return catalog


def _round_robin_pairs(score_items, catalog, maximum):
    from collections import defaultdict
    grouped = defaultdict(list)
    for entry in catalog.get('entries', []):
        if entry.get('test_ref') and entry.get('test_ref_source') == 'EXACT_DECLARED_PUBLIC_ASSERTION':
            grouped[entry['test_ref']].append(entry)
    tests = sorted((entry for entries in grouped.values() for entry in entries),
                   key=lambda entry: (entry['test_ref'], entry['catalog_entry_sha256']))
    items = sorted((item for item in score_items
                    if item.get('dimension') == 'Correctness Verification'),
                   key=lambda item: int(item['item_index']))
    pairs = []
    if not items or not tests:
        return pairs
    per_item = [[] for _ in items]
    for i, test in enumerate(tests):
        per_item[i % len(items)].append(test)
    depth = max((len(x) for x in per_item), default=0)
    for offset in range(depth):
        for item_index, item in enumerate(items):
            if offset < len(per_item[item_index]):
                pairs.append((item, per_item[item_index][offset]))
                if len(pairs) >= maximum:
                    return pairs
    return pairs


def rule_only_evidence(f, row, score_items, max_execution_calls=10):
    """Run a deterministic, budget-matched set of public checks.

    Pass, failure, and unresolved outcomes remain program-level observations;
    none is mapped to a score item by this helper.
    """
    import hashlib
    import json

    artifact = {'code': row['answer'], 'language': row['language'],
                'question': row['question'], 'public_test': row['public_tests']}
    catalog = bind_public_assertions(f.build_catalog(artifact), row)
    entries = sorted(
        (entry for entry in catalog.get('entries', [])
         if entry.get('test_ref') and entry.get('test_ref_source') == 'EXACT_DECLARED_PUBLIC_ASSERTION'),
        key=lambda entry: (entry['test_ref'], entry['catalog_entry_sha256']))
    entries = entries[:max(0, int(max_execution_calls)) // 2]
    checks = []
    execution_process_events = []
    execution_calls = 0
    for check_index, entry in enumerate(entries):
        result = f.execute_reproducibly_traced(
            str(row['answer']), entry, [], 'OUTPUT_MISMATCH')
        execution_calls += 2
        first, second = result.get('first') or {}, result.get('second') or {}
        expected_binding = {
            'sample_id': row['sample_id'],
            'fact_package_sha256': row['fact_package_sha256'],
            'artifact_sha256': f.sha_text(str(row['answer'])),
            'test_ref': entry.get('test_ref'),
            'catalog_entry_sha256': entry.get('catalog_entry_sha256'),
            'test_ref_source': entry.get('test_ref_source'),
        }
        for run_index, (run_name, run_record) in enumerate((('first', first), ('second', second))):
            echoed_binding = run_record.get('executor_invocation_binding')
            if echoed_binding is not None and any(
                    echoed_binding.get(key) != value for key, value in expected_binding.items()):
                raise RuntimeError('RULE_ONLY_EXECUTOR_BINDING_MISMATCH')
            execution_process_events.append({
                'sample_id': row['sample_id'],
                'check_index': check_index,
                'execution_call_index': check_index * 2 + run_index,
                'run': run_name,
                'invocation_binding': expected_binding,
                'binding_echoed_by_executor': isinstance(echoed_binding, dict),
                'executed': run_record.get('executed'),
                'status': run_record.get('status'),
                'returncode': run_record.get('returncode'),
                'execution_result_sha256': hashlib.sha256(json.dumps(
                    run_record, ensure_ascii=False, sort_keys=True,
                    separators=(',', ':'), default=str).encode('utf-8')).hexdigest(),
            })
        reproduced = (
            first.get('executed') is True and second.get('executed') is True
            and result.get('reproducible') is True
            and result.get('failure_observed') is True
            and result.get('observed_failure') in {'OUTPUT_MISMATCH', 'EXCEPTION'}
            and entry.get('test_ref')
        )
        passed = (
            first.get('executed') is True and second.get('executed') is True
            and result.get('reproducible') is True
            and first.get('status') == 'PASS' and second.get('status') == 'PASS'
        )
        checks.append({
            'evidence_status': (
                'PROGRAM_LEVEL_COUNTEREXAMPLE' if reproduced else
                'PROGRAM_LEVEL_PASS_OBSERVED' if passed else 'UNRESOLVED'
            ),
            'sample_id': row['sample_id'],
            'artifact_sha256': row['artifact_sha256'],
            'test_ref': entry['test_ref'],
            'catalog_entry_sha256': entry['catalog_entry_sha256'],
            'public_assertion': entry.get('assertion'),
            'observed_failure': result.get('observed_failure'),
            'first_status': first.get('status'),
            'second_status': second.get('status'),
            'execution_signature': result.get('execution_signature'),
            'both_runs_executed': (
                first.get('executed') is True and second.get('executed') is True
            ),
            'reproduced': bool(reproduced),
        })
    candidate_processes = sum(
        event.get('executed') is True for event in execution_process_events)
    return {
        'program_claim_state': 'REFUTED' if any(
            item['evidence_status'] == 'PROGRAM_LEVEL_COUNTEREXAMPLE' for item in checks
        ) else 'UNRESOLVED',
        'program_level_checks': checks,
        'execution_process_events': execution_process_events,
        'execution_calls': execution_calls,
        'candidate_processes': candidate_processes,
        'public_assertions_tested': len(entries),
        'budget_max_execution_calls': int(max_execution_calls),
        'selection_policy': 'PUBLIC_TEST_REF_SORTED_PREFIX; NO_SCORE_ITEM_MAPPING',
        'unsupported_public_test_formats': 'NO_EXECUTION; RETAINED_AS_NO_EVIDENCE',
    }


def verified_item_evidence(row, item, review_record, *, require_model_relevance=True):
    """Return double-replayed evidence bound to this exact rubric item.

    When ``require_model_relevance`` is false, this function verifies only the
    structural item/test/artifact bindings and reproducible execution. The
    scorer must then judge semantic relevance under the official rubric; the
    Controller does not pre-decide that question.
    """
    score_id = score_item_identity(row['sample_id'], item)
    fact_package_sha256 = row.get('fact_package_sha256')
    if not isinstance(fact_package_sha256, str) or len(fact_package_sha256) != 64:
        raise ValueError('MISSING_OR_INVALID_FACT_PACKAGE_SHA256')
    allowed_test_refs = declared_public_test_refs(row)
    verified = []
    for execution in (review_record or {}).get('selective_executions', []):
        result = execution.get('result') or {}
        first, second = result.get('first') or {}, result.get('second') or {}
        record_payload = {
            key: value for key, value in execution.items()
            if key != 'record_sha256'
        }
        record_hash_ok = execution.get('record_sha256') == _canonical_sha256(record_payload)
        first_binding = first.get('executor_invocation_binding') or {}
        second_binding = second.get('executor_invocation_binding') or {}
        if (
            not record_hash_ok
            or execution.get('sample_id') != row['sample_id']
            or execution.get('artifact_sha256') != row['artifact_sha256']
            or execution.get('fact_package_sha256') != fact_package_sha256
            or execution.get('score_item_id') != score_id
            or not execution.get('test_ref')
            or execution.get('test_ref') not in allowed_test_refs
            or execution.get('execution_argument_binding', {}).get(
                'fact_package_sha256') != fact_package_sha256
            or execution.get('execution_argument_binding', {}).get(
                'artifact_sha256') != row['artifact_sha256']
            or execution.get('execution_argument_binding', {}).get('test_ref') != execution.get('test_ref')
            or execution.get('execution_argument_binding', {}).get('test_ref_source')
               != 'EXACT_DECLARED_PUBLIC_ASSERTION'
            or execution.get('execution_argument_binding', {}).get('catalog_entry_sha256')
               != execution.get('catalog_entry_sha256')
            or execution.get('execution_argument_binding', {}).get('catalog_lookup_match') is not True
            or first_binding.get('test_ref') != execution.get('test_ref')
            or second_binding.get('test_ref') != execution.get('test_ref')
            or first_binding.get('fact_package_sha256') != fact_package_sha256
            or second_binding.get('fact_package_sha256') != fact_package_sha256
            or first_binding.get('artifact_sha256') != row['artifact_sha256']
            or second_binding.get('artifact_sha256') != row['artifact_sha256']
            or first_binding.get('test_ref_source') != 'EXACT_DECLARED_PUBLIC_ASSERTION'
            or second_binding.get('test_ref_source') != 'EXACT_DECLARED_PUBLIC_ASSERTION'
            or first_binding.get('catalog_entry_sha256') != execution.get('catalog_entry_sha256')
            or second_binding.get('catalog_entry_sha256') != execution.get('catalog_entry_sha256')
            or result.get('admissible_path_grounded_refutation') is not True
            or first.get('executed') is not True
            or second.get('executed') is not True
            or result.get('reproducible') is not True
            or result.get('failure_observed') is not True
            or result.get('prediction_match') is not True
            or result.get('quote_executed') is not True
            or (require_model_relevance and
                execution.get('item_relevance_review', {}).get('status') != 'RELEVANT')
        ):
            continue
        relevance = execution.get('item_relevance_review') or {}
        verified.append({
            'evidence_status': (
                'MODEL_CONFIRMED_ITEM_RELEVANCE_DOUBLE_REPLAY'
                if require_model_relevance else
                'STRUCTURALLY_ITEM_BOUND_DOUBLE_REPLAY_SCORER_RELEVANCE_PENDING'
            ),
            'sample_id': row['sample_id'],
            'fact_package_sha256': fact_package_sha256,
            'artifact_sha256': row['artifact_sha256'],
            'score_item_id': score_id,
            'candidate_ref': execution.get('candidate_ref'),
            'test_ref': execution['test_ref'],
            'public_assertion': execution.get('public_assertion'),
            'observed_failure': result.get('observed_failure'),
            'execution_signature': result.get('execution_signature'),
            'both_runs_executed': True,
            'reproduced': True,
            'path_ref': execution.get('path_ref'),
            'path_quote': execution.get('path_quote'),
            'path_quote_absolute_lines': execution.get('path_quote_absolute_lines'),
            'path_covered_both_runs': True,
            'execution_record_sha256': execution.get('record_sha256'),
            'item_relevance_review': {
                key: relevance.get(key)
                for key in ('status', 'reason', 'reviewer', 'review_mode')
            },
            'semantic_relevance_is_model_adjudicated_not_proven': True,
            'scorer_must_judge_item_relevance': not require_model_relevance,
        })
    verified.sort(key=lambda x: (x['test_ref'], x['execution_signature']))
    return verified


class BudgetStop(Exception):
    pass


class Generator:
    def __init__(self, model, *, max_calls=11, max_input_tokens=65536,
                 max_output_tokens=4620):
        self.model = model
        self.max_calls = int(max_calls)
        self.max_input_tokens = int(max_input_tokens)
        self.max_output_tokens = int(max_output_tokens)
        self.calls = self.inputs = self.outputs = 0
        self.events = []

    def generate(self, prompt, mock_payload=None):
        # mock_payload is an unused legacy API argument, never an output source.
        messages = [dict(role='system', content='Follow the JSON protocol exactly. '
            'Propose checks using only the declared public specification. Model observations are advisory.'),
            dict(role='user', content=prompt)]
        try:
            n = int(self.model.encode(messages, 420).shape[1])
        except ValueError as exc:
            raise BudgetStop('review_context_budget_exhausted') from exc
        if (self.calls >= self.max_calls or self.inputs + n > self.max_input_tokens
                or self.outputs + 420 > self.max_output_tokens):
            raise BudgetStop('review_budget_exhausted')
        raw, event = self.model.generate(messages, 420)
        self.calls += 1
        self.inputs += event['input_tokens']
        self.outputs += event['generated_tokens']
        self.events.append(dict(event, messages=messages))
        return raw, dict(input_token_n=event['input_tokens'], output_token_n=event['generated_tokens'])


def review(f, model, row, pcr, method, depth, phase, continue_after_refutation=False):
    """Fresh history for every condition, with real tool feedback on later turns."""
    catalog = f.build_catalog(dict(code=row['answer'], language=row['language'],
        question=row['question'], public_test=row['public_tests']))
    if method == 'Evidence-Gated':
        raise RuntimeError('Evidence-Gated must be run through review_evidence_gated')
    syntax = f.syntax_precheck(row)
    state = 'REFUTED' if syntax['refuted'] else 'UNRESOLVED'
    turns, executions, requests = [], [], []
    generator = Generator(model)
    original_execute = f.execute_once_traced
    original_challenger = f.challenger_prompt
    check_events = []

    def counted(code, entry, lines):
        import time
        if len(check_events) >= 10:
            raise BudgetStop('execution_budget_exhausted')
        begin = time.perf_counter()
        result = original_execute(code, entry, lines)
        check_events.append(dict(seconds=time.perf_counter()-begin, status=result.get('status')))
        return result

    def prompt(actor, item, request, cat, prior):
        import json
        text = original_challenger(actor, item, request, cat, prior)
        text += '\nActual execution feedback from this run: ' + json.dumps(executions, ensure_ascii=False)
        if method == 'SingleAgent':
            text += '\nYou are continuing your own review as one persistent reviewer.'
        return text

    f.execute_once_traced = counted
    f.challenger_prompt = prompt
    stopped = None
    try:
        if not syntax['refuted']:
            turns.append(f.generate_lead_initial(generator, phase, row))
            for k in range(1, depth+1):
                # The legacy scheduler recognises these actor IDs when excluding
                # attempted routes. Single-agent identity is expressed in its
                # prompt, not by bypassing the scheduler's history accounting.
                actor = f.CHALLENGER_ACTORS[k-1]
                request = f.next_route_request(row, pcr, turns, actor, k)
                if request is None:
                    stopped = 'no_eligible_request'
                    break
                requests.append(request)
                challenger = f.generate_challenger(generator, phase, row, request, catalog, turns)
                turns.append(challenger)
                if challenger['proposals']:
                    # Same response opportunity and ceiling for all model review arms.
                    if method == 'SingleAgent':
                        own_prompt = f.lead_response_prompt(row, challenger['proposals'][0])
                        own_prompt += '\nContinue your own earlier review. You are the same single reviewer.'
                        reflection, _ = generator.generate(own_prompt)
                        turns.append(dict(actor='REVIEW_A',turn_type='SELF_REFLECTION',
                                          proposals=[],responses=[],observation=reflection))
                    else:
                        turns.append(f.generate_lead_response(generator, phase, row, challenger))
                    for proposal in challenger['proposals'][:1]:
                        result = f.compile_and_execute(row, proposal, catalog, pcr, actor, k)
                        executions.append(result)
                        if method != 'ToolDebate' and result['result'].get('admissible_path_grounded_refutation'):
                            state = 'REFUTED'
                if state == 'REFUTED' and not continue_after_refutation:
                    stopped = 'verified_failure'
                    break
    except BudgetStop as exc:
        stopped = str(exc)
    finally:
        f.execute_once_traced = original_execute
        f.challenger_prompt = original_challenger
    return dict(claim_state=state, syntax_precheck=syntax, turns=turns,
        selective_executions=executions, route_assignments=requests,
        model_events=generator.events, execution_events=check_events,
        review_model_calls=generator.calls, review_input_tokens=generator.inputs,
        review_output_tokens=generator.outputs, execution_calls=len(check_events), stopped=stopped,
        depth_requested=depth, independent_run=True, archived_history_read=False,
        tool_feedback_policy='raw_feedback_no_admission' if method=='ToolDebate' else 'deterministic_admission')


def review_evidence_gated(f, model, row, pcr, depth, phase, score_items,
                         method='FAIR-Code'):
    """Run blind role rounds, then a fixed candidate-relevance cross-review.

    Multi-agent reviewer prompts contain immutable facts, the assigned item,
    fixed role instructions, and the assigned options. The Lead output affects
    scheduling only; peer claims stay in a separate scheduler ledger.
    SingleAgent receives its own earlier turns and tool feedback. Neither
    condition treats an agent claim as evidence.
    """
    items = sorted((item for item in score_items
                    if item.get('dimension') == 'Correctness Verification'),
                   key=lambda item: int(item['item_index']))
    if not items:
        return {
            'claim_state': 'UNRESOLVED', 'syntax_precheck': {'refuted': False},
            'turns': [], 'selective_executions': [], 'route_assignments': [],
            'execution_calls': 0, 'review_model_calls': 0,
            'stopped': 'NO_ELIGIBLE_CORRECTNESS_SCORE_ITEM',
            'independent_run': True, 'archived_history_read': False,
            'tool_feedback_policy': 'NO_SCORE_ITEM_NO_REVIEW',
        }

    reviewers = tuple(f.CHALLENGER_ACTORS[:3])
    role_prompts = {
        reviewers[0]: 'Check task constraints, boundary cases, and whether the assigned behavior satisfies the stated contract.',
        reviewers[1]: 'Check state transitions, invariants, data flow, and whether the assigned path can violate them.',
        reviewers[2]: 'Take an adversarial test-design view: inspect edge cases and try to falsify the proposed behavior.',
    }
    single_role_by_depth = tuple(role_prompts[actor] for actor in reviewers)
    original_build_catalog = f.build_catalog
    original_lead_initial_prompt = f.lead_initial_prompt
    original_select_options = f.controller_selective_option_catalog
    original_next_request = f.next_route_request
    original_challenger_prompt = f.challenger_prompt
    original_validate = f.validate_challenger_candidate
    original_compile_and_execute = f.compile_and_execute
    original_execute_once = f.execute_once_traced
    current = {'item': items[0], 'score_item_id': score_item_identity(row['sample_id'], items[0])}
    # Lead + three proposal calls + at most three cross/self-relevance reviews.
    # Identical hard ceilings keep the single- and multi-agent evidence arms matched.
    generator = Generator(model, max_calls=7, max_output_tokens=2940)
    turns = []
    executions = []
    assignments = []
    candidate_reviews = []
    execution_events = []
    stopped = None

    def bound_build_catalog(artifact):
        return bind_public_assertions(original_build_catalog(artifact), row)

    def bound_lead_initial_prompt(row_arg):
        prompt = original_lead_initial_prompt(row_arg)
        index = {
            'fact_package_sha256': row['fact_package_sha256'],
            'rubric_sha256': row['rubric_sha256'],
            'score_items': [{
                'score_item_id': score_item_identity(row['sample_id'], item),
                'item_index': int(item['item_index']),
                'dimension': item['dimension'],
                'checklist': item['checklist'],
            } for item in score_items],
            'public_test_refs': declared_public_test_refs(row),
        }
        return (prompt + '\nIMMUTABLE FACT INDEX (read-only):\n'
                + json.dumps(index, ensure_ascii=False, sort_keys=True))

    def bound_select_options(catalog_arg, path_catalog, covered, maximum=24):
        eligible = [entry for entry in catalog_arg.get('entries', [])
                    if entry.get('test_ref')
                    and entry.get('test_ref_source') == 'EXACT_DECLARED_PUBLIC_ASSERTION']
        if not eligible:
            return []
        bound_catalog = dict(catalog_arg, entries=eligible)
        options = original_select_options(bound_catalog, path_catalog, covered, maximum)
        entry_lookup = {str(entry['catalog_id']): entry for entry in eligible}
        output = []
        for option in options:
            entry = entry_lookup.get(str(option.get('catalog_ref')))
            if entry is None:
                continue
            bound = dict(option,
                score_item_id=current['score_item_id'],
                test_ref=entry['test_ref'],
                public_assertion=entry.get('assertion'),
                item_index=int(current['item']['item_index']),
                dimension=str(current['item']['dimension']),
                checklist=str(current['item']['checklist']))
            binding = {
                'prior_binding_sha256': str(option.get('binding_sha256', '')),
                'score_item_id': bound['score_item_id'],
                'test_ref': bound['test_ref'],
                'item_index': bound['item_index'],
                'dimension': bound['dimension'],
                'checklist': bound['checklist'],
            }
            bound['binding_sha256'] = _canonical_sha256(binding)
            bound['option_ref'] = 'OPTION_' + bound['binding_sha256'][:16]
            output.append(bound)
        return output

    def bound_next_request(row_arg, pcr_map, prior_turns, actor, turn_depth):
        if method == 'SingleAgent':
            target_index = int(turn_depth) - 1
        else:
            target_index = reviewers.index(actor)
        target = items[target_index % len(items)]
        current.update(item=target,
                       score_item_id=score_item_identity(row['sample_id'], target))
        request = original_next_request(row_arg, pcr_map, prior_turns, actor, turn_depth)
        if request:
            covered = f.covered_selective_keys(prior_turns)
            alternatives = bound_select_options(
                catalog, request['controller_path_catalog'], covered, maximum=5)
            if not alternatives:
                return None
            request['controller_selective_option_catalog'] = alternatives
            request['controller_selective_option_catalog_sha256'] = f.sha_text(alternatives)
            request['controller_assigned_option_ref'] = None
            request['controller_assigned_option_only'] = len(alternatives) == 1
            request['model_choice_set_size'] = len(alternatives)
            request['score_item_id'] = current['score_item_id']
            request['item_index'] = int(target['item_index'])
            request['dimension'] = str(target['dimension'])
            request['checklist'] = str(target['checklist'])
            request['available_test_refs'] = [option['test_ref'] for option in alternatives]
        return request

    def bound_challenger_prompt(actor, row_arg, request, catalog_arg, prior_turns):
        role = (single_role_by_depth[int(request.get('depth', 1)) - 1]
                if method == 'SingleAgent'
                else role_prompts[actor])
        options = [{key: option.get(key) for key in (
            'option_ref', 'test_ref', 'public_assertion', 'path_ref',
            'path_quote', 'predicted_failure')}
            for option in request['controller_selective_option_catalog']]
        packet = {
            'sample_id': row['sample_id'],
            'fact_package_sha256': row['fact_package_sha256'],
            'artifact_sha256': row['artifact_sha256'],
            'public_task': row['question'],
            'assigned_score_item': {
                'score_item_id': request['score_item_id'],
                'item_index': request['item_index'],
                'dimension': request['dimension'],
                'checklist': request['checklist'],
            },
            'assigned_route': {
                'obligation_id': request['obligation_id'],
                'route_id': request['route_id'],
                'fragment': request['route_fragment'],
                'absolute_lines': [request['fragment_start_line'], request['fragment_end_line']],
            },
            'available_public_check_options': options,
            'choice_set_size': len(options),
        }
        prior = f.compact_prior(prior_turns)
        tool_feedback = executions if method == 'SingleAgent' else []
        return (
            f'You are {actor}, a fixed-role code reviewer. Your role is: {role}\n'
            'The Fact and assigned score item are immutable. Select at most one option_ref '
            'from available_public_check_options, or return an empty JSON array to abstain. '
            'Do not invent or edit tests, triggers, paths, failures, score items, or facts. '
            'Do not issue a score or program verdict. A reproduced failure alone does not prove '
            'that the failure is relevant to the assigned checklist. Return exactly [] or a '
            'one-element JSON array containing exactly {"proposal_type":"CHECK_REQUEST", '
            '"option_ref":"<one listed option_ref>", "consequence":"<task-visible consequence>"}.\n'
            'IMMUTABLE ASSIGNMENT AND OPTIONS:\n'
            + json.dumps(packet, ensure_ascii=False, sort_keys=True)
            + '\nPRIOR REVIEW CONTEXT (single-agent history only; multi-agent peers are hidden):\n'
            + json.dumps(prior, ensure_ascii=False, sort_keys=True)
            + '\nPRIOR TOOL FEEDBACK (single-agent history only):\n'
            + json.dumps(tool_feedback, ensure_ascii=False, sort_keys=True)
        )

    def bound_validate(entry, row_arg, request, catalog_arg):
        proposal = original_validate(entry, row_arg, request, catalog_arg)
        selected_option = next((option for option in request.get(
            'controller_selective_option_catalog', [])
            if str(option.get('option_ref')) == str(entry.get('option_ref'))), None)
        if selected_option is None:
            raise ValueError('CONTROLLER_OPTION_BINDING_MISMATCH')
        proposal.update(score_item_id=request['score_item_id'],
                        fact_package_sha256=row['fact_package_sha256'],
                        artifact_sha256=row['artifact_sha256'],
                        test_ref=selected_option['test_ref'],
                        item_index=request['item_index'],
                        dimension=request['dimension'],
                        checklist=request['checklist'],
                        public_assertion=selected_option.get('public_assertion'))
        proposal['proposal_sha256'] = f.sha_text({k:v for k,v in proposal.items()
                                                  if k!='proposal_sha256'})
        return proposal

    def counted_execute(code, entry, lines):
        import time
        if len(execution_events) >= 6:
            raise BudgetStop('execution_budget_exhausted')
        executed_artifact_sha256 = f.sha_text(code)
        if executed_artifact_sha256 != row['artifact_sha256']:
            raise RuntimeError('EXECUTOR_ARTIFACT_HASH_MISMATCH')
        event = {
            'sample_id': row['sample_id'],
            'fact_package_sha256_argument': row['fact_package_sha256'],
            'artifact_sha256_argument': executed_artifact_sha256,
            'test_ref_argument': entry.get('test_ref'),
            'catalog_entry_sha256_argument': entry.get('catalog_entry_sha256'),
            'test_ref_source_argument': entry.get('test_ref_source'),
            'absolute_lines_argument': list(lines),
        }
        begin = time.perf_counter()
        result = original_execute_once(code, entry, lines)
        result = dict(result)
        result['executor_invocation_binding'] = {
            'sample_id': row['sample_id'],
            'fact_package_sha256': row['fact_package_sha256'],
            'artifact_sha256': executed_artifact_sha256,
            'test_ref': entry.get('test_ref'),
            'catalog_entry_sha256': entry.get('catalog_entry_sha256'),
            'test_ref_source': entry.get('test_ref_source'),
        }
        event.update(seconds=time.perf_counter()-begin,
                     executed=result.get('executed'), status=result.get('status'),
                     executor_invocation_binding=result['executor_invocation_binding'])
        execution_events.append(event)
        return result

    def bound_compile_and_execute(row_arg, proposal, catalog_arg, pcr_map, actor, turn_depth):
        record = original_compile_and_execute(row_arg, proposal, catalog_arg, pcr_map, actor, turn_depth)
        entry = next((item for item in catalog_arg.get('entries', [])
                      if str(item.get('catalog_id')) == str(proposal.get('catalog_ref'))), None)
        binding_ok = bool(
            entry
            and proposal.get('fact_package_sha256') == row['fact_package_sha256']
            and proposal.get('artifact_sha256') == row['artifact_sha256']
            and entry.get('test_ref') == proposal.get('test_ref')
            and entry.get('test_ref_source') == 'EXACT_DECLARED_PUBLIC_ASSERTION'
            and entry.get('catalog_entry_sha256') == record.get('catalog_entry_sha256'))
        execution_result = record.get('result') or {}
        first_binding = (execution_result.get('first') or {}).get('executor_invocation_binding') or {}
        second_binding = (execution_result.get('second') or {}).get('executor_invocation_binding') or {}
        executor_binding_ok = bool(
            binding_ok
            and first_binding.get('test_ref') == proposal.get('test_ref')
            and second_binding.get('test_ref') == proposal.get('test_ref')
            and first_binding.get('catalog_entry_sha256') == record.get('catalog_entry_sha256')
            and second_binding.get('catalog_entry_sha256') == record.get('catalog_entry_sha256'))
        record.update(score_item_id=proposal['score_item_id'],
                      fact_package_sha256=row['fact_package_sha256'],
                      artifact_sha256=row['artifact_sha256'],
                      candidate_ref=f'C{int(turn_depth)}',
                      proposal_sha256=proposal.get('proposal_sha256'),
                      test_ref=proposal['test_ref'],
                      item_index=proposal['item_index'],
                      dimension=proposal['dimension'],
                      checklist=proposal['checklist'],
                      public_assertion=proposal.get('public_assertion'),
                      execution_argument_binding={
                          'fact_package_sha256': (
                              row['fact_package_sha256'] if executor_binding_ok else None),
                          'artifact_sha256': (
                              row['artifact_sha256'] if executor_binding_ok else None),
                          'test_ref': proposal['test_ref'] if executor_binding_ok else None,
                          'catalog_entry_sha256': record.get('catalog_entry_sha256') if executor_binding_ok else None,
                          'test_ref_source': entry.get('test_ref_source') if entry else None,
                          'catalog_lookup_match': binding_ok,
                          'both_executor_invocations_echoed_binding': executor_binding_ok,
                      })
        record['record_sha256'] = _canonical_sha256({
            k: v for k, v in record.items() if k != 'record_sha256'
        })
        return record

    def reseal_execution_record(execution):
        execution['record_sha256'] = _canonical_sha256({
            key: value for key, value in execution.items()
            if key != 'record_sha256'
        })

    def parse_relevance(raw, candidate_ref):
        text = raw.strip()
        if text.startswith('```'):
            import re
            text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return {'status': 'UNRESOLVED', 'reason': 'INVALID_JSON'}
        if (not isinstance(value, dict)
                or set(value) != {'candidate_ref', 'relevance', 'reason'}
                or value.get('candidate_ref') != candidate_ref
                or value.get('relevance') not in {'RELEVANT', 'NOT_RELEVANT', 'UNRESOLVED'}
                or not isinstance(value.get('reason'), str)
                or not value['reason'].strip()):
            return {'status': 'UNRESOLVED', 'reason': 'SCHEMA_OR_BINDING_MISMATCH'}
        return {'status': value['relevance'], 'reason': value['reason']}

    f.build_catalog = bound_build_catalog
    f.lead_initial_prompt = bound_lead_initial_prompt
    f.controller_selective_option_catalog = bound_select_options
    f.next_route_request = bound_next_request
    f.challenger_prompt = bound_challenger_prompt
    f.validate_challenger_candidate = bound_validate
    f.compile_and_execute = bound_compile_and_execute
    f.execute_once_traced = counted_execute
    try:
        syntax = f.syntax_precheck(row)
        catalog = bind_public_assertions(f.build_catalog(dict(
            code=row['answer'], language=row['language'], question=row['question'],
            public_test=row['public_tests'])), row)
        lead = f.generate_lead_initial(generator, phase, row)
        allowed_obligations = tuple(getattr(f, 'OBLIGATION_IDS', ()))
        lead_obligations = []
        for proposal in lead.get('proposals', []):
            obligation = proposal.get('obligation_id')
            if (proposal.get('proposal_type') == 'CHECK_REQUEST'
                    and obligation in allowed_obligations
                    and obligation not in lead_obligations):
                lead_obligations.append(obligation)
        obligation_plan = list(lead_obligations)
        obligation_plan.extend(
            obligation for obligation in allowed_obligations
            if obligation not in obligation_plan
        )
        lead_turns = [lead]
        turns.extend(lead_turns)

        review_round_n = min(max(int(depth), 0), len(reviewers))
        for index in range(review_round_n):
            actor = reviewers[index] if method != 'SingleAgent' else reviewers[0]
            depth_index = index + 1
            reviewer_context = [] if method != 'SingleAgent' else list(turns)
            scheduler_context = (list(turns) if method == 'SingleAgent'
                                 else list(candidate_reviews))
            target_obligation = (
                obligation_plan[depth_index - 1]
                if depth_index <= len(obligation_plan) else None
            )
            planned_routes = (
                {key: value for key, value in pcr.items()
                 if isinstance(key, tuple) and len(key) == 2
                 and key[1] == target_obligation}
                if target_obligation is not None else {}
            )
            used_lead_plan = bool(planned_routes)
            if not used_lead_plan:
                planned_routes = pcr
            request = f.next_route_request(
                row, planned_routes, scheduler_context, actor, depth_index)
            if request is None and used_lead_plan:
                request = f.next_route_request(
                    row, pcr, scheduler_context, actor, depth_index)
                used_lead_plan = False
            if request is None:
                candidate_reviews.append({
                    'actor': actor, 'depth': depth_index,
                    'status': 'NO_ELIGIBLE_ROUTE', 'proposals': [],
                    'lead_plan_obligation': target_obligation,
                    'lead_plan_source': 'NO_ELIGIBLE_ROUTE'})
                continue
            assignments.append(request)
            request['lead_plan_obligation'] = target_obligation
            request['lead_plan_source'] = (
                'LEAD_CHECK_REQUEST' if used_lead_plan
                and target_obligation in lead_obligations
                else 'FROZEN_DEFAULT_ORDER' if used_lead_plan
                else 'GLOBAL_REMAINING_ROUTE_FALLBACK'
            )
            challenger = f.generate_challenger(
                generator, phase, row, request, catalog, reviewer_context)
            candidate_reviews.append(challenger)
            if challenger.get('proposals'):
                proposal = challenger['proposals'][0]
                execution = f.compile_and_execute(
                    row, proposal, catalog, pcr, actor, depth_index)
                executions.append(execution)
            if method == 'SingleAgent':
                turns.append(challenger)
                if challenger.get('proposals'):
                    turns.append({
                        'actor': 'CONTROLLER_TOOL_FEEDBACK',
                        'turn_type': 'EXECUTION_FEEDBACK',
                        'proposals': [],
                        'execution_refs': [executions[-1].get('candidate_ref')],
                    })

        cross_examinations = []
        for index, execution in enumerate(executions):
            proposal = next((proposal for turn in candidate_reviews
                             for proposal in turn.get('proposals', [])
                             if proposal.get('proposal_sha256') == execution.get('proposal_sha256')), None)
            if proposal is None:
                execution['item_relevance_review'] = {
                    'status': 'UNRESOLVED', 'reason': 'PROPOSAL_RECORD_MISSING'}
                reseal_execution_record(execution)
                continue
            candidate_index = int(execution['candidate_ref'][1:]) - 1
            reviewer = reviewers[0] if method == 'SingleAgent' else reviewers[(candidate_index + 1) % 3]
            item_packet = {
                'candidate_ref': execution['candidate_ref'],
                'fact_package_sha256': row['fact_package_sha256'],
                'artifact_sha256': row['artifact_sha256'],
                'score_item_id': execution.get('score_item_id'),
                'dimension': execution.get('dimension'),
                'checklist': execution.get('checklist'),
                'public_test': execution.get('public_assertion'),
                'test_ref': execution.get('test_ref'),
                'program_path_claim': {
                    'path_quote': execution.get('path_quote'),
                    'absolute_lines': execution.get('path_quote_absolute_lines'),
                    'predicted_failure': execution.get('predicted_failure'),
                    'consequence': execution.get('consequence'),
                },
                'execution_record': execution.get('result'),
            }
            prompt = (
                f'You are {reviewer}, performing the pre-registered cross-review. '
                'The Fact package hash, artifact hash, score item, and execution record are read-only. Decide only whether '
                'this exact public-test counterexample directly bears on the exact checklist. '
                'Do not set a score or program verdict. A reproduced program failure alone does '
                'not establish checklist relevance. Return exactly JSON with keys candidate_ref, '
                'relevance, reason. relevance must be RELEVANT, NOT_RELEVANT, or UNRESOLVED. '
                'Use UNRESOLVED if the checklist-to-test relation is not clear from the public facts.\n'
                + json.dumps(item_packet, ensure_ascii=False, sort_keys=True))
            raw, _ = generator.generate(prompt)
            relevance = parse_relevance(raw, execution['candidate_ref'])
            relevance.update({
                'reviewer': reviewer,
                'review_mode': 'SELF_REVIEW' if method == 'SingleAgent' else 'BLIND_CROSS_REVIEW',
                'prompt': prompt,
                'raw_response': raw,
            })
            execution['item_relevance_review'] = relevance
            reseal_execution_record(execution)
            cross_examinations.append(relevance)

        claim_state = 'REFUTED' if syntax.get('refuted') or any(
            (execution.get('result') or {}).get('admissible_path_grounded_refutation') is True
            for execution in executions) else 'UNRESOLVED'
        return {
            'claim_state': claim_state,
            'syntax_precheck': syntax,
            'turns': candidate_reviews,
            'lead_turn': lead,
            'selective_executions': executions,
            'route_assignments': assignments,
            'lead_obligation_plan': obligation_plan,
            'lead_plan_source': (
                'LEAD_CHECK_REQUESTS_WITH_FROZEN_DEFAULT_FILL'
                if lead_obligations else 'FROZEN_DEFAULT_ORDER'
            ),
            'lead_plan_proposal_sha256': lead.get('turn_sha256'),
            'cross_examinations': cross_examinations,
            'cross_review_complete': all(
                'item_relevance_review' in execution for execution in executions),
            'execution_events': execution_events,
            'execution_calls': len(execution_events),
            'review_model_events': generator.events,
            'review_model_calls': generator.calls,
            'review_input_tokens': generator.inputs,
            'review_output_tokens': generator.outputs,
            'stopped': stopped or ('SYNTAX_PRECHECK_REFUTED' if syntax.get('refuted') else None),
            'depth_requested': review_round_n,
            'independent_run': True,
            'archived_history_read': False,
            'tool_feedback_policy': 'PROGRAM_CLAIM_REQUIRES_CONTROLLER_EXECUTION; ITEM_RELEVANCE_REQUIRES_CROSS_REVIEW',
            'agent_topology': (
                'THREE_ROLE_CONDITIONED_REVIEWERS_BLIND_FIRST_ROUND_AND_ROTATING_CROSS_REVIEW'
                if method != 'SingleAgent' else 'ONE_PERSISTENT_REVIEWER_THREE_TURNS_AND_SELF_REVIEW'),
            'input_separation_policy': {
                'lead_hypotheses_shared_with_multi_reviewers': False,
                'peer_claims_shared_with_multi_reviewers': False,
                'lead_plan_used_for_scheduler_only': True,
                'route_use_ledger_exposed_to_reviewers': False,
            },
            'same_checkpoint_role_conditioned_calls': True,
            'fixed_role_prompts': (
                role_prompts if method != 'SingleAgent'
                else {'REVIEW_A_DEPTH_VIEWS': list(single_role_by_depth)}),
            'score_item_ids': {
                int(item['item_index']): score_item_identity(row['sample_id'], item)
                for item in items
            },
        }
    except BudgetStop as exc:
        stopped = str(exc)
        return {
            'claim_state': 'REFUTED' if any(
                (execution.get('result') or {}).get('admissible_path_grounded_refutation') is True
                for execution in executions) else 'UNRESOLVED',
            'syntax_precheck': locals().get('syntax', {'refuted': False}),
            'turns': candidate_reviews,
            'lead_turn': locals().get('lead'),
            'selective_executions': executions,
            'route_assignments': assignments,
            'lead_obligation_plan': locals().get('obligation_plan', []),
            'lead_plan_source': (
                'LEAD_CHECK_REQUESTS_WITH_FROZEN_DEFAULT_FILL'
                if locals().get('lead_obligations') else 'FROZEN_DEFAULT_ORDER'
            ),
            'lead_plan_proposal_sha256': (locals().get('lead') or {}).get('turn_sha256'),
            'cross_examinations': list(locals().get('cross_examinations', [])),
            'cross_review_complete': all(
                'item_relevance_review' in execution for execution in executions),
            'cross_review_pending_candidate_refs': [
                execution.get('candidate_ref') for execution in executions
                if 'item_relevance_review' not in execution
            ],
            'lead_turn': locals().get('lead'),
            'execution_events': execution_events,
            'execution_calls': len(execution_events),
            'review_model_events': generator.events,
            'review_model_calls': generator.calls,
            'review_input_tokens': generator.inputs,
            'review_output_tokens': generator.outputs,
            'stopped': stopped,
            'depth_requested': min(max(int(depth), 0), len(reviewers)),
            'independent_run': True,
            'archived_history_read': False,
            'tool_feedback_policy': 'BUDGET_STOP_FAILS_CLOSED',
            'agent_topology': 'INCOMPLETE_DUE_TO_BUDGET_STOP',
            'same_checkpoint_role_conditioned_calls': True,
        }
    finally:
        f.build_catalog = original_build_catalog
        f.lead_initial_prompt = original_lead_initial_prompt
        f.controller_selective_option_catalog = original_select_options
        f.next_route_request = original_next_request
        f.challenger_prompt = original_challenger_prompt
        f.validate_challenger_candidate = original_validate
        f.compile_and_execute = original_compile_and_execute
        f.execute_once_traced = original_execute_once
