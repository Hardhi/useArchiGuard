"""Lead-selected, item-bound Reviewer activation for the v12 protocol."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping

from runtime_support import (
    BudgetStop,
    Generator,
    _canonical_sha256,
    bind_public_assertions,
    declared_public_test_refs,
    score_item_identity,
)


MAX_REVIEWERS = 5
MAX_CANDIDATE_CALLBACKS = 2 * MAX_REVIEWERS
NO_PROGRESS_PATIENCE = 2
MAX_REVIEW_MODEL_CALLS = 1 + (3 * MAX_REVIEWERS)
MAX_REVIEW_INPUT_TOKENS = 65536
MAX_REVIEW_OUTPUT_TOKENS = MAX_REVIEW_MODEL_CALLS * 420
ROLE_PROMPTS = {
    # Exact actor IDs exported by the frozen V148F R4 runtime.
    "REVIEW_A": "Check task constraints, boundary cases, and the stated contract.",
    "REVIEW_B": "Trace state transitions, invariants, and data flow along the assigned path.",
    "REVIEW_C": "Use adversarial test design to try to falsify the assigned behavior.",
    "REVIEW_D": "Inspect input validation, exceptional paths, and contract checks.",
    "REVIEW_E": "Inspect interactions between branches and possible unintended side effects.",
}


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _parse_lead_action(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    action = value.get("action")
    if action == "STOP":
        required = {"action", "reason"}
        allowed = required | {"claim"}
        if not required.issubset(value) or set(value) - allowed:
            return None
        if not isinstance(value.get("reason"), str) or not value["reason"].strip():
            return None
        if "claim" in value and not isinstance(value["claim"], str):
            return None
        return value
    if action == "ACTIVATE":
        required = {"action", "reviewer_id", "obligation_id", "score_item_id"}
        allowed = required | {"claim"}
        if not required.issubset(value) or set(value) - allowed:
            return None
        if not all(isinstance(value.get(k), str) and value[k].strip()
                   for k in required - {"action"}):
            return None
        if "claim" in value and not isinstance(value["claim"], str):
            return None
        return value
    return None


def _validated_reviewer_pool(f, method: str) -> tuple[str, ...]:
    if method not in {"LeadSelected", "SingleAgent", "NonSelectiveMatchedCount"}:
        raise ValueError("UNKNOWN_REVIEWER_METHOD")
    actors = tuple(getattr(f, "CHALLENGER_ACTORS", ()))
    if (
        not actors
        or len(actors) > MAX_REVIEWERS
        or len(set(actors)) != len(actors)
        or any(actor not in ROLE_PROMPTS for actor in actors)
    ):
        raise RuntimeError("FROZEN_RUNTIME_REVIEWER_POOL_INVALID")
    if int(getattr(f, "NO_PROGRESS_PATIENCE", -1)) != NO_PROGRESS_PATIENCE:
        raise RuntimeError("FROZEN_RUNTIME_NO_PROGRESS_POLICY_MISMATCH")
    return actors


def _matched_count_action(
    actions: list[dict[str, str]],
    sample_id: str,
    turn_index: int,
    seed: int = 42,
) -> dict[str, str]:
    """Choose an eligible reviewer/obligation/item tuple without model input."""
    if not actions:
        raise ValueError("MATCHED_COUNT_SCHEDULE_HAS_NO_ELIGIBLE_ACTION")
    canonical_actions = sorted(
        ({
            "reviewer_id": str(item["reviewer_id"]),
            "obligation_id": str(item["obligation_id"]),
            "score_item_id": str(item["score_item_id"]),
        } for item in actions),
        key=lambda item: (item["reviewer_id"], item["obligation_id"], item["score_item_id"]),
    )
    digest = hashlib.sha256(
        f"fair-code-v12-matched-count|{seed}|{sample_id}|{turn_index}".encode("utf-8")
    ).digest()
    action_index = int.from_bytes(digest[:8], "big") % len(canonical_actions)
    return {
        "action": "ACTIVATE",
        **canonical_actions[action_index],
        "claim": "PRE_REGISTERED_CONTENT_INDEPENDENT_SCHEDULE",
    }


def _consecutive_no_progress(
    turns: list[Mapping[str, Any]], reviewer_ids: tuple[str, ...],
) -> int:
    attempts = [turn for turn in turns if turn.get("actor") in reviewer_ids]
    count = 0
    for turn in reversed(attempts):
        if int(turn.get("accepted_entry_n", 0)) != 0:
            break
        count += 1
    return count


def _has_verified_refutation(executions: list[Mapping[str, Any]]) -> bool:
    return any(
        (execution.get("result") or {}).get("admissible_path_grounded_refutation") is True
        for execution in executions
    )


def _normalized_interaction_history(
    turns: list[Mapping[str, Any]], executions: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expose a compact, explicitly non-factual summary of this run only."""
    history: list[dict[str, Any]] = []
    for turn in turns[-12:]:
        proposals = [{
            "obligation_id": proposal.get("obligation_id"),
            "observation": proposal.get("observation"),
            "consequence": proposal.get("consequence"),
            "proposal_type": proposal.get("proposal_type"),
            "status": "ADVISORY_NOT_FACT",
        } for proposal in turn.get("proposals", [])]
        responses = [{
            "response_type": response.get("response_type"),
            "observation": response.get("observation"),
            "status": "ADVISORY_NOT_FACT",
        } for response in turn.get("responses", [])]
        history.append({
            "actor": turn.get("actor"),
            "turn_type": turn.get("turn_type"),
            "score_item_id": turn.get("score_item_id"),
            "proposals": proposals,
            "responses": responses,
        })
    for execution in executions[-MAX_REVIEWERS:]:
        result = execution.get("result") or {}
        history.append({
            "actor": "CONTROLLER",
            "turn_type": "PUBLIC_CHECK_RESULT",
            "score_item_id": execution.get("score_item_id"),
            "test_ref": execution.get("test_ref"),
            "first_status": (result.get("first") or {}).get("status"),
            "second_status": (result.get("second") or {}).get("status"),
            "reproducible": result.get("reproducible"),
            "verified_item_bound_refutation": result.get(
                "admissible_path_grounded_refutation"
            ) is True,
            "status": "PUBLIC_EXECUTION_OBSERVATION_NOT_GLOBAL_VERDICT",
        })
    return history


def _routes_for_obligation(
    pcr: Mapping[Any, Mapping[str, Any]],
    sample_id: str,
    obligation_id: str,
    obligation_ids: tuple[str, ...],
) -> dict[Any, Mapping[str, Any]]:
    """Keep the frozen runtime's complete PCR key contract but expose one route."""
    obligations = tuple(str(value) for value in obligation_ids)
    if obligation_id not in obligations or len(obligations) != len(set(obligations)):
        raise ValueError("UNKNOWN_OR_DUPLICATED_ROUTE_OBLIGATION")
    expected_keys = {(sample_id, value) for value in obligations}
    if set(pcr) != expected_keys:
        raise ValueError("FROZEN_RUNTIME_PCR_OBLIGATION_SET_MISMATCH")
    result: dict[Any, Mapping[str, Any]] = {}
    for key in expected_keys:
        record = pcr[key]
        result[key] = record if key[1] == obligation_id else dict(record, regions=[])
    return result


def review_lead_selected_v12(
    f,
    model,
    row: Mapping[str, Any],
    pcr: Mapping[Any, Any],
    depth: int,
    phase: str,
    score_items: list[Mapping[str, Any]],
    *,
    method: str = "LeadSelected",
    matched_count: int | None = None,
    schedule_seed: int = 42,
) -> dict[str, Any]:
    """Run one strictly validated Lead decision per Reviewer activation.

    The multi-agent method has at most five distinct Reviewers. Invalid Lead
    plans stop the review; they are never default-filled, truncated, retried,
    or silently omitted from the enclosing experiment denominator.
    """
    items = sorted(
        (dict(item) for item in score_items
         if item.get("dimension") == "Correctness Verification"),
        key=lambda item: int(item["item_index"]),
    )
    if not items:
        return {
            "claim_state": "UNRESOLVED", "syntax_precheck": {"refuted": False},
            "turns": [], "selective_executions": [], "route_assignments": [],
            "lead_decisions": [], "execution_calls": 0, "review_model_calls": 0,
            "stopped": "NO_ELIGIBLE_CODE_GENERATION_CORRECTNESS_ITEM",
            "reviewer_activation_count": 0, "distinct_reviewer_count": 0,
            "invalid_lead_plan": False, "independent_run": True,
            "archived_history_read": False,
        }

    all_reviewers = _validated_reviewer_pool(f, method)
    if method == "SingleAgent":
        reviewers = all_reviewers[:1]
        activation_ceiling = 1
    elif method == "NonSelectiveMatchedCount":
        if type(matched_count) is not int or not 0 <= matched_count <= MAX_REVIEWERS:
            raise ValueError("MATCHED_REVIEWER_COUNT_OUT_OF_RANGE")
        reviewers = all_reviewers
        activation_ceiling = matched_count
    else:
        reviewers = all_reviewers
        activation_ceiling = min(MAX_REVIEWERS, max(0, int(depth)))
    if not reviewers:
        raise RuntimeError("FROZEN_RUNTIME_HAS_NO_REVIEWER_POOL")

    original_build_catalog = f.build_catalog
    original_lead_initial_prompt = f.lead_initial_prompt
    original_generate_lead_initial = f.generate_lead_initial
    original_generate_lead_response = f.generate_lead_response
    original_select_options = f.controller_selective_option_catalog
    original_next_request = f.next_route_request
    original_challenger_prompt = f.challenger_prompt
    original_validate = f.validate_challenger_candidate
    original_compile_and_execute = f.compile_and_execute
    original_execute_once = f.execute_once_traced

    current: dict[str, Any] = {
        "item": items[0],
        "score_item_id": score_item_identity(row["sample_id"], items[0]),
    }
    generator = Generator(
        model,
        max_calls=MAX_REVIEW_MODEL_CALLS,
        max_input_tokens=MAX_REVIEW_INPUT_TOKENS,
        max_output_tokens=MAX_REVIEW_OUTPUT_TOKENS,
    )
    reviewer_turns: list[dict[str, Any]] = []
    interaction_turns: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    execution_events: list[dict[str, Any]] = []
    used_reviewers: list[str] = []
    used_obligations: list[str] = []
    stopped: str | None = (
        "ZERO_REVIEWER_MATCHED_COUNT"
        if method == "NonSelectiveMatchedCount" and activation_ceiling == 0
        else None
    )
    invalid_lead_plan = False
    lead_initial_turn: dict[str, Any] | None = None

    def bound_build_catalog(artifact):
        return bind_public_assertions(original_build_catalog(artifact), row)

    def bound_select_options(catalog, path_catalog, covered, maximum=24):
        eligible = [entry for entry in catalog.get("entries", [])
                    if entry.get("test_ref")
                    and entry.get("test_ref_source") == "EXACT_DECLARED_PUBLIC_ASSERTION"]
        if not eligible:
            return []
        options = original_select_options(
            dict(catalog, entries=eligible), path_catalog, covered, maximum=5
        )
        lookup = {str(entry["catalog_id"]): entry for entry in eligible}
        result = []
        for option in options:
            entry = lookup.get(str(option.get("catalog_ref")))
            if entry is None:
                continue
            bound = dict(
                option,
                score_item_id=current["score_item_id"],
                item_index=int(current["item"]["item_index"]),
                dimension=str(current["item"]["dimension"]),
                checklist=str(current["item"]["checklist"]),
                test_ref=entry["test_ref"],
                public_assertion=entry.get("assertion"),
            )
            bound["binding_sha256"] = _sha({
                "option_binding_sha256": option.get("binding_sha256"),
                "score_item_id": bound["score_item_id"],
                "test_ref": bound["test_ref"],
                "item_index": bound["item_index"],
                "dimension": bound["dimension"],
                "checklist": bound["checklist"],
            })
            bound["option_ref"] = "OPTION_" + bound["binding_sha256"][:16]
            result.append(bound)
        return result

    def bound_challenger_prompt(actor, row_arg, request, catalog, prior_turns):
        # Later reviewers receive only this run's normalized advisory history.
        base = original_challenger_prompt(
            actor, row_arg, request, catalog,
            list(prior_turns),
        )
        assignment = {
            "sample_id": row["sample_id"],
            "fact_package_sha256": row["fact_package_sha256"],
            "artifact_sha256": row["artifact_sha256"],
            "score_item_id": request["score_item_id"],
            "item_index": request["item_index"],
            "dimension": request["dimension"],
            "checklist": request["checklist"],
            "rubric_sha256": row["rubric_sha256"],
        }
        return (
            f"\nFIXED REVIEW ROLE: {ROLE_PROMPTS[actor]}\n"
            "The assigned CodeCriticBench score item and checklist are immutable. "
            "Do not recommend a numerical score or a score cap. The Controller validates "
            "execution and binding; the scorer alone decides whether evidence is relevant "
            "under the official dimension rubric.\nASSIGNED SCORE ITEM:\n"
            + json.dumps(assignment, ensure_ascii=False, sort_keys=True)
            + "\n"
            + base
            + "\nCURRENT-RUN INTERACTION HISTORY (observations, not facts or verdicts):\n"
            + json.dumps(
                _normalized_interaction_history(interaction_turns, executions),
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    def bound_validate(entry, row_arg, request, catalog):
        proposal = original_validate(entry, row_arg, request, catalog)
        selected = next((option for option in request.get(
            "controller_selective_option_catalog", [])
            if str(option.get("option_ref")) == str(entry.get("option_ref"))), None)
        if selected is None:
            raise ValueError("CONTROLLER_OPTION_BINDING_MISMATCH")
        proposal.update(
            score_item_id=request["score_item_id"],
            fact_package_sha256=row["fact_package_sha256"],
            artifact_sha256=row["artifact_sha256"],
            test_ref=selected["test_ref"],
            item_index=request["item_index"],
            dimension=request["dimension"],
            checklist=request["checklist"],
            public_assertion=selected.get("public_assertion"),
        )
        proposal["proposal_sha256"] = _sha({
            key: value for key, value in proposal.items() if key != "proposal_sha256"
        })
        return proposal

    def counted_execute(code, entry, lines):
        if len(execution_events) >= MAX_CANDIDATE_CALLBACKS:
            raise BudgetStop("candidate_callback_budget_exhausted")
        artifact_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if artifact_sha != row["artifact_sha256"]:
            raise RuntimeError("EXECUTOR_ARTIFACT_HASH_MISMATCH")
        begin = time.perf_counter()
        binding = {
            "sample_id": row["sample_id"],
            "fact_package_sha256": row["fact_package_sha256"],
            "artifact_sha256": artifact_sha,
            "test_ref": entry.get("test_ref"),
            "catalog_entry_sha256": entry.get("catalog_entry_sha256"),
            "test_ref_source": entry.get("test_ref_source"),
        }
        try:
            result = dict(original_execute_once(code, entry, lines))
        except Exception as error:
            execution_events.append({
                **binding,
                "absolute_lines_argument": list(lines),
                "seconds": time.perf_counter() - begin,
                "executed": None,
                "status": "CALLBACK_EXCEPTION",
                "error_type": type(error).__name__,
            })
            raise
        result["executor_invocation_binding"] = binding
        execution_events.append({
            **binding,
            "absolute_lines_argument": list(lines),
            "seconds": time.perf_counter() - begin,
            "executed": result.get("executed"),
            "status": result.get("status"),
        })
        return result

    def bound_compile_and_execute(row_arg, proposal, catalog, pcr_map, actor, turn_depth):
        record = original_compile_and_execute(
            row_arg, proposal, catalog, pcr_map, actor, turn_depth
        )
        entry = next((item for item in catalog.get("entries", [])
                      if str(item.get("catalog_id")) == str(proposal.get("catalog_ref"))), None)
        result = record.get("result") or {}
        first = result.get("first") or {}
        second = result.get("second") or {}
        binding_ok = bool(
            entry
            and proposal.get("fact_package_sha256") == row["fact_package_sha256"]
            and proposal.get("artifact_sha256") == row["artifact_sha256"]
            and proposal.get("score_item_id") == current["score_item_id"]
            and proposal.get("test_ref") == entry.get("test_ref")
            and entry.get("test_ref_source") == "EXACT_DECLARED_PUBLIC_ASSERTION"
            and entry.get("catalog_entry_sha256") == record.get("catalog_entry_sha256")
            and (first.get("executor_invocation_binding") or {}).get("test_ref") == proposal.get("test_ref")
            and (second.get("executor_invocation_binding") or {}).get("test_ref") == proposal.get("test_ref")
        )
        record.update(
            score_item_id=proposal["score_item_id"],
            fact_package_sha256=row["fact_package_sha256"],
            artifact_sha256=row["artifact_sha256"],
            candidate_ref=f"C{int(turn_depth)}",
            proposal_sha256=proposal.get("proposal_sha256"),
            test_ref=proposal["test_ref"],
            item_index=proposal["item_index"],
            dimension=proposal["dimension"],
            checklist=proposal["checklist"],
            public_assertion=proposal.get("public_assertion"),
            item_relevance_review={
                "status": "SCORER_REQUIRED",
                "reviewer": None,
                "review_mode": "NO_CONTROLLER_RELEVANCE_PREJUDGMENT",
            },
            execution_argument_binding={
                "fact_package_sha256": row["fact_package_sha256"] if binding_ok else None,
                "artifact_sha256": row["artifact_sha256"] if binding_ok else None,
                "test_ref": proposal["test_ref"] if binding_ok else None,
                "catalog_entry_sha256": record.get("catalog_entry_sha256") if binding_ok else None,
                "test_ref_source": entry.get("test_ref_source") if entry else None,
                "catalog_lookup_match": binding_ok,
                "both_executor_invocations_echoed_binding": binding_ok,
            },
        )
        record["record_sha256"] = _canonical_sha256({
            key: value for key, value in record.items() if key != "record_sha256"
        })
        return record

    def obligation_routes(obligation):
        return _routes_for_obligation(
            pcr, row["sample_id"], obligation,
            tuple(getattr(f, "OBLIGATION_IDS", ())),
        )

    def available_actions():
        actions = []
        if syntax.get("refuted") or _has_verified_refutation(executions):
            return actions
        for actor in reviewers:
            if actor in used_reviewers:
                continue
            for obligation in getattr(f, "OBLIGATION_IDS", ()):
                if obligation in used_obligations:
                    continue
                subset = obligation_routes(obligation)
                if not subset:
                    continue
                for item in items:
                    item_id = score_item_identity(row["sample_id"], item)
                    current.update(item=item, score_item_id=item_id)
                    request = original_next_request(
                        row, subset, interaction_turns, actor, len(assignments) + 1
                    )
                    if request is not None:
                        actions.append({
                            "reviewer_id": actor,
                            "obligation_id": obligation,
                            "score_item_id": item_id,
                        })
        return actions

    def lead_prompt(actions, previous_claim):
        packet = {
            "sample_id": row["sample_id"],
            "fact_package_sha256": row["fact_package_sha256"],
            "rubric_sha256": row["rubric_sha256"],
            "task": row["question"],
            "candidate_code": row["answer"],
            "task_family": row.get("task_family", "CODE_GENERATION"),
            "eligible_score_items": [{
                "score_item_id": score_item_identity(row["sample_id"], item),
                "item_index": int(item["item_index"]),
                "dimension": item["dimension"],
                "checklist": item["checklist"],
            } for item in items],
            "available_actions": actions,
            "previous_lead_claim": previous_claim,
            "lead_initial_observations": [
                proposal.get("observation")
                for proposal in (lead_initial_turn or {}).get("proposals", [])
            ],
            "interaction_history": _normalized_interaction_history(
                interaction_turns, executions
            ),
            "reviewer_observations": [{
                "reviewer_id": turn.get("actor"),
                "obligation_id": ((turn.get("residual_evidence_requests") or [{}])[0]
                                   .get("obligation_id")),
                "proposal_consequences": [p.get("consequence") for p in turn.get("proposals", [])],
                "execution_summaries": [{
                    "test_ref": ex.get("test_ref"),
                    "first_status": ((ex.get("result") or {}).get("first") or {}).get("status"),
                    "second_status": ((ex.get("result") or {}).get("second") or {}).get("status"),
                    "reproducible": (ex.get("result") or {}).get("reproducible"),
                    "admissible_path_grounded_refutation":
                        (ex.get("result") or {}).get("admissible_path_grounded_refutation"),
                } for ex in executions if ex.get("actor") == turn.get("actor")],
            } for turn in reviewer_turns],
        }
        return (
            "You are the Lead in a CodeCriticBench-aligned, evidence-seeking review. "
            "The Lead has already recorded an initial localization observation. At each turn, "
            "either ACTIVATE exactly one unused Reviewer for one available obligation and one "
            "Correctness Verification checklist item, or STOP. You may activate zero to five "
            "distinct Reviewers. Do not request defaults, invent a route, or repeat a Reviewer "
            "or obligation. Do not output or change a score, label, score cap, or verdict. "
            "Reviewer and execution observations are not immutable facts; no score is supplied. "
            "Return exactly one JSON object. ACTIVATE requires exactly these fields: "
            "{\"action\":\"ACTIVATE\",\"reviewer_id\":\"...\","
            "\"obligation_id\":\"...\",\"score_item_id\":\"...\"}. "
            "You may add one optional string field \"claim\" with a brief rationale; "
            "omitting it is valid. STOP requires exactly {\"action\":\"STOP\","
            "\"reason\":\"...\"}; it may also include optional string \"claim\". "
            "No other keys or prose.\nIMMUTABLE FACTS AND CURRENT OPTIONS:\n"
            + json.dumps(packet, ensure_ascii=False, sort_keys=True)
        )

    def reseal(record):
        record["record_sha256"] = _canonical_sha256({
            key: value for key, value in record.items() if key != "record_sha256"
        })

    def reseal_turn(turn):
        turn["turn_sha256"] = _sha({
            key: value for key, value in turn.items() if key != "turn_sha256"
        })

    f.build_catalog = bound_build_catalog
    f.controller_selective_option_catalog = bound_select_options
    f.challenger_prompt = bound_challenger_prompt
    f.validate_challenger_candidate = bound_validate
    f.compile_and_execute = bound_compile_and_execute
    f.execute_once_traced = counted_execute
    try:
        syntax = f.syntax_precheck(row)
        catalog = bind_public_assertions(f.build_catalog({
            "code": row["answer"], "language": row["language"],
            "question": row["question"], "public_test": row["public_tests"],
        }), row)
        previous_claim = ""
        if syntax.get("refuted"):
            stopped = "SYNTAX_PRECHECK_REFUTED_NO_REVIEW"
        else:
            lead_initial_turn = original_generate_lead_initial(generator, phase, row)
            lead_initial_turn["score_item_id"] = None
            lead_initial_turn["advisory_only"] = True
            reseal_turn(lead_initial_turn)
            interaction_turns.append(lead_initial_turn)
            for turn_index in range(activation_ceiling):
                actions = available_actions()
                if not actions:
                    stopped = (
                        "TWO_CONSECUTIVE_REVIEWERS_WITHOUT_VALID_REQUEST"
                        if _consecutive_no_progress(reviewer_turns, reviewers)
                        >= NO_PROGRESS_PATIENCE
                        else "NO_ELIGIBLE_RESIDUAL_ROUTE"
                    )
                    break
                if method == "NonSelectiveMatchedCount":
                    action = _matched_count_action(
                        actions, row["sample_id"], turn_index + 1, schedule_seed
                    )
                    decision = {
                        "actor": "CONTROLLER_SCHEDULE",
                        "turn_type": "NONSELECTIVE_MATCHED_COUNT_ASSIGNMENT",
                        "turn_index": turn_index + 1,
                        "parsed_action": action,
                        "schedule_seed": schedule_seed,
                        "schedule_source": "SHA256_SAMPLE_ID_AND_TURN_INDEX_ONLY",
                        "model_call": False,
                    }
                else:
                    prompt = lead_prompt(actions, previous_claim)
                    raw, event = generator.generate(prompt)
                    action = _parse_lead_action(raw)
                    decision = {
                        "actor": "LEAD",
                        "turn_type": "LEAD_ACTIVATION_DECISION",
                        "turn_index": turn_index + 1,
                        "prompt": prompt,
                        "raw_response": raw,
                        "raw_response_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                        "model_event": event,
                        "parsed_action": action,
                        "advisory_only": True,
                    }
                decision["turn_sha256"] = _sha(decision)
                decisions.append(decision)
                if action is None:
                    invalid_lead_plan = True
                    stopped = "INVALID_LEAD_PLAN"
                    break
                previous_claim = action.get("claim", "")
                if action["action"] == "STOP":
                    stopped = "LEAD_STOP:" + action["reason"]
                    break

                allowed_triples = {
                    (x["reviewer_id"], x["obligation_id"], x["score_item_id"])
                    for x in actions
                }
                actor = action["reviewer_id"]
                obligation = action["obligation_id"]
                item_lookup = {
                    score_item_identity(row["sample_id"], item): item for item in items
                }
                if (
                    (actor, obligation, action["score_item_id"]) not in allowed_triples
                    or actor in used_reviewers
                    or action["score_item_id"] not in item_lookup
                ):
                    invalid_lead_plan = True
                    stopped = "INVALID_LEAD_PLAN"
                    decision["validation_error"] = "UNAVAILABLE_OR_REPEATED_ACTIVATION_BINDING"
                    reseal_turn(decision)
                    break

                target = item_lookup[action["score_item_id"]]
                current.update(item=target, score_item_id=action["score_item_id"])
                request = original_next_request(
                    row, obligation_routes(obligation), interaction_turns, actor,
                    len(assignments) + 1,
                )
                if request is None:
                    invalid_lead_plan = True
                    stopped = "INVALID_LEAD_PLAN_ROUTE_BINDING_FAILURE"
                    decision["validation_error"] = "ROUTE_NOT_AVAILABLE_AT_EXECUTION"
                    reseal_turn(decision)
                    break
                request.update(
                    score_item_id=action["score_item_id"],
                    item_index=int(target["item_index"]),
                    dimension=str(target["dimension"]),
                    checklist=str(target["checklist"]),
                    fact_package_sha256=row["fact_package_sha256"],
                    rubric_sha256=row["rubric_sha256"],
                    lead_claim=action.get("claim", ""),
                    activation_event_sha256=decision["turn_sha256"],
                    lead_decision_sha256=(
                        decision["turn_sha256"]
                        if method != "NonSelectiveMatchedCount" else None
                    ),
                    lead_plan_source=(
                        "PRE_REGISTERED_CONTENT_INDEPENDENT_SCHEDULE"
                        if method == "NonSelectiveMatchedCount"
                        else "EXPLICIT_VALIDATED_LEAD_ACTIVATION"
                    ),
                )
                assignments.append(dict(request))
                used_reviewers.append(actor)
                used_obligations.append(obligation)
                challenger = f.generate_challenger(
                    generator, phase, row, request, catalog, interaction_turns
                )
                challenger["activation_event_sha256"] = decision["turn_sha256"]
                challenger["lead_decision_sha256"] = (
                    decision["turn_sha256"]
                    if method != "NonSelectiveMatchedCount" else None
                )
                challenger["score_item_id"] = action["score_item_id"]
                challenger["dimension"] = target["dimension"]
                challenger["checklist"] = target["checklist"]
                reseal_turn(challenger)
                reviewer_turns.append(challenger)
                interaction_turns.append(challenger)
                if challenger.get("proposals"):
                    lead_response = original_generate_lead_response(
                        generator, phase, row, challenger
                    )
                    lead_response.update(
                        score_item_id=action["score_item_id"],
                        reviewer_id=actor,
                        obligation_id=obligation,
                        advisory_only=True,
                    )
                    reseal_turn(lead_response)
                    interaction_turns.append(lead_response)
                    execution = f.compile_and_execute(
                        row, challenger["proposals"][0], catalog, pcr,
                        actor, len(assignments),
                    )
                    execution["actor"] = actor
                    execution["activation_event_sha256"] = decision["turn_sha256"]
                    execution["lead_decision_sha256"] = (
                        decision["turn_sha256"]
                        if method != "NonSelectiveMatchedCount" else None
                    )
                    reseal(execution)
                    executions.append(execution)
                    if (execution.get("result") or {}).get(
                        "admissible_path_grounded_refutation"
                    ) is True:
                        stopped = "STOP_AFTER_VERIFIED_ITEM_BOUND_REFUTATION"
                        break
        if stopped is None:
            stopped = (
                "MATCHED_COUNT_REACHED"
                if method == "NonSelectiveMatchedCount"
                else "REVIEWER_ACTIVATION_BUDGET_EXHAUSTED"
            )
        claim_state = "REFUTED" if syntax.get("refuted") or _has_verified_refutation(executions) else "UNRESOLVED"
        return {
            "claim_state": claim_state,
            "syntax_precheck": syntax,
            "turns": interaction_turns,
            "reviewer_turns": reviewer_turns,
            "lead_initial_turn": lead_initial_turn,
            "lead_response_turns": [
                turn for turn in interaction_turns
                if turn.get("turn_type") == "LEAD_RESPONSE"
            ],
            "interaction_history": _normalized_interaction_history(
                interaction_turns, executions
            ),
            "lead_decisions": decisions,
            "selective_executions": executions,
            "route_assignments": assignments,
            "lead_plan_source": (
                "PRE_REGISTERED_CONTENT_INDEPENDENT_SCHEDULE"
                if method == "NonSelectiveMatchedCount"
                else "STRICT_TURN_BY_TURN_ACTIVATE_OR_STOP_NO_DEFAULTS"
            ),
            "reviewer_activations": used_reviewers,
            "reviewer_activation_count": len(used_reviewers),
            "distinct_reviewer_count": len(set(used_reviewers)),
            "lead_plan_invalid": invalid_lead_plan,
            "invalid_lead_plan": invalid_lead_plan,
            "cross_review_complete": False,
            "semantic_relevance_policy": "SCORER_JUDGES_UNDER_OFFICIAL_ITEM_RUBRIC_NO_CONTROLLER_PREJUDGMENT",
            "execution_events": execution_events,
            "execution_calls": len(execution_events),
            "review_model_events": generator.events,
            "review_model_calls": generator.calls,
            "review_input_tokens": generator.inputs,
            "review_output_tokens": generator.outputs,
            "stopped": stopped or "REVIEWER_ACTIVATION_BUDGET_EXHAUSTED",
            "stop_reason_code": stopped or "REVIEWER_ACTIVATION_BUDGET_EXHAUSTED",
            "consecutive_no_valid_request_count": _consecutive_no_progress(
                reviewer_turns, reviewers
            ),
            "no_progress_patience": NO_PROGRESS_PATIENCE,
            "review_model_call_budget": MAX_REVIEW_MODEL_CALLS,
            "depth_requested": activation_ceiling,
            "requested_matched_reviewer_count": matched_count,
            "matched_count_attained": (
                len(used_reviewers) == matched_count
                if method == "NonSelectiveMatchedCount" else None
            ),
            "independent_run": True,
            "archived_history_read": False,
            "tool_feedback_policy": "DOUBLE_REPLAY_AND_EXACT_BINDING; SCORE_RELEVANCE_UNDER_FROZEN_RUBRIC",
            "agent_topology": (
                "CONTENT_INDEPENDENT_HASH_SCHEDULE_MATCHED_TO_PRIMARY_REVIEWER_COUNT"
                if method == "NonSelectiveMatchedCount" else
                "LEAD_SELECTS_UP_TO_FIVE_UNIQUE_REVIEWERS_TURN_BY_TURN"
                if method != "SingleAgent" else "LEAD_ACTIVATES_AT_MOST_ONE_SINGLE_REVIEWER"
            ),
            "score_item_ids": {
                int(item["item_index"]): score_item_identity(row["sample_id"], item)
                for item in items
            },
            "maximum_reviewers": MAX_REVIEWERS,
            "maximum_candidate_callbacks": MAX_CANDIDATE_CALLBACKS,
            "maximum_double_replay_attempts": MAX_CANDIDATE_CALLBACKS // 2,
        }
    except BudgetStop as error:
        return {
            "claim_state": "REFUTED" if _has_verified_refutation(executions) else "UNRESOLVED",
            "syntax_precheck": locals().get("syntax", {"refuted": False}),
            "turns": interaction_turns,
            "reviewer_turns": reviewer_turns,
            "lead_initial_turn": lead_initial_turn,
            "lead_response_turns": [
                turn for turn in interaction_turns
                if turn.get("turn_type") == "LEAD_RESPONSE"
            ],
            "interaction_history": _normalized_interaction_history(
                interaction_turns, executions
            ),
            "lead_decisions": decisions,
            "selective_executions": executions,
            "route_assignments": assignments,
            "reviewer_activations": used_reviewers,
            "reviewer_activation_count": len(used_reviewers),
            "distinct_reviewer_count": len(set(used_reviewers)),
            "lead_plan_invalid": invalid_lead_plan,
            "invalid_lead_plan": invalid_lead_plan,
            "execution_events": execution_events,
            "execution_calls": len(execution_events),
            "review_model_events": generator.events,
            "review_model_calls": generator.calls,
            "review_input_tokens": generator.inputs,
            "review_output_tokens": generator.outputs,
            "stopped": str(error),
            "stop_reason_code": str(error),
            "consecutive_no_valid_request_count": _consecutive_no_progress(
                reviewer_turns, reviewers
            ),
            "no_progress_patience": NO_PROGRESS_PATIENCE,
            "review_model_call_budget": MAX_REVIEW_MODEL_CALLS,
            "depth_requested": activation_ceiling,
            "independent_run": True,
            "archived_history_read": False,
            "tool_feedback_policy": "BUDGET_STOP_FAILS_CLOSED_NO_RETRY",
            "agent_topology": "INCOMPLETE_DUE_TO_BUDGET_STOP",
            "maximum_reviewers": MAX_REVIEWERS,
            "maximum_candidate_callbacks": MAX_CANDIDATE_CALLBACKS,
            "maximum_double_replay_attempts": MAX_CANDIDATE_CALLBACKS // 2,
        }
    finally:
        f.build_catalog = original_build_catalog
        f.controller_selective_option_catalog = original_select_options
        f.challenger_prompt = original_challenger_prompt
        f.validate_challenger_candidate = original_validate
        f.compile_and_execute = original_compile_and_execute
        f.execute_once_traced = original_execute_once
