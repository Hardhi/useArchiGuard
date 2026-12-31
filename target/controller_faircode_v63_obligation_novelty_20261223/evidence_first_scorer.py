"""One-call v12 scorer prompt ablation; no review, execution or label IO."""

import hashlib
import json
import re


VARIANT = "evidence-first-rubric-v1"
SCORE_TOKEN_BUDGET = 256  # v12 native scoring budget
EXACT = "EXACT_SCORE_ITEM_ONLY"
EVIDENCE_SCOPES = {EXACT, "PROGRAM_LEVEL_UNATTRIBUTED", "RAW_FEEDBACK_UNVERIFIED"}
VERIFIED_STATUS = "STRUCTURALLY_ITEM_BOUND_DOUBLE_REPLAY_SCORER_RELEVANCE_PENDING"
INSTRUCTION = (
    "\nEVIDENCE-FIRST RUBRIC PROCEDURE (same JSON keys and score bands): "
    "In reason, first identify the specific requirement in this checklist. "
    "For supplied observations, distinguish what they show from what they do not show "
    "about that requirement. Treat reviewer claims as advisory, not facts. "
    "If the evidence establishes a violation, explain its scope and which supplied "
    "rubric band it supports; if not, explain why the observation does not establish one. "
    "Then choose the integer supported by that rubric. No evidence, evidence scope, or "
    "relation label prescribes an integer or a cap. In the JSON, put reason first, "
    "then evidence_relation only when required, then score. Earlier examples show keys, not order."
)


def _canonical_sha256(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate scorer payload key")
        result[key] = value
    return result


def _validated_payload(messages):
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(msg, dict) or set(msg) != {"role", "content"}
                   or not isinstance(msg["content"], str) for msg in messages)
            or [msg["role"] for msg in messages] != ["system", "user"]
            or INSTRUCTION in messages[0]["content"]):
        raise ValueError("expected a native v12 scorer conversation")
    payload = json.loads(messages[1]["content"], object_pairs_hook=_unique_object)
    required = {"task", "submitted_answer", "declared_public_test", "dimension",
                "checklist", "item_index", "score_item_id", "fact_package_sha256",
                "dimension_rubric", "score_bands", "evidence"}
    if not isinstance(payload, dict) or not required <= payload.keys():
        raise ValueError("incomplete native scorer payload")
    fact_sha = payload["fact_package_sha256"]
    item_id = payload["score_item_id"]
    if (not _valid_sha256(fact_sha) or not isinstance(item_id, str)
            or not item_id.startswith("ccb-item-v1:")
            or not _valid_sha256(item_id[len("ccb-item-v1:"):])):
        raise ValueError("invalid immutable fact or scoring item identity")

    evidence = payload["evidence"]
    if evidence is None:
        return payload, "NONE"
    if not isinstance(evidence, dict) or evidence.get("evidence_scope") not in EVIDENCE_SCOPES:
        raise ValueError("unknown scorer evidence scope")
    reference = evidence.get("evidence_ref")
    if reference != _canonical_sha256({k: v for k, v in evidence.items() if k != "evidence_ref"}):
        raise ValueError("scorer evidence reference mismatch")
    scope = evidence["evidence_scope"]
    if scope == EXACT:
        counterexamples = evidence.get("counterexamples")
        if (evidence.get("score_item_id") != item_id
                or evidence.get("evidence_status") != VERIFIED_STATUS
                or not isinstance(counterexamples, list) or not counterexamples
                or any(not isinstance(entry, dict)
                       or entry.get("score_item_id") != item_id
                       or entry.get("fact_package_sha256") != fact_sha
                       or entry.get("evidence_status") != VERIFIED_STATUS
                       or entry.get("both_runs_executed") is not True
                       or entry.get("reproduced") is not True for entry in counterexamples)):
            raise ValueError("scorer counterexample does not bind to this fact package and item")
    return payload, scope


def make_candidate_messages(control_messages):
    """Change only system instructions; leave the frozen scorer payload byte-identical."""
    _validated_payload(control_messages)
    candidate = [dict(message) for message in control_messages]
    candidate[0]["content"] += INSTRUCTION
    return candidate


def replay_pair(model, control_messages, *, split, native_parser):
    """Probe on trusted development messages, one greedy call for each prompt.

    The caller must supply a development split from a verified input inventory
    and the frozen v12 native score parser, and persist outputs only in a new
    pilot directory. No pair is retried here. If either context is too long,
    return zero-call status for both, so this cannot pick a favorable subset
    silently or fit by removing evidence from one arm.
    """
    if split != "development":
        raise ValueError("candidate scorer replay is development-only")
    payload, scope = _validated_payload(control_messages)
    variants = {"v12_control": [dict(message) for message in control_messages],
                VARIANT: make_candidate_messages(control_messages)}
    order = list(variants)
    if int(payload["score_item_id"][-1], 16) % 2:
        order.reverse()
    result = {
        "score_item_id": payload["score_item_id"],
        "fact_package_sha256": payload["fact_package_sha256"],
        "evidence_ref": (payload["evidence"] or {}).get("evidence_ref"),
        "evidence_scope": scope,
        "split": split,
        "generation_order": order,
        "max_new_tokens_per_arm": SCORE_TOKEN_BUDGET,
        "prompt_sha256": {arm: _canonical_sha256(messages) for arm, messages in variants.items()},
        "arms": {},
    }
    blocked = []
    for arm in order:
        try:
            model.encode(variants[arm], SCORE_TOKEN_BUDGET)
        except ValueError:
            blocked.append(arm)
    if blocked:
        result.update(status="PAIR_CONTEXT_BLOCKED", blocked_arms=blocked)
        result["arms"] = {arm: {"model_calls": 0, "score": None} for arm in order}
        return result

    has_evidence = scope != "NONE"
    for arm in order:
        raw, event = model.generate(variants[arm], SCORE_TOKEN_BUDGET,
                                    stop_on_native_score=True,
                                    native_score_has_evidence=has_evidence)
        if type(event.get("model_calls")) is not int or event["model_calls"] != 1:
            raise RuntimeError("unexpected scorer model-call accounting")
        parsed = native_parser(raw, has_evidence=has_evidence)
        result["arms"][arm] = {
            "status": "VALID" if parsed is not None else "INVALID_NATIVE_SCORE",
            "score": parsed["score"] if parsed is not None else None,
            "reason": parsed["reason"] if parsed is not None else None,
            "reason_first": next(iter(parsed)) == "reason" if parsed is not None else None,
            "evidence_relation": parsed.get("evidence_relation") if parsed is not None else None,
            "model_calls": 1,
            "input_tokens": event["input_tokens"],
            "generated_tokens": event["generated_tokens"],
            "seconds": event["seconds"],
            "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        }
    result["status"] = "PAIR_EXECUTED"
    return result
