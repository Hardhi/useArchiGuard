"""Freeze a bounded, label-free scorer replay plan after v12 delivery."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from evidence_first_scorer import EXACT, VARIANT, _canonical_sha256, _validated_payload


V12_PROTOCOL_SHA = "f3e93a034519914d67e6d6c35b132850ab8fe1f69858d2ae6c3898f56b91d8aa"
RECEIPT = "aggregate_delivery_receipt_v2.json"
SEAL = "joint_prelabel_seal.json"
DIMENSION = "Correctness Verification"
PER_SCOPE = 32
SAMPLE_SEED = "fair-code-v13-scorer-development-v1"
SOURCES = {
    "NONE": "Direct__depth0__none__DIRECT",
    "PROGRAM_LEVEL_UNATTRIBUTED": "Agentless-Rule-Only__depth0__none__RULE_ONLY",
    EXACT: "Evidence-Gated Lead-Selected Multi-Agent__depth5__HRSG-K5__EVIDENCE_GATED",
    "RAW_FEEDBACK_UNVERIFIED": "Lead-Selected Raw-Feedback Replay__depth5__HRSG-K5__RAW_FEEDBACK_REPLAY",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _bound_bytes(path, sha):
    path = Path(path)
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"sealed input is absent or aliased: {path.name}")
    data = path.read_bytes()
    if _sha(data) != sha:
        raise ValueError(f"sealed input hash changed: {path.name}")
    return data


def choose(candidates):
    """Deterministic, at most one item per problem in each scope."""
    unique = {}
    for row in sorted(candidates, key=lambda x: _canonical_sha256(
            [SAMPLE_SEED, x["scope"], x["problem_id"], x["case_id"], x["score_item_id"]])):
        unique.setdefault(row["problem_id"], row)
    return list(unique.values())[:PER_SCOPE], len(unique)


def assess_source_score(score, row, expected_scope):
    """Choose by evidence provenance, never by the prior score or its validity."""
    if score.get("dimension") != DIMENSION:
        return None
    messages = score["messages"]
    payload, scope = _validated_payload(messages)
    if (payload["dimension"] != DIMENSION
            or payload["item_index"] != score.get("item_index")
            or payload["score_item_id"] != score.get("score_item_id")
            or payload["fact_package_sha256"] != row.get("fact_package_sha256")
            or ((payload["evidence"] or {}).get("evidence_ref") or "") != score.get("evidence_ref")):
        raise ValueError("scorer payload and sealed item identity differ")
    if scope == "NONE" and expected_scope != "NONE":
        return None
    if scope != expected_scope:
        raise ValueError("unexpected evidence scope for the source condition")
    return {
        "item_index": payload["item_index"],
        "score_item_id": payload["score_item_id"],
        "scope": scope,
        "control_prompt_sha256": _canonical_sha256(messages),
    }


def _fixed_gate(analysis, receipt_sha):
    analysis = Path(analysis).resolve(strict=True)
    receipt = json.loads(_bound_bytes(analysis / RECEIPT, receipt_sha))
    if (receipt.get("schema") != "fair-code-v12-aggregate-delivery-receipt-v2"
            or receipt.get("status") != "VERIFIED_AGGREGATE_REPORT_SET"):
        raise ValueError("pilot requires the verified v12 aggregate delivery")
    seal_bytes = _bound_bytes(analysis / SEAL, receipt["joint_seal_sha256"])
    seal = json.loads(seal_bytes)
    if (seal.get("schema") != "fair-code-v12-prelabel-seal-v1"
            or seal.get("status") != "PASSED_PRELABEL_SEAL"
            or seal.get("run_protocol_sha256") != V12_PROTOCOL_SHA
            or seal.get("targets_read") is not False or seal.get("benchmark_opened") is not False
            or seal.get("no_v76", {}).get("status") != "PASSED_JOINT_PRELABEL_GATE"
            or receipt.get("seal_bound_server_evidence") != seal.get("evidence_files")):
        raise ValueError("inconsistent v12 joint delivery gate")
    return seal, receipt["joint_seal_sha256"]


def _development_cases(seal):
    identity = seal["evidence_files"]["identity_manifest"]
    obj = json.loads(_bound_bytes(identity["path"], identity["sha256"]))
    if (obj.get("schema") != "fair-code-v12-unlabeled-identity-manifest-v1"
            or obj.get("status") != "PASSED_LABEL_FREE_ONE_TO_ONE_JOIN"
            or obj.get("labels_read") is not False or obj.get("targets_read") is not False
            or identity["sha256"] != seal.get("identity_manifest_sha256")
            or obj.get("inputs_sha256") != seal.get("input_sha256")):
        raise ValueError("inconsistent label-free identity manifest")
    splits = {}
    for row in obj["records"]:
        case, split = row["case_id"], row["split"]
        if not re.fullmatch(r"program_[0-9]+", case) or case in splits or split not in (
                "development", "evaluation"):
            raise ValueError("invalid case in sealed split inventory")
        splits[case] = split
    counts = Counter(splits.values())
    if counts != seal.get("split_counts") or counts != {"development": 547, "evaluation": 2511}:
        raise ValueError("case split counts differ from the v12 cohort")
    return {case for case, split in splits.items() if split == "development"}


def build_plan(analysis, receipt_sha):
    seal, seal_sha = _fixed_gate(analysis, receipt_sha)
    development = _development_cases(seal)
    run = Path(seal["run_root"])
    inventory = seal["evidence_files"]["prediction_inventory"]
    if inventory["sha256"] != seal.get("prediction_inventory_sha256"):
        raise ValueError("inconsistent prediction inventory digest")
    indexes = {condition: {} for condition in SOURCES.values()}
    for line in _bound_bytes(inventory["path"], inventory["sha256"]).splitlines():
        entry = json.loads(line)
        case_id = entry["case_id"]
        if case_id not in development:
            continue  # no evaluation prediction is opened
        condition, _, name = entry["relative_path"].partition("/")
        if condition not in indexes:
            continue
        if (name != f"{case_id}.json" or entry.get("targets_read") is not False
                or case_id in indexes[condition]):
            raise ValueError("invalid sealed development prediction inventory")
        indexes[condition][case_id] = entry

    def load_row(entry):
        row = json.loads(_bound_bytes(run / entry["relative_path"], entry["sha256"]))
        if (row.get("case_id") != entry["case_id"] or row.get("split") != "development"
                or not isinstance(row.get("problem_id"), str) or not row["problem_id"]):
            raise ValueError("prediction does not match sealed development identity")
        return row

    selections = []
    strata = {}
    for scope, condition in SOURCES.items():
        if set(indexes[condition]) != development:
            raise ValueError("missing development case in pilot source condition")
        pool = []
        for entry in indexes[condition].values():
            row = load_row(entry)
            for score in row["scores"]:
                candidate = assess_source_score(score, row, scope)
                if candidate is not None:
                    pool.append({**candidate, "case_id": row["case_id"],
                                 "problem_id": row["problem_id"],
                                 "prediction_path": entry["relative_path"],
                                 "prediction_sha256": entry["sha256"]})
        selected, problems = choose(pool)
        selections.extend(selected)
        strata[scope] = {"source_condition": condition, "eligible_items": len(pool),
                         "eligible_problems": problems, "planned_pairs": len(selected),
                         "planned_shortfall": PER_SCOPE - len(selected)}
    return {
        "schema": "fair-code-v13-label-free-replay-plan-v1", "status": "PLANNED_NOT_STARTED",
        "candidate": VARIANT, "candidate_source_sha256": _sha(
            Path(__file__).with_name("evidence_first_scorer.py").read_bytes()),
        "run_root": str(run), "protocol_sha256": V12_PROTOCOL_SHA, "joint_seal_sha256": seal_sha,
        "delivery_receipt_sha256": receipt_sha, "identity_sha256": seal["identity_manifest_sha256"],
        "split": "development", "dimension": DIMENSION, "seed": SAMPLE_SEED,
        "source_prediction_inventory_sha256": inventory["sha256"],
        "targets_read": False, "evaluation_predictions_opened": False, "calls_made": 0,
        "max_scoring_model_calls": 2 * len(selections), "strata": strata, "pairs": selections,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    plan = build_plan(args.analysis, args.receipt_sha256)
    out = args.out_dir.absolute()
    if out.resolve() != out or any(root == out or root in out.parents for root in (
            args.analysis.resolve(), Path(plan["run_root"]))):
        raise ValueError("pilot output must be a separate, new directory")
    out.mkdir(mode=0o700, exist_ok=False)
    with (out / "plan.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
