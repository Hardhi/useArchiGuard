"""V148W three-arm, four-dimension constrained scoring."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from archiguard.scoring import (
    DIMENSION_RULES,
    LABEL_TO_SCORE,
    SCORE_ANCHORS,
    ScoringBackend,
)

from .io import (
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)
from .system import stable_shard


ARMS = (
    "DIRECT_LLAMA",
    "FULL_ARCHIGUARD_STANDARD",
    "FULL_ARCHIGUARD_DIMENSION_AWARE",
)
TARGET_DIMENSION = "Correctness Verification"
EXPECTED_SCORE_RECORDS = 24948
EXPECTED_ITEM_PREDICTIONS = 50514
EXPECTED_NEW_MODEL_CALLS = 40298
COMMON_RULES = (
    "Score only the current checklist item and current official dimension.",
    "Do not transfer a defect from one dimension into another dimension.",
    "Use exactly the same official definition and score anchors in Direct and "
    "ArchiGuard arms.",
    "ArchiGuard may change only the admitted evidence available to the scorer.",
    "Return one A-J label, where A=1 and J=10.",
)
OFFICIAL_SCORE_ANCHORS = tuple(
    {
        "minimum": minimum,
        "maximum": maximum,
        "official_guideline": guideline,
    }
    for minimum, maximum, guideline in SCORE_ANCHORS
)


def _evidence_payload(prediction: Mapping[str, Any]) -> Dict[str, Any]:
    functional = prediction.get("functional_claim") or {}
    parse_claim = prediction.get("parse_claim") or {}
    compile_claim = prediction.get("compile_claim") or {}
    selected = functional.get("selected") or []
    return {
        "program_claim_state": prediction.get("program_claim_state"),
        "route_family": prediction.get("route_family"),
        "engine": prediction.get("engine"),
        "reason": prediction.get("reason"),
        "parse_claim_state": parse_claim.get("claim_state"),
        "compile_claim_state": compile_claim.get("claim_state"),
        "functional_claim_state": functional.get("claim_state"),
        "executed_public_check_n": functional.get("execution_n"),
        "selected_checks": [
            {
                "step": entry.get("step"),
                "actor": entry.get("actor"),
                "obligation_id": entry.get("obligation_id"),
                "catalog_ref": entry.get("catalog_ref"),
                "first_status": entry.get("first_status"),
                "second_status": entry.get("second_status"),
                "reproducible": entry.get("reproducible"),
                "observed_failure": entry.get("observed_failure"),
                "admissible_refutation": entry.get(
                    "admissible_path_grounded_refutation"
                ),
            }
            for entry in selected[:5]
        ],
        "admitted_evidence": prediction.get("admitted_evidence"),
        "scope_warning": (
            "Finite checks support only the exercised artifact version, inputs, "
            "paths, and assumptions. Absence of an admitted counterexample is not "
            "a proof of universal correctness."
        ),
    }


def build_prompt(
    row: Mapping[str, Any],
    item: Mapping[str, Any],
    arm: str,
    prediction: Mapping[str, Any],
    coverage: Optional[Mapping[str, Any]] = None,
) -> str:
    dimension = str(item["dimension"])
    payload = {
        "benchmark": "CodeCriticBench",
        "task_family": row["task_family"],
        "source": row["source"],
        "subset": row.get("subset"),
        "difficulty": row.get("difficulty"),
        "question": row["question"],
        "submitted_answer": row["code"],
        "declared_public_test": (
            row.get("public_tests")
            if row["task_family"] == "CODE_GENERATION"
            else None
        ),
        "official_evaluation_contract": {
            "dimension": dimension,
            "official_definition": DIMENSION_RULES[dimension]["definition"],
            "dimension_specific_guardrails": DIMENSION_RULES[dimension][
                "guardrails"
            ],
            "official_score_anchors": OFFICIAL_SCORE_ANCHORS,
            "common_rules": COMMON_RULES,
        },
        "item_to_score": {
            "item_index": int(item["item_index"]),
            "dimension": dimension,
            "checklist": item["checklist"],
        },
        "arm": arm,
        "label_scale": LABEL_TO_SCORE,
    }
    if arm == "DIRECT_LLAMA":
        payload["verified_archiguard_evidence"] = None
        payload["evidence_instruction"] = (
            "Use only the task, submitted answer, declared public test when present, "
            "the checklist item, and the official rubric."
        )
    else:
        payload["verified_archiguard_evidence"] = _evidence_payload(prediction)
        payload["evidence_instruction"] = (
            "Use only the supplied version-bound and scope-matched ArchiGuard record "
            "as additional evidence. Agent language is not itself admitted evidence."
        )
    if arm == "FULL_ARCHIGUARD_DIMENSION_AWARE" and coverage is not None:
        payload["deterministic_checklist_specific_coverage"] = {
            key: coverage.get(key)
            for key in (
                "requested_categories",
                "public_test_categories",
                "covered_categories",
                "uncovered_categories",
                "coverage_status",
                "coverage_ratio",
                "public_test_case_n",
                "static_support_categories",
                "target_obligation_class",
                "program_refutation_aligned_to_item",
            )
        }
        static_indicators = coverage.get("static_handling_indicators") or {}
        payload["deterministic_checklist_specific_coverage"][
            "static_handling_indicators"
        ] = (
            static_indicators.get("indicators")
            if isinstance(static_indicators, Mapping)
            else static_indicators
        )
        payload["coverage_interpretation"] = {
            "absence_is_not_failure": True,
            "high_score_requirement": (
                "Scores 9-10 require strong support for the explicit Correctness "
                "Verification obligation."
            ),
            "static_limit": (
                "Static handling indicators are inspection cues and are not proof "
                "of correct behavior."
            ),
        }
    return canonical_json(payload) + "\nReturn exactly one label from A to J.\nLabel:"


def _standard_cap(raw_score: int, dimension: str, prediction: Mapping[str, Any]):
    if (
        dimension == TARGET_DIMENSION
        and prediction.get("program_claim_state") == "REFUTED"
        and raw_score > 3
    ):
        return 3, "CV_ADMITTED_REFUTATION_CAP_3"
    return raw_score, None


def _dimension_aware_cap(
    raw_score: int,
    prediction: Mapping[str, Any],
    coverage: Mapping[str, Any],
):
    score, first = _standard_cap(raw_score, TARGET_DIMENSION, prediction)
    rules = [first] if first else []
    requested_n = int(coverage.get("requested_n", 0))
    status = str(coverage.get("coverage_status", "NOT_REQUESTED"))
    ratio = coverage.get("coverage_ratio")
    if (
        prediction.get("program_claim_state") != "REFUTED"
        and requested_n >= 1
        and status == "NONE"
        and score > 7
    ):
        score = 7
        rules.append("EXPLICIT_OBLIGATION_ZERO_PUBLIC_COVERAGE_CAP_7")
    if (
        prediction.get("program_claim_state") != "REFUTED"
        and requested_n >= 2
        and status == "PARTIAL"
        and ratio is not None
        and float(ratio) < 0.5
        and score > 8
    ):
        score = 8
        rules.append("LOW_PARTIAL_PUBLIC_COVERAGE_CAP_8")
    return score, "+".join(rules) if rules else None


def _score_prompts(backend: ScoringBackend, prompts: Sequence[str]):
    labels = [str(value).strip().upper() for value in backend.score_labels(prompts)]
    if len(labels) != len(prompts):
        raise ValueError("scoring backend cardinality mismatch")
    if any(label not in LABEL_TO_SCORE for label in labels):
        raise ValueError("scoring backend returned a label outside A-J")
    return labels


def score_row(
    row: Mapping[str, Any],
    prediction: Mapping[str, Any],
    backend: ScoringBackend,
    coverage: Mapping[Tuple[int, str, int], Mapping[str, Any]],
    existing_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[Dict[str, Any], ...]:
    mock_backend = bool(getattr(backend, "mock_backend", False))
    backbone = str(
        getattr(backend, "model_id", "Meta-Llama-3-8B-Instruct")
    )
    records = []
    standard_items = None
    existing_records = existing_records or {}
    for arm in ARMS:
        if arm in existing_records:
            existing = dict(existing_records[arm])
            records.append(existing)
            if arm == "FULL_ARCHIGUARD_STANDARD":
                standard_items = {
                    (int(item["item_index"]), item["dimension"]): item
                    for item in existing["item_scores"]
                }
            continue
        target_items = list(row["target_items"])
        new_call_n = 0
        if arm in {"DIRECT_LLAMA", "FULL_ARCHIGUARD_STANDARD"}:
            prompts = [
                build_prompt(row, item, arm, prediction) for item in target_items
            ]
            labels = _score_prompts(backend, prompts)
            new_call_n = len(labels)
            item_scores = []
            for item, label in zip(target_items, labels):
                raw = LABEL_TO_SCORE[label]
                if arm == "FULL_ARCHIGUARD_STANDARD":
                    final, adjustment = _standard_cap(
                        raw, str(item["dimension"]), prediction
                    )
                else:
                    final, adjustment = raw, None
                item_scores.append(
                    {
                        "item_index": int(item["item_index"]),
                        "dimension": item["dimension"],
                        "official_definition": DIMENSION_RULES[item["dimension"]][
                            "definition"
                        ],
                        "raw_score": raw,
                        "predicted_score": final,
                        "selected_label": label,
                        "reason": adjustment or "",
                        "deterministic_adjustment": adjustment,
                        "score_origin": (
                            "NEW_BENCHMARK_ALIGNED_DIRECT_SCORE"
                            if arm == "DIRECT_LLAMA"
                            else "NEW_BENCHMARK_ALIGNED_STANDARD_FULL_ARCHIGUARD_SCORE"
                        ),
                        "dimension_contract": "CODECRITICBENCH_OFFICIAL_R2",
                    }
                )
            if arm == "FULL_ARCHIGUARD_STANDARD":
                standard_items = {
                    (int(item["item_index"]), item["dimension"]): item
                    for item in item_scores
                }
        else:
            if standard_items is None:
                raise RuntimeError("standard arm must precede dimension-aware arm")
            cv_items = [
                item for item in target_items if item["dimension"] == TARGET_DIMENSION
            ]
            cv_coverage = [
                coverage.get(
                    (int(row["row_index"]), str(row["variant"]), int(item["item_index"])),
                    {
                        "requested_n": 0,
                        "coverage_status": "NOT_REQUESTED",
                        "coverage_ratio": None,
                    },
                )
                for item in cv_items
            ]
            labels = _score_prompts(
                backend,
                [
                    build_prompt(row, item, arm, prediction, local_coverage)
                    for item, local_coverage in zip(cv_items, cv_coverage)
                ],
            )
            new_call_n = len(labels)
            cv_results = {}
            for item, local_coverage, label in zip(cv_items, cv_coverage, labels):
                raw = LABEL_TO_SCORE[label]
                final, adjustment = _dimension_aware_cap(
                    raw, prediction, local_coverage
                )
                cv_results[(int(item["item_index"]), item["dimension"])] = {
                    "item_index": int(item["item_index"]),
                    "dimension": item["dimension"],
                    "official_definition": DIMENSION_RULES[item["dimension"]][
                        "definition"
                    ],
                    "raw_score": raw,
                    "predicted_score": final,
                    "selected_label": label,
                    "reason": adjustment or "",
                    "deterministic_adjustment": adjustment,
                    "score_origin": "NEW_BENCHMARK_ALIGNED_CV_CHECKLIST_SPECIFIC_SCORE",
                    "dimension_contract": "CODECRITICBENCH_OFFICIAL_R2",
                }
            item_scores = []
            for item in target_items:
                key = (int(item["item_index"]), item["dimension"])
                if item["dimension"] == TARGET_DIMENSION:
                    item_scores.append(cv_results[key])
                else:
                    copied = dict(standard_items[key])
                    copied["score_origin"] = (
                        "SAME_RUN_BENCHMARK_ALIGNED_STANDARD_SCORE_REUSED"
                    )
                    item_scores.append(copied)

        record = {
            "row_index": int(row["row_index"]),
            "base_sample_id": row["base_sample_id"],
            "sample_id": row["sample_id"],
            "variant": row["variant"],
            "artifact_sha256": row["artifact_sha256"],
            "source": row["source"],
            "subset": row.get("subset"),
            "difficulty": row.get("difficulty"),
            "task_family": row["task_family"],
            "arm": arm,
            "program_claim_state": prediction["program_claim_state"],
            "engine": prediction["engine"],
            "item_scores": item_scores,
            "model_attempt_n": 1,
            "new_model_item_call_n": new_call_n,
            "scoring_backbone": backbone,
            "scoring_adapter": "CONSTRAINED_SINGLE_TOKEN_A_TO_J_LOGIT",
            "targets_read": False,
            "checklist_scores_read": False,
            "overall_score_read": False,
            "private_tests_read": False,
            "mock_scorer": mock_backend,
        }
        record["prediction_record_sha256"] = sha256_value(record)
        records.append(record)
    return tuple(records)


def run_score_shard(
    workspace: Path,
    backend: ScoringBackend,
    *,
    coverage_path: Optional[Path] = None,
    shard_index: int = 0,
    shard_count: int = 1,
    resume: bool = True,
    formal: bool = False,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    if (workspace / "state" / "ground_truth_opened.lock").exists():
        raise RuntimeError("ground truth is already open")
    if not (workspace / "model" / "system_prediction_freeze.json").is_file():
        raise RuntimeError("system predictions must be frozen before scoring")
    if formal and bool(getattr(backend, "mock_backend", False)):
        raise RuntimeError("mock scorer is prohibited in formal mode")
    if formal and coverage_path is None:
        raise RuntimeError("formal scoring requires checklist coverage")
    inputs = [
        row
        for row in read_jsonl(
            workspace / "preparation" / "four_dimension_inputs_no_target.jsonl"
        )
        if stable_shard(str(row["base_sample_id"]), shard_count, "SCORE")
        == shard_index
    ]
    system = {
        (int(row["row_index"]), row["variant"]): row
        for row in read_jsonl(
            workspace / "output" / "paired_full_archiguard_records_no_target.jsonl"
        )
    }
    coverage_rows = list(read_jsonl(Path(coverage_path))) if coverage_path else []
    coverage = {
            (int(row["row_index"]), row["variant"], int(row["item_index"])): row
            for row in coverage_rows
        }
    if len(coverage) != len(coverage_rows):
        raise ValueError("duplicate checklist coverage key")
    if formal and len(coverage) != 6622:
        raise RuntimeError("formal checklist coverage count mismatch")
    required_coverage = {
        (int(row["row_index"]), row["variant"], int(item["item_index"]))
        for row in inputs
        for item in row["target_items"]
        if item["dimension"] == TARGET_DIMENSION
    }
    if formal and not required_coverage.issubset(coverage):
        raise RuntimeError("formal checklist coverage is incomplete")
    shard_path = workspace / "score_shards" / f"score-{shard_index:03d}.jsonl"
    existing = (
        {
            (int(row["row_index"]), row["variant"], row["arm"]): row
            for row in read_jsonl(shard_path)
        }
        if resume and shard_path.exists()
        else {}
    )
    output = []
    for row in inputs:
        key = (int(row["row_index"]), row["variant"])
        existing_keys = {(key[0], key[1], arm) for arm in ARMS}
        if existing_keys.issubset(existing):
            output.extend(existing[item] for item in sorted(existing_keys, key=lambda x: ARMS.index(x[2])))
            continue
        prediction = system.get(key)
        if prediction is None:
            raise ValueError(f"missing system prediction for {key}")
        row_existing = {
            arm: existing[(key[0], key[1], arm)]
            for arm in ARMS
            if (key[0], key[1], arm) in existing
        }
        generated = score_row(
            row,
            prediction,
            backend,
            coverage,
            existing_records=row_existing,
        )
        output.extend(generated)
    output.sort(key=lambda row: (int(row["row_index"]), row["variant"], ARMS.index(row["arm"])))
    write_jsonl(shard_path, output)
    audit = {
        "status": "PASS",
        "record_n": len(output),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "records_sha256": sha256_file(shard_path),
        "formal": formal,
        "ground_truth_opened": False,
        "targets_read": False,
    }
    write_json(workspace / "audit" / f"score-shard-{shard_index:03d}.json", audit)
    return audit


def merge_score_shards(
    workspace: Path,
    *,
    shard_count: int = 1,
    formal: bool = False,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    records = []
    for index in range(shard_count):
        path = workspace / "score_shards" / f"score-{index:03d}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        records.extend(read_jsonl(path))
    records.sort(key=lambda row: (int(row["row_index"]), row["variant"], ARMS.index(row["arm"])))
    keys = [(int(row["row_index"]), row["variant"], row["arm"]) for row in records]
    item_prediction_n = sum(len(row["item_scores"]) for row in records)
    new_call_n = sum(int(row["new_model_item_call_n"]) for row in records)

    standard = {
        (int(row["row_index"]), row["variant"]): row
        for row in records
        if row["arm"] == "FULL_ARCHIGUARD_STANDARD"
    }
    non_cv_mismatch_n = 0
    for row in records:
        if row["arm"] != "FULL_ARCHIGUARD_DIMENSION_AWARE":
            continue
        baseline = {
            (int(item["item_index"]), item["dimension"]): item
            for item in standard[(int(row["row_index"]), row["variant"])]["item_scores"]
        }
        for item in row["item_scores"]:
            if item["dimension"] == TARGET_DIMENSION:
                continue
            prior = baseline[(int(item["item_index"]), item["dimension"])]
            if item["predicted_score"] != prior["predicted_score"]:
                non_cv_mismatch_n += 1

    checks = {
        "keys_unique": len(keys) == len(set(keys)),
        "arms_exact": set(row["arm"] for row in records) == set(ARMS),
        "non_cv_invariance_exact": non_cv_mismatch_n == 0,
        "formal_record_n": not formal or len(records) == EXPECTED_SCORE_RECORDS,
        "formal_item_prediction_n": not formal
        or item_prediction_n == EXPECTED_ITEM_PREDICTIONS,
        "formal_new_model_call_n": not formal
        or new_call_n == EXPECTED_NEW_MODEL_CALLS,
        "formal_no_mock_scorer": not formal
        or all(row.get("mock_scorer") is False for row in records),
        "ground_truth_closed": not (
            workspace / "state" / "ground_truth_opened.lock"
        ).exists(),
    }
    output = workspace / "output" / "four_dimension_three_arm_scores_no_target.jsonl"
    write_jsonl(output, records)
    freeze = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "record_n": len(records),
        "item_prediction_n": item_prediction_n,
        "new_model_item_call_n": new_call_n,
        "non_cv_mismatch_n": non_cv_mismatch_n,
        "checks": checks,
        "scores_sha256": sha256_file(output),
        "ground_truth_opened": False,
        "targets_read": False,
    }
    freeze["freeze_sha256"] = sha256_value(freeze)
    write_json(workspace / "model" / "prediction_freeze.json", freeze)
    if freeze["status"] != "PASS":
        raise RuntimeError("score shard merge failed")
    return freeze


__all__ = [
    "ARMS",
    "EXPECTED_ITEM_PREDICTIONS",
    "EXPECTED_NEW_MODEL_CALLS",
    "EXPECTED_SCORE_RECORDS",
    "build_prompt",
    "merge_score_shards",
    "run_score_shard",
    "score_row",
]
