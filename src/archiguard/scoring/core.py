"""Constrained four-dimension CodeCriticBench scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence, Tuple

from archiguard.agents import ArtifactFacts
from archiguard.controller import ClaimState, ControllerResult


LABEL_TO_SCORE = {label: index + 1 for index, label in enumerate("ABCDEFGHIJ")}
SCORE_ANCHORS = (
    (1, 2, "Critical, fundamental failures"),
    (3, 4, "Significant technical deficiencies"),
    (5, 6, "Functional but requires major improvements"),
    (7, 8, "Solid implementation with minor refinement needs"),
    (9, 10, "Exceptional, near-perfect solution"),
)
TASK_DIMENSIONS = {
    "CODE_GENERATION": ("Correctness Verification", "Maintainability"),
    "CODE_QA": ("Correctness", "Reliability"),
}
DIMENSION_RULES = {
    "Correctness Verification": {
        "definition": (
            "Assess whether the code is capable of solving the problem accurately "
            "and passing all test cases."
        ),
        "guardrails": (
            "Evaluate functional problem solving and test-case behavior.",
            "Finite public tests support only exercised inputs and paths.",
            "Do not infer maintainability from functional correctness.",
        ),
    },
    "Maintainability": {
        "definition": (
            "Assess whether the code structure is modular, easily optimized and "
            "expandable in the future."
        ),
        "guardrails": (
            "Evaluate modularity, structure, optimization readiness, and extensibility.",
            "A functional defect does not automatically imply poor maintainability.",
            "Correctness-specific public-test coverage caps are forbidden.",
        ),
    },
    "Correctness": {
        "definition": (
            "Ensure the solution is accurate and addresses the core needs of the problem."
        ),
        "guardrails": (
            "Evaluate the accuracy of the answer and whether it solves the core need.",
            "Do not reinterpret this dimension as code test-case correctness.",
            "Code-generation public-test coverage caps are forbidden.",
        ),
    },
    "Reliability": {
        "definition": (
            "Ensure that the opinions and suggestions are based on reliable, "
            "verifiable evidence."
        ),
        "guardrails": (
            "Evaluate evidence traceability, verifiability, and appropriate uncertainty.",
            "Do not reinterpret Reliability as runtime robustness.",
            "Code-generation public-test coverage caps are forbidden.",
        ),
    },
}
CORRECTNESS_RELATED = frozenset(
    ("Correctness Verification", "Correctness", "Reliability")
)


class ScoringArm(str, Enum):
    DIRECT_RUBRIC = "DIRECT_RUBRIC"
    ARCHIGUARD_EVIDENCE = "ARCHIGUARD_EVIDENCE"


class ScoringBackend(Protocol):
    def score_labels(self, prompts: Sequence[str]) -> Sequence[str]:
        ...


@dataclass(frozen=True)
class ScoreRecord:
    dimension: str
    arm: ScoringArm
    raw_label: str
    raw_score: int
    final_score: int
    cap_applied: bool


class DeterministicScorer:
    def __init__(self, backend: ScoringBackend) -> None:
        self.backend = backend

    @staticmethod
    def _prompt(
        facts: ArtifactFacts,
        dimension: str,
        arm: ScoringArm,
        controller: ControllerResult,
    ) -> str:
        evidence = None
        if arm == ScoringArm.ARCHIGUARD_EVIDENCE:
            admitted = controller.admitted_evidence
            evidence = {
                "claim_state": controller.claim_state.value,
                "admitted_refutation": (
                    {
                        "path_ref": admitted.observation.path_ref,
                        "path_quote": admitted.observation.path_quote,
                        "predicted_failure": admitted.observation.predicted_failure,
                        "reason": admitted.reason,
                    }
                    if admitted is not None
                    else None
                ),
            }
        payload = {
            "dimension": dimension,
            "official_definition": DIMENSION_RULES[dimension]["definition"],
            "dimension_specific_guardrails": DIMENSION_RULES[dimension]["guardrails"],
            "anchors": SCORE_ANCHORS,
            "question": facts.question,
            "code": facts.code,
            "archiguard_record": evidence,
        }
        return (
            "Score this single dimension using the official 1-10 rubric. "
            "Return exactly one label A-J, where A=1 and J=10. Do not explain.\n"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        )

    def score(
        self,
        facts: ArtifactFacts,
        controller: ControllerResult,
        *,
        task_type: str,
        arm: ScoringArm,
    ) -> Tuple[ScoreRecord, ...]:
        try:
            dimensions = TASK_DIMENSIONS[task_type]
        except KeyError as error:
            raise ValueError(f"unsupported task type: {task_type}") from error
        prompts = [self._prompt(facts, item, arm, controller) for item in dimensions]
        labels = tuple(str(label).strip().upper() for label in self.backend.score_labels(prompts))
        if len(labels) != len(dimensions):
            raise ValueError("scoring backend returned the wrong number of labels")

        records = []
        for dimension, label in zip(dimensions, labels):
            if label not in LABEL_TO_SCORE:
                raise ValueError(f"invalid constrained score label: {label!r}")
            raw_score = LABEL_TO_SCORE[label]
            cap_applied = (
                arm == ScoringArm.ARCHIGUARD_EVIDENCE
                and controller.claim_state == ClaimState.REFUTED
                and dimension in CORRECTNESS_RELATED
                and raw_score > 3
            )
            records.append(
                ScoreRecord(
                    dimension=dimension,
                    arm=arm,
                    raw_label=label,
                    raw_score=raw_score,
                    final_score=min(raw_score, 3) if cap_applied else raw_score,
                    cap_applied=cap_applied,
                )
            )
        return tuple(records)


__all__ = [
    "CORRECTNESS_RELATED",
    "DeterministicScorer",
    "DIMENSION_RULES",
    "LABEL_TO_SCORE",
    "SCORE_ANCHORS",
    "ScoreRecord",
    "ScoringArm",
    "ScoringBackend",
    "TASK_DIMENSIONS",
]
