"""Deterministic route assignment, evidence admission, and adjudication."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, Sequence, Tuple

from archiguard.agents import (
    AgentObservation,
    ArtifactFacts,
    ControllerAssignment,
    RouteCandidate,
)


class ClaimState(str, Enum):
    REFUTED = "REFUTED"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class ExecutionResult:
    executed: bool
    failure_observed: bool
    observed_failure: Optional[str]
    execution_signature: str
    covered_lines: Tuple[int, ...]


class EvidenceExecutor(Protocol):
    def execute(
        self,
        facts: ArtifactFacts,
        observation: AgentObservation,
    ) -> ExecutionResult:
        ...


@dataclass(frozen=True)
class EvidenceAdmission:
    accepted: bool
    reason: str
    observation: AgentObservation
    first_run: Optional[ExecutionResult] = None
    second_run: Optional[ExecutionResult] = None


@dataclass(frozen=True)
class ControllerResult:
    claim_state: ClaimState
    admissions: Tuple[EvidenceAdmission, ...]
    admitted_evidence: Optional[EvidenceAdmission]
    targets_read: bool = False
    scores_read: bool = False
    private_tests_read: bool = False


class DeterministicController:
    """The only component allowed to admit evidence or issue a claim state."""

    def __init__(self, executor: EvidenceExecutor) -> None:
        self.executor = executor

    def assign_next(
        self,
        facts: ArtifactFacts,
        routes: Sequence[RouteCandidate],
        used_route_ids: Sequence[str],
        *,
        actor: str,
        depth: int,
    ) -> Optional[ControllerAssignment]:
        used = set(used_route_ids)
        eligible = sorted(
            (route for route in routes if route.route_id not in used),
            key=lambda route: (
                route.route_id,
                route.option_ref,
                route.provenance_sha256,
            ),
        )
        if not eligible:
            return None
        return ControllerAssignment(
            artifact_sha256=facts.artifact_sha256,
            actor=actor,
            depth=depth,
            route=eligible[0],
        )

    @staticmethod
    def _binding_error(
        facts: ArtifactFacts,
        assignment: ControllerAssignment,
        observation: AgentObservation,
    ) -> Optional[str]:
        route = assignment.route
        expected = (
            facts.artifact_sha256,
            assignment.actor,
            assignment.depth,
            route.route_id,
            route.option_ref,
            route.path_ref,
            route.path_quote,
            route.absolute_lines,
            route.provenance_sha256,
        )
        observed = (
            observation.artifact_sha256,
            observation.actor,
            observation.depth,
            observation.route_id,
            observation.option_ref,
            observation.path_ref,
            observation.path_quote,
            observation.absolute_lines,
            observation.provenance_sha256,
        )
        if observed != expected:
            return "PROVENANCE_OR_PATH_BINDING_MISMATCH"
        if (
            not observation.trigger
            or not observation.predicted_failure
            or not observation.consequence
        ):
            return "INCOMPLETE_CHALLENGE"
        return None

    def evaluate(
        self,
        facts: ArtifactFacts,
        assignment: ControllerAssignment,
        observation: AgentObservation,
    ) -> EvidenceAdmission:
        binding_error = self._binding_error(facts, assignment, observation)
        if binding_error:
            return EvidenceAdmission(False, binding_error, observation)

        first = self.executor.execute(facts, observation)
        second = self.executor.execute(facts, observation)
        if not first.executed or not second.executed:
            return EvidenceAdmission(
                False, "EXECUTION_INCOMPLETE", observation, first, second
            )
        if (
            not first.execution_signature
            or first.execution_signature != second.execution_signature
        ):
            return EvidenceAdmission(
                False, "TWO_RUN_REPRODUCIBILITY_MISMATCH", observation, first, second
            )

        required_lines = set(assignment.route.absolute_lines)
        if not required_lines.issubset(first.covered_lines) or not required_lines.issubset(
            second.covered_lines
        ):
            return EvidenceAdmission(
                False, "RUNTIME_PATH_NOT_COVERED", observation, first, second
            )

        predicted = observation.predicted_failure
        observed_match = (
            first.failure_observed
            and second.failure_observed
            and first.observed_failure == predicted
            and second.observed_failure == predicted
        )
        if not observed_match:
            return EvidenceAdmission(
                False,
                "PREDICTED_OBSERVED_FAILURE_MISMATCH",
                observation,
                first,
                second,
            )
        return EvidenceAdmission(
            True,
            "REPRODUCIBLE_PATH_GROUNDED_REFUTATION",
            observation,
            first,
            second,
        )

    @staticmethod
    def adjudicate(admissions: Sequence[EvidenceAdmission]) -> ControllerResult:
        admitted = next((item for item in admissions if item.accepted), None)
        return ControllerResult(
            claim_state=(
                ClaimState.REFUTED if admitted is not None else ClaimState.UNRESOLVED
            ),
            admissions=tuple(admissions),
            admitted_evidence=admitted,
        )


__all__ = [
    "ClaimState",
    "ControllerResult",
    "DeterministicController",
    "EvidenceAdmission",
    "EvidenceExecutor",
    "ExecutionResult",
]
