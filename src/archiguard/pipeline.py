"""Selective Lead/Review orchestration for the public ArchiGuard pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from .agents import (
    AgentBackend,
    AgentObservation,
    ArtifactFacts,
    LeadAgent,
    LeadAssessment,
    ReviewAgent,
    RouteCandidate,
)
from .controller import ControllerResult, DeterministicController
from .scoring import DeterministicScorer, ScoreRecord, ScoringArm


REVIEW_FLOW = ("AGENT_A", "AGENT_B", "AGENT_C", "AGENT_D", "AGENT_E")


@dataclass(frozen=True)
class InspectionResult:
    lead: LeadAssessment
    observations: Tuple[AgentObservation, ...]
    controller: ControllerResult
    activated_reviewers: Tuple[str, ...]
    stop_reason: str
    all_agents_are_challengers: bool = True
    agent_c_is_verifier: bool = False


@dataclass(frozen=True)
class EvaluationResult:
    inspection: InspectionResult
    scores: Tuple[ScoreRecord, ...]


class ArchiGuardPipeline:
    def __init__(
        self,
        agent_backend: AgentBackend,
        controller: DeterministicController,
        *,
        review_budget: int = 5,
    ) -> None:
        self.lead = LeadAgent(agent_backend)
        self.reviewers = {
            actor: ReviewAgent(agent_backend, actor) for actor in REVIEW_FLOW
        }
        self.controller = controller
        self.review_budget = max(0, min(int(review_budget), len(REVIEW_FLOW)))

    def inspect(
        self,
        facts: ArtifactFacts,
        routes: Sequence[RouteCandidate],
    ) -> InspectionResult:
        lead = self.lead.assess(facts)
        observations = []
        admissions = []
        activated = []
        used_routes = []
        stop_reason = "REVIEW_BUDGET_EXHAUSTED"

        for depth, actor in enumerate(REVIEW_FLOW[: self.review_budget], start=1):
            assignment = self.controller.assign_next(
                facts,
                routes,
                used_routes,
                actor=actor,
                depth=depth,
            )
            if assignment is None:
                stop_reason = "NO_ELIGIBLE_RESIDUAL_ROUTE"
                break
            used_routes.append(assignment.route.route_id)
            observation = self.reviewers[actor].review(
                facts, assignment, lead, observations
            )
            admission = self.controller.evaluate(facts, assignment, observation)
            observations.append(observation)
            admissions.append(admission)
            activated.append(actor)
            if admission.accepted:
                stop_reason = "REFUTATION_ADMITTED"
                break

        result = self.controller.adjudicate(admissions)
        return InspectionResult(
            lead=lead,
            observations=tuple(observations),
            controller=result,
            activated_reviewers=tuple(activated),
            stop_reason=stop_reason,
        )

    def evaluate(
        self,
        facts: ArtifactFacts,
        routes: Sequence[RouteCandidate],
        scorer: DeterministicScorer,
        *,
        task_type: str,
        arm: ScoringArm = ScoringArm.ARCHIGUARD_EVIDENCE,
    ) -> EvaluationResult:
        inspection = self.inspect(facts, routes)
        scores = scorer.score(
            facts,
            inspection.controller,
            task_type=task_type,
            arm=arm,
        )
        return EvaluationResult(inspection=inspection, scores=scores)


__all__ = [
    "ArchiGuardPipeline",
    "EvaluationResult",
    "InspectionResult",
    "REVIEW_FLOW",
]
