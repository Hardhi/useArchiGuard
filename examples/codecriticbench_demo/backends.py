"""Deterministic demo-only adapters; formal mode rejects these adapters."""

from archiguard.agents import AgentObservation
from archiguard.controller import DeterministicController, ExecutionResult
from archiguard.pipeline import ArchiGuardPipeline


class DemoAgentBackend:
    mock_backend = True

    def generate_lead(self, facts):
        return {"summary": "demo public-fact summary", "hypotheses": ["boundary"]}

    def generate_review(self, facts, assignment, lead, prior):
        route = assignment.route
        return {
            "artifact_sha256": assignment.artifact_sha256,
            "actor": assignment.actor,
            "depth": assignment.depth,
            "route_id": route.route_id,
            "option_ref": route.option_ref,
            "path_ref": route.path_ref,
            "path_quote": route.path_quote,
            "absolute_lines": route.absolute_lines,
            "provenance_sha256": route.provenance_sha256,
            "trigger": "demo trigger",
            "predicted_failure": "OUTPUT_MISMATCH",
            "consequence": "demo mismatch",
        }


class DemoExecutor:
    mock_executor = True

    def execute(self, facts, observation: AgentObservation):
        failure = ":0:" in facts.sample_id and facts.sample_id.endswith("::VR")
        return ExecutionResult(
            executed=True,
            failure_observed=failure,
            observed_failure="OUTPUT_MISMATCH" if failure else None,
            execution_signature=f"demo:{facts.sample_id}:{failure}",
            covered_lines=observation.absolute_lines,
        )


class DemoScoringBackend:
    mock_backend = True
    model_id = "DEMO_FIXED_LABEL_BACKEND"

    def score_labels(self, prompts):
        return ["J" for _ in prompts]


def create_pipeline():
    return ArchiGuardPipeline(
        DemoAgentBackend(),
        DeterministicController(DemoExecutor()),
        review_budget=1,
    )


def create_scoring_backend():
    return DemoScoringBackend()
