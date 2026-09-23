from __future__ import annotations

import unittest
from collections.abc import Mapping

from archiguard.agents import ArtifactFacts, RouteCandidate
from archiguard.controller import (
    ClaimState,
    ControllerResult,
    DeterministicController,
    ExecutionResult,
)
from archiguard.pipeline import ArchiGuardPipeline
from archiguard.scoring import (
    LABEL_TO_SCORE,
    DeterministicScorer,
    ScoringArm,
)


def route(number):
    return RouteCandidate.create(
        route_id=f"route-{number}",
        option_ref=f"option-{number}",
        path_ref=f"function:f/branch:{number}",
        path_quote=f"return {number}",
        absolute_lines=(number,),
    )


def facts():
    return ArtifactFacts.from_mapping(
        {
            "sample_id": "sample-1",
            "artifact_sha256": "abc123",
            "code": "def f(x):\n    return x + 1\n",
            "language": "python",
            "question": "Increment x.",
            "public_tests": [{"input": "1", "output": "2"}],
        }
    )


class FakeAgentBackend:
    def __init__(self):
        self.review_n = 0

    def generate_lead(self, artifact):
        return {"summary": "public summary", "hypotheses": ["boundary"]}

    def generate_review(self, artifact, assignment, lead, prior):
        self.review_n += 1
        item = assignment.route
        return {
            "artifact_sha256": assignment.artifact_sha256,
            "actor": assignment.actor,
            "depth": assignment.depth,
            "route_id": item.route_id,
            "option_ref": item.option_ref,
            "path_ref": item.path_ref,
            "path_quote": item.path_quote,
            "absolute_lines": item.absolute_lines,
            "provenance_sha256": item.provenance_sha256,
            "trigger": "boundary input",
            "predicted_failure": "OUTPUT_MISMATCH",
            "consequence": "incorrect result",
            "claim_state": "REFUTED",
            "admit_evidence": True,
        }


class RouteAwareExecutor:
    def __init__(self, failing_routes=(), signatures=None, covered_lines=None):
        self.failing_routes = set(failing_routes)
        self.signatures = list(signatures or ())
        self.covered_lines = covered_lines
        self.calls = 0

    def execute(self, artifact, observation):
        self.calls += 1
        failure = observation.route_id in self.failing_routes
        signature = (
            self.signatures.pop(0)
            if self.signatures
            else f"stable:{observation.route_id}:{failure}"
        )
        return ExecutionResult(
            executed=True,
            failure_observed=failure,
            observed_failure="OUTPUT_MISMATCH" if failure else None,
            execution_signature=signature,
            covered_lines=(
                tuple(self.covered_lines)
                if self.covered_lines is not None
                else observation.absolute_lines
            ),
        )


class FixedScoringBackend:
    def __init__(self, labels):
        self.labels = labels

    def score_labels(self, prompts):
        return self.labels[: len(prompts)]


class WrongPredictionBackend(FakeAgentBackend):
    def generate_review(self, artifact, assignment, lead, prior):
        payload = super().generate_review(artifact, assignment, lead, prior)
        payload["predicted_failure"] = "TIMEOUT"
        return payload


class GuardedMapping(Mapping):
    FORBIDDEN = {"label", "ground_truth", "private_tests", "scores"}

    def __init__(self, values):
        self.values = values
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        if key in self.FORBIDDEN:
            raise AssertionError(f"forbidden field read: {key}")
        return self.values[key]

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)


class AgentControllerScorerTests(unittest.TestCase):
    def test_router_output_and_agent_claim_cannot_admit_evidence(self):
        backend = FakeAgentBackend()
        executor = RouteAwareExecutor()
        pipeline = ArchiGuardPipeline(
            backend, DeterministicController(executor), review_budget=1
        )

        result = pipeline.inspect(facts(), [route(1)])

        self.assertEqual(result.controller.claim_state, ClaimState.UNRESOLVED)
        self.assertIsNone(result.controller.admitted_evidence)
        self.assertEqual(executor.calls, 2)

    def test_invalid_provenance_is_rejected_before_execution(self):
        backend = FakeAgentBackend()
        executor = RouteAwareExecutor({"route-1"})
        controller = DeterministicController(executor)
        assignment = controller.assign_next(
            facts(), [route(1)], [], actor="AGENT_A", depth=1
        )
        payload = backend.generate_review(facts(), assignment, None, [])
        payload["provenance_sha256"] = "tampered"
        from archiguard.agents import AgentObservation

        observation = AgentObservation.from_backend(payload, assignment)
        admission = controller.evaluate(facts(), assignment, observation)

        self.assertFalse(admission.accepted)
        self.assertEqual(admission.reason, "PROVENANCE_OR_PATH_BINDING_MISMATCH")
        self.assertEqual(executor.calls, 0)

    def test_two_run_mismatch_is_rejected(self):
        backend = FakeAgentBackend()
        executor = RouteAwareExecutor({"route-1"}, signatures=["first", "second"])
        controller = DeterministicController(executor)
        assignment = controller.assign_next(
            facts(), [route(1)], [], actor="AGENT_A", depth=1
        )
        from archiguard.agents import AgentObservation

        observation = AgentObservation.from_backend(
            backend.generate_review(facts(), assignment, None, []), assignment
        )
        admission = controller.evaluate(facts(), assignment, observation)

        self.assertFalse(admission.accepted)
        self.assertEqual(admission.reason, "TWO_RUN_REPRODUCIBILITY_MISMATCH")

    def test_matching_reproducible_counterexample_refutes(self):
        pipeline = ArchiGuardPipeline(
            FakeAgentBackend(),
            DeterministicController(RouteAwareExecutor({"route-1"})),
        )

        result = pipeline.inspect(facts(), [route(1), route(2)])

        self.assertEqual(result.controller.claim_state, ClaimState.REFUTED)
        self.assertEqual(result.activated_reviewers, ("AGENT_A",))
        self.assertEqual(result.stop_reason, "REFUTATION_ADMITTED")

    def test_missing_runtime_path_coverage_is_rejected(self):
        pipeline = ArchiGuardPipeline(
            FakeAgentBackend(),
            DeterministicController(
                RouteAwareExecutor({"route-1"}, covered_lines=())
            ),
            review_budget=1,
        )

        result = pipeline.inspect(facts(), [route(1)])

        self.assertEqual(result.controller.claim_state, ClaimState.UNRESOLVED)
        self.assertEqual(
            result.controller.admissions[0].reason, "RUNTIME_PATH_NOT_COVERED"
        )

    def test_predicted_and_observed_failure_must_agree(self):
        pipeline = ArchiGuardPipeline(
            WrongPredictionBackend(),
            DeterministicController(RouteAwareExecutor({"route-1"})),
            review_budget=1,
        )

        result = pipeline.inspect(facts(), [route(1)])

        self.assertEqual(result.controller.claim_state, ClaimState.UNRESOLVED)
        self.assertEqual(
            result.controller.admissions[0].reason,
            "PREDICTED_OBSERVED_FAILURE_MISMATCH",
        )

    def test_selective_reviews_stop_at_resolution_or_budget(self):
        resolved = ArchiGuardPipeline(
            FakeAgentBackend(),
            DeterministicController(RouteAwareExecutor({"route-2"})),
        ).inspect(facts(), [route(1), route(2), route(3)])
        budgeted = ArchiGuardPipeline(
            FakeAgentBackend(),
            DeterministicController(RouteAwareExecutor()),
            review_budget=2,
        ).inspect(facts(), [route(1), route(2), route(3)])

        self.assertEqual(resolved.activated_reviewers, ("AGENT_A", "AGENT_B"))
        self.assertEqual(resolved.controller.claim_state, ClaimState.REFUTED)
        self.assertEqual(budgeted.activated_reviewers, ("AGENT_A", "AGENT_B"))
        self.assertEqual(budgeted.controller.claim_state, ClaimState.UNRESOLVED)
        self.assertEqual(budgeted.stop_reason, "REVIEW_BUDGET_EXHAUSTED")

    def test_score_mapping_and_refutation_caps(self):
        self.assertEqual(LABEL_TO_SCORE, dict(zip("ABCDEFGHIJ", range(1, 11))))
        controller = ControllerResult(ClaimState.REFUTED, (), None)
        scorer = DeterministicScorer(FixedScoringBackend(["J", "I"]))

        evidence = scorer.score(
            facts(),
            controller,
            task_type="CODE_GENERATION",
            arm=ScoringArm.ARCHIGUARD_EVIDENCE,
        )
        direct = scorer.score(
            facts(),
            controller,
            task_type="CODE_GENERATION",
            arm=ScoringArm.DIRECT_RUBRIC,
        )

        self.assertEqual([item.final_score for item in evidence], [3, 9])
        self.assertEqual([item.cap_applied for item in evidence], [True, False])
        self.assertEqual([item.final_score for item in direct], [10, 9])

    def test_private_and_target_fields_are_never_read(self):
        row = GuardedMapping(
            {
                "sample_id": "sample-guarded",
                "code": "return 1",
                "language": "python",
                "label": 0,
                "ground_truth": 1,
                "private_tests": ["secret"],
                "scores": [10],
            }
        )

        artifact = ArtifactFacts.from_mapping(row)

        self.assertEqual(artifact.code, "return 1")
        self.assertTrue(GuardedMapping.FORBIDDEN.isdisjoint(row.reads))


if __name__ == "__main__":
    unittest.main()
