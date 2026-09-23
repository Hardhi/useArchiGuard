"""Local Meta-Llama-3 adapter for ArchiGuard agents."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from archiguard.llama import LocalLlamaRuntime

from .contracts import (
    AgentObservation,
    ArtifactFacts,
    ControllerAssignment,
    LeadAssessment,
)


class LocalLlamaAgentBackend:
    """Generate structured Lead/Review output with local Llama weights."""

    def __init__(self, runtime: LocalLlamaRuntime) -> None:
        self.runtime = runtime

    def generate_lead(self, facts: ArtifactFacts) -> Mapping[str, Any]:
        prompt = (
            "You are the ArchiGuard Lead. Summarize only public facts and list "
            "possible residual risks. You are not a verifier and your output is "
            "not evidence. Return JSON with summary and hypotheses.\n"
            + json.dumps(facts.public_payload(), ensure_ascii=False, sort_keys=True)
        )
        return self.runtime.generate_json(prompt)

    def generate_review(
        self,
        facts: ArtifactFacts,
        assignment: ControllerAssignment,
        lead: LeadAssessment,
        prior: Sequence[AgentObservation],
    ) -> Mapping[str, Any]:
        route = assignment.route
        contract = {
            "artifact_sha256": assignment.artifact_sha256,
            "actor": assignment.actor,
            "depth": assignment.depth,
            "route_id": route.route_id,
            "option_ref": route.option_ref,
            "path_ref": route.path_ref,
            "path_quote": route.path_quote,
            "absolute_lines": route.absolute_lines,
            "provenance_sha256": route.provenance_sha256,
        }
        prompt = (
            "You are an ArchiGuard residual challenger, not a verifier, judge, "
            "voter, evidence controller, or verdict authority. Examine only the "
            "single controller-assigned route. Return one JSON object that copies "
            "every contract field exactly and adds trigger, predicted_failure, and "
            "consequence. Do not add a claim state or score.\n"
            "CONTROLLER_ASSIGNMENT:\n"
            + json.dumps(contract, ensure_ascii=False, sort_keys=True)
            + "\nLEAD_CONTEXT:\n"
            + json.dumps(
                {"summary": lead.summary, "hypotheses": lead.hypotheses},
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\nPRIOR_CHALLENGES:\n"
            + json.dumps(
                [item.predicted_failure for item in prior],
                ensure_ascii=False,
            )
            + "\nPUBLIC_FACTS:\n"
            + json.dumps(facts.public_payload(), ensure_ascii=False, sort_keys=True)
        )
        return self.runtime.generate_json(prompt)


__all__ = ["LocalLlamaAgentBackend"]
