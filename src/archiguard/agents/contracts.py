"""Public contracts for ArchiGuard lead and review agents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, Tuple


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PublicTest:
    input: str
    expected_output: str


@dataclass(frozen=True)
class ArtifactFacts:
    """Immutable, public facts made available before prediction freezing."""

    sample_id: str
    artifact_sha256: str
    code: str
    language: str
    question: str = ""
    public_tests: Tuple[PublicTest, ...] = ()

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "ArtifactFacts":
        """Read only the public input contract, never labels or private tests."""

        code = str(
            row.get("code", row.get("answer", row.get("candidate_code", "")))
        )
        if not code:
            raise ValueError("artifact code is required")

        raw_tests = row.get("public_tests", row.get("tests", ()))
        tests = []
        if isinstance(raw_tests, Sequence) and not isinstance(raw_tests, (str, bytes)):
            for item in raw_tests:
                if not isinstance(item, Mapping):
                    continue
                tests.append(
                    PublicTest(
                        input=str(item.get("input", "")),
                        expected_output=str(
                            item.get("expected_output", item.get("output", ""))
                        ),
                    )
                )

        artifact_sha256 = str(row.get("artifact_sha256", ""))
        if not artifact_sha256:
            artifact_sha256 = _sha256_text(code)

        return cls(
            sample_id=str(row.get("sample_id", artifact_sha256[:16])),
            artifact_sha256=artifact_sha256,
            code=code,
            language=str(row.get("language", "")),
            question=str(row.get("question", "")),
            public_tests=tuple(tests),
        )

    def public_payload(self) -> Mapping[str, Any]:
        return {
            "sample_id": self.sample_id,
            "artifact_sha256": self.artifact_sha256,
            "code": self.code,
            "language": self.language,
            "question": self.question,
            "public_tests": [
                {"input": item.input, "expected_output": item.expected_output}
                for item in self.public_tests
            ],
        }


@dataclass(frozen=True)
class RouteCandidate:
    """A router-discovered candidate; it is never evidence by itself."""

    route_id: str
    option_ref: str
    path_ref: str
    path_quote: str
    absolute_lines: Tuple[int, ...]
    provenance_sha256: str

    @classmethod
    def create(
        cls,
        *,
        route_id: str,
        path_ref: str,
        path_quote: str,
        absolute_lines: Sequence[int],
        option_ref: str = "",
        provenance_sha256: str = "",
    ) -> "RouteCandidate":
        lines = tuple(int(line) for line in absolute_lines)
        if not route_id or not path_ref or not path_quote or not lines:
            raise ValueError("route_id, path_ref, path_quote, and lines are required")
        canonical = json.dumps(
            {
                "route_id": route_id,
                "option_ref": option_ref or route_id,
                "path_ref": path_ref,
                "path_quote": path_quote,
                "absolute_lines": lines,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return cls(
            route_id=route_id,
            option_ref=option_ref or route_id,
            path_ref=path_ref,
            path_quote=path_quote,
            absolute_lines=lines,
            provenance_sha256=provenance_sha256 or _sha256_text(canonical),
        )


@dataclass(frozen=True)
class ControllerAssignment:
    artifact_sha256: str
    actor: str
    depth: int
    route: RouteCandidate


@dataclass(frozen=True)
class LeadAssessment:
    summary: str
    hypotheses: Tuple[str, ...]


@dataclass(frozen=True)
class AgentObservation:
    """A challenger proposal. This type intentionally has no verdict field."""

    artifact_sha256: str
    actor: str
    depth: int
    route_id: str
    option_ref: str
    path_ref: str
    path_quote: str
    absolute_lines: Tuple[int, ...]
    provenance_sha256: str
    trigger: str
    predicted_failure: str
    consequence: str

    @classmethod
    def from_backend(
        cls,
        payload: Mapping[str, Any],
        assignment: ControllerAssignment,
    ) -> "AgentObservation":
        raw_lines = payload.get("absolute_lines", ())
        lines = (
            tuple(int(line) for line in raw_lines)
            if isinstance(raw_lines, Sequence)
            and not isinstance(raw_lines, (str, bytes))
            else ()
        )
        return cls(
            artifact_sha256=str(payload.get("artifact_sha256", "")),
            actor=str(payload.get("actor", assignment.actor)),
            depth=int(payload.get("depth", assignment.depth)),
            route_id=str(payload.get("route_id", "")),
            option_ref=str(payload.get("option_ref", "")),
            path_ref=str(payload.get("path_ref", "")),
            path_quote=str(payload.get("path_quote", "")),
            absolute_lines=lines,
            provenance_sha256=str(payload.get("provenance_sha256", "")),
            trigger=str(payload.get("trigger", "")),
            predicted_failure=str(payload.get("predicted_failure", "")),
            consequence=str(payload.get("consequence", "")),
        )


class AgentBackend(Protocol):
    def generate_lead(self, facts: ArtifactFacts) -> Mapping[str, Any]:
        ...

    def generate_review(
        self,
        facts: ArtifactFacts,
        assignment: ControllerAssignment,
        lead: LeadAssessment,
        prior: Sequence[AgentObservation],
    ) -> Mapping[str, Any]:
        ...


class LeadAgent:
    def __init__(self, backend: AgentBackend) -> None:
        self._backend = backend

    def assess(self, facts: ArtifactFacts) -> LeadAssessment:
        payload = self._backend.generate_lead(facts)
        raw_hypotheses = payload.get("hypotheses", ())
        hypotheses = (
            tuple(str(item) for item in raw_hypotheses)
            if isinstance(raw_hypotheses, Sequence)
            and not isinstance(raw_hypotheses, (str, bytes))
            else ()
        )
        return LeadAssessment(
            summary=str(payload.get("summary", "")),
            hypotheses=hypotheses,
        )


class ReviewAgent:
    def __init__(self, backend: AgentBackend, actor: str) -> None:
        self._backend = backend
        self.actor = actor

    def review(
        self,
        facts: ArtifactFacts,
        assignment: ControllerAssignment,
        lead: LeadAssessment,
        prior: Sequence[AgentObservation],
    ) -> AgentObservation:
        if assignment.actor != self.actor:
            raise ValueError("review actor does not match controller assignment")
        payload = self._backend.generate_review(facts, assignment, lead, prior)
        return AgentObservation.from_backend(payload, assignment)


__all__ = [
    "AgentBackend",
    "AgentObservation",
    "ArtifactFacts",
    "ControllerAssignment",
    "LeadAgent",
    "LeadAssessment",
    "PublicTest",
    "ReviewAgent",
    "RouteCandidate",
]
