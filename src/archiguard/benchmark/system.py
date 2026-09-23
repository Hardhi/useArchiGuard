"""Sharded system execution over prepared VR/VB artifacts."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from archiguard.agents import ArtifactFacts, RouteCandidate
from archiguard.controller import ClaimState
from archiguard.pipeline import ArchiGuardPipeline

from .io import read_jsonl, sha256_file, sha256_value, write_json, write_jsonl
from .variants import EXPECTED_VARIANTS


FULL_AGENT_ENGINE = "FULL_V148F_R4_EXPERT_A_TO_E"
DETERMINISTIC_ENGINE = "DETERMINISTIC_CONTRACT_PRECHECK_OR_NO_EXECUTOR"
EXPECTED_FULL_AGENT = 2756
EXPECTED_DETERMINISTIC = 5842


def _pipeline_mock_flags(pipeline: ArchiGuardPipeline) -> Dict[str, bool]:
    agent_backend = getattr(getattr(pipeline, "lead", None), "_backend", None)
    executor = getattr(getattr(pipeline, "controller", None), "executor", None)
    return {
        "agent_backend": bool(getattr(agent_backend, "mock_backend", False)),
        "evidence_executor": bool(
            getattr(executor, "mock_executor", False)
            or getattr(executor, "mock_backend", False)
        ),
    }


def _assert_formal_pipeline(pipeline: ArchiGuardPipeline) -> None:
    flags = _pipeline_mock_flags(pipeline)
    if flags["agent_backend"]:
        raise RuntimeError("mock agent backend is prohibited in formal mode")
    if flags["evidence_executor"]:
        raise RuntimeError("mock evidence executor is prohibited in formal mode")


def stable_shard(value: str, shard_count: int, namespace: str) -> int:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    return int(sha256_value([namespace, value])[:16], 16) % shard_count


def _route(value: Mapping[str, Any]) -> RouteCandidate:
    return RouteCandidate.create(
        route_id=str(value["route_id"]),
        option_ref=str(value.get("option_ref", value["route_id"])),
        path_ref=str(value["path_ref"]),
        path_quote=str(value["path_quote"]),
        absolute_lines=tuple(int(line) for line in value["absolute_lines"]),
        provenance_sha256=str(value.get("provenance_sha256", "")),
    )


def _admitted_evidence(result) -> Optional[Dict[str, Any]]:
    admitted = result.controller.admitted_evidence
    if admitted is None:
        return None
    first = admitted.first_run
    return {
        "actor": admitted.observation.actor,
        "depth": admitted.observation.depth,
        "route_id": admitted.observation.route_id,
        "path_ref": admitted.observation.path_ref,
        "path_quote": admitted.observation.path_quote,
        "predicted_failure": admitted.observation.predicted_failure,
        "observed_failure": first.observed_failure if first else None,
        "reason": admitted.reason,
        "execution_signature": first.execution_signature if first else None,
    }


def _run_full_agent(
    row: Mapping[str, Any],
    route_record: Mapping[str, Any],
    pipeline: ArchiGuardPipeline,
) -> Dict[str, Any]:
    if str(route_record.get("artifact_sha256")) != str(row["artifact_sha256"]):
        raise ValueError(f"route/artifact binding mismatch for {row['sample_id']}")
    routes = [_route(item) for item in route_record.get("routes", [])]
    facts = ArtifactFacts.from_mapping(row)
    result = pipeline.inspect(facts, routes)
    admitted = _admitted_evidence(result)
    return {
        "program_claim_state": result.controller.claim_state.value,
        "reason": result.stop_reason,
        "engine": FULL_AGENT_ENGINE,
        "llm_called": True,
        "observed_challenger_depth": len(result.observations),
        "activation_by_actor": {
            actor: result.activated_reviewers.count(actor)
            for actor in ("AGENT_A", "AGENT_B", "AGENT_C", "AGENT_D", "AGENT_E")
        },
        "admitted_evidence": admitted,
        "admitted_evidence_present": admitted is not None,
    }


def _run_deterministic(
    row: Mapping[str, Any],
    route_record: Mapping[str, Any],
) -> Dict[str, Any]:
    state = ClaimState(str(route_record.get("claim_state", "UNRESOLVED")))
    admitted = route_record.get("admitted_evidence")
    if state == ClaimState.REFUTED and not isinstance(admitted, Mapping):
        raise ValueError("deterministic REFUTED record requires admitted_evidence")
    return {
        "program_claim_state": state.value,
        "reason": str(route_record.get("reason", "DETERMINISTIC_CONTRACT")),
        "engine": DETERMINISTIC_ENGINE,
        "llm_called": False,
        "observed_challenger_depth": 0,
        "activation_by_actor": {
            actor: 0
            for actor in ("AGENT_A", "AGENT_B", "AGENT_C", "AGENT_D", "AGENT_E")
        },
        "admitted_evidence": dict(admitted) if isinstance(admitted, Mapping) else None,
        "admitted_evidence_present": isinstance(admitted, Mapping),
    }


def run_system_shard(
    workspace: Path,
    routes_path: Path,
    pipeline: ArchiGuardPipeline,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
    resume: bool = True,
    formal: bool = False,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    if (workspace / "state" / "ground_truth_opened.lock").exists():
        raise RuntimeError("ground truth is already open")
    if not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard index")
    if formal:
        _assert_formal_pipeline(pipeline)
    pipeline_mock_flags = _pipeline_mock_flags(pipeline)
    input_path = workspace / "preparation" / "paired_variant_rows_no_target.jsonl"
    rows = [
        row
        for row in read_jsonl(input_path)
        if stable_shard(str(row["base_sample_id"]), shard_count, "SYSTEM")
        == shard_index
    ]
    route_rows = list(read_jsonl(Path(routes_path)))
    routes = {str(row["sample_id"]): row for row in route_rows}
    if len(routes) != len(route_rows):
        raise ValueError("duplicate route/contract sample_id")
    if formal and len(routes) != EXPECTED_VARIANTS:
        raise RuntimeError("formal route/contract record count mismatch")
    shard_path = workspace / "shards" / f"system-{shard_index:03d}.jsonl"
    existing = (
        {str(row["sample_id"]): row for row in read_jsonl(shard_path)}
        if resume and shard_path.exists()
        else {}
    )

    records = []
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in existing:
            records.append(existing[sample_id])
            continue
        route_record = routes.get(sample_id)
        if route_record is None:
            raise ValueError(f"missing route/contract record for {sample_id}")
        mode = str(route_record.get("mode", "FULL_AGENT"))
        if formal and bool(route_record.get("mock", False)):
            raise RuntimeError("mock route records are prohibited in formal mode")
        if mode == "FULL_AGENT":
            local = _run_full_agent(row, route_record, pipeline)
        elif mode == "DETERMINISTIC_CONTRACT":
            local = _run_deterministic(row, route_record)
        else:
            raise ValueError(f"unsupported system mode: {mode}")
        record = {
            "row_index": int(row["row_index"]),
            "base_sample_id": row["base_sample_id"],
            "sample_id": sample_id,
            "variant": row["variant"],
            "artifact_sha256": row["artifact_sha256"],
            "source": row["source"],
            "subset": row.get("subset"),
            "language": row["language"],
            "transformation_status": row["transformation_status"],
            **local,
            "paper_flow_preserved": True,
            "all_agents_are_challengers": True,
            "agent_c_is_verifier": False,
            "agent_verdict_used": False,
            "router_used_as_program_evidence": False,
            "targets_read": False,
            "scores_read": False,
            "private_tests_read": False,
            "mock_system": bool(route_record.get("mock", False))
            or any(pipeline_mock_flags.values()),
        }
        record["record_sha256"] = sha256_value(record)
        records.append(record)

    records.sort(key=lambda row: (int(row["row_index"]), row["variant"]))
    write_jsonl(shard_path, records)
    audit = {
        "status": "PASS",
        "shard_index": shard_index,
        "shard_count": shard_count,
        "record_n": len(records),
        "records_sha256": sha256_file(shard_path),
        "resume": resume,
        "formal": formal,
        "targets_read": False,
    }
    write_json(workspace / "audit" / f"system-shard-{shard_index:03d}.json", audit)
    return audit


def merge_system_shards(
    workspace: Path,
    *,
    shard_count: int = 1,
    formal: bool = False,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    records = []
    for index in range(shard_count):
        path = workspace / "shards" / f"system-{index:03d}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        records.extend(read_jsonl(path))
    records.sort(key=lambda row: (int(row["row_index"]), row["variant"]))
    keys = [(int(row["row_index"]), row["variant"]) for row in records]
    engines = collections.Counter(row["engine"] for row in records)
    checks = {
        "keys_unique": len(keys) == len(set(keys)),
        "states_valid": all(
            row["program_claim_state"] in {"REFUTED", "UNRESOLVED"}
            for row in records
        ),
        "roles_valid": all(
            row["all_agents_are_challengers"] is True
            and row["agent_c_is_verifier"] is False
            and row["agent_verdict_used"] is False
            and row["router_used_as_program_evidence"] is False
            for row in records
        ),
        "formal_variant_n": not formal or len(records) == EXPECTED_VARIANTS,
        "formal_full_agent_n": not formal
        or engines[FULL_AGENT_ENGINE] == EXPECTED_FULL_AGENT,
        "formal_deterministic_n": not formal
        or engines[DETERMINISTIC_ENGINE] == EXPECTED_DETERMINISTIC,
        "formal_no_mock_system": not formal
        or all(row.get("mock_system") is False for row in records),
    }
    output = workspace / "output" / "paired_full_archiguard_records_no_target.jsonl"
    write_jsonl(output, records)
    freeze = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "record_n": len(records),
        "engine_counts": dict(engines),
        "claim_state_counts": dict(
            collections.Counter(row["program_claim_state"] for row in records)
        ),
        "checks": checks,
        "records_sha256": sha256_file(output),
        "targets_read": False,
    }
    freeze["freeze_sha256"] = sha256_value(freeze)
    write_json(workspace / "model" / "system_prediction_freeze.json", freeze)
    if freeze["status"] != "PASS":
        raise RuntimeError("system shard merge failed")
    return freeze


__all__ = [
    "DETERMINISTIC_ENGINE",
    "EXPECTED_DETERMINISTIC",
    "EXPECTED_FULL_AGENT",
    "FULL_AGENT_ENGINE",
    "merge_system_shards",
    "run_system_shard",
    "stable_shard",
]
