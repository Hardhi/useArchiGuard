"""Execute one frozen development replay on the v12 scorer, with no target IO."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from evidence_first_scorer import INSTRUCTION, SCORE_TOKEN_BUDGET, VARIANT, _canonical_sha256, replay_pair
from plan_development_replay import (
    SOURCES, V12_PROTOCOL_SHA, _bound_bytes, _sha, assess_source_score, build_plan,
)


REFERENCE_SHA = "df8cf52a5685be2a361a3b31bcdff7640a30549cab7e62aad25434335ac5f9b8"
GPU_ID = re.compile(r"GPU-[0-9a-fA-F-]{36}\Z")
DEFAULT_ALLOWED_GPU_PIDS = frozenset({2063048, 2063065, 2063438, 2172752})
MIN_FREE_MIB = 16 * 1024


def _private_directory(path):
    return path.is_dir() and not path.stat().st_mode & 0o077


def verified_plan(analysis, delivery_sha, path, digest):
    path = Path(path).absolute()
    if path.name != "plan.json" or not _private_directory(path.parent):
        raise ValueError("expected an immutable plan.json in a private plan directory")
    plan = json.loads(_bound_bytes(path, digest))
    expected = build_plan(analysis, delivery_sha)
    if plan != expected or not 0 < plan["max_scoring_model_calls"] <= 256:
        raise ValueError("plan differs from current frozen development inputs")
    return plan


def load_messages(plan, pair):
    path = Path(plan["run_root"]) / pair["prediction_path"]
    expected_path = Path(plan["run_root"]) / SOURCES[pair["scope"]] / (pair["case_id"] + ".json")
    if path != expected_path:
        raise ValueError("replay pair path does not match the source condition")
    row = json.loads(_bound_bytes(path, pair["prediction_sha256"]))
    if (row.get("split") != "development" or row.get("case_id") != pair["case_id"]
            or row.get("problem_id") != pair["problem_id"]):
        raise ValueError("replay pair no longer matches development identity")
    matches = [score for score in row["scores"] if score.get("score_item_id") == pair["score_item_id"]]
    if len(matches) != 1:
        raise ValueError("replay pair must match exactly one score item")
    candidate = assess_source_score(matches[0], row, pair["scope"])
    if not candidate or any(pair[key] != value for key, value in candidate.items()):
        raise ValueError("replay pair does not match the pinned scorer message")
    return matches[0]["messages"]


def durable_jsonl(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_once(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        durable_jsonl(stream, value)


class ScorerCallLedger:
    def __init__(self, model, stream, limit):
        self.model, self.stream, self.limit = model, stream, limit
        self.attempts, self.completions, self.pair = 0, 0, None

    def encode(self, messages, budget):
        return self.model.encode(messages, budget)

    def generate(self, messages, budget, **kwargs):
        if (self.attempts != self.completions or self.attempts >= self.limit
                or not self.pair or budget != SCORE_TOKEN_BUDGET):
            raise RuntimeError("replay scorer budget or pending intent gate failed")
        call = {"ordinal": self.attempts + 1, "pair": self.pair,
                "arm": VARIANT if messages[0]["content"].endswith(INSTRUCTION) else "v12_control",
                "prompt_sha256": _canonical_sha256(messages)}
        durable_jsonl(self.stream, {**call, "status": "INTENT"})
        self.attempts += 1
        raw, event = self.model.generate(messages, budget, **kwargs)
        if type(event.get("model_calls")) is not int or event["model_calls"] != 1:
            raise RuntimeError("native scorer returned unexpected call accounting")
        durable_jsonl(self.stream, {**call, "status": "COMPLETED", "raw_sha256": _sha(raw.encode("utf-8")),
                                    **{k: event[k] for k in ("model_calls", "input_tokens",
                                                              "generated_tokens", "seconds")}})
        self.completions += 1
        return raw, event


def _gpu_snapshot(gpu):
    def query(*args):
        return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                              text=True, capture_output=True, check=True, timeout=10).stdout.splitlines()

    gpu_rows = query("--query-gpu=uuid,memory.used,memory.free,utilization.gpu")
    if len(gpu_rows) != 1:
        raise ValueError("expected exactly one visible GPU")
    uuid, used, free, utilization = (word.strip() for word in gpu_rows[0].split(","))
    if uuid != gpu or not GPU_ID.fullmatch(uuid):
        raise ValueError("original v12 GPU is not available")
    apps = []
    allowed = DEFAULT_ALLOWED_GPU_PIDS | {os.getpid()}
    for row in query("--query-compute-apps=pid,process_name,used_memory,gpu_uuid"):
        fields = [word.strip() for word in row.split(",")]
        if len(fields) != 4:
            raise ValueError("unknown GPU process identity")
        pid, process_name, used_memory, device = fields
        if not pid.isdigit() or not GPU_ID.fullmatch(device) or not used_memory.isdigit():
            raise ValueError("unknown GPU process identity")
        record = {"pid": int(pid), "process_name": process_name,
                  "used_memory_mib": int(used_memory), "gpu_uuid": device}
        apps.append(record)
        if int(pid) not in allowed or device != gpu:
            raise ValueError("unknown GPU process identity: %s" % record)
    snapshot = {"timestamp_unix": time.time(), "gpu_uuid": uuid,
                "memory_used_mib": int(used), "memory_free_mib": int(free),
                "utilization_gpu": int(utilization), "compute_apps": apps,
                "allowed_training_pids": sorted(DEFAULT_ALLOWED_GPU_PIDS),
                "runner_pid": os.getpid(), "min_free_mib": MIN_FREE_MIB}
    if int(free) < MIN_FREE_MIB:
        raise ValueError("insufficient free GPU memory: %s MiB" % free)
    return snapshot


def _idle_gpu(gpu, guard_path=None):
    snapshot = _gpu_snapshot(gpu)
    target = guard_path or os.environ.get("FAIRCODE_GPU_GUARD_PATH")
    if target:
        path = Path(target).absolute()
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump({"status": "GPU_ADMISSION_RECORDED", "snapshot": snapshot},
                          stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
    return snapshot


def guard_relation_parser(native):
    """Keep native scores unchanged; an array/object is never a relation label."""
    def parse(raw, *, has_evidence):
        try:
            return native(raw, has_evidence=has_evidence)
        except TypeError as exc:
            if (has_evidence is not True or type(raw) is not str or str(exc) not in
                    ("unhashable type: 'list'", "unhashable type: 'dict'")):
                raise
            value = raw.strip()
            if value.startswith(chr(96) * 3):
                value = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", value)
            obj = json.loads(value)
            if (isinstance(obj, dict) and set(obj) == {"reason", "score", "evidence_relation"}
                    and isinstance(obj["evidence_relation"], (dict, list))):
                return None
            raise
    return parse


def bind_scorer(analysis, plan):
    """Verify active runtime, source and full model weights without loading a model."""
    home = Path(analysis).resolve().parent
    reference = home / "no_v76_preflight_source_v1_20261218" / "reference_runtime_observed.json"
    observed = json.loads(_bound_bytes(reference, REFERENCE_SHA))
    runtime = observed["runtime"]
    executable = Path(sys.executable).absolute()
    gpu = observed["gpu_uuid"]
    if (observed.get("reference_protocol_sha256") != V12_PROTOCOL_SHA
            or not GPU_ID.fullmatch(gpu) or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu
            or executable != Path(runtime["python"])
            or _sha(executable.read_bytes()) != runtime["binary_sha256"]
            or platform.python_version() != runtime["python_version"]
            or platform.machine() != runtime["platform"]
            or any(metadata.version(name) != version for name, version in runtime["package_versions"].items())):
        raise ValueError("runtime or GPU binding differs from the observed v12 scorer")
    run = Path(plan["run_root"])
    protocol = json.loads(_bound_bytes(run / "protocol.json", V12_PROTOCOL_SHA))
    if (protocol.get("targets_read") is not False or protocol.get("temperature") != 0
            or protocol.get("score_output_budget") != [SCORE_TOKEN_BUDGET]):
        raise ValueError("v12 scorer decoding configuration drift")
    runner = run.parents[1] / "source" / "schema4c" / "runner"
    for name in ("run_main.py", "runtime_support.py", "llama_backend.py", "common.py",
                 "audit_scorer.py", "review_v12.py", "score_contract.py"):
        _bound_bytes(runner / name, protocol["runner_source_sha256"][name])
    sys.path.insert(0, str(runner))
    import llama_backend
    import run_main
    if (Path(llama_backend.__file__).resolve() != runner / "llama_backend.py"
            or Path(run_main.__file__).resolve() != runner / "run_main.py"
            or protocol.get("scorer") != llama_backend.SCORE_PROTOCOL):
        raise ValueError("imported native scorer does not match the frozen runner")
    model = Path(protocol["scorer_model_path"])
    digest = run_main.model_manifest_sha256(model)
    if digest != protocol["scorer_model_manifest_sha256"]:
        raise ValueError("scorer model changed since v12")
    # Process-local only. The stopping criterion looks up this symbol at every token.
    if protocol['runner_source_sha256']['llama_backend.py'] != '3e77b500fafe154744616e141ae27610209b04a1ff2b09b581190c55db4ac428':
        raise ValueError('unverified parser implementation')
    llama_backend.parse_native_score = guard_relation_parser(llama_backend.parse_native_score)
    return (lambda: llama_backend.Llama(model)), llama_backend.parse_native_score, gpu, digest


def execute(plan, out, model_factory, native_parser, *, request, idle_check):
    # Validate the selected sources again before reserving the one-shot results path.
    messages = [load_messages(plan, pair) for pair in plan["pairs"]]
    if len(messages) * 2 != plan["max_scoring_model_calls"] or not 0 < len(messages) <= 128:
        raise ValueError("planned scorer budget does not close")
    idle_check()
    out.mkdir(mode=0o700, exist_ok=False)
    write_once(out / "request.json", request)
    ledger = None
    try:
        with (out / "call_ledger.jsonl").open("x", encoding="utf-8", newline="\n") as call_stream, \
                (out / "paired_scores.jsonl").open("x", encoding="utf-8", newline="\n") as pairs:
            idle_check()
            ledger = ScorerCallLedger(model_factory(), call_stream, plan["max_scoring_model_calls"])
            blocked = 0
            for index, (pair, prompt) in enumerate(zip(plan["pairs"], messages), 1):
                idle_check()
                ledger.pair = index
                result = replay_pair(ledger, prompt, split="development", native_parser=native_parser)
                blocked += result["status"] == "PAIR_CONTEXT_BLOCKED"
                durable_jsonl(pairs, {"case_id": pair["case_id"], "problem_id": pair["problem_id"],
                                      "pair": index, **result})
        status = {"status": "DEVELOPMENT_REPLAY_COMPLETE_NO_TARGETS", "planned_pairs": len(messages),
                  "context_blocked_pairs": blocked, "model_calls": ledger.completions,
                  "targets_read": False, "file_sha256": {
                      name: _sha((out / name).read_bytes())
                      for name in ("request.json", "call_ledger.jsonl", "paired_scores.jsonl")}}
        if ledger.completions != (len(messages) - blocked) * 2:
            raise RuntimeError("planned scorer pairs and completed calls do not close")
        write_once(out / "complete.json", status)
    except Exception as error:
        write_once(out / "failed.json", {"status": "STOPPED_NO_AUTOMATIC_RETRY",
                                         "exception_class": type(error).__name__,
                                         "started_calls": ledger.attempts if ledger else 0,
                                         "completed_calls": ledger.completions if ledger else 0})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    out = args.plan.absolute().parent / "results"
    if out.exists() or out.is_symlink():
        raise FileExistsError("existing replay results or intent; no retry")
    plan = verified_plan(args.analysis, args.receipt_sha256, args.plan, args.plan_sha256)
    model_factory, native_parser, gpu, model_digest = bind_scorer(args.analysis, plan)
    execute(plan, out, model_factory, native_parser,
            idle_check=lambda: _idle_gpu(gpu, args.plan.absolute().parent / "gpu_guard_start.json"), request={
        "plan_sha256": args.plan_sha256, "delivery_receipt_sha256": args.receipt_sha256,
        "gpu_uuid": gpu, "scorer_model_manifest_sha256": model_digest,
        "source_sha256": _sha(Path(__file__).read_bytes()),
        "max_scoring_model_calls": plan["max_scoring_model_calls"], "targets_read": False,
    })


if __name__ == "__main__":
    main()
