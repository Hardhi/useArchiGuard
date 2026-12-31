"""Target-free adapter for the old Table 3 A–J scoring protocol.

The historical renderer and single-forward scorer run unchanged. Method
context is the only arm-specific field. Reviewer generation stays separate.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
import hashlib
import json
import math
import time


SCHEMA = "faircode-table3-v149a-ab-logit-v1"
MAX_INPUT = 6500
LABELS = "ABCDEFGHIJ"
TOKEN_IDS = [362, 426, 356, 423, 469, 435, 480, 473, 358, 622]
VENDOR_SHA = "a08c324c721acdcc16d6c57b664a4387df8cd001988d605a2bc68929c128d398"
CONTRACT_CONTENT_SHA = "96fde1e202a987afdc21b19b854449cdd01156063da648195eeff97c6c799ebb"
LABEL_PROTOCOL_SHA = "1a8fdcad40e397a5fdc0f63dff32e1aa39839d5fae65bac90ce6f75c1e167776"
ASSETS = {
    "config.json": "61f3de03a16ca8046b05dc777bce72717022bc8522152eee61a69072272ef54b",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
    "tokenizer.json": "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7",
    "tokenizer_config.json": "da0e3a7cce6e4d787e85eb1c24d548420e0d7fe2c7a214e192795c46e40d75bb",
    "generation_config.json": "d1af74d8ba49428ab2faa65f7948165cc6bf52b740e57e840f8af772587c894c",
    "model.safetensors.index.json": "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b",
}
FORBIDDEN = {
    "ground_truth", "ground_truth_score", "gt", "checklist_score", "checklist_scores",
    "private_test", "private_tests", "reference_score", "gold_score", "target_score",
    "human_score", "label_score", "predicted_score", "selected_label",
}


def need(ok, cause):
    if not ok:
        raise ValueError(cause)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(raw):
    def unique(pairs):
        out = dict(pairs)
        need(len(out) == len(pairs), "duplicate JSON key")
        return out
    return json.loads(raw, object_pairs_hook=unique)


def target_free(node):
    if isinstance(node, dict):
        need(not {str(k).lower() for k in node} & FORBIDDEN, "disallowed scorer input field")
        for sub in node.values():
            target_free(sub)
    elif isinstance(node, list):
        for sub in node:
            target_free(sub)


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    prompt_sha256: str
    payload_sha256: str


class Protocol:
    def __init__(self, reference_root):
        root = Path(reference_root)
        source = root / "v149_shared.py"
        normalized = source.read_text(encoding="utf-8").encode("utf-8")
        labels = (root / "reference/baseline_protocol_freeze.json").read_bytes()
        need(sha(normalized) == VENDOR_SHA and sha(labels) == LABEL_PROTOCOL_SHA,
             "historical scorer source or label protocol drift")
        ref = ModuleType("_table3_v149a_frozen")
        exec(compile(normalized, str(source), "exec", dont_inherit=True), ref.__dict__)
        contract = read_json((root / "reference/codecriticbench_selected_dimension_contract.json").read_bytes())
        need(ref.sha_text(contract) == CONTRACT_CONTENT_SHA, "Table 3 rubric content drift")
        frozen_contract = ref.canonical(contract)
        ref.official_contract = lambda: read_json(frozen_contract)
        self.ref = ref
        self.label_spec = read_json(labels)["constrained_score_adapter"]["label_tokenization"]
        need(ref.MAX_INPUT_TOKENS == MAX_INPUT and tuple(LABELS) == ref.SCORE_LABELS and
             self.label_spec == dict(variant="SPACE_PREFIX", prefix=" ", labels=list(LABELS),
                                    label_strings=[" " + label for label in LABELS], token_ids=TOKEN_IDS),
             "historical adapter constants drift")

    def base_payload(self, row, item):
        need(item in row["items"] and type(item["item_index"]) is int, "unexpected checklist identity")
        source = dict(task_family=row["task_family"], question=row["question"],
                      answer=row["submitted_answer"], public_test=row["public_test"],
                      source=row["source"], subset=row["subset"], difficulty=row["difficulty"])
        return self.ref.common_item_payload(source, item)

    def evidence_context(self, row, item, evidence, item_id):
        if evidence is None:
            return {}
        need(item["dimension"] == "Correctness Verification", "execution evidence on another dimension")
        scope = evidence["evidence_scope"]
        body = {k: v for k, v in evidence.items() if k != "evidence_ref"}
        need(evidence["evidence_ref"] == self.ref.sha_text(body), "evidence digest")
        if scope == "EXACT_SCORE_ITEM_ONLY":
            need(body["score_item_id"] == item_id and body["counterexamples"] and all(
                c["score_item_id"] == item_id and c["fact_package_sha256"] == row["fact_package_sha256"]
                and c["artifact_sha256"] == row["artifact_sha256"] and c["reproduced"] is True
                and c["both_runs_executed"] is True for c in body["counterexamples"]), "item evidence binding")
        elif scope == "PROGRAM_LEVEL_UNATTRIBUTED":
            need(body["program_level_checks"] and all(
                "score_item_id" not in c and c["fact_package_sha256"] == row["fact_package_sha256"]
                and c["artifact_sha256"] == row["artifact_sha256"] and c["reproduced"] is True
                and c["both_runs_executed"] is True for c in body["program_level_checks"]), "public evidence binding")
        else:
            need(scope == "RAW_FEEDBACK_UNVERIFIED" and bool(body["observations"]),
                 "unknown evidence scope")
        # The arm name, prior score, or a proposed numerical adjustment never enter the scorer.
        return {"execution_evidence": body}

    def prompt(self, payload, context):
        need("method_specific_context" not in payload, "duplicate method context")
        target_free(payload)
        target_free(context)
        raw = self.ref.canonical({**payload, "method_specific_context": context})
        user = raw + "\nSelect exactly one score label A-J."
        system = self.ref.SCORER_SYSTEM
        return Prompt(system, user, self.ref.sha_text([SCHEMA, system, user]), self.ref.sha_text(payload))

    def prepare(self, row, item, evidence, item_id):
        return self.prompt(self.base_payload(row, item), self.evidence_context(row, item, evidence, item_id))

    def table3_control(self, row, item, raw_execution):
        """Historical raw-public execution control; never substitute for no-tool Direct."""
        fields = {"archiguard_admission_metadata_included", "controller_state_included",
                  "ground_truth_included", "private_test_included"}
        need(set(raw_execution) == fields | {"source", "outcomes"} and
             raw_execution["source"] == "FROZEN_V148W_PUBLIC_TEST_EXECUTION" and
             all(raw_execution[k] is False for k in fields) and
             isinstance(raw_execution["outcomes"], list) and
             all(set(x) == {"public_test_ref", "test_text", "run1_status", "run2_status"}
                 for x in raw_execution["outcomes"]), "historical raw execution shape")
        return self.prompt({**self.base_payload(row, item), "raw_public_test_execution": raw_execution}, {})

    def bind_tokenizer(self, tokenizer):
        ref = self.ref
        judge = object.__new__(ref.LocalJudge)
        judge.tokenizer = tokenizer
        judge.label_spec = ref.resolve_label_tokenization(tokenizer, ref.SCORE_LABELS)
        need(judge.label_spec == self.label_spec, "historical A–J label IDs drift")
        return judge

    def render(self, tokenizer, prompt):
        judge = self.bind_tokenizer(tokenizer)
        return self._render(judge, prompt)

    def _render(self, judge, prompt):
        need(prompt.system == self.ref.SCORER_SYSTEM and
             prompt.prompt_sha256 == self.ref.sha_text([SCHEMA, prompt.system, prompt.user]),
             "scoring prompt drift")
        ids = judge._render_ids(prompt.system, prompt.user)
        need(0 < len(ids) <= MAX_INPUT, "historical context bound")
        return ids

    def attach(self, backend):
        """Reuse the runtime-bound model that serves Lead and Reviewer turns."""
        import torch
        tokenizer = copy(backend.tokenizer)
        need(tokenizer.is_fast, "old Table 3 used a fast tokenizer")
        tokenizer.padding_side = "left"
        tokenizer.clean_up_tokenization_spaces = False
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        judge = self.bind_tokenizer(tokenizer)
        judge.torch = torch
        judge.model = backend.model
        params = next(judge.model.parameters())
        need(params.device.type == "cuda" and not judge.model.training and
             params.dtype == (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) and
             backend.max_context >= MAX_INPUT, "runtime not compatible with Table 3")
        return Forward(self, judge)


class Forward:
    def __init__(self, proto, judge):
        self.proto = proto
        self.judge = judge

    def context(self, prompt):
        ids = self.proto._render(self.judge, prompt)
        return prompt.prompt_sha256, ids, self.proto.ref.sha_text(ids)

    def score(self, prompt, prepared):
        prompt_sha, ids, ids_sha = prepared
        need(prompt_sha == prompt.prompt_sha256 and 0 < len(ids) <= MAX_INPUT
             and ids_sha == self.proto.ref.sha_text(ids), "input token drift")
        # Reuse the already-rendered historical IDs, with the exact old forward and top-k code.
        ref = self.proto.ref
        judge = object.__new__(ref.LocalJudge)
        judge.__dict__.update(self.judge.__dict__)
        def prepared_ids(system, user):
            need((system, user) == (prompt.system, prompt.user), "wrong prepared messages")
            return ids
        judge._render_ids = prepared_ids
        start = time.perf_counter()
        result = judge.score_candidates(prompt.system, prompt.user, ref.SCORE_LABELS)
        elapsed = time.perf_counter() - start
        label = result["selected_label"]
        need(label in LABELS and len(label) == 1 and
             all(math.isfinite(result[f]) for f in ("confidence", "candidate_margin")) and
             result["input_token_n"] == len(ids), "invalid Table 3 scoring result")
        return dict(raw=label, score=ref.LABEL_TO_SCORE[label], input=len(ids), output=0,
                    seconds=elapsed, model_calls=1, token_ids_sha256=ids_sha,
                    confidence=result["confidence"], margin=result["candidate_margin"],
                    candidate_logits_sha256=result["candidate_logits_sha256"])


def verify_token_assets(model_root):
    model = Path(model_root)
    for file, expected in ASSETS.items():
        need(sha((model / file).read_bytes()) == expected, "Table 3 token/model asset drift: " + file)
    # The historical run did not hash its weight shards.
    return {"historical_assets": dict(ASSETS), "historical_weight_bytes_verified": False}
