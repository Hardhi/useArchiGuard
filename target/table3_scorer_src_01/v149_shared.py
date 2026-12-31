from __future__ import annotations
import json, hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
# Exact definitions extracted from V149A; no original module startup actions.
MAX_INPUT_TOKENS = 6500

SCORER_SYSTEM = """You are a strict code-evaluation scorer. Evaluate exactly one CodeCriticBench checklist item on its official 1-10 integer scale using only the supplied task, submitted answer, public test when present, official dimension contract, checklist item, and method-specific context. Do not import facts not present in the payload. Your answer is represented internally by one label only: A=1, B=2, C=3, D=4, E=5, F=6, G=7, H=8, I=9, J=10."""


SCORE_LABELS = tuple("ABCDEFGHIJ")


LABEL_TO_SCORE = {label: i + 1 for i, label in enumerate(SCORE_LABELS)}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha_text(value: Any) -> str:
    text = value if isinstance(value, str) else canonical(value)
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError({"missing": missing})


def recursive_keys(value: Any) -> set:
    out = set()
    if isinstance(value, Mapping):
        for key, local in value.items():
            out.add(str(key))
            out.update(recursive_keys(local))
    elif isinstance(value, list):
        for local in value:
            out.update(recursive_keys(local))
    return out


FORBIDDEN_TARGET_KEYS = {
    "ground_truth_score",
    "checklist_scores",
    "target_score",
    "reference_score",
    "private_test",
}


def assert_target_free_record(value: Mapping[str, Any], where: str) -> None:
    bad = sorted(recursive_keys(value).intersection(FORBIDDEN_TARGET_KEYS))
    if bad:
        raise RuntimeError({
            "reason": "TARGET_FIELD_PRESENT_BEFORE_AUTHORIZATION",
            "where": where,
            "keys": bad,
        })


def official_contract() -> Dict[str, Any]:
    require([OFFICIAL_CONTRACT])
    value = read_json(OFFICIAL_CONTRACT)
    if "task_families" not in value or "score_anchors" not in value:
        raise RuntimeError("Official CodeCriticBench contract malformed")
    return value


def dimension_contract(task_family: str, dimension: str) -> Dict[str, Any]:
    contract = official_contract()
    family = contract["task_families"].get(task_family)
    if family is None:
        raise KeyError(("task_family", task_family))
    local = (family.get("dimensions") or {}).get(dimension)
    if local is None:
        raise KeyError(("dimension", task_family, dimension))
    return local


def common_item_payload(row: Mapping[str, Any], item: Mapping[str, Any]) -> Dict[str, Any]:
    contract = official_contract()
    local = dimension_contract(str(row["task_family"]), str(item["dimension"]))
    return {
        "benchmark": "CodeCriticBench",
        "task_family": row["task_family"],
        "source": row["source"],
        "subset": row.get("subset"),
        "difficulty": row.get("difficulty"),
        "question": row["question"],
        "submitted_answer": row["answer"],
        "declared_public_test": row.get("public_test") if row["task_family"] == "CODE_GENERATION" else None,
        "official_evaluation_contract": {
            "dimension": item["dimension"],
            "official_definition": local["official_definition"],
            "dimension_specific_guardrails": local.get("dimension_specific_guardrails"),
            "official_score_anchors": contract["score_anchors"],
            "common_rules": contract.get("common_rules"),
        },
        "item_to_score": {
            "item_index": int(item["item_index"]),
            "dimension": item["dimension"],
            "checklist": item["checklist"],
        },
        "label_scale": LABEL_TO_SCORE,
    }


def resolve_label_tokenization(tokenizer: Any, labels: Sequence[str]) -> Dict[str, Any]:
    for variant_name, prefix in (("SPACE_PREFIX", " "), ("NO_PREFIX", "")):
        strings = [prefix + label for label in labels]
        encoded = [tokenizer.encode(value, add_special_tokens=False) for value in strings]
        if all(len(ids) == 1 for ids in encoded):
            token_ids = [ids[0] for ids in encoded]
            if len(set(token_ids)) == len(token_ids):
                return {
                    "variant": variant_name,
                    "prefix": prefix,
                    "labels": list(labels),
                    "label_strings": strings,
                    "token_ids": token_ids,
                }
    raise RuntimeError({
        "reason": "NO_UNIQUE_SINGLE_TOKEN_LABEL_REPRESENTATION",
        "labels": list(labels),
    })


class LocalJudge:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        self.tokenizer.padding_side = "left"
        self.tokenizer.clean_up_tokenization_spaces = False
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.label_spec = resolve_label_tokenization(self.tokenizer, SCORE_LABELS)
        frozen = read_json(PROTOCOL_FREEZE)["constrained_score_adapter"]["label_tokenization"]
        for key in ("variant", "prefix", "labels", "label_strings", "token_ids"):
            if self.label_spec[key] != frozen[key]:
                raise RuntimeError({
                    "reason": "SCORE_LABEL_TOKENIZATION_CHANGED",
                    "key": key,
                    "frozen": frozen[key],
                    "observed": self.label_spec[key],
                })
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        kwargs: Dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
            "dtype": dtype,
        }
        if torch.cuda.is_available():
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), **kwargs)
        self.model.eval()

    def _render_ids(self, system: str, user: str) -> List[int]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        token_ids = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if len(token_ids) > MAX_INPUT_TOKENS:
            prefix_n = min(1024, MAX_INPUT_TOKENS // 3)
            tail_n = MAX_INPUT_TOKENS - prefix_n
            token_ids = token_ids[:prefix_n] + token_ids[-tail_n:]
        if not token_ids:
            raise RuntimeError("empty encoded prompt")
        return list(token_ids)

    def generate(self, system: str, user: str, max_new_tokens: int) -> Tuple[str, Dict[str, Any]]:
        ids = self._render_ids(system, user)
        torch = self.torch
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        continuation = output[:, input_ids.shape[1]:]
        text = self.tokenizer.decode(continuation[0], skip_special_tokens=True).strip()
        return text, {
            "input_token_n": len(ids),
            "output_token_n": int(continuation.shape[1]),
            "response_sha256": sha_text(text),
        }

    def score_candidates(self, system: str, user: str, labels: Sequence[str]) -> Dict[str, Any]:
        labels = tuple(labels)
        spec = self.label_spec if labels == SCORE_LABELS else resolve_label_tokenization(self.tokenizer, labels)
        ids = self._render_ids(system, user)
        torch = self.torch
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).logits[:, -1, :]
            candidate_ids = torch.tensor(spec["token_ids"], dtype=torch.long, device=logits.device)
            candidate_logits = logits.index_select(1, candidate_ids).float()[0]
            probabilities = torch.softmax(candidate_logits, dim=0)
            top_values, top_indices = torch.topk(candidate_logits, k=min(2, len(labels)))
        selected_index = int(top_indices[0].item())
        values = [round(float(value), 8) for value in candidate_logits.detach().cpu().tolist()]
        return {
            "selected_label": labels[selected_index],
            "confidence": float(probabilities[selected_index].item()),
            "candidate_margin": (
                float((top_values[0] - top_values[1]).item()) if len(labels) >= 2 else None
            ),
            "candidate_logits_sha256": sha_text(values),
            "input_token_n": len(ids),
        }

    def score_1_to_10(self, payload: Mapping[str, Any], method_context: Mapping[str, Any]) -> Dict[str, Any]:
        user = canonical({
            **dict(payload),
            "method_specific_context": dict(method_context),
        }) + "\nSelect exactly one score label A-J."
        value = self.score_candidates(SCORER_SYSTEM, user, SCORE_LABELS)
        value["predicted_score"] = LABEL_TO_SCORE[value["selected_label"]]
        return value


def _skip_ws(text: str, position: int) -> int:
    while position < len(text) and text[position] in " \t\r\n":
        position += 1
    return position


def _skip_string(text: str, position: int) -> int:
    if position >= len(text) or text[position] != '"':
        raise ValueError("expected JSON string")
    position += 1
    while position < len(text):
        if text[position] == "\\":
            position += 2
            continue
        if text[position] == '"':
            return position + 1
        position += 1
    raise ValueError("unterminated JSON string")


def _skip_value(text: str, position: int) -> int:
    position = _skip_ws(text, position)
    if position >= len(text):
        raise ValueError("missing JSON value")
    char = text[position]
    if char == '"':
        return _skip_string(text, position)
    if char in "[{":
        stack = [char]
        position += 1
        in_string = False
        while position < len(text) and stack:
            char = text[position]
            if in_string:
                if char == "\\":
                    position += 2
                    continue
                if char == '"':
                    in_string = False
                position += 1
                continue
            if char == '"':
                in_string = True
            elif char in "[{":
                stack.append(char)
            elif char == "]":
                if stack[-1] != "[":
                    raise ValueError("mismatched bracket")
                stack.pop()
            elif char == "}":
                if stack[-1] != "{":
                    raise ValueError("mismatched brace")
                stack.pop()
            position += 1
        if stack:
            raise ValueError("unterminated container")
        return position
    while position < len(text) and text[position] not in ",}":
        position += 1
    return position


def selective_checklist_scores(raw_line: str) -> List[Any]:
    decoder = json.JSONDecoder()
    text = raw_line.strip()
    position = _skip_ws(text, 0)
    if not text or text[position] != "{":
        raise ValueError("top-level value is not an object")
    position += 1
    while True:
        position = _skip_ws(text, position)
        if position >= len(text):
            raise ValueError("unterminated object")
        if text[position] == "}":
            break
        key, key_end = decoder.raw_decode(text, position)
        position = _skip_ws(text, key_end)
        if text[position] != ":":
            raise ValueError("missing colon")
        value_start = _skip_ws(text, position + 1)
        value_end = _skip_value(text, value_start)
        if key == "checklist_scores":
            value = json.loads(text[value_start:value_end])
            if not isinstance(value, list):
                raise TypeError("checklist_scores must be a list")
            return value
        position = _skip_ws(text, value_end)
        if position < len(text) and text[position] == ",":
            position += 1
            continue
        if position < len(text) and text[position] == "}":
            break
        raise ValueError("invalid object separator")
    raise KeyError("checklist_scores")
