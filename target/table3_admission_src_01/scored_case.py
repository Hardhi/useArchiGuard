"""Table 3 scoring integration at the V13 Controller/score boundary."""
import math

from checks import digest
from controller import FULL, evidence, item_id, review
from experiment import Journal
from table3_scorer import LABELS, MAX_INPUT, SCHEMA, need


SCORE_KEYS = {"raw", "score", "input", "output", "seconds", "model_calls",
              "token_ids_sha256", "confidence", "margin", "candidate_logits_sha256"}


def is_digest(x):
    return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")


def check_response(value, tokens, fingerprint):
    raw = value.get("raw")
    need(set(value) == SCORE_KEYS and isinstance(raw, str) and len(raw) == 1 and raw in LABELS
         and type(value["score"]) is int and value["score"] == LABELS.index(raw)+1
         and type(value["input"]) is int and 0 < value["input"] == tokens <= MAX_INPUT
         and type(value["output"]) is int and value["output"] == 0
         and type(value["model_calls"]) is int and value["model_calls"] == 1
         and value["token_ids_sha256"] == fingerprint and is_digest(value["candidate_logits_sha256"])
         and all(type(value[k]) in (int, float) and math.isfinite(value[k]) for k in ("confidence", "margin", "seconds"))
         and 0 <= value["confidence"] <= 1 and value["margin"] >= 0 and value["seconds"] >= 0,
         "invalid Table 3 score ledger completion")


class Table3Journal(Journal):
    def __init__(self, path, review_model, limits, protocol, tokenizer, forward):
        super().__init__(path, review_model, limits)
        need((forward is None) == self.audit, "wrong Table 3 scoring journal mode")
        self.protocol = protocol
        self.tokenizer = protocol.bind_tokenizer(tokenizer)
        self.forward = forward

    def call(self, who, msg, budget, has=None):
        need(who != "score" and has is None, "native JSON scorer is retired")
        return super().call(who, msg, budget)

    def score_table3(self, prompt):
        key = prompt.prompt_sha256
        if key in self.cache:
            r = self.cache[key]
            self.cost.update(cache_hits=1, avoided_input=r["input"], avoided_output=0)
            return {**r, "cached": True}
        if self.audit:
            ids = self.protocol._render(self.tokenizer, prompt)
            fingerprint = self.protocol.ref.sha_text(ids)
        else:
            checked_prompt, ids, fingerprint = self.forward.context(prompt)
            need(checked_prompt == key, "score prompt drift")
        tokens = len(ids)
        self.event(["table3_context", key, fingerprint, tokens])
        value = self.invoke("model", [SCHEMA, key, fingerprint, tokens],
                            lambda: self.forward.score(prompt, (key, ids, fingerprint)))
        check_response(value, tokens, fingerprint)
        self.cost.update(model_calls=1, input_tokens=tokens, output_tokens=0,
                         score_forward_calls=1, model_seconds=value["seconds"])
        data = dict(**value, cached=False, prompt=key, origin=self.arm)
        self.cache[key] = data
        return data


def scored_case(j, unit, row, prior, route, arms):
    """Same V13 review and tool policy, with one bound A–J scoring decision per item."""
    need(bool(arms) and arms[0] == FULL, "Full must precede the matched controls")
    j.unit = unit
    j.cache = {}
    results = {}
    from collections import Counter
    for arm in arms:
        j.arm = arm
        j.cost = Counter()
        j.n_review = j.review_input = 0
        full = results.get(FULL, {}).get("trace")
        trace = review(row, route, arm, j.ask, j.execute, full, initial=prior)
        j.cost["review_calls"] = j.n_review
        j.cost["invocations"] = 2 * len(trace["checks"])
        for c in trace["checks"]:
            for proc in c["pair"]:
                j.cost.update(sandbox_seconds=proc["seconds"], confirmed=int(proc["worker_confirmed"]))
        scores = []
        for item in row["items"]:
            sid = item_id(row, item)
            ev = evidence(row, item, trace, full)
            prompt = j.protocol.prepare(row, item, ev, sid)
            call = j.score_table3(prompt)
            scores.append(dict(id=sid, index=item["item_index"], dimension=item["dimension"], evidence=ev,
                               status="VALID", score=call["score"], relation=None,
                               relation_state="NOT_EMITTED_BY_A_J", response=call))
        results[arm] = dict(trace=trace, scores=scores, cost=dict(j.cost))
    return dict(unit=unit, case_id=row["case_id"], fact=row["fact_package_sha256"], conditions=results)
