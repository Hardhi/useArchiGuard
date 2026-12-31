"""One real local model, explicit chat templates, outputs and token accounting."""
import json
import re
import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

SCORE_PROTOCOL = 'codecriticbench_item_rubric_integer_1to10_v12_no_score_cap_conditional_relation'
SCORE_TOKEN_BUDGET = 256


class StopAtCompleteScoreJSON(StoppingCriteria):
    """Stop once a complete, schema-valid score object has been generated."""

    def __init__(self, tokenizer, prompt_tokens, has_evidence):
        self.tokenizer = tokenizer
        self.prompt_tokens = int(prompt_tokens)
        self.has_evidence = bool(has_evidence)

    def __call__(self, input_ids, scores, **kwargs):
        completed = []
        for sequence in input_ids:
            raw = self.tokenizer.decode(
                sequence[self.prompt_tokens:], skip_special_tokens=True
            )
            completed.append(parse_native_score(raw, has_evidence=self.has_evidence) is not None)
        return torch.tensor(completed, dtype=torch.bool, device=input_ids.device)


class Llama:
    def __init__(self,path):
        torch.set_num_threads(4)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
            dtype=torch.bfloat16,device_map={'':0}).eval()
        self.events=[]
        self.max_context=int(self.model.config.max_position_embeddings)

    def encode(self,messages,reserve=1):
        ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                               return_tensors='pt').to(self.model.device)
        if ids.shape[1]+reserve>self.max_context:
            raise ValueError(f'Context exceeds model limit: {ids.shape[1]} + {reserve} > {self.max_context}')
        return ids

    def classify(self,messages,labels,prefix=''):
        token_ids=[self.tokenizer.encode(prefix+x,add_special_tokens=False) for x in labels]
        if any(len(t)!=1 for t in token_ids):raise ValueError('Classification labels must be single tokens')
        ids=self.encode(messages)
        torch.cuda.synchronize(); start=time.perf_counter()
        with torch.inference_mode():logits=self.model(ids).logits[0,-1].float()
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start
        values=logits[[x[0] for x in token_ids]].cpu()
        result=dict(label=labels[int(values.argmax())],label_logits=values.tolist(),
                    token_ids=[x[0] for x in token_ids],input_tokens=int(ids.shape[1]),
                    generated_tokens=0,classifications=1,model_calls=1,seconds=elapsed)
        self.events.append(result)
        return result

    def generate(self,messages,max_new_tokens=420,*,stop_on_native_score=False,
                 native_score_has_evidence=None):
        ids=self.encode(messages,max_new_tokens)
        torch.cuda.synchronize(); start=time.perf_counter()
        stops=[self.tokenizer.eos_token_id,self.tokenizer.convert_tokens_to_ids('<|eot_id|>')]
        generation_options = {}
        if stop_on_native_score:
            if type(native_score_has_evidence) is not bool:
                raise ValueError('Native score generation requires an explicit evidence-schema mode')
            generation_options['stopping_criteria'] = StoppingCriteriaList([
                StopAtCompleteScoreJSON(
                    self.tokenizer, ids.shape[1], native_score_has_evidence)
            ])
        with torch.inference_mode():
            out=self.model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=max_new_tokens,
                do_sample=False,pad_token_id=self.tokenizer.eos_token_id,eos_token_id=list(set(stops)),
                **generation_options)
        torch.cuda.synchronize()
        raw=self.tokenizer.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        event=dict(raw=raw,input_tokens=int(ids.shape[1]),generated_tokens=int(out.shape[1]-ids.shape[1]),
                   model_calls=1,seconds=time.perf_counter()-start)
        self.events.append(event)
        return raw,event


def native_score_messages(row, item, contract, evidence=None, score_item_id=''):
    """Score one untouched benchmark checklist under its own frozen family rubric."""
    from score_contract import rubric_for_item

    task_family, rubric = rubric_for_item(
        item, contract, row.get('task_family') or row.get('task_type')
    )
    payload=dict(task=row['question'], submitted_answer=row.get(
        'submitted_answer', row.get('answer', row.get('code', ''))),
        declared_public_test=row.get('public_test', row.get('public_tests')),
        task_family=task_family, dimension=item['dimension'], checklist=item['checklist'],
        item_index=item.get('item_index'), score_item_id=score_item_id,
        dimension_rubric=rubric, score_bands=contract['score_anchors'], evidence=evidence,
        score_label_mapping={chr(65 + i): i + 1 for i in range(10)},
        fact_package_sha256=row.get('fact_package_sha256'))
    family_name = {
        'CODE_GENERATION': 'code-generation',
        'CODE_QA': 'code-question-answering',
    }[task_family]
    guardrails = rubric.get('dimension_specific_guardrails', [])
    family_guidance = (
        'For Code Generation, passing finite tests is not proof of correctness and missing tests '
        'alone do not justify a low score. Judge Maintainability independently of functionality. '
        if task_family == 'CODE_GENERATION' else
        'For Code QA, evaluate the answer to the question under its own Correctness or Reliability '
        'rubric; code-generation test outcomes are not a substitute for answer accuracy or evidence quality. '
    )
    has_evidence = evidence is not None
    schema_instructions = (
        'Evidence is supplied. Return exactly one syntactically valid JSON object with keys score, '
        'reason, evidence_relation. evidence_relation must be exactly one of '
        '"RELEVANT_TO_CHECKLIST", "NOT_RELEVANT_TO_CHECKLIST", or "UNRESOLVED". '
        'Example: {"score":7,"reason":"The verified counterexample bears on this checklist '
        'item and supports the score under the rubric.","evidence_relation":"RELEVANT_TO_CHECKLIST"}. '
        if has_evidence else
        'No evidence is supplied. Return exactly one syntactically valid JSON object with only the '
        'keys score and reason. Do not include evidence_relation, evidence references, or any '
        'evidence assessment. Example: {"score":7,"reason":"The rubric supports this score."}. '
    )
    reference_guidance = (
        ' Evidence references are opaque identifiers: do not copy, paraphrase, or invent them.'
        if has_evidence else ''
    )
    system = (f'You are a CodeCriticBench {family_name} evaluator. Evaluate only the requested '
        'official checklist item and dimension. Preserve the checklist text verbatim. '
        'Apply the supplied official dimension definition, dimension guardrails, and score bands. '
        'Scores are integers 1–10 with the benchmark mapping A=1, B=2, …, J=10. '
        'Do not transfer a defect or evidence from another dimension. '
        + family_guidance + 'Dimension-specific guardrails: '
        + ' '.join(str(x) for x in guardrails) + ' '
        + ('If evidence is supplied, judge its relation to this checklist. The reason must justify '
        'the score under the rubric and explain how any relevant evidence was weighed, including '
        'whether it changes the score band and why. If relevant verified evidence is compatible with a '
        'score of 10, explain the rubric-specific reason; do not ignore the evidence. Evidence does not '
        'automatically determine the score. ' if has_evidence else '')
        + 'No fixed cap, error-count penalty, or score post-processing is allowed. '
        + reference_guidance + ' '
        'Use JSON double quotes around every key and every string value. score must be an integer '
        'from 1 to 10. ' + schema_instructions + 'Do not emit comments, trailing commas, '
        'Markdown fences, or any text outside the JSON object.')
    return [dict(role='system', content=system),
            dict(role='user',content=json.dumps(payload,ensure_ascii=False))]


def parse_native_score(raw, *, has_evidence):
    import re
    value=raw.strip()
    if value.startswith('```'):
        value=re.sub(r'^```(?:json)?\s*|\s*```$', '', value)
    try:
        obj=json.loads(value)
    except json.JSONDecodeError:
        return None
    expected_keys = {'reason', 'score', 'evidence_relation'} if has_evidence else {'reason', 'score'}
    if not isinstance(obj,dict) or set(obj) != expected_keys: return None
    if type(obj['score']) is not int or not 1<=obj['score']<=10: return None
    if not isinstance(obj['reason'],str) or not obj['reason'].strip(): return None
    if has_evidence and obj['evidence_relation'] not in {
        'RELEVANT_TO_CHECKLIST', 'NOT_RELEVANT_TO_CHECKLIST', 'UNRESOLVED'
    }: return None
    return obj


def integer_score_messages(row, item, contract, evidence=None):
    messages = native_score_messages(row, item, contract, evidence)
    messages[0]['content'] = (
        'You are a code evaluator. Evaluate only the requested checklist item. '
        'Use the task, submitted code and declared evidence. Passing finite tests '
        'is not a proof of correctness. Missing tests alone do not justify a low '
        'score. Judge Maintainability independently of functionality. '
        'Apply the supplied dimension rubric and score bands. '
        'Return only one integer from 1 to 10. No explanation, JSON, or other text.')
    return messages


def parse_integer_score(raw):
    value = raw.strip()
    if re.fullmatch(r'(?:[1-9]|10)', value) is None:
        return None
    return {'score': int(value), 'reason': None}


def score_messages(row,item,contract,encoding='letters',evidence=None):
    labels=list('ABCDEFGHIJ') if encoding!='digits' else [str(i) for i in range(1,11)]
    values=list(range(1,11))
    if encoding=='reversed': values=list(reversed(values))
    mapping=dict(zip(labels,values))
    payload=dict(task=row['question'],submitted_answer=row.get('submitted_answer',row['code']),
        declared_public_test=row['public_test'],dimension=item['dimension'],checklist=item['checklist'],
        official_rubric=contract,score_mapping=mapping,evidence=evidence)
    messages=[dict(role='system',content='Evaluate the submitted code against the specified checklist and rubric. '
                   'Use only the provided task, submission, public tests and evidence. '
                   'Tests cover finite behaviors. Do not infer low quality solely from missing evidence. '
                   'Assess Maintainability independently of functional test outcomes. Return exactly one allowed score label.'),
              dict(role='user',content=json.dumps(payload,ensure_ascii=False)+'\nAllowed labels: '+', '.join(labels))]
    return messages,labels,mapping
