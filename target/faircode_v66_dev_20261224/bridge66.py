"""Independent development-only A-J experiment, no changes to any release binding."""
from common66 import *
from importlib import metadata
from copy import copy
import os
ENTRY=b.ROOT/'table3_admission_src_01'
REF=b.ROOT/'table3_scorer_src_01'
MD=b.BASE/'model/Meta-Llama-3-8B-Instruct'
assert sha(ENTRY/'score_admission.py')=='7a770931b1129591db27d1cb199d1b6113a4f57d07bd224a6f620e35e50e04f3'
sys.path.insert(1,str(ENTRY))
import score_admission
RECEIPT='46d01aec40254b437df50463737488ea2d201c87f996315b5a6a8e740dc692ba'
adm=score_admission.checked_receipt(RECEIPT)
assert adm['delivery']==b.pr['receipt'] and adm['v4_sha256']==sha(b.BASE/'data/v4/inputs.jsonl')
sys.path.insert(1,str(REF))
import table3_scorer as ts, project_metadata
proto=ts.Protocol(REF)
assert ts.SCHEMA==adm['protocol']
for k,v in adm['tokenizer']['versions'].items():assert metadata.version(k)==v
assert ts.verify_token_assets(MD)['historical_assets']==adm['tokenizer']['historical_assets']
proj=project_metadata.load_projection((REF/'source_metadata.json').read_bytes(),adm['sources']['source_metadata.json'])
def row66(cid):return project_metadata.bind_row(b.rows[cid][0],proj)
def tokenize():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(MD),local_files_only=True,trust_remote_code=False,use_fast=True)
    assert tok.is_fast and ts.sha(tok.chat_template.encode())==adm['tokenizer']['chat_template_sha256']
    tok.padding_side='left';tok.clean_up_tokenization_spaces=False
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    return proto.bind_tokenizer(tok)
def check(judge):
    items=[];count=0
    for cid in b.rows:
        r=row66(cid)
        for i in r['items']:
            pm=proto.prepare(r,i,None,'unused')
            ids=proto._render(judge,pm); count+=len(ids)
            items.append([pm.prompt_sha256,proto.ref.sha_text(ids)])
    assert len(items)==1063 and count==adm['tokenizer']['input_tokens']
    assert proto.ref.sha_text(items)==adm['tokenizer']['prompt_token_stream_sha256']
    return dict(inputs=count,stream=proto.ref.sha_text(items),receipt=RECEIPT)
def context(r,i,ctx):
    return proto.prompt(proto.base_payload(r,i),ctx)
class Bridge:
    """Collect the same ten logits from the same unmodified forward, check digest."""
    def __init__(self,live):
        self.live=live;self.events=live.events
        self.forward=proto.attach(live)
        check(self.forward.judge)
    def classify(self,msg,options):
        if not isinstance(msg,dict):return self.live.classify(msg,options)
        prompt=ts.Prompt(**msg); prepared=self.forward.context(prompt)
        assert options==list(ts.LABELS)
        buffer=[]
        def record(mod,args,value):
            buffer.append(value.logits[0,-1,ts.TOKEN_IDS].detach().float().cpu().tolist())
        h=self.live.model.register_forward_hook(record)
        try:res=self.forward.score(prompt,prepared)
        finally:h.remove()
        vals,=buffer
        assert proto.ref.sha_text([round(float(x),8) for x in vals])==res['candidate_logits_sha256']
        assert options.index(res['raw'])==res['score']-1
        # torch.topk can resolve exact bf16 ties differently from argmax.
        assert vals[res['score']-1]==max(vals)
        return dict(label=res['raw'],label_logits=vals,input_tokens=res['input'],generated_tokens=0,
                    seconds=res['seconds'],model_calls=1,token_ids=res['token_ids_sha256'],logits_sha=res['candidate_logits_sha256'])
def aj(ask,prompt):
    e=ask('aj',vars(prompt),list(ts.LABELS))
    vals=e['label_logits']
    assert ts.LABELS.index(e['label'])+1==proto.ref.LABEL_TO_SCORE[e['label']]
    assert proto.ref.sha_text([round(float(x),8) for x in vals])==e['logits_sha']
    w=[math.exp(x-max(vals)) for x in vals]
    return [ts.LABELS.index(e['label'])+1,math.floor(.5+sum((i+1)*v for i,v in enumerate(w))/sum(w))]
if __name__=='__main__':print(check(tokenize()),Counter(row66(c)['difficulty'] for c in b.rows))
