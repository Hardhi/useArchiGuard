"""One-shot GPU runner and deterministic, call-free transcript audit."""
import argparse
import json
import os
from collections import Counter
from bound import ROOT,OUT_ROOT,ANALYSIS,PROTOCOL,INPUT,RUBRIC,READY_TO_RUN,load,sha,require,read,strict,save,sources
from checks import catalog,digest
from bound import FOLDERS,binding,manifest
from stage_guard import prior
from controller import FULL,ARMS,evidence,review,item_id,facts
from prepare_cf import packets
from sandbox import once
from plan_development_replay import _fixed_gate, RECEIPT
from run_development_replay import bind_scorer,_idle_gpu
from evidence_first_scorer import make_candidate_messages,EXACT,VARIANT

CF_ARMS=(FULL,'NoHistory','OneReview','Persistent','MatchedPublic','AllPublic','RawReplay','Direct','NoRouting')


def aligned_messages(row,item,rubric,evidence,score_item_id):
    """Mirror the pinned V12 system instructions, not its historical evidence contents."""
    from llama_backend import native_score_messages
    from evidence_first_scorer import _validated_payload
    evidence_scope='NONE' if evidence is None else evidence['evidence_scope']
    def build_messages(current_evidence):
        current = native_score_messages(
            row, item, rubric, current_evidence, score_item_id=score_item_id)
        current[0]['content'] += (
            '\nIMMUTABLE FACT PACKAGE SHA-256: '
            + str(row.get('fact_package_sha256', 'MISSING'))
            + '. Score only the supplied official rubric item; this hash identifies the '
            'frozen task, code, public tests, score-item text, and rubric used for this call.'
        )
        if evidence_scope == 'EXACT_SCORE_ITEM_ONLY' and score_item_id:
            current[0]['content'] += (
                ' Reproducible evidence is structurally bound to score_item_id '
                + score_item_id + ', but its semantic relevance has not been pre-decided. '
                'Judge relevance only under this checklist item and the official dimension rubric. '
                'A public-test outcome is finite evidence, not proof of all behavior.'
            )
        elif evidence_scope == 'RAW_FEEDBACK_UNVERIFIED':
            current[0]['content'] += (
                ' The attached same-item reviewer observations and public-test outputs are raw '
                'and have not passed the Controller evidence-validation gate. Independently judge '
                'whether each observation is relevant under this checklist item and the official '
                'dimension rubric; a test failure alone is not proof of overall correctness.'
            )
        elif evidence_scope == 'PROGRAM_LEVEL_UNATTRIBUTED':
            current[0]['content'] += (
                ' The attached observations are program-level public-test results, '
                'not automatically attributed to this checklist item. Judge their relevance '
                'from the official rubric; do not transfer a failure to unrelated items.'
            )
        return current
    messages=build_messages(evidence)
    payload,scope=_validated_payload(messages)
    require(scope==evidence_scope and payload['score_item_id']==score_item_id and
            payload['fact_package_sha256']==row['fact_package_sha256'] and
            payload['checklist']==item['checklist'] and payload['dimension']==item['dimension'] and
            payload['item_index']==item['item_index'] and payload['evidence']==evidence,'scoring contract drift')
    return messages


def selection(receipt):
    pins=binding()
    require(pins['receipt']==receipt,'wrong receipt')
    _fixed_gate(ANALYSIS,receipt)
    pilot=ROOT/'scorer_dev_01'
    summary=strict(read(pilot/'results/development_summary.json',pins['screen']))
    require(summary['status']=='DEVELOPMENT_SCREENING_ONLY' and summary['scope']=='development'
        and sha(pilot/'plan.json')==summary['plan_sha256']
        and sha(pilot/'results/complete.json')==summary['replay_complete_sha256']
        and summary['target_join_manifest_sha256']==strict(read(ANALYSIS/RECEIPT,receipt))['target_join_manifest_sha256'],
        'development replay identity')
    table=summary['strata']; exact=table[EXACT]
    upgraded=(exact['common_valid_pairs']>=10 and exact['candidate_minus_v12_mae']<0 and
              exact['candidate_minus_v12_ser']<=0 and
              all(x['arms'][VARIANT]['valid']>=x['arms']['v12_control']['valid'] for x in table.values()))
    return upgraded,digest(summary)


def expected_routes():
    routes=binding()['routes']
    return dict(development=routes['matched'],evaluation=routes['matched'],counterfactual=routes['cf'])


def dataset(stage):
    if stage!='counterfactual':
        rows,routes,contract,_,rh=load(stage,True)
        return {k:(r,None) for k,r in rows.items()},routes,contract,rh,ARMS
    _,_,contract,p,_=load('development')
    route_root=FOLDERS['cf']
    meta=manifest('cf')
    require(meta['status']=='CLEAN_HRSG_ROUTES_FROZEN' and meta['checkpoint_sha256']==p['checkpoint_sha256']
            and meta['inputs_sha256']==sha(ROOT/'dev_cf_route_input_01/inputs.jsonl')=='e6a7660775f579270828e6223b66563859310c5b7cc6314326433ad7fc5d6c9a'
            and meta['route_builder_sha256']=='58ad747ebc9158d0cd427055663df2a612071698ceeab27f6fe774630a4314d3'
            and meta['training_source_manifest_sha256']==p['training_source_manifest_sha256'] and meta['targets_read'] is False,'cf provenance')
    base,lookup,inputs=packets()
    lines=read(route_root/'routes_pcr.jsonl',meta['routes_sha256']).splitlines()
    routes={v['case_id']:v for v in map(strict,lines)}
    require(len(lines)==56 and routes.keys()==base.keys(),'fresh route count')
    rows={}
    for opaque,cid in lookup.items():
        v=base[cid];code=v['code']
        from checks import text_hash
        r=facts({**v,'submitted_answer':code,'submitted_answer_sha256':text_hash(code)},'CODE_GENERATION',RUBRIC)
        rows[opaque]=(r,inputs[opaque]['initial_observation'])
    return rows,routes,contract,meta['routes_sha256'],CF_ARMS


class Journal:
    def __init__(self, path, model, limits):
        self.path=path
        self.model=model
        self.limits=limits
        self.count=Counter()
        self.audit=model is None
        self.handle=path.open('r' if self.audit else 'x',encoding='utf8')

    def event(self,payload):
        if self.audit:
            require(strict(self.handle.readline())==payload,'ledger drift')
        else:
            print(json.dumps(payload,ensure_ascii=False,allow_nan=False),file=self.handle,flush=True)
            os.fsync(self.handle.fileno())

    def invoke(self,category,arg,compute):
        self.count[category]+=1
        require(self.count[category]<=self.limits[category],'budget exceeded')
        tag=[self.unit,self.arm,category,self.count[category],digest(arg)]
        self.event(['intent',tag])
        if self.audit:
            state,seen,value=strict(self.handle.readline())
            require(state=='done' and seen==tag,'missing completion')
        else:
            value=compute()
            self.event(['done',tag,value])
        return value

    def execute(self,r,t):
        return self.invoke('sandbox',[r['fact_package_sha256'],t],lambda:once(r,t))

    def call(self,who,msg,budget,has=None):
        is_score=who=='score'
        key=digest([who,msg,budget,has])
        if is_score and key in self.cache:
            data=self.cache[key]
            return {**data,'cached':True}
        if self.audit:
            status,prompt,tokens=strict(self.handle.readline())
            require(status=='context' and prompt==key and type(tokens)==int and tokens>=0,'bad context record')
        else:
            try:
                tokens=int(self.model.encode(msg,budget).shape[1])
            except ValueError as exc:
                if not str(exc).startswith('Context exceeds model limit:'):
                    raise
                tokens=0
            self.event(['context',key,tokens])
        if not tokens or (not is_score and (self.review_input+tokens>65536 or self.n_review>=10)):
            return None
        if not is_score:
            self.review_input+=tokens
            self.n_review+=1
        def generate():
            raw,evt=self.model.generate(msg,budget,stop_on_native_score=is_score,native_score_has_evidence=has)
            require(evt['model_calls']==1 and raw==evt['raw'],'unexpected backend')
            self.model.events.clear()
            return dict(raw=raw,input=evt['input_tokens'],output=evt['generated_tokens'],seconds=evt['seconds'])
        result=self.invoke('model',[who,key,budget],generate)
        require(result['input']==tokens and 0<=result['output']<=budget and result['seconds']>=0,'token ledger')
        self.cost.update(model_calls=1,input_tokens=tokens,output_tokens=result['output'],model_seconds=result['seconds'])
        data=dict(**result,cached=False,prompt=key,origin=self.arm)
        if is_score:
            self.cache[key]=data
        return data

    def ask(self,who,msg):
        return (self.call(who,msg,256) or {}).get('raw')


def case(j,unit,row,prior,route,arms,contract,upgrade,native,parser):
    j.unit=unit
    j.cache={}
    results={}
    for arm in arms:
        j.arm=arm
        j.cost=Counter()
        j.n_review=j.review_input=0
        full=results.get(FULL,{}).get('trace')
        trace=review(row,route,arm,j.ask,j.execute,full,initial=prior)
        j.cost['review_calls']=j.n_review
        j.cost['invocations']=2*len(trace['checks'])
        for c in trace['checks']:
            for x in c['pair']:
                j.cost.update(sandbox_seconds=x['seconds'],confirmed=int(x['worker_confirmed']))
        scores=[]
        for item in row['items']:
            sid=item_id(row,item)
            ev=evidence(row,item,trace,full)
            msg=native(row,item,contract,ev,sid)
            if upgrade:
                msg=make_candidate_messages(msg)
            call=j.call('score',msg,256,ev is not None)
            parsed=None
            if call is not None:
                try:
                    parsed=parser(call['raw'],has_evidence=ev is not None)
                except (ValueError,TypeError,RecursionError):
                    pass
                if call['cached']:
                    j.cost.update(cache_hits=1,avoided_input=call['input'],avoided_output=call['output'])
            scores.append(dict(id=sid,index=item['item_index'],dimension=item['dimension'],evidence=ev,
                 status='VALID' if parsed else 'INVALID' if call else 'MISSING',score=(parsed or {}).get('score'),
                 relation=(parsed or {}).get('evidence_relation'),response=call))
        results[arm]=dict(trace=trace,scores=scores,cost=dict(j.cost))
    return dict(unit=unit,case_id=row['case_id'],fact=row['fact_package_sha256'],conditions=results)


def run(stage,mode,receipt):
    os.umask(0o077)
    require(stage in ('development','counterfactual'),
            'evaluation is intentionally locked: this benchmark has already been used for development')
    require(READY_TO_RUN,'prebind source cannot execute before strict HRSG provenance is frozen')
    upgrade,screen=selection(receipt)
    require(upgrade is False,'v62 locks the shared native Table 3 scoring protocol')
    previous=prior(OUT_ROOT,stage,receipt,sources(),screen,upgrade,ARMS,CF_ARMS,expected_routes())
    rows,routes,contract,rh,arms=dataset(stage)
    for r,_ in rows.values():
        require(len(catalog(r)[0])<=5,'all-public over budget')
    n=len(rows);items=sum(len(r['items']) for r,_ in rows.values())
    limits=dict(model=len(arms)*(10*n+items),sandbox=len(arms)*10*n)
    protocol=dict(stage=stage,prior_stages=previous,receipt=receipt,screen=screen,upgrade=upgrade,arms=list(arms),
                  source=sources(),inputs=INPUT,routes=rh,rubric=RUBRIC,reference=PROTOCOL,
                  units=digest(list(rows)),program_inputs=n,items=items,limits=limits,seed=42,
                  scorer_context='v12-native-plus-fact-and-scope-v1',
                  controller_policy='execution-authoritative-continue-after-first-refutation-v2',
                  generation_limit=256,review_tokens=65536,score_postprocessing=False,targets_read=False)
    out=OUT_ROOT/('run_'+stage+'_01')
    audit=mode=='audit'
    if audit:
        require(not (out/'audit.json').exists() and strict((out/'protocol.json').read_bytes())==protocol,'audit drift')
        complete=strict((out/'complete.json').read_bytes())
        require(complete['status']=='FROZEN' and complete['protocol']==sha(out/'protocol.json') and
                complete['ledger']==sha(out/'ledger.jsonl') and complete['predictions']==sha(out/'predictions.jsonl'),'freeze drift')
        model=None
    else:
        require(not out.exists(),'no automatic restart')
        seal,_=_fixed_gate(ANALYSIS,receipt)
        factory,_,gpu,_=bind_scorer(ANALYSIS,{'run_root':seal['run_root']})
        _idle_gpu(gpu)
        out.mkdir(mode=0o700)
        save(out/'protocol.json',protocol)
        import torch
        torch.manual_seed(42)
        _idle_gpu(gpu)
        model=factory()
    from llama_backend import parse_native_score
    j=Journal(out/'ledger.jsonl',model,limits)
    with j.handle,(out/'predictions.jsonl').open('r' if audit else 'x',encoding='utf8') as stream:
        for k,(unit,(row,prior_observation)) in enumerate(rows.items(),1):
            rec=case(j,unit,row,prior_observation,routes[row['case_id']],arms,contract,upgrade,aligned_messages,parse_native_score)
            if audit:
                require(strict(stream.readline())==rec,'reconstructed transcript mismatch')
            else:
                print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
                os.fsync(stream.fileno())
            if k%25==0:
                print(stage,mode,k,n,dict(j.count),flush=True)
        if audit:
            require(not stream.readline() and not j.handle.readline(),'extra records')
    require(protocol['source']==sources(),'source changed during run')
    result=dict(status='FROZEN',protocol=sha(out/'protocol.json'),ledger=sha(out/'ledger.jsonl'),
                predictions=sha(out/'predictions.jsonl'),cost=dict(j.count),targets_read=False,units=n,items=items)
    if audit:
        require(result==complete,'incomplete audit')
        save(out/'audit.json',dict(**{**result,'status':'TRANSCRIPT_VERIFIED'},freeze=sha(out/'complete.json')))
    else:
        save(out/'complete.json',result)
    print(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['development','counterfactual'])
    ap.add_argument('mode',choices=['run','audit'])
    ap.add_argument('receipt')
    args=ap.parse_args()
    run(args.stage,args.mode,args.receipt)
