"""Strict candidate-only routing with a single checkpoint, matched NoV76 and bound controls."""
import argparse
import ast
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from strict_chain import (BASE,ROOT,MODEL,SOURCE,DEST,INPUT,CF_INPUT,VARIANT,check,read,save,require,
                          sha,digest,unique,checkpoint,bind,on_target)

V12=BASE/'faircode_v12_run_20261218_schema4c'
RELEASE=BASE/'release/experiments'
INITIAL=RELEASE/'rq3_routing/data/initial'
BUILD=INITIAL/'hgt_runtime/build'
FULL=ROOT/'strict_routes_full_01'
CF=ROOT/'strict_routes_cf_01'
ABL=ROOT/'strict_routes_matched_01'
PINS={
    'trainer':'d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8',
    'builder':'8afa90b3e9b068cf5916bc12d61914d84d3b348e86b7cf4d3c331c3bb41cae80',
    'v100a':'736a29c434c4e817371651695a5e8b3a7b90bfde20d1c6aaac7b2ea907d666aa',
    'v101a':'73ffe88ecb8ddd5562b244acd59374dda9e92b61c6fb20c9c1d3ec6e9a544b73',
    'e1':'2ef14342a98cd5904ec05074bdc05323a06f5d1f92dbf08b5984c1685ebea96d',
    'routing':'1ae4562c655ccf6a39ca8d0fca1bfd58a144af89d1e232611fa2cbf18cbf8102',
    'masking':'85b07adb9659d45d276c4f9eb39844e0a6d3cc2bb6b4d4c62470e121046e015c',
    'common':'97d6ff080a71093afd0c74659ec19ce15829b9cef9f1ea9389efccfc22f630f1',
    'ablator':'b0b3e02b6eacf6d1a05c9ab046aa34d42f6e111ad2ea4ff3bd6417bc91a061e7'}
GPU_REF='df8cf52a5685be2a361a3b31bcdff7640a30549cab7e62aad25434335ac5f9b8'


def paths():
    rt=INITIAL/'hgt_runtime'
    exp=INITIAL/'experiments'
    trainer,=(rt/'base').glob('v76*/step5s*trainer.py')
    router,=exp.glob('V148A*/runtime/v148a_r1_*.py')
    mask,=exp.glob('V133C*/runtime/v130a_base.py')
    files=dict(trainer=trainer,builder=BUILD/'v95i_d_clean_label_free_graph_builder_certification.py',
        v100a=BUILD/'v100a_native_v76_warmstart_22016_r2.py',v101a=BUILD/'v101a_r6_collision_quarantine_complete_experiment.py',
        e1=RELEASE/'review_e1/experiment.py',routing=router,masking=mask,common=V12/'source/schema4c/route_source/common.py',
        ablator=V12/'analysis/postfreeze_source_v7_20261218/supplements/no_v76_k5_20261218/build_matched_no_v76_routes.py')
    return {k:check(p,PINS[k]) for k,p in files.items()}


def module(name,p):
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PINS[name], 'source mismatch')
    tree=ast.parse(raw,filename=str(p))
    if name=='builder':
        require(ast.dump(tree.body[-1])==ast.dump(ast.parse('main()').body[0]),'builder entry point changed')
        tree.body.pop()
    mod=types.ModuleType('strict_hgt_'+name)
    mod.__file__=str(p)
    sys.modules[mod.__name__]=mod
    exec(compile(tree,str(p),'exec',dont_inherit=True),mod.__dict__)
    return mod


def model_file_guard(path):
    reads=[]
    def verify(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):
            return
        p=Path(os.fsdecode(args[0]))
        if p.suffix in ('.pt','.pth','.safetensors','.ckpt'):
            require(p==path and p.resolve()==path and not reads, 'other or repeated checkpoint access')
            reads.append(p)
        if p.name in ('targets_private.jsonl','CodeCriticBench.jsonl','construction_key_private.json','predictions.jsonl'):
            raise ValueError('disallowed routing input')
    sys.addaudithook(verify)
    return reads


def resources():
    mods={k:module(k,p) for k,p in paths().items()}
    u=types.SimpleNamespace(**mods)
    require(u.routing.PCR_TOP_K==3 and len(u.routing.OBLIGATIONS)==3,'routing environment')
    t=u.trainer
    require(t.HIDDEN_DIM==128 and t.HGT_LAYERS==t.MLP_LAYERS==2 and t.DROPOUT==0.20 and
            t.ADD_REVERSE_EDGES and t.ADD_SELF_LOOPS_AS_SELF_LINEAR and t.DROP_PATCH_PRESENCE and
            t.DROP_SUSPICIOUS_NODE_KEYS, 'trainer environment')
    u.profile_feature_names=u.builder.resolve_profile_feature_names(t)
    require(u.profile_feature_names==list(t.STEP5SC_PROFILE_FEATURE_NAMES) and len(u.profile_feature_names)==48, 'profile')
    return u


def load_rows(which):
    cf=which=='cf'
    src=ROOT/'dev_cf_route_input_01/inputs.jsonl' if cf else BASE/'data/v4/inputs.jsonl'
    pin=CF_INPUT if cf else INPUT
    rows=[json.loads(line,object_pairs_hook=unique) for line in check(src,pin).read_bytes().splitlines()]
    require(len(rows)==len({r['case_id'] for r in rows})==(56 if cf else 3058),'cohort')
    expected={'development':56} if cf else {'development':547,'evaluation':2511}
    require(Counter(r['split'] for r in rows)==expected and all(r['case_id'].startswith('cf_')==cf for r in rows),'split')
    if cf:
        meta=read(src.parent/'summary.json','2ce416c412da0fbc355ba665c3dcaa662087cef2431ddd1de7cca29a339cc0c1')
        require(meta['targets_read'] is False and meta['inputs_sha256']==pin,'cf inputs only')
        require(all(set(r)=={'case_id','code','language','items','question','public_test','split'} for r in rows), 'intervention leaked')
    return src,pin,rows,expected


def payload(u,code,question,language,public):
    import torch
    fixed=dict(problem_text=question,candidate_code=code,reference_code='',language=language,
        public_tests=u.e1.graph_tests(u.e1.public_contract(public)),time_limit=None,memory_limit=None)
    c=u.builder.canonical_model_input(fixed)
    require(u.builder.validate_model_input(c)['valid'] and c['reference_code']=='' and
            c['language'] in ('python','cpp','java') and c['candidate_code'].strip(), 'canonical input')
    graph=u.builder.build_graph_from_model_input(c,u.profile_feature_names)
    raw=u.v100a.exact_prepare_graph(u.trainer,graph,u.graph_spec,'full','profile')
    result=u.e1.isolate(raw,torch)
    require(set(result)=={'node_features','edge_index','numeric_features'}, 'unexpected model input')
    u.e1.assert_isolated(result,torch)
    return result


def confirm_cf(rows):
    base=ROOT/'dev_cf_blind_01'
    meta=read(base/'summary.json','7fab3ddbba2c6febd5704d91f2df919cd72b67b2e4934403b1acb1f2dc1e766a')
    packets=read(base/'packets.json',meta['packets_sha256'])
    idx=ROOT/'dev_cf_route_input_01'
    routes=read(idx/'lookup.json',read(idx/'summary.json','2ce416c412da0fbc355ba665c3dcaa662087cef2431ddd1de7cca29a339cc0c1')['lookup_sha256'])
    core={r['case_id']:r for r in rows}
    require(set(routes)==set(packets) and len(routes)==168 and Counter(routes.values())==Counter({k:3 for k in core}), 'history balance')
    histories={k:set() for k in core}
    for token,p in packets.items():
        ident=routes[token];row=core[ident]
        require(p['observation_verified'] is False and all(p[k]==row[k] for k in ['code','language','public_test','question'])
                and p['criteria']==row['items'], 'changed fixed content')
        histories[ident].add(p['initial_observation'])
    require(len({frozenset(h) for h in histories.values()})==1 and all(len(h)==3 for h in histories.values()), 'history imbalance')


def restore(u,pin,selected):
    import io
    import torch
    import math
    data=checkpoint('v76').read_bytes()
    require(hashlib.sha256(data).hexdigest()==pin==selected['checkpoint_sha256'],'checkpoint drift')
    ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
    require(ck['epoch']==selected['epoch'] and ck['seed']==42 and ck['variant_name']==VARIANT['v76'] and
            ck['hidden_dim']==128 and ck['hgt_layers']==2 and math.isclose(float(ck['val_score']),selected['val_score'],abs_tol=1e-9)
            and math.isclose(float(ck['threshold']),selected['threshold'],abs_tol=1e-9) and
            u.v100a.resolve_modes(ck)==('profile','full'), 'selected model metadata')
    spec=MODEL/'v76_train/step5g_b_hgt_graph_spec.json'
    u.graph_spec=u.v100a.rehydrate_graph_spec(ck['graph_spec'])
    require(u.common.checkpoint_graph_spec(u.graph_spec)==ck['graph_spec']==read(spec,selected['files'][str(spec.relative_to(MODEL))]),'graph schema')
    model=u.trainer.HGTClassifier(u.graph_spec)
    model.load_state_dict(ck['model_state'],strict=True)
    u.model=model.to('cuda:0').eval().requires_grad_(False)
    state=u.v101a.state_dict_sha256(u.model.state_dict())
    require(state==u.v101a.state_dict_sha256(ck['model_state']) and all(not p.requires_grad for p in model.parameters()), 'model identity')
    return state


def preflight():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    reads=model_file_guard(None)
    import torch
    torch.set_num_threads(2)
    require(not torch.cuda.is_available(), 'CPU-only preview')
    u=resources()
    tally={}
    for which in ['full','cf']:
        _,_,rows,counts=load_rows(which)
        require(u.common.validate_clean_route_inputs(rows)==counts,'counterfactual or main split')
        u.ablator._check_target_free(rows)
        if which=='cf':
            confirm_cf(rows)
        tally[which]=len(rows)
    # Synthetic problem only: do not load historical model or any training/evaluation record into the graph builder.
    raw=dict(problem_text='Return the next integer.',candidate_code='def inc(x):'+chr(10)+'    return x+1',
             reference_code='',language='python',public_tests=[dict(input='2',output='3')],time_limit=None,memory_limit=None)
    c=u.builder.canonical_model_input(raw)
    require(c['reference_code']=='' and u.builder.validate_model_input(c)['valid'],'nonempty reference')
    graph=u.builder.build_graph_from_model_input(c,u.profile_feature_names)
    require(graph and not reads,'unexpected checkpoint')
    print('INPUT_AND_BUILDER_CHECKED',tally,'history_packets',168,'checkpoint_reads',len(reads),'forwards',0)


def idle():
    gpu=read(V12/'analysis/no_v76_preflight_source_v1_20261218/reference_runtime_observed.json',GPU_REF)['gpu_uuid']
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==gpu and gpu.startswith('GPU-'),'original device')
    def query(arg):
        return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
    require(gpu in query('--query-gpu=uuid') and gpu not in query('--query-compute-apps=gpu_uuid'),'busy GPU')
    return gpu


def evidence(receipt_pin,training_pin):
    d=V12/'analysis/postfreeze_v12_20261218'
    rec=read(d/'aggregate_delivery_receipt_v2.json',receipt_pin)
    seal=read(d/'joint_prelabel_seal.json',rec['joint_seal_sha256'])
    require(rec['status']=='VERIFIED_AGGREGATE_REPORT_SET' and seal['status']=='PASSED_PRELABEL_SEAL'
            and seal['no_v76']['status']=='PASSED_JOINT_PRELABEL_GATE' and seal['targets_read'] is False
            and seal['run_protocol_sha256']=='f3e93a034519914d67e6d6c35b132850ab8fe1f69858d2ae6c3898f56b91d8aa','joint delivery')
    verified=read(DEST/'training.json',training_pin)
    require(verified==bind(),'training binding')
    return verified


def src_pins():
    return {**PINS,'strict_chain':sha(HERE/'strict_chain.py'),'strict_routes':sha(Path(__file__).resolve())}


def build(which,receipt_pin,training_pin,preview=None):
    training=evidence(receipt_pin,training_pin)
    src,inp,rows,counts=load_rows(which)
    if which=='cf':
        confirm_cf(rows)
    out=dict(full=FULL,cf=CF,matched=ABL)[which]
    require(not out.exists() and not out.is_symlink(), 'no restart')
    prior=None
    if which in ('matched','cf'):
        require(preview and len(preview)==64, 'verified full manifest required')
        prior=read(FULL/'route_manifest.json',preview)
        require(prior['training_source_manifest_sha256']==training_pin and prior['receipt']==receipt_pin and
                prior['sources']==src_pins() and prior['inputs_sha256']==INPUT and prior['selected_case_ids']==[r['case_id'] for r in load_rows('full')[2]],'wrong source route file')
        check(FULL/'routes_pcr.jsonl',prior['routes_sha256'])
    elif which!='full' or preview:
        raise ValueError('unknown scope')
    gpu=idle() if which!='matched' else None
    if gpu is None:
        os.environ['CUDA_VISIBLE_DEVICES']=''
    allowed=checkpoint('v76') if gpu else None
    opened=model_file_guard(allowed)
    out.mkdir(mode=0o700)
    os.environ['V148A_R1_ROOT']=str(out/'structural_runtime')
    intent=dict(receipt=receipt_pin,training=training_pin,inputs=inp,sources=src_pins(),gpu=gpu,which=which,prior=preview)
    save(out/'intent.json',intent)
    import torch
    torch.set_num_threads(4)
    u=resources()
    u.ablator._check_target_free(rows)
    require(u.common.validate_clean_route_inputs(rows)==counts,'route split identity')
    route_file=out/'routes_pcr.jsonl'
    if which=='matched':
        a=u.ablator
        records=a.augment_route_rows(rows,a.read_jsonl(FULL/'routes_pcr.jsonl'),u.routing)
        require([r['case_id'] for r in records]==prior['selected_case_ids'] and not opened,'ablation inventory')
        a.write_jsonl(route_file,records)
        manifest=a.build_manifest(prior,FULL/'route_manifest.json',src,FULL/'routes_pcr.jsonl',route_file,
            Path(u.routing.__file__),Path(u.ablator.__file__),records,{r['case_id']:r['split'] for r in rows})
        manifest.update(scope='matched',extra_forwards=0,extra_checkpoint_reads=0,intent=sha(out/'intent.json'))
    else:
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,'CUDA unavailable')
        torch.manual_seed(42)
        state=restore(u,training['checkpoint_sha256'],training['selected_checkpoint'])
        require(opened==[allowed], 'unexpected model file')
        cost=Counter()
        with route_file.open('x',encoding='utf8') as dst:
            for i,row in enumerate(rows,1):
                rec=route(u,row,cost)
                print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=dst)
                if i%100==0:
                    print(which,i,dict(cost),flush=True)
            dst.flush()
            os.fsync(dst.fileno())
        require(cost['forwards']==cost['supported_with_regions']+cost['masked'] and cost['forwards']>0,'forward inventory')
        manifest=dict(schema='strict-hrsg-v13-routes-v1',status='CLEAN_HRSG_ROUTES_FROZEN',scope=which,
             intent=sha(out/'intent.json'),sources=src_pins(),receipt=receipt_pin,checkpoint_path=str(allowed),
             checkpoint_sha256=training['checkpoint_sha256'],selected_checkpoint_epoch=training['selected_checkpoint']['epoch'],
             state_sha256=state,seed=42,training_source_manifest_path=str(DEST/'training.json'),
             training_source_manifest_sha256=training_pin,inputs_path=str(src),inputs_sha256=inp,old_routes_read=False,
             route_builder_sha256=sha(Path(__file__).resolve()),route_programs=len(rows),input_split_counts=counts,
             selected_case_ids=[r['case_id'] for r in rows],codehacks_included=False,targets_read=False,
             routes_path=str(route_file),routes_sha256=sha(route_file),checkpoint_reads=len(opened),counts=dict(cost))
    require(src_pins()==intent['sources'] and sha(route_file)==manifest['routes_sha256'] and sha(src)==inp,'output drift')
    paths()
    save(out/'route_manifest.json',manifest)
    print('FROZEN',which,sha(out/'route_manifest.json'))


def route(u,row,cost):
    import torch
    routing=u.routing
    masking=u.masking
    model_source='STRICT_RETRAINED_V76'
    supported=row['language'] in ('python','cpp','java') and bool(row['code'].strip())
    regions=routing.structural_wrsg(row['code'],row['case_id'],row['language'])['regions']
    require(regions,'empty region pool')
    def infer(code):
        prepared=payload(u,code,row['question'],row['language'],row['public_test'])
        with torch.inference_mode():
            result=u.model([u.v101a.move_to_device(prepared,'cuda:0')])
        cost['forwards']+=1
        return result['embedding'].detach().cpu(),result['binary_logits'].detach().cpu()
    if supported:
        cost['supported_with_regions']+=1
        cost['masked']+=len(regions)
    else:
        cost['fallback']+=1
    def text_digest(s):
        return hashlib.sha256(s.encode()).hexdigest()
    if supported and regions:
        full=infer(row['code'])
        for region in regions:
            line=row['code'].splitlines()[region['start_line']-1]
            region['indentation']=line[:len(line)-len(line.lstrip())]
            code=masking.neutralize(row['code'],region,language=row['language'])
            masked=infer(code)
            region['v76_embedding_l2']=float(torch.linalg.vector_norm(full[0]-masked[0]))
            region['v76_logit_l2']=float(torch.linalg.vector_norm(full[1]-masked[1]))
            region['v76_margin_delta']=abs(float(full[1][0,1]-full[1][0,0]-masked[1][0,1]+masked[1][0,0]))
            region['v76_combined']=sum(region[k] for k in ('v76_embedding_l2','v76_logit_l2','v76_margin_delta'))
    else:
        for region in regions:region['v76_combined']=0.0
    rankings=routing.obligation_routes(row['case_id'],row['question'],regions,supported)
    no_encoder=routing.obligation_routes(row['case_id'],row['question'],regions,False)
    methods={}
    for name,ranked in [('HRSG',rankings),('HRSG-No-Encoder',no_encoder)]:
        pcr={}
        for obligation,route in ranked.items():
            selected=[]
            for rank,reg in enumerate(route['ranked_regions'][:3],1):
                selected.append(dict(region_id=reg['region_id'],start_line=reg['start_line'],end_line=reg['end_line'],
                    kind=reg['kind'],node_type=reg['node_type'],fragment=reg['fragment'],fragment_sha256=text_digest(reg['fragment']),
                    fragment_hash_verified=True,routing_rank=rank,routing_score=reg['route_score']))
            rec=dict(sample_id=row['case_id'],artifact_sha256=text_digest(row['code']),obligation_id=obligation,
                obligation_name=routing.OBLIGATIONS[obligation]['name'] if 'name' in routing.OBLIGATIONS[obligation] else obligation,
                dimension=routing.OBLIGATIONS[obligation]['dimension'],route_backend=model_source+'_CANDIDATE_ONLY_'+name,
                regions=selected,targets_read=False)
            rec['route_sha256']=text_digest(json.dumps(rec,sort_keys=True))
            pcr[obligation]=rec
        methods[name]=pcr
    return dict(case_id=row['case_id'],encoder_supported=supported,methods=methods,rankings=rankings,
                no_encoder_rankings=no_encoder)


if __name__=='__main__':
    on_target()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['preflight','full','matched','cf'])
    p.add_argument('--receipt')
    p.add_argument('--training')
    p.add_argument('--full-manifest')
    a=p.parse_args()
    if a.mode=='preflight':
        preflight()
    else:
        require(a.training and a.receipt and len(a.training)==len(a.receipt)==64,'verified pins required')
        with Path(__file__).open('rb') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            build(a.mode,a.receipt,a.training,a.full_manifest)
