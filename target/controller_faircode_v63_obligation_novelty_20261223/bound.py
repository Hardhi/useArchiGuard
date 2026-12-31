"""Bound target-only inputs. No labels, historical predictions or benchmark reader."""
import os
import sys
import json
import hashlib
from pathlib import Path
from checks import strict,digest,CV
from controller import facts

BASE=Path('/home/jh/p1_recovery_20261019')
ROOT=BASE/'faircode_v13_iterative_20261219'
OUT_ROOT=ROOT/'controller_faircode_v63_obligation_novelty_20261223'
V12=BASE/'faircode_v12_run_20261218_schema4c'
ANALYSIS=V12/'analysis/postfreeze_v12_20261218'
CODE=V12/'source/schema4c/runner'
PROTOCOL='f3e93a034519914d67e6d6c35b132850ab8fe1f69858d2ae6c3898f56b91d8aa'
INPUT='dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0'
RUBRIC='9469064e266b56cab0ec33708cf1465501d68d1e2ac65d7eaf70e8ac12c6228e'
BASE_BINDING_SHA='77c431f7b4c490bd93f374f7548c51bea5fc338351f37386f986d72613881943'
SOFT_BINDING=Path(__file__).with_name('soft_route_binding.json')
SOFT_BINDING_SHA='2091b801af7b3be56578ec9775a4ce2f8f8520ab4d88257e39790ac2a588a808'
READY_TO_RUN=True
FOLDERS={k:ROOT/('quarantine_routes_'+k+'_01') for k in ('full','matched','cf')}


def require(x, reason):
    if not x:
        raise ValueError(reason)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):
            h.update(buf)
    return h.hexdigest()


def read(p,expected):
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==expected,'hash mismatch: '+str(p))
    return raw


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def sources():
    return {f.name:sha(f) for f in sorted(Path(__file__).resolve().parent.iterdir()) if f.suffix in ('.py','.md','.json')}


def binding():
    require(READY_TO_RUN,'soft-route release is not sealed')
    folder=Path(__file__).resolve().parent
    require(folder==OUT_ROOT,'wrong source release')
    soft=strict(read(SOFT_BINDING,SOFT_BINDING_SHA))
    require(soft['schema']=='fair-code-v63-controller-binding-v1'
            and soft['status']=='V63_REVIEW_CONTROLLER_BOUND'
            and soft['targets_read'] is False and soft['old_routes_read'] is False
            and soft['preferred_region_is_soft'] is True,
            'invalid soft-route binding')
    for name,pin in soft['source_files'].items():
        require(name not in {'bound.py','soft_route_binding.json'} and sha(folder/name)==pin,
                'soft-route source drift: '+name)
    pins=strict(read(ROOT/'system_quarantine_release_02'/'binding.json',BASE_BINDING_SHA))
    require(pins['status']=='STRICT_ROUTES_VERIFIED' and pins['statements']['candidate_only_routing'] is True
            and pins['statements']['targets_read'] is False and pins['statements']['old_routes_read'] is False,
            'unsigned route inventory')
    training=ROOT/'quarantine_training_binding_01/training.json'
    meta=strict(read(training,pins['training']))
    require(meta['stage_verification_checks_passed'] is True and meta['codehacks_included'] is False and
            meta['preparation']['graph_audit']=='faf8897f5d384b7aa606d827306e30a41cfd544c68b8a7ecffe745e95a634a09'
            and meta['schema']=='semantic-quarantine-training-route-binding-v1'
            and meta['training_driver']=='8524baea7247dcca9007eda905070035b5a8666ebb0995abc14e860cf626394f'
            and meta['checker']=='5f28b0ab4b7f07ef6189dd755a9ea37980c659127bcc18991a24001ae8353f43'
            and pins['receipt']=='2287e9d4863525947e5859ff05f1a2fed18ba08ada793a295befb5d627906866'
            and meta['selected_checkpoint']['checkpoint_sha256']==meta['checkpoint_sha256']==pins['checkpoint'], 'training mismatch')
    return pins




def manifest(scope):
    pins=binding()
    folder=FOLDERS[scope]
    m=strict(read(folder/'route_manifest.json',pins['manifests'][scope]))
    ck=ROOT/'hrsg_quarantine_model_01/v76_train/hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2/seed_42/best_model.pt'
    require(m['status']=='CLEAN_HRSG_ROUTES_FROZEN' and m['scope']==scope and m['receipt']==pins['receipt']
            and m['training_source_manifest_sha256']==pins['training'] and m['checkpoint_path']==str(ck)
            and m['sources']['strict_routes']=='58ad747ebc9158d0cd427055663df2a612071698ceeab27f6fe774630a4314d3' and m['sources']['strict_chain']=='5f28b0ab4b7f07ef6189dd755a9ea37980c659127bcc18991a24001ae8353f43'
            and m['checkpoint_sha256']==pins['checkpoint']==sha(ck) and m['state_sha256']==pins['state']
            and m['targets_read'] is False and m['old_routes_read'] is False and m['codehacks_included'] is False
            and m['routes_path']==str(folder/'routes_pcr.jsonl') and m['routes_sha256']==pins['routes'][scope]
            and sha(folder/'intent.json')==m['intent'],'strict route lineage')
    return m


def load(split,supplement=False):
    require(split in ('development','evaluation'),'unknown split')
    p=strict(read(V12/'run/full_unmarked_schema4c_r1/protocol.json',PROTOCOL))
    for name in ['score_contract.py','llama_backend.py']:
        read(CODE/name,p['runner_source_sha256'][name])
    sys.path.insert(0,str(CODE))
    from score_contract import validate_benchmark_row
    rubric,=(BASE/'release/experiments/rq3_routing/data/initial/experiments').glob('V148W*/model/codecriticbench_selected_dimension_contract.json')
    contract=strict(read(rubric,RUBRIC))
    src=[strict(l) for l in read(BASE/'data/v4/inputs.jsonl',INPUT).splitlines()]
    sets={s:{r['problem_id'] for r in src if r['split']==s} for s in ['development','evaluation']}
    require(not sets['development'] & sets['evaluation'],'cluster crossing')
    ids=[r['case_id'] for r in src]
    require(len(src)==len(set(ids))==3058,'bad identities')
    rows={r['case_id']:facts(r,validate_benchmark_row(r,contract),RUBRIC) for r in src if r['split']==split}
    items=[i for r in rows.values() for i in r['items']]
    counts=(len(rows),len(items),sum(i['dimension']==CV for i in items))
    require(counts==((547,1063,594) if split=='development' else (2511,4880,2717)),'split mismatch')
    base=manifest('full')
    require(base['selected_case_ids']==ids and base['inputs_sha256']==INPUT,'route cohort')
    m=base
    folder=FOLDERS['full']
    if supplement:
        m=manifest('matched');folder=FOLDERS['matched']
        require(m['source_route_manifest_sha256']==binding()['manifests']['full'] and
                m['source_routes_sha256']==base['routes_sha256'] and m['selected_case_ids']==ids and
                m['matched_weight_ablation']['status']=='TARGET_FREE_NO_V76_K5_ROUTES_FROZEN','ablation source')
    routes={}
    with (folder/'routes_pcr.jsonl').open('rb') as f:
        h=hashlib.sha256()
        found=[]
        for line in f:
            h.update(line)
            r=strict(line)
            found.append(r['case_id'])
            if r['case_id'] in rows:
                routes[r['case_id']]=r
    require(found==ids and h.hexdigest()==m['routes_sha256'],'unbound routes')
    return rows,routes,contract,base,m['routes_sha256']
