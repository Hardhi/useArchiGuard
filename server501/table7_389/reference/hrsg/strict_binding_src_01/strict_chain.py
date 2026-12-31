"""Verify strict graph preparation now; issue a new binding only AFTER both GPU stages finish."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

BASE=Path('/home/jh/p1_recovery_20261019')
ROOT=BASE/'faircode_v13_iterative_20261219'
MODEL=ROOT/'hrsg_strict_model_01'
PREP=ROOT/'hrsg_strict_train_01'
DEST=ROOT/'strict_training_binding_01'
SOURCE=ROOT/'strict_binding_src_01'
AUDIT='8f6707261ac7054ec616ff4ed4f13ae6620d84e0d515d9a5c7325ba5c2fa7aa4'
INPUT='dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0'
CF_INPUT='e6a7660775f579270828e6223b66563859310c5b7cc6314326433ad7fc5d6c9a'
VARIANT={'v50':'hgt_full_runtime__rt_full__sel_performance__h128_l2',
         'v76':'hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2'}
PARAM={'v50':'1e1f94a4079ff1a5150ceb10ff803d4599080191ccacfdb63fc3fa8f19247844',
       'v76':'5e654410fa8c4b4517821f5b5d70223e2feb8a032c7391bfbdd607c43ad11de8'}
TRAIN={'v50':'5f0b1df7b18b6e3e79d1addf8da9529541590437e77080aebc8a9ff741f0972e',
       'v76':'0e00da15949d4d09263739c5f662b19273b0db56f03a9fc3738d3c0615d7100e'}
SPLITS={'train':14236,'val':1662,'test':1666}
GRAPH={'v50':MODEL/'v50_build/graphs','v76':MODEL/'v75_build'}


def require(x,why):
    if not x:
        raise ValueError(why)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def sha(path):
    require(path.is_file() and path.resolve()==path,'unbound or aliased path: '+str(path))
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):
            h.update(chunk)
    return h.hexdigest()


def check(path,pin):
    require(sha(path)==pin,'hash mismatch: '+str(path))
    return path


def unique(pairs):
    d=dict(pairs)
    require(len(pairs)==len(d),'duplicate JSON key')
    return d


def read(path,pin=None):
    if pin is not None:
        check(path,pin)
    require(path.resolve()==path,'path alias')
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())


def checkpoint(stage):
    return MODEL/(stage+'_train')/VARIANT[stage]/'seed_42/best_model.pt'


def on_target():
    os.umask(0o077)
    require(Path(__file__).resolve().parent==SOURCE and sys.flags.isolated and sys.dont_write_bytecode
            and Path(sys.executable)==BASE/'environment/runtime/bin/python','use the isolated target interpreter -B -I')


def graph_checks():
    audit=read(ROOT/'r3_graph_audit_20261219/graph_exposure.json',AUDIT)
    require(audit['status']=='VERIFIED_GRAPH_IDENTITIES_AND_QUARANTINE' and audit['ccb_scores_read'] is False
            and audit['new_repair_task_crossings']==0 and audit['retained_pairs_strict']==0,'graph exposure')
    pins=audit['inputs_sha256']
    for name,pin in pins.items():
        if name.startswith(ROOT.name+'/'):
            check(BASE/name,pin)
    prep=read(PREP/'preparation.complete.json',pins[str((PREP/'preparation.complete.json').relative_to(BASE))])
    require(prep['kept_pairs']==17564 and prep['splits']==SPLITS and prep['cluster_crossings']==prep['reference_crossings']==0
            and prep['prior_checkpoints_read'] is False and prep['ccb_score_targets_read'] is False,'prep flags')
    for name,k in [('source_records.jsonl','source_subset'),('runtime_manifest.jsonl','runtime'),('preparation.intent.json','intent')]:
        check(PREP/name,prep[k])
    f=MODEL/'v50_build/input_manifest.json'
    base=read(f,'fabb99bfe73220ed7cb81815e3b75124d22daf2a4b8a15c27184011a1ccd5ab3')
    require(base['input_graphs']==prep['v48'] and base['runtime_manifest_sha256']==prep['runtime'],'v50 graph ancestry')
    check(f.parent/'trainer.py',base['generated_trainer_sha256'])
    graph_hashes={s:{} for s in VARIANT}
    for split,n in SPLITS.items():
        name='step5d_patch_merged_graphs_'+split+'.pt'
        check(PREP/'v48_rebuilt'/name,prep['v48'][split])
        for s,path in GRAPH.items():
            graph_hashes[s][split]=pins[str((path/name).relative_to(BASE))]
            key='any_direct_screen_flag' if s=='v50' else 'any_direct_screen_flag_after_augmentation'
            row=audit['strict'][split][key]
            expected=15659 if split=='train' and s=='v76' else n
            require(row['graphs']==expected and row['linked_graphs']==row['linked_candidate_sources']==row['linked_reference_sources']==0,'exposed graph')
    return dict(graph_audit=AUDIT,graphs=graph_hashes,source=prep['source_subset'],runtime=prep['runtime'],
                preparation=sha(PREP/'preparation.complete.json'),input_manifest=sha(f),splits=SPLITS)


def select(log,epochs,patience):
    require(0<len(log)<=epochs,'training length')
    best=None
    for i,row in enumerate(log,1):
        score=float(row['val_score'])
        require(int(row['epoch'])==i and math.isfinite(score),'missing epoch or invalid validation score')
        if best is None or score>best[1]+1e-8:
            best=(i,score,float(row['threshold']))
        require(i-best[0]<patience or i==len(log),'training continued past early stopping')
    require(len(log)==epochs or len(log)-best[0]==patience,'incomplete training log')
    return best


def verify_stage(stage,graphs):
    f=checkpoint(stage);root=f.parents[2];seed=f.parent
    paths=[root/n for n in ('step5g_b_hgt_train_summary.json','requested_parameters.json','step5g_b_hgt_graph_spec.json','step5g_b_hgt_variant_plan.json')]
    paths.extend(seed/n for n in ('resume_status.json','metrics.json','training_log.csv','best_model.pt'))
    recorded={str(p.relative_to(MODEL)):sha(p) for p in paths}
    summary,requested,spec,variants,status,metrics=map(read,paths[:6])
    require(summary['ok'] is True and summary['missing_or_incomplete']==[] and summary['graph_spec']==spec
            and status['state']=='complete' and status['metrics']==str(seed/'metrics.json'),'unfinished stage')
    pre=summary['preflight']
    require(pre['out_dir']==str(root) and pre['merged_graph_dir']==str(GRAPH[stage]) and pre['seeds']==[42]
            and pre['mode']=='all' and pre['variant_set']=='full_only' and pre['device'].split(':')[0]=='cuda'
            and pre['limits']==dict.fromkeys(SPLITS,0) and digest(pre['train_config'])==TRAIN[stage],'training preflight')
    require(requested['graph_sha256']==graphs[stage] and digest(requested['parameters'])==PARAM[stage]
            and requested['stage']==stage and requested['smoke'] is False,'training contract')
    policy=pre['no_leakage_policy']
    require(policy['candidate_role_failure_type_pair_source_dataset_as_input'] is False and
            policy['test_hard_manifest_used_for_training'] is False and policy['metadata_used_for_slice_reporting_only'] is True,
            'training feature contract')
    if stage=='v76':
        require(all(policy[k] is True for k in ['step5s_profile_source_columns_zeroed','graphspec_train_only','step5s_profile_runtime_masked_by_runtime_mode']), 'V76 feature policy')
    a,=summary['results_by_seed'];plan,=variants['plan']
    require(a['variant_name']==metrics['variant_name']==plan['variant_name']==VARIANT[stage] and a['seed']==metrics['seed']==42
            and metrics['resume_mode']=='fresh' and metrics['paths']['best_model']==str(f) and metrics['best']['path']==str(f), 'checkpoint provenance')
    config=pre['train_config']
    with (seed/'training_log.csv').open(encoding='utf-8-sig') as stream:
        history=list(csv.DictReader(stream))
    epoch,score,threshold=select(history,config['max_epochs'],config['patience'])
    best=metrics['best']
    require(epoch==a['best_epoch']==best['epoch'] and abs(score-best['score'])<1e-9
            and abs(threshold-best['threshold'])<1e-9, 'selected epoch or validation metric drift')
    require(recorded=={str(p.relative_to(MODEL)):sha(p) for p in paths}, 'files changed during inspection')
    return dict(epoch=epoch,val_score=score,threshold=threshold,training_epochs=len(history),
                checkpoint_sha256=sha(f),variant_name=VARIANT[stage],files=recorded,seed=42)


def warm_start(w,v50):
    require(w['loaded'] is True and w['source_stage']=='v50_train' and w['checkpoint_sha256']==v50['checkpoint_sha256']
            and w['compatible_tensors']>0 and w['skipped_tensors']>=0 and w['optimizer_loaded'] is False
            and w['scheduler_loaded'] is False,'wrong V50 warm start')


def bind():
    info=graph_checks()
    stages={stage:verify_stage(stage,info['graphs']) for stage in VARIANT}
    path=MODEL/'v76_train/warm_start.json'
    warm_start(read(path),stages['v50'])
    require(not (MODEL/'v50_train/warm_start.json').exists(), 'unexpected V50 warm start')
    return dict(schema='strict-training-route-binding-v1',status='TRAINING_COMPLETE_AND_SOURCE_BOUND',
            source_datasets=['APPS','CodeContests','FixEval'],codehacks_included=False,
            stage_verification_checks_passed=True,checkpoint_sha256=stages['v76']['checkpoint_sha256'],
            selected_checkpoint=stages['v76'],v50=stages['v50'],warm_start=sha(path),preparation=info,
            checker=sha(Path(__file__).resolve()),ccb_targets_read=False)


if __name__=='__main__':
    on_target()
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check-graphs','check-stages','seal'])
    parser.add_argument('--checked-digest')
    args=parser.parse_args()
    if args.mode=='check-graphs':
        result=graph_checks()
        print('GRAPH_BINDING_VERIFIED',result['splits'],digest(result))
    else:
        result=bind()
        if args.mode=='check-stages':
            print('CHECKED',digest(result),result['selected_checkpoint']['epoch'],result['checkpoint_sha256'])
        else:
            require(args.checked_digest==digest(result),'independent check required')
            DEST.mkdir(mode=0o700)
            save(DEST/'training.json',result)
            print('SEALED',sha(DEST/'training.json'))
