"""Read only verified predictions. No 1–10 labels are assigned to counterfactuals."""
from collections import Counter,defaultdict
import argparse
import os
import sys
from bound import ANALYSIS,ROOT,OUT_ROOT,V12,sources,require,sha,save,read,strict
from checks import CV,digest
from experiment import dataset,selection,RECEIPT,CF_ARMS,ARMS,FULL
from prepare_cf import POOL
from stage_guard import transcript,prior,quality
from experiment import expected_routes


def verified(stage,receipt):
    out=OUT_ROOT/('run_'+stage+'_01')
    upgrade,screen=selection(receipt)
    source=sources()
    protocol,audit=transcript(out,stage,receipt,source,screen,upgrade,CF_ARMS if stage=='counterfactual' else ARMS)
    require(protocol['prior_stages']==prior(OUT_ROOT,stage,receipt,source,screen,upgrade,ARMS,CF_ARMS,expected_routes()),'prior stage drift')
    rows,routes,_,rh,arms=dataset(stage)
    require(protocol['units']==digest(list(rows)) and protocol['items']==sum(len(r['items']) for r,_ in rows.values()),'item inventory')
    require(rh==protocol['routes'] and list(arms)==protocol['arms'],'input drift')
    z={}
    with (out/'predictions.jsonl').open('rb') as stream:
        import hashlib
        h=hashlib.sha256()
        for unit,(r,_) in rows.items():
            line=stream.readline();h.update(line);rec=strict(line)
            require(rec['unit']==unit and rec['fact']==r['fact_package_sha256'] and
                    list(rec['conditions'])==list(arms),'case manifest')
            z[unit]=rec['conditions']
        require(not stream.readline() and h.hexdigest()==audit['predictions'],'prediction drift')
    return out,rows,z,protocol


def diag(z,arms):
    output={}
    for arm in arms:
        costs=Counter();stats=Counter();hist=Counter();stop=Counter();turn=Counter();states=Counter()
        for case in z.values():
            rec=case[arm];t=rec['trace'];hist[t['reviewers']]+=1;stop[t['stop']]+=1;costs.update(rec['cost'])
            stats['eligible']+=t['available']>0
            stats['lead_decisions']+=len(t['lead']);stats['invalid_lead']+=t['lead'].count(None)
            stats['invalid_review']+=sum(x['observation'] is None for x in t['turns'])
            stats['review_repairs']+=sum(bool(x.get('repair_attempted')) for x in t['turns'])
            stats['repair_recovered']+=sum(bool(x.get('repair_recovered')) for x in t['turns'])
            stats['repair_failed']+=sum(bool(x.get('repair_attempted')) and x['observation'] is None for x in t['turns'])
            stats['review_rounds']+=len(t['turns'])
            stats['distinct_reviewers']+=len({x['actor'] for x in t['turns']})
            stats['unique_checks']+=len(set(x['ref'] for x in t['checks']))
            stats['repeat_checks']+=len(t['checks'])-len(set(x['ref'] for x in t['checks']))
            stats['matched_round_shortfall']+=int(arm=='FixedSchedule' and t['reviewers']!=case[FULL]['trace']['reviewers'])
            states.update(x['outcome'] for x in t['checks'])
            predicted=[x for x in t['checks'] if x.get('prediction') is not None]
            verified=[x for x in t['checks'] if x.get('execution_verified',x['admitted'])]
            item_hits={x['item'] for x in verified if x.get('item') not in (None,'PROGRAM')}
            stats['reviewer_predictions']+=len(predicted)
            stats['reviewer_prediction_mismatches']+=sum(not x.get('prediction_aligned',False) for x in predicted)
            stats['controller_verified_failures']+=len(verified)
            stats['verified_failures_after_first']+=sum(bool(x.get('admitted')) for x in t['checks'][1:])
            stats['verified_failures_predicted_as_pass']+=sum(x.get('prediction')=='PASS' for x in verified)
            stats['verified_item_candidates']+=len(item_hits)
            stats['programs_with_multiple_verified_items']+=len(item_hits)>=2
            hits=[c['turn'] for c in t['checks'] if c['admitted']]
            if hits:
                turn[min(hits)]+=1
            for x in rec['scores']:
                stats[x['status']]+=1
                stats['with_evidence']+=bool(x['evidence'])
                stats['relevant_with_10']+=x['score']==10 and x['relation']=='RELEVANT_TO_CHECKLIST'
        output[arm]=dict(cost=costs,counts=stats,rounds=hist,stop=stop,first_admission=turn,checks=states)
    return output


def labels(receipt,rows,stage):
    meta=strict(read(ANALYSIS/RECEIPT,receipt))
    m=strict(read(ANALYSIS/'targets_private.jsonl.manifest.json',meta['target_join_manifest_sha256']))
    require(m['no_v76_joint_gate'] is True and m['status']=='PASSED_EXACT_TARGET_JOIN' and
            m['prelabel_seal_sha256']==meta['joint_seal_sha256'] and m['target_join_sha256']==meta['server_only_target_join_sha256'],
            'target lineage')
    required={(cid,i['item_index'],i['dimension']) for cid,(r,_) in rows.items() for i in r['items']}
    targets={}
    for line in read(ANALYSIS/'targets_private.jsonl',m['target_join_sha256']).splitlines():
        v=strict(line)
        if v['split']!=stage:
            continue
        k=v['case_id'],v['item_index'],v['dimension']
        require(k in required and k not in targets and type(v['target_score'])==int and 1<=v['target_score']<=10,'exact item')
        targets[k]=v
    require(set(targets)==required,'split completeness')
    return targets


def metrics(rows,z,targets):
    src=V12/'analysis/postfreeze_source_v7_20261218'
    read(src/'v12_postfreeze.py','053d87d21f0e6a7d31ffa92d793cee667ecd8eb9e91d7f2e0115cc3bbe09ca95')
    sys.path.insert(0,str(src))
    import v12_postfreeze as v
    import numpy as np
    predictions={a:{} for a in ARMS};invalid=set();scores={}
    problems={cid:r['problem_id'] for cid,(r,_) in rows.items()}
    dims=sorted({k[-1] for k in targets})
    for a in ARMS:
        for cid,case in z.items():
            for x in case[a]['scores']:
                k=cid,x['index'],x['dimension']
                require(k not in predictions[a],'duplicate score')
                predictions[a][k]=x['score']
                if x['status']=='INVALID':
                    invalid.add((a,k))
        require(predictions[a].keys()==targets.keys(),'incomplete scores')
        scores[a]={}
        for d in dims+['Overall']:
            keys=[k for k in targets if d=='Overall' or k[-1]==d]
            vals=[(problems[k[0]],targets[k]['target_score'],predictions[a][k]) for k in keys if predictions[a][k] is not None]
            inv=sum((a,k) in invalid for k in keys)
            scores[a][d]=dict(**v._metric_point(vals),itt=len(keys),invalid=inv,missing=len(keys)-len(vals)-inv)
        maes=[scores[a][d]['mae'] for d in dims]
        scores[a]['dimension_macro_mae']=sum(maes)/len(dims) if None not in maes else None
    keys=[k for k in targets if k[-1]==CV]
    clusters=sorted({problems[k[0]] for k in keys});ci={c:i for i,c in enumerate(clusters)}
    counts=v._sample_multiplicities(len(clusters),reps=10000,seed=20261219)
    comparisons={}
    for label,other in [('primary',['AllPublic']),('cost_matched',['MatchedPublic']),('mechanism',['Persistent','OneReview','NoHistory','RawReplay','MixedView','FixedSchedule','AssertOnly','Direct']),('routing',['K1','K3','RandomK3','NoV76','NoRouting'])]:
        group=[]
        for arm in other:
            pair=v._pair_effect(FULL,arm,keys,targets,predictions,problems,ci,counts,clusters,invalid)
            deltas=pair.pop('_cluster_delta');n=pair.pop('_common_n')
            pair['itt_items']=pair.pop('itt_evaluation_items')
            pair.update(v._paired_signflip(deltas,pair['mae_difference'],n,seed=20261220,reps=100000))
            group.append(pair)
        comparisons[label]=v.holm_adjust(group)
    return dict(scores=scores,paired_cv=comparisons)


def cfstats(z):
    src=ROOT/'dev_cf_blind_01'
    key=strict(read(src/'construction_key_private.json',strict(read(src/'summary.json',POOL))['key_sha256']))
    require(set(key)==set(z),'pilot completeness')
    result={}
    for a in CF_ARMS:
        groups=defaultdict(Counter);pairs=defaultdict(dict)
        for k,r in key.items():
            tr=z[k][a]['trace']
            hit=any(c['admitted'] for c in tr['checks'])
            mode='mutant' if r['mutated'] else 'passing'
            stratum='mixed' if r['partial_detection'] else 'all_detect'
            g=groups[mode+'_'+stratum+'_'+r['intervention']]
            g['n']+=1;g['admitted']+=int(hit);g['checks']+=len(tr['checks'])
            g['after_first']+=int(hit and not tr['checks'][0]['admitted'])
            for x in z[k][a]['scores']:
                pairs[r['base_case'],mode,stratum,x['index']][r['intervention']]=x['score']
        for (_,mode,stratum,_),p in pairs.items():
            require(set(p)=={'neutral','negative','positive'},'pilot cells')
            for sign in ['positive','negative']:
                g=groups[mode+'_'+stratum+'_'+sign]
                if p[sign] is not None and p['neutral'] is not None:
                    diff=p[sign]-p['neutral']
                    g['common_items']+=1;g['sum_change_vs_neutral']+=diff;g['sum_abs_change_vs_neutral']+=abs(diff)
        result[a]=dict(groups)
    return dict(descriptive_only=result)


def main(stage,receipt):
    os.umask(0o077)
    out,rows,z,protocol=verified(stage,receipt)
    pilot=stage=='counterfactual'
    diagnostic=diag(z,CF_ARMS if pilot else ARMS)
    result=cfstats(z) if pilot else metrics(rows,z,labels(receipt,rows,stage))
    report=dict(status='EXPLORATORY_ONLY',stage=stage,diagnostics=diagnostic,
                audit=sha(out/'audit.json'),receipt=receipt,**result)
    save(out/'report.json',report)
    if stage=='development':
        gate=quality(report,ARMS,protocol['items'])
        save(out/'quality_gate.json',dict(release=gate,audit=report['audit'],source=sources(),
             screen=protocol['screen'],report=sha(out/'report.json'),receipt=receipt))
    print(stage,sha(out/'report.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['development','counterfactual'])
    ap.add_argument('receipt')
    args=ap.parse_args()
    main(args.stage,args.receipt)
