"""V13 sequential admission. Bound into the fresh source release, never imported by v12."""
import hashlib
import json
from pathlib import Path

STAGES=('development','counterfactual','evaluation')
EXPECTED={'development':(547,1063,16),'counterfactual':(168,None,9),'evaluation':(2511,4880,16)}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    need(p.resolve()==p and p.is_file(),'unbound stage file')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(4194304),b''):
            h.update(part)
    return h.hexdigest()


def load(p,pin=None):
    def unique(pairs):
        d=dict(pairs)
        need(len(d)==len(pairs),'duplicate JSON field')
        return d
    need(p.resolve()==p and p.is_file(),'missing or aliased record')
    raw=p.read_bytes()
    need(pin is None or hashlib.sha256(raw).hexdigest()==pin,'changed record: '+p.name)
    return json.loads(raw,object_pairs_hook=unique)


def check_budget(stage,protocol,complete,arms):
    n,items,k=EXPECTED[stage]
    need(len(arms)==len(set(arms))==k and list(arms)==protocol['arms'] and arms[0]=='Full','incomplete controls')
    need(protocol['stage']==stage and protocol['program_inputs']==complete['units']==n and
         type(complete['items']) is int and complete['items']==protocol['items'] and
         (complete['items']==items if items is not None else complete['items']>=n),'cohort size')
    limits=dict(model=k*(10*n+complete['items']),sandbox=k*10*n)
    need(protocol['limits']==limits and set(complete['cost'])==set(limits) and
         all(type(actual) is int and 0<=actual<=limits[name] for name,actual in complete['cost'].items()) and
         complete['cost']['sandbox']%2==0,'ledger not closed or over budget')
    need(protocol['targets_read'] is False and protocol['score_postprocessing'] is False and protocol['seed']==42
         and protocol['review_tokens']==65536 and protocol['generation_limit']==256,'invalid protocol')


def transcript(folder,stage,receipt,src,screen,upgrade,arms):
    audit=load(folder/'audit.json')
    complete=load(folder/'complete.json',audit['freeze'])
    need(complete['status']=='FROZEN' and complete['targets_read'] is False and
         audit==dict(complete,status='TRANSCRIPT_VERIFIED',freeze=audit['freeze']),'not audited')
    protocol=load(folder/'protocol.json',complete['protocol'])
    need(protocol['source']==src and protocol['screen']==screen and protocol['upgrade'] is upgrade and
         protocol['receipt']==receipt,'different run version')
    check_budget(stage,protocol,complete,arms)
    need(sha(folder/'predictions.jsonl')==audit['predictions'] and sha(folder/'ledger.jsonl')==audit['ledger'], 'stage drift')
    return protocol,complete


def quality(report,arms,items):
    diag=report['diagnostics']
    need(set(diag)==set(arms),'missing arm diagnostics')
    for row in diag.values():
        c=row['counts']
        need(all(type(c.get(k,0)) is int and c.get(k,0)>=0 for k in ('VALID','INVALID','MISSING')) and
             sum(c.get(k,0) for k in ('VALID','INVALID','MISSING'))==items, 'invalid denominator')
    c=diag['Full']['counts']
    n,r=c['lead_decisions'],c['review_rounds']
    need(0<=c['invalid_lead']<=n and 0<=c['invalid_review']<=r,'invalid format counts')
    return (all(100*d['counts'].get('VALID',0)>=95*items for d in diag.values()) and n>0 and r>0
            and c['unique_checks']>0 and 10*c['invalid_lead']<=n and 10*c['invalid_review']<=r)


def prior(root,stage,receipt,src,screen,upgrade,arms,cf_arms,expected_routes):
    need(stage in STAGES,'invalid stage')
    proof={}
    for prev in STAGES[:STAGES.index(stage)]:
        d=root/('run_'+prev+'_01')
        p,c=transcript(d,prev,receipt,src,screen,upgrade,cf_arms if prev=='counterfactual' else arms)
        need(p['routes']==expected_routes[prev],'prior route drift')
        audit=sha(d/'audit.json')
        report=load(d/'report.json')
        need(report['audit']==audit and report['receipt']==receipt and report['stage']==prev and
             report['status']=='EXPLORATORY_ONLY','prior report identity')
        seal=dict(audit=audit,report=sha(d/'report.json'),protocol=c['protocol'])
        if prev=='development':
            gate=load(d/'quality_gate.json')
            need(gate==dict(release=True,audit=audit,source=src,screen=screen,report=seal['report'],receipt=receipt)
                 and gate['release'] is True and quality(report,arms,c['items']),'development quality not verified')
            seal['quality']=sha(d/'quality_gate.json')
        else:
            need(set(report['descriptive_only'])==set(cf_arms) and 'scores' not in report and 'paired_cv' not in report,
                 'counterfactual is diagnostic only')
            folder=root/'rq2_opportunity_20261219'
            diag=load(folder/'mechanism_counterfactual.json')
            need(diag['audit']==audit and diag['receipt']==receipt and diag['stage']==prev
                 and diag['status']=='EXPLORATORY_POST_AUDIT' and diag['targets_read'] is False
                 and diag['source']==sha(folder/'after_audit.py')=='f20a5143c150da2dd3b1e3730c3ceb4ea8ee88cf60ac646db32e8a13dad9a58c'
                 and diag['comparison_held_for_control_drift'] is False, 'negative controls require review')
            detail=diag['detail'];negative=detail['negative_controls']
            need(detail['families']==28 and detail['problem_clusters']==22 and detail['negative_control_drift'] is False
                 and set(negative)=={a+'/'+s for a in ('NoHistory','Direct','AllPublic') for s in ('positive','negative')}
                 and all(c['pairs']==56 and c['any_difference']==0 for c in negative.values()),'incomplete negative controls')
            seal['mechanism']=sha(folder/'mechanism_counterfactual.json')
        need(p['prior_stages']==proof,'prior chain has changed')
        proof[prev]=seal
    return proof
