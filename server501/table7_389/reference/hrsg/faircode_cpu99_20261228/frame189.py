"""RQ3/4 pre-outcome population register. Target CPU, no inference or candidate execution."""
from match134 import D,read,key,save,dump,sha,os,sys,fcntl,Counter
from collections import defaultdict
import re,shutil
UP={'match134':'eef75d39273b488d4124d448ca5006dffcd9fd48f165568d0e1a24623c44bea6',
    'map167':'b063b805be85d5ee34300eadad61f6e85a48a4e00143b152ba3c23be3a236af2',
    'inventory146':'fbef84362f6e423ab838bb03ce584d4936a882cc203d02c5cc1a0d4620a7c6f9',
    'static147':'53858dbc6e07ccc4028c5b70750555d9a9c3126097e3aa1366d453c54fb6194d',
    'domain151':'ecb4a3250f8052ca74d6f7d1278a0c881d7d6085001ec0f199d8bee57190dc5f'}
def parent(name,h):
    d=D/name
    assert d.resolve()==d and not list(d.rglob('STOP.json')) and sha(d/'receipt.json')==h
    assert read(d/'receipt.json')==dict(complete=sha(d/'complete.json'))
    c=read(d/'complete.json')
    assert c['protocol']==key(dump(read(d/'protocol.json'))) and not c['targets_read']
    assert c['calls']==c['executions']==0
    assert set(c['files'])=={'protocol.json','ledger.json','summary.json'}
    assert all(sha(d/n)==v for n,v in c['files'].items())
def protocol():
    for n,v in UP.items():parent(n,v)
    return dict(name='frame189',parents=UP,code=sha(D/'frame189.py'),calls=0,executions=0,
        scope='Blind analysis design and complete index register only. No admission. No ratings, model outputs or submission execution.',
        population='Original order 3200. Confirmatory mechanisms: 2511 evaluation programs (one vote per program, whole normalized-question clusters). Keep missing scope, unsupported, abstentions and no route. Development 547 and fallback 142 separate. Never restrict on observed method success.',
        enhanced='Question-embedded examples only, within R146 commitments. Before execution require independent re-extraction, typed unique-output contract and safe isolated replica pair. Separate metadata withheld, no private tests. Exclude both sample outputs and labels from the policy input beyond the original question. Do not claim original construction.',
        controls=['Full','MatchedNoV76','NoGraph','NoHistory','SelfDialogue','FirstOnly','NoAttribution','NoEvidence'],
        rq3='Primary Full minus MatchedNoV76: mean across budgets 1..5 of cumulative distinct independently confirmed condition triggers per program. Equal upstream candidates and original problem. Recompute route and trajectory per arm; same-state swap diagnostic only. NoGraph secondary. Names, selected inputs and mere line reach do not count as verified behavior.',
        rq4='Primary Full vs NoHistory and vs SelfDialogue: probability of discovering a previously unobserved confirmed condition after an earlier decidable observation (rounds 2..5). Same first observation and action envelope. Additional contrast Full minus NoAttribution on official coarse MSE, paired same observed events. Report explicit/full denominator and common parse; no score replacement. FirstOnly is a prefix, NoEvidence a scoring replay.',
        attribution='Never interpret accepted pointers as proof. Require exact precondition, two matching complete isolated runs, independent semantic contract and specific affected checklist proposition before marking contradiction. Otherwise unknown. Score shifts without reliable item readout cannot establish scope.',
        stats='Four two-sided contrasts in one Holm family (.05), whole-question paired bootstrap and sign flips 10000 replicates each, seed 42. Report paired effects, missingness, raw and adjusted p, unadjusted percentile intervals and effective clusters. Inestimable retained with p=1 in family, no equivalence from non-significance.',
        budget=dict(seed=42,review_slots=5,replicas_per_action=2,planning_limit=96,score_limit=2048,context=8192,
            policies=5,views=8,max_planning_per_active=30,max_replica_processes_per_active=50,max_scores_per_active=8,
            note='Logical upper bounds only; shared first, prefix and exact cache not counted twice as physical cost. No retries. At most five trajectories with one Lead plus up to five proposals each. At most one additional fallback score per inactive row across all views. Runtime authorization requires separate sealed gate.'),
        recovery='No model or execution authorized by this register. For downstream admissions bind source, predicates, obligations, sample map, candidate order, prefix tests, budgets, isolation and host environment first. Halt on any unclosed intent, unknown binding, corruption, or STOP.')
def analyze():
    match,slots,inv,routes=[read(D/n/'ledger.json') for n in ('match134','map167','inventory146','static147')]
    c=defaultdict(Counter);groups=defaultdict(set);ledger=[]
    for i,(a,b,v,g) in enumerate(zip(match,slots,inv,routes,strict=True)):
        s=a['split'];assert s in ('development','evaluation','fallback')
        assert i==a['index']==b['index']==v['index']==g['index']
        assert a['prompt']==g['prompt']==b['prompt'] and a['source']==v['source']
        assert a['group']==v['group'] and s==v['split'] and a['matched']==(s!='fallback')
        assert len(b['numbers'])==len(g['regions'])==len(g['matched'])==10
        assert list(map(len,g['regions']))==list(map(len,g['matched']))
        origin=v['origin'];n=len(v['commitments'])
        assert bool(n)==bool(origin) and len(set(v['commitments']))==n
        visible=origin in ('question_args','question_io')
        assert not visible or (a['source'],origin) in [('codeforce','question_io'),('live-code-bench','question_args')]
        assert visible or origin in (None,'declared_assert','declared_io')
        cv=a['cv']>0;route=any(g['regions'])
        if s=='fallback':assert not (n or route or cv)
        # This is an upper envelope only: CV is bookkeeping, not a routing or eligibility feature.
        top=n if visible else 0
        for label in (s,s+'_'+a['source']):
            x=c[label];groups[label].add(a['group'])
            x.update(rows=1,items=a['items'],cv_items=a['cv'],has_cv=int(cv),has_route=int(route),
                     no_route=int(not route),visible=int(visible),possible=top,multi=int(top>=2),
                     multi_cv=int(top>=2 and cv),multi_route=int(top>=2 and route),
                     visible_no_route=int(visible and not route),only_metadata=int(bool(n) and not visible),
                     no_input=int(not n),odd=int(b['numbers'][-1]!=10))
        ledger.append(dict(index=i,group=a['group'],split=s,source=a['source'],prompt=a['prompt'],
            slots=b['items'],route_pair=key(dump(g)),scope=origin if visible else ('unavailable' if not n else 'withheld'),
            candidates=v['commitments'] if visible else []))
    assert len(ledger)==3200 and not groups['development'].intersection(groups['evaluation'])
    assert [c[k]['rows'] for k in ('development','evaluation','fallback')]==[547,2511,142]
    assert c['evaluation']['cv_items']==2717 and c['evaluation']['items']==4880 and c['evaluation']['visible']==1014
    assert c['development']['visible']==201 and c['development']['possible']==505
    for name in c:c[name]['clusters']=len(groups[name])
    a=c['evaluation']['visible'];b=c['evaluation']['rows']-a
    upper=dict(lead_reviewer=30*a,scores=8*a+b,replica_processes=50*a,model_calls=38*a+b,
               input_tokens=(38*a+b)*8192,generated_tokens=30*a*96+(8*a+b)*2048)
    return ledger,dict(strata={k:dict(x) for k,x in c.items()},ceilings_not_admission=upper)
def job(name,config,compute):
    os.nice(10)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and __debug__
    lease=(D/'cpu.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(D).free>8*2**30 and not list(D.rglob('STOP.json'))
    mode=sys.argv[1];out=D/name
    assert mode in ('check','run','verify') and len(sys.argv)==(2 if mode=='check' else 3)
    if mode!='verify':assert not os.path.lexists(out)
    else:assert out.resolve()==out
    cfg=config();ph=key(dump(cfg))
    if mode!='check':assert sys.argv[2]==ph
    rows,summary=compute()
    assert cfg==config()
    if mode=='check':print('CHECK',ph,len(rows),key(dump(summary)));return
    data={'protocol.json':cfg,'ledger.json':rows,'summary.json':summary}
    if mode=='run':
        out.mkdir(mode=0o700)
        for k,v in data.items():save(out/k,v)
    assert all(dump(read(out/k))==dump(v) for k,v in data.items())
    c=dict(protocol=ph,files={k:sha(out/k) for k in data},targets_read=False,calls=0,executions=0)
    if mode=='run':save(out/'complete.json',c)
    assert read(out/'complete.json')==c
    r=dict(complete=sha(out/'complete.json'))
    if mode=='run':save(out/'receipt.json',r)
    assert read(out/'receipt.json')==r
    assert set(f.name for f in out.iterdir())==set(data)|{'complete.json','receipt.json'}
    print(mode,sha(out/'receipt.json'),key(dump(summary)))
if __name__=='__main__':job('frame189',protocol,analyze)
