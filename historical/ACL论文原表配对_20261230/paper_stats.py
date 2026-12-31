"""Historical ACL Tables 3-8 only. Offline, fail closed on source or table drift.
Run python -I -B -X utf8 paper_stats.py <historical release root>; JSON to stdout.
No new experiment files, predictions, targets.jsonl, benchmark or live formal labels used.
"""
import sys, csv, io, itertools
from collections import Counter, defaultdict
import numpy as np
from pathlib import Path
import hashlib,json
root=Path(sys.argv[1]).resolve()
e=root/'experiments'
ref=root/'final_results/current'
d=e/'rq3_routing/data'
f=e/'rq4_components/data'
s=e/'rq2_main/data'
files={'t3':s/'main_predictions.jsonl','t4cases':d/'initial/routing_cases.jsonl','t4cb':d/'downstream/codebert_rankings_no_target.jsonl','t4ll':d/'routing/v150j_llama3/output/llama3_8b_router_per_case_metrics.jsonl','t5':d/'downstream/router_downstream_predictions_no_target.jsonl','t6':d/'e2e/scores.jsonl','t7':e/'rq4_components/components/cap_audit/results/paired_cv_items.jsonl','t8':ref/'table8/review_budget/review_scored_no_target.jsonl','plans':f/'review_budget/review_plan_no_target.jsonl','info':f/'information_removal.jsonl'}
assert __debug__
SHA={
't3':'899fe92e396f1a6e268f7686f7bfc5958835c35b62838c9fde17a849fbad38a8',
't4cases':'6f12cbd9d71605a589d620b643a023b3351893c94ba70b16d4b6282db0613bc1',
't4ll':'a8c41fcee5d898d232a6cf30206cdde9c69017bd5671a61eef61c47d6bedb286',
't4cb':'c092aa7bfbdbe1a7f13c5f474571b04d8c52ed36c00b5f089de81a84285ba4c9',
't5':'51f404b1c0845704dc0050c90f942a10c4bbb97de6d3bb34b68b6fb73c159a0f',
't6':'262768417c904efbe8aad46ae8da47a3ca11e2aa324d3a5b05d0781224ce902f',
't7':'ccf02ffeb3c2a43c70331fec6737af825582e8ec5c519ecf64a3238defeb9efd',
't8':'1db5258cd1ec9415cec580e27bc9df9504a4928752203340bd3526e60583966d',
'plans':'3788bfdfb8541112252c985685cc088c0e6ab2c34f36271c86f7cbdab739bb56',
'info':'809aa518d5788bf378ae771de2aa3fd3f80fbfb3539da8fd92760dc0d551cc3e'}
def records(k):
    raw=files[k].read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA[k],k
    for line in io.BytesIO(raw):yield json.loads(line)
def csvrows(name):
    with (ref/name).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def unique(rows,key):
    m={}
    for x in rows:
        k=key(x)
        assert k not in m
        m[k]=x
    return m
def key(x):return (x['base_sample_id'],x['dimension'],int(x['item_index']))
def check(actual,expected,tol=0.00005001):
    assert abs(actual-float(expected))<tol,(actual,expected)
tests=defaultdict(list)
def compare(family,diagnostic,a,b,grp,left,right):
    # Paired difference in item losses, summed within one randomization unit.
    assert len(grp)==len(left)==len(right)>0
    agg=defaultdict(float)
    for g,x,y in zip(grp,left,right):agg[g]+=float(x)-float(y)
    z=np.array([agg[g] for g in sorted(agg) if abs(agg[g])>1e-12])
    t=abs(z.sum()); n=len(z)
    if n<=225 and np.all(z==np.rint(z)):
        dist=Counter({0:1})
        for u in abs(z).astype(int).tolist():
            old=dist;dist=Counter()
            for v,w in old.items():dist[v+u]+=w;dist[v-u]+=w
        p=sum(w for v,w in dist.items() if abs(v)>=t)/2**n
        mode='exact'
    else:
        reps=100000; exceed=0; rng=np.random.default_rng(742)
        for j in range(0,reps,500):
            signs=rng.integers(0,2,(500,n),dtype=np.int8)*2-1
            exceed+=int((abs(np.einsum('ij,j->i',signs,z))>=t-1e-9).sum())
        p=(1+exceed)/(reps+1); mode='MC100k'
    tests[family].append(dict(metric=diagnostic,left=a,right=b,items=len(grp),units=len(agg),nz=n,
        x=float(np.mean(left)),y=float(np.mean(right)),delta=float(z.sum()/len(grp)),p=p,mode=mode))
CV='Correctness Verification'
methods=['Direct Prompting','CodeJudge','CheckEval','Multi-Agent Debate','FAIR-Code']
main=unique(records('t3'),lambda r:(r['method'],r['presentation'],key(r)))
assert len(main)==59430
bn={k:r for (a,b,k),r in main.items() if a=='FAIR-Code' and b=='BN'}
K=sorted(bn)
assert len(K)==5943 and len({i[0] for i in K})==3058 and sum(i[1]==CV for i in K)==3311
Y={i:bn[i]['reference_score'] for i in K}
def errors(scores,ks):
    return np.array([abs(scores[i]-Y[i]) for i in ks])
def metrics(arr):return {'mMAE':arr,'SER':(arr>=4).astype(int),'mMSE':arr**2}
tab3={(x['Method'],x['Difficulty']):x for x in csvrows('table3/table3.csv')}
for level in ['Overall','Easy','Medium','Hard']:
    ks=[k for k in K if level=='Overall' or bn[k]['difficulty']==level]
    scores={}
    for a in methods:
        orig=[main[a,'BN',i] for i in ks]
        alt=[main[a,'BF',i] for i in ks]
        for i,x,y in zip(ks,orig,alt):
            assert x['reference_score']==y['reference_score']==Y[i]
            assert x['artifact_sha256']==bn[i]['artifact_sha256'] and x['difficulty']==y['difficulty']==bn[i]['difficulty']
        loss=errors({k:x['score'] for k,x in zip(ks,orig)},ks)
        ms=metrics(loss);ms['Absolute shift']=np.array([abs(x['score']-y['score']) for x,y in zip(orig,alt)])
        ms['CV']=loss[[i[1]==CV for i in ks]];ms['Maint']=loss[[i[1]!=CV for i in ks]]
        for m,v in ms.items():check(v.mean(),tab3[a,level][m],1e-9)
        scores[a]=ms
    for a in methods[:-1]:
        for m in ms:
            groups=[i[0] for i in ks if m not in ('CV','Maint') or (m=='CV')==(i[1]==CV)]
            compare('T3',level+' '+m,'FAIR-Code',a,groups,scores['FAIR-Code'][m],scores[a][m])
routers={}
r4=csvrows('table4/table_rq3_routing.csv')
for name,slot,num in [('t4cases','wrsg_ranking',3),('t4cb','ranking',0),('t4ll','ranking',2)]:
    data=unique(records(name),lambda x:x['source_id'])
    if num==3:cases=data
    assert len(data)==1314 and set(data)==set(cases)
    ranks=[]
    for i in sorted(cases):
        ranked=data[i][slot]
        oracle=cases[i]['oracle_regions']
        if num==2:assert set(oracle)==set(data[i]['oracle_regions'])
        rank=min([j+1 for j,v in enumerate(ranked) if v in oracle] or [float('inf')])
        ranks.append(rank)
    arr=np.array(ranks)
    vals={f'Hit@{j}':(arr<=j).astype(int) for j in [1,3,5,10]}
    vals['MRR']=1/arr
    for m,v in vals.items():
        if num==0 and m=='MRR':check(v.mean(),0.58566876954434,1e-12)
        else:check(v.mean(),r4[num][m])
    routers[num]=vals
for num in [0,2]:
    for m in vals:
        if num==0 and m=='MRR':continue
        compare('T4',m,'HRSG',['CodeBERT','','Llama-3'][num],sorted(cases),routers[3][m],routers[num][m])
def arms(data):
    out=defaultdict(dict)
    for x in data:
        a=x['condition']; k=key(x)
        assert k not in out[a] and x['variant']=='VR'
        v=x['predicted_score']
        if x.get('adjustment')=='CV_ADMITTED_REFUTATION_CAP_3':
            assert v==3 and x['raw_score']>3 and x['dimension']==CV
            v=min(4,x['raw_score'])
        out[a][k]=v
    return out
def panel(name,data,labels,comparisons,n,units,expected,cluster=None,cols=('mMAE','SER')):
    assert set(data)==set(labels)
    ks=sorted(data[labels[0]]); groups=[cluster[i] if cluster else i[0] for i in ks]
    assert len(ks)==n and len(set(groups))==units
    mm={}
    for a,row in zip(labels,expected,strict=True):
        assert sorted(data[a])==ks
        mm[a]=metrics(errors(data[a],ks))
        for m in cols:check(mm[a][m].mean(),row[m],0.0005001 if name=='T7' else 0.00005001)
    for a,b in comparisons:
        for m in cols:
            compare(name,m,a,b,groups,mm[a][m],mm[b][m])
n5=['NO_ROUTING','CODEBERT_K1','CODEBERT_K5','LLAMA3_K1','LLAMA3_K5','WRSG_K1','WRSG_K5']
M5=arms(records('t5'))
assert {i[0] for i in M5[n5[0]]}==set(cases)
panel('T5',M5,n5,[(a,n5[0]) for a in n5[1:]]+[('WRSG_K5','WRSG_K1')],2497,1314,csvrows('table5/table_rq3_scoring_effect.csv'))
n6=['LEXICAL','WRSG','WRSG_NO_ENCODER']
panel('T6',arms(records('t6')),n6,[(n6[1],n6[0]),(n6[1],n6[2]),(n6[2],n6[0])],1559,800,csvrows('table6/table_rq3_e2e.csv'))
n7=['Direct','Direct+Cap','FAIR raw','FAIR+Cap'];M7={a:{} for a in n7}
cl={}
for x in records('t7'):
    k=(x['base_sample_id'],CV,x['item_index'])
    assert k not in cl and x['target']==Y[k]
    cl[k]=x['cluster_artifact_sha256']
    assert cl[k]==bn[k]['artifact_sha256']
    v=main['Direct Prompting','BN',k]['score'];u=x['evidence_uncapped']
    cap=4 if x['group']=='Refuted' else x['cap']
    assert min(u,cap)==bn[k]['score']
    for a,sco in zip(n7,[v,min(v,cap),u,min(u,cap)]):M7[a][k]=sco
panel('T7',M7,n7,[(n7[i],n7[j]) for i,j in [(3,2),(1,0),(3,1),(3,0),(2,0)]],3311,2282,csvrows('table7/table_rq4_caps.csv'),cl,('mMAE','mMSE','SER'))
n8=['REVIEW_OFF','REVIEW_D1','REVIEW_D5']
plans=unique((p for p in records('plans') if p['row']['task_family']=='CODE_GENERATION'),lambda x:x['row']['base_sample_id'])
assert set(plans)=={i[0] for i in K}
rr=[x for x in records('t8') if x['base_sample_id'] in plans]
cut={x['base_sample_id'] for x in rr if x['scorer_truncated']}
open_ids={i for i,v in plans.items() if v['pre_review_program_state']=='UNRESOLVED' and v['review_applicable']}
for part,ids,n,units in [('a',set(plans)-cut,5935,3054),('b',open_ids,2514,1323)]:
    M8=arms(x for x in rr if x['base_sample_id'] in ids)
    panel('T8'+part,M8,n8,[(n8[i],n8[j]) for i,j in [(1,0),(2,0),(2,1)]],n,units,csvrows('table8/table8_panel_'+part+'.csv'))
    if part=='b':
        ks=sorted(M8[n8[0]])
        base=errors(M8[n8[0]],ks)
        for a,counts in zip(n8[1:],[(112,64),(128,126)]):
            cur=errors(M8[a],ks)
            assert (((cur==0)&(base!=0)).sum(),((cur!=0)&(base==0)).sum())==counts
inf=defaultdict(dict)
for x in records('info'):
    a=(x['serialization'],x['method'],x['profile'])
    i=(x['item_id'],x['presentation'])
    assert i not in inf[a]
    inf[a][i]=x
assert len(inf)==8 and all(len(v)==1000 for v in inf.values())
keys=sorted(set.intersection(*({i for i,x in v.items() if x['status']=='OK'} for v in inf.values())))
assert Counter(i[1] for i in keys)=={'BN':499,'BF':499}
for i in keys:assert len({(v[i]['reference_score'],v[i]['base_sample_id'],v[i]['dimension']) for v in inf.values()})==1
def inferr(v):
    return np.array([abs(min(v[i]['raw_score'],v[i]['cap'])-v[i]['reference_score']) for i in keys])
for fmt in ['Raw','Structured']:
    deltas={}
    for method in ['Direct scorer','Replay scorer']:
        x=inf[fmt,method,'Execution-dependent fields removed'];y=inf[fmt,method,'Full information']
        groups=[x[i]['base_sample_id'] for i in keys]
        lbl=fmt+' '+('Direct' if method=='Direct scorer' else 'Controller')
        xv,yv=inferr(x),inferr(y);deltas[method]=xv-yv
        check((xv-yv).mean(),{'Raw Direct':.221,'Raw Controller':.832,'Structured Direct':.013,'Structured Controller':.586}[lbl],.00050001)
        compare('Info','mMAE',lbl+' removed','Full',groups,xv,yv)
    compare('Info','change',fmt+' Controller',fmt+' Direct',groups,deltas['Replay scorer'],deltas['Direct scorer'])
for fam,rows in tests.items():
    mx=0
    for j,r in enumerate(sorted(rows,key=lambda x:x['p'])):
        mx=max(mx,min(1,r['p']*(len(rows)-j)));r['holm']=mx
if __name__=='__main__':print(json.dumps(tests,allow_nan=False))
