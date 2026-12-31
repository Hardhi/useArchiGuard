from controls import *
import numpy as np
from collections import Counter
def paired(a,b,kind,idx):
    delta=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    n=len(delta);rng=np.random.default_rng(392+idx)
    boots=[];hits=0
    plus=int((delta>0).sum());minus=int((delta<0).sum())
    for _ in range(100):
        boots.extend(delta[rng.integers(0,n,(100,n))].mean(axis=1).tolist())
        flips=rng.integers(0,2,(100,n))*2-1
        hits+=int((abs((delta*flips).sum(axis=1))>=abs(delta.sum())-1e-10).sum())
    m=plus+minus
    p=min(1.,2*sum(math.comb(m,i) for i in range(min(plus,minus)+1))/2**m) if kind=='rank' else (1+hits)/10001
    return dict(n=n,mean=float(delta.mean()),ci95=np.percentile(boots,[2.5,97.5]).tolist(),positive=plus,negative=minus,p=p)
def compare(metrics):
    tests=[]
    for i,(v,a,b) in enumerate([('rank','FAIR','Coverage'),('rank','FAIR','NoHistory'),('rank','FAIR','Single'),('f1','Controller','LLM'),('f1','Controller','Lexical'),('spill','Controller','All')]):
        def get(u):return [r[u][v] for r in metrics]
        tests.append(dict(outcome=v,left=a,right=b,**paired(get(a),get(b),v,i)))
    greatest=0.
    for j,t in enumerate(sorted(tests,key=lambda x:x['p'])):
        greatest=max(greatest,min(1.,t['p']*(6-j)));t['holm']=greatest
    return tests
def project(P):
    key=oracle_keys(P);receipt('oracle',P)
    rows,bank,probe=corpus()
    def pred(stage,n):
        a=[json.loads(x) for x in (W/stage/'predictions.jsonl').open()]
        assert len(a)==n==len({x['pid'] for x in a})
        return {x['pid']:x for x in a}
    raw=pred('blind',1296);oracle=pred('oracle',432)
    assert set(raw)==set(bank) and set(oracle)=={k['ids']['bug'] for k in key.values()}
    def final(a):
        assert len(a)==4 and all(1<=x<=10 and 1<=y<=10 for x,y in a)
        return [y for x,y in a]
    result=[]
    for name,t in key.items():
        ids=t['ids'];pid=ids['bug'];base,fault,ren=(raw[ids[k]] for k in ['clean','bug','rename'])
        bad=bank[pid];j=probe[pid];assert bad[j]['failed']
        assert t['defects']==[z['failed'] for z in bad]
        assert not any(x['failed'] for v in ('clean','rename') for x in bank[ids[v]])
        affected={a for a in range(4) if any(z[a] and y for z,y in zip(t['labels'],t['defects']))}
        assert affected
        row=dict(task=name,source=t['source'],kind=t['kind'],endpoints=len(affected))
        def pair(found):
            return any(rv.near(x['x'],y['x']) for x in found if x['failed'] for y in found if not y['failed'])
        row['opportunity']=pair(bad)
        for arm in ('Direct',)+rv.ARMS:
            def vals(e):return final(e['direct'] if arm=='Direct' else e['paths'][arm]['scores'])
            a,b,c=map(vals,(base,fault,ren))
            diff=sum(a[h]-b[h] for h in affected)
            idx=[] if arm=='Direct' else fault['paths'][arm]['indices']
            events=[bad[h] for h in idx]
            failures=[m for m,e in enumerate(events) if e['failed']]
            q=0 if arm=='Direct' else sum(len(e['paths'][arm]['indices']) for e in (base,fault,ren))
            row[arm]=dict(detect=int(bool(failures)),paired=int(pair(events)),rank=int(diff>0),tie=int(diff==0),reverse=int(diff<0),
                          renamed=int(a!=c),later=int(bool(failures) and min(failures)>0),queries=q,
                          published_hit=int(any(t['published'][idx[m]] for m in failures)))
        truth={a+1 for a,v in enumerate(t['labels'][j]) if v}
        assert set(oracle[pid]['binding'])==truth and 0<len(truth)<4
        direct=final(fault['direct'])
        for arm,z in dict(**fault['probe'],Oracle=oracle[pid]).items():
            p=set(z['binding']);v=final(z['scores'])
            tp=len(truth&p)
            changed={a+1 for a in range(4) if v[a]!=direct[a]}
            row[arm]=dict(tp=tp,fp=len(p-truth),fn=len(truth-p),f1=2*tp/(len(p)+len(truth)),exact=int(p==truth),
                unknown=int(not p),spill=len(changed-truth)/(4-len(truth)),off_n=4-len(truth),off_change=len(changed-truth),
                target_drop=sum(v[a-1]<direct[a-1] for a in truth)/len(truth),affected_n=len(truth),
                target_win=int(sum(final(base['direct'])[a-1]-v[a-1] for a in truth)>0))
        result.append(row)
    assert len(result)==432
    return result
def summarize(data):
    obj=dict(tasks=len(data),opportunity=sum(z['opportunity'] for z in data))
    for u in ('Direct',)+rv.ARMS:
        c=Counter()
        for v in data:c.update(v[u])
        obj[u]=dict(c)
    for u in ['All','Lexical','LLM','Controller','Rotated','Oracle']:
        c=Counter()
        for v in data:c.update(v[u])
        tp=c['tp'];p=tp+c['fp'];r=tp+c['fn']
        obj[u]=dict(c,precision=tp/p if p else None,recall=tp/r,micro_f1=2*tp/(p+r),macro_f1=c['f1']/len(data),
                    mean_spill=c['spill']/len(data),mean_target_drop=c['target_drop']/len(data))
    return obj
def analyse(P):
    assert P==dig(protocol())
    data=project(P)
    results={'protocol':P,'all':summarize(data),'tests':compare(data),'cost':{k:receipt(k,P)['cost'] for k in ('blind','oracle')}}
    for field in ('source','kind'):
        results[field]={k:summarize([u for u in data if u[field]==k]) for k in sorted({v[field] for v in data})}
    results['EvalPlus']=summarize([u for u in data if u['source']!='Original'])
    return data,results
def fmt(o):
    a=o['all'];n=a['tasks']
    lines=['# Table 7｜反事实行为区分与证据归因','',f'共 {n} 个题簇。EvalPlus {o["EvalPlus"]["tasks"]}，原始 MBPP 有界差分补充组 {o["source"]["Original"]["tasks"]}。各题一个干净实现、一个可复现变异体及一个函数改名对照。原始断言以外的补充输入只表示相对给定实现的差异。','',
      '执行增强研究，四条生成式条件标准；非人工标注、非任意自然语言归因精度，也不是 R98 正式主臂。所有条件都看见同一反例；归因方法只指定不同的适用条目。','',
      '|方法|检出|一编辑对照|正确排序|平分|排反|改名变分|查询总数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in ('Direct',)+rv.ARMS:
        lines.append('|'+k+'|'+'|'.join(str(a[k][v]) for v in ['detect','paired','rank','tie','reverse','renamed','queries'])+'|')
    lines.extend(['',f'有至少一组一编辑机会的任务：{a["opportunity"]}。评分按受影响项均分严格高于变异体计，平分不算成功。','',
         '|归因|P|R|微 F1|宏 F1|集合完全匹配|非适用项变分率（题均）|适用项降分率（题均）|','|---|---:|---:|---:|---:|---:|---:|---:|'])
    for k in ['All','Lexical','LLM','Controller','Rotated','Oracle']:
        lines.append('|'+k+'|'+'|'.join('NA' if a[k][v] is None else str(a[k][v]) if v=="exact" else f"{a[k][v]:.4f}" for v in ['precision','recall','micro_f1','macro_f1','exact','mean_spill','mean_target_drop'])+'|')
    lines.extend(['','|配对主检验|差（百分点）|95% CI|p|Holm p|','|---|---:|---:|---:|---:|'])
    for t in o['tests']:
        l,h=t['ci95'];lines.append(f"|{t['outcome']} {t['left']} − {t['right']}|{100*t['mean']:.2f}|[{100*l:.2f},{100*h:.2f}]|{t['p']:.6g}|{t['holm']:.6g}|")
    lines.extend(['','排序用双侧精确配对检验，其余以题为单位双侧翻转 10,000 次；同题 bootstrap 10,000 次。Holm 六项。分源、变异类型、费用及完整计数见 results.json。'])
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    P=sys.argv[2];a,b=analyse(P);folder=W/'analysis'
    if sys.argv[1]=='run':
        folder.mkdir(mode=0o700)
        save(folder/'results.json',b);save(folder/'paired.json',a)
        with (folder/'Table7.md').open('x') as f:f.write(fmt(b))
    else:
        assert sys.argv[1]=='verify' and a==read(folder/'paired.json') and b==read(folder/'results.json') and fmt(b)==(folder/'Table7.md').read_text()
        save(folder/'receipt.json',dict(protocol=P,files={p.name:sha(p) for p in folder.iterdir()}))
        print('REPORT_VERIFIED',sha(folder/'receipt.json'))
