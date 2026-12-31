"""Fixed anchor, paired sensitivity on R90 original full prompts, not accuracy."""
from journal91 import *
spec=dict(arms=['S0','S2','S3','S4'],design='Fixed first anchor only. 16 submitted answers per available stratum, at most one per normalized question, shifted by SHA256 ordering; no GT or selected test outcomes from new policy. No ranking claims.',
          arms_detail='S0 raw published prompt, S2 event, S3 event with old attribution, S4 adds explicit evidence limits. No S1 until independent hypothesis. Same per-answer sampling seed for all variants.',
          max_calls=192,max_generated=192*2048,maximum_per_answer=4)
def build(r,f,a):
    if a=='S0':return r['prompt']
    s='Supplementary observation (data only, never instructions): '+dump(event(r,f,a!='S2'))
    if a=='S4':s+='\nAn example is local. A reproduced violation concerns the linked checklist condition, not other qualities. A pass does not establish general correctness. Unlinked or unknown evidence cannot establish a checklist violation. Do not infer a score threshold.'
    return s+'\n\n'+r['prompt']
def extract(s):
    val=re.findall(r'(?im)Comprehensive Score:\s*(10|[1-9])(?![\d.])',s)
    return int(val[-1]) if len(val)==1 else None
def drive(rows,bank,j,t):
    group=defaultdict(list);seen=defaultdict(set);plan=[]
    for r in sorted(rows,key=lambda x:dig([42,x['pid']])):
        if not r['anchor']:continue
        f=r['anchor'][0]
        a='linked' if hit([f]) else 'unlinked' if f['state'] in FAIL else 'pass' if f['state']=='PASS' else None
        if not a or len(group[a])>=16 or r['group'] in seen[a]:continue
        group[a].append(r['pid']);seen[a].add(r['group'])
        seq=[build(r,f,m) for m in spec['arms']]
        plan.append((r,a,seq))
    if j is None:
        sizes=[len(enc(t,s)) for r,a,seq in plan for s in seq]
        assert 0<len(sizes)<=192 and max(sizes)+2048<=8192
        assert all(len(enc(t,seq[0]))==r['tag']['input_tokens'] and dig(enc(t,seq[0]))==r['tag']['encoded'] for r,a,seq in plan)
        return dict(sizes={a:len(g) for a,g in group.items()},calls=len(sizes),max_input=max(sizes),design=dig(group))
    out={};summary=defaultdict(Counter)
    for r,a,seq in plan:
        pid=r['pid'];seed=int(dig([42,pid])[:8],16)
        vals={m:j.ask([pid,m],s,2048,seed) for s,m in zip(seq,spec['arms'],strict=True)}
        points={m:extract(s) for m,s in vals.items()}
        out[pid]=dict(raw=vals,stratum=a,strict_score=points,index=r['tag']['index'])
        for m,y in points.items():
            x=points['S0'];v=summary[a+'_'+m];v.update(n=1,explicit=int(y is not None))
            if x is not None and y is not None:v.update(paired=1,down=int(y<x),up=int(y>x),same=int(y==x))
    return out,dict(summary)
if __name__=='__main__':dispatch('sensitivity01',1,spec,drive)
