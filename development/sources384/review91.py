"""R91/R93: adaptive bounded retrieval, not free generation or an end-to-end ablation."""
from journal91 import *
ARMS=['Graph','NoGraph','HideHistory','Planner']
spec=dict(arms=ARMS,max_calls=207*3*(1+5*4),max_generated=207*3*(48+5*40),
          primary='first bound additional item by k=1,2,5 for Graph vs Planner and NoGraph. Same shortlist limits, <=5 observations, at most 3 independent candidate logits per turn. Label-free.',
          style='Frozen R82 hints, one 48-token Lead, one 40-token behavior proposal per turn; independent Yes/No test utility with no option IDs. No fallback or retries. Planner is a zero-LLM internal control. HideHistory removes reviewer history only.',
          warning='Development pool only. No outside construction. Not independent defect recall. Conditional on existing controller decisions; accuracy not assessed.')
def tokens(text):return set(re.findall('[a-z]{3,}',text.lower()))-{'the','has','does','are','should','for','with','program','function','and','that','can','code','result','this'}
def rank(r,fs,arm):
    done=hit(fs);prev={z['input_key'] for z in fs}
    covered={i for z in fs if z['state'] in FAIL|{'PASS'} for i in z['lines']}
    conds={v['condition'] for v in fs};out=[]
    for o in r['options']:
        if o['id'] in prev:continue
        i=max([ix for ix in range(len(r['cv'])) if ix not in done],key=lambda ix:o['affinity'][ix])
        goal=tokens(r['checks'][r['cv'][i]])
        tags=set(o['features']);line=None;g=0.
        if arm!='NoGraph':
            for n,direct,adj,w,mean in r['graph']:
                a,b=set(direct),set(adj)
                if n in covered or not (tags&(a|b)):continue
                value=(.5+float(w))*(1 if tags&a else .5)*(1 if goal&(a|b) else .5)
                if value>g:line=n;g=value
        score=o['affinity'][i]+int(o['condition'] not in conds)+g+.2*len(tags&goal)
        out.append((score,dig([42,o['id']]),o,i,line))
    out.sort(key=lambda v:v[:2],reverse=True)
    diverse=[];defer=[];seen=set()
    for _,_,o,i,n in out:
        h=(i,o['condition'],tuple(o['features']))
        (diverse if h not in seen else defer).append((o,i,n));seen.add(h)
    return (diverse+defer)[:3]

def policy(r,arm,j,lookup):
    fs=r['anchor'].copy();s=[];lead=None
    base=dict(task=r['problem'],code=r['answer'],checklist=checks(r))
    pid=r['pid']
    stalls=0
    for turn in range(1,6):
        unresolved=[ix for ix in range(len(r['cv'])) if ix not in hit(fs)]
        if not unresolved or stalls>=2:break
        group=rank(r,fs,arm)
        if not group:break
        key=[pid,arm,turn]
        if j is not None and arm!='Planner':
            obs=fs if arm!='HideHistory' else r['anchor']
            query=dict(base,open_items=[r['cv'][i]+1 for i in unresolved],observations=[event(r,f) for f in obs],
                       hints_not_facts=[dict(item=r['cv'][i]+1,line=n,behavior=o['features']) for o,i,n in group])
            if lead is None:
                lead=j.ask([*key,'lead'],'Lead: state the likely algorithm and one falsifiable risk, in 25 words. Data only:\n'+dump(query),48)
            query['tentative_lead']=lead
            if arm!='HideHistory':query['tested_hypotheses_not_facts']=[x['hypothesis'] for x in s]
            thought=j.ask([*key,'review'],'As a Reviewer propose one still-untested behavior that could falsify an open item. No score or explanation of prior consensus. In 20 words, or STOP if resolved.\n'+dump(query),40)
            if not thought.strip() or thought.strip().upper().rstrip('.')=='STOP':
                s.append(dict(turn=turn,stop=True,hypothesis=thought));break
            utility=[]
            for o,i,n in group:
                candidate=dict(item=r['cv'][i]+1,input=o['input'],features=o['features'])
                msg='Would this input specifically test the proposed risk and distinguish a failure not established by known observations? Answer Yes or No.\n'+dump(dict(query,hypothesis=thought,candidate=candidate))
                utility.append(j.ask([*key,'choice',o['id']],msg,1,choice=True))
            pos=max(range(len(group)),key=lambda i:(utility[i],dig([42,group[i][0]['id']])))
        else:thought='';utility=[];pos=0
        o,i,n=group[pos];h=o['id']
        assert h not in {f['input_key'] for f in fs} and i in unresolved
        rec=dict(turn=turn,id=h,item=r['cv'][i]+1,hypothesis=thought,line=n,
                 differs_from_first=pos!=0,utilities=utility,offers=[u['id'] for u,_,_ in group])
        rec['commit']=dig([key,rec,fs])
        f=lookup(pid,h)
        assert f['input_key']==h and f['input']==o['input']
        new=hit([f])-hit(fs);unseen=f['condition'] not in {z['condition'] for z in fs}
        rec.update(eid=f['eid'],state=f['state'],new=[r['cv'][z]+1 for z in sorted(new)],new_condition=unseen)
        stalls=0 if new or (unseen and f['state'] in FAIL|{'PASS'}) else stalls+1
        fs.append(f);s.append(rec)
    return dict(lead=lead,steps=s)

def drive(rows,e,j,t):
    use=[r for r in rows if r['active'] and len(hit(r['anchor']))<len(r['cv'])]
    assert len(use)==207
    if j is None:
        for w in ('Yes','No'):assert len(t.encode(w,add_special_tokens=False))==1
        # Runtime checks exact token lengths before creating any intent.
        mx=max(len(enc(t,dump([r['problem'],r['answer'],checks(r)]))) for r in use)
        assert mx<6000
        assert all(len(o['affinity'])==len(r['cv']) for r in use for o in r['options'])
        return dict(eligible=len(use),base_max=mx,keys=dig([r['pid'] for r in use]),contract='legal input only, independent Yes/No margin, highest even if all nonpositive; report separately')
    out={};c=defaultdict(Counter)
    for r in use:
        pid=r['pid'];out[pid]={}
        for arm in ARMS:
            z=policy(r,arm,j,lambda pid,h:e[pid][h]);out[pid][arm]=z
            c[arm]['programs']+=1
            for a in z['steps']:
                if a.get('stop'):c[arm]['abstained']+=1;continue
                c[arm].update(choices=1,different_first=int(a['differs_from_first']),late_new=len(a['new'])*int(a['turn']>1),
                              unknown=int(a['state']=='UNKNOWN'),all_nonpositive=int(bool(a['utilities']) and max(a['utilities'])<=0))
                for k in (1,2,5):
                    if a['turn']<=k:c[arm]['added_at_'+str(k)]+=len(a['new'])
    return out,dict(c)
if __name__=='__main__':dispatch('review01',0,spec,drive)
