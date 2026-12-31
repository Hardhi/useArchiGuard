"""Blind development: separate input contract, tied position, rendering and one repair."""
from runner100 import *
from score101g1b import source
from policy100 import choose, tasks, link
from interface99 import signature
from contract99 import eligible
from watch96 import inspect_run
from exec109 import Proc
import secure109 as box, gate109g1, domain109 as parse, review108 as v
from targets105 import predicates

NAME='loop108s'
ARMS=('FlatOld','FlatTied','Full','NoRepair')
PARENT='bb236fc0722b7235613f1db3f05cd79cba0971f794b03507eb032b53c5eb00b5'
GATE='fc40842fd93082326f69f385e2b3e685020811eac3ab2196cdb89a04fa2473aa'
N=109
LIMIT=96

def pins():
    g=ROOT/'gate109g1'
    assert sha(g/'receipt.json')==GATE
    p=gate109g1.design()
    assert verify(g,dig(p))['cost']==dict(calls=0,executions=0,synthetic=6)
    assert gate109g1.validate(read(g/'fixtures.json'))
    assert read(g/'protocol.json')==json.loads(dump(p))
    assert dig(read(ROOT/'loop100g1b.plan.json'))==PARENT

def context(r,initial):
    lead=initial['lead']
    assert lead==(initial['raw'] if initial['valid'] else '') and len(dump(lead).encode())<=384
    return lead,tasks(r,True),v.goals(r),predicates(r)

def hits(evt,branches):
    if 'key' not in evt or evt['state'] not in FAIL|{'PASS'}:return None
    arcs={tuple(p) for p in evt['edges']}
    return sorted(set((p['line'],p['entry']) for p in branches if (p['line'],p['entry']) in arcs))

def descriptor(r,base,options,arm):
    p=v.route(options,base)
    if arm=='FlatOld':
        return dict(base,branch=None,id=dig([base['item'],base['kind'],base['line']]))
    return p

def program(r,initial,request,process):
    lead,opts,options,branches=context(r,initial)
    f=eligible(r);sig=signature(r);pid=r['pid']
    first=choose(opts,[],lead,True)
    focus=v.route(options,first)['branch']
    common=[focus['line'],focus['entry']] if focus else None
    memo={}
    def sample(goal,hist,arm,mode):
        q=v.message(r,goal,lead,hist,mode,arm in ('Full','NoRepair'))
        fields=json.loads(q.split('\n')[1])
        assert all(len(json.dumps(a,ensure_ascii=False).replace('<',r'\u003c').replace('>',r'\u003e').encode())<=1150 for a in fields['observations'])
        key=[pid,arm,len(hist)+1,'propose']
        raw,cut,origin=request(key,q,memo)
        s,x=parse.parse(f,sig,raw,cut,mode)
        return dict(status=s,input=x,raw=raw,cut=cut,origin=origin,prompt=dig(q))
    typed=sample(first,[],'TypedFirst','typed')
    out={}
    for arm in ARMS:
        history=[];seen=set();goal=None
        for i in range(1,6):
            retry=(arm!='NoRepair' and goal is not None and v.retry_target(goal,history))
            if not retry:
                base=choose(opts,history,lead,True)
                if not base:break
                goal=descriptor(r,base,options,arm)
            a=sample(goal,history,arm,'flat')
            x=a['input']
            if x is not None:
                if dig(x) in seen:a['status']='duplicate'
                seen.add(dig(x))
            commit=dig([pid,arm,i,goal,a,dig(history)])
            evt=process.run(r,x,commit) if a['status']=='ok' else dict(state=a['status'])
            item=goal['item']
            arcs=hits(evt,branches)
            branch=goal['branch']
            active=[branch['line'],branch['entry']] if branch else None
            history.append(dict(a,round=i,item=item,kind=goal['kind'],line=goal['line'],
                goal_id=goal['id'],event=evt,commit=commit,repair=retry,
                exposed=bool(active and arm in ('Full','NoRepair')),planned=active,
                hit=None if active is None or arcs is None else tuple(active) in arcs,
                arcs=None if arcs is None else [list(edge) for edge in arcs],
                link=link(r['checks'][item-1],evt['state'])))
            if a['status']=='stop':break
        out[arm]=history
    assert out['Full'][0]['prompt']==out['NoRepair'][0]['prompt']
    return dict(lead_valid=initial['valid'],first_target=dig(first),common=common,
                typed=typed,arms=out,unique_calls=len(memo))

def metrics(r,p,counts):
    known={dig(x['input']) for x in r['options']+r['anchor']}
    typed=p['typed'];flat=p['arms']['FlatOld'][0]
    pair=str(int(typed['status']=='ok'))+str(int(flat['status']=='ok'))
    for k in ('all',signature(r)['kind']):
        counts[k].update(n=1,valid_lead=int(p['lead_valid']),calls=p['unique_calls'],
                        common=int(p['common'] is not None))
        counts[k]['pair_'+pair]+=1
        for prefix,a in [('typed',typed),('flat',flat)]:
            counts[k][prefix+'_'+a['status']]+=1
            counts[k][prefix+'_new']+=int(a['status']=='ok' and dig(a['input']) not in known)
    for arm,h in p['arms'].items():
        c=counts[arm];c.update(n=1,rounds=len(h))
        failures=set();edges=set();items=set()
        for i,a in enumerate(h):
            e=a['event'];st=e['state'];arc={tuple(x) for x in a['arcs'] or []}
            new=arc-edges
            c[st]+=1
            c.update(in_scope=int(a['status']=='ok'),ran=int('key' in e),
                     reused=int(e.get('reused',False)),repair=int(a['repair']),
                     repair_ok=int(a['repair'] and 'key' in e),
                     exposed=int(a['exposed']),target_hit=int(a['hit'] is True),
                     new_arc_late=int(i>0 and bool(new)))
            if st in FAIL:
                if not failures:c['first_failure_late']+=int(i>0)
                failures.add(e['key'])
                c['new_input_failure']+=int(dig(a['input']) not in known)
                c['unattributed']+=int(a['link']!='VIOLATION')
                if a['link']=='VIOLATION':items.add(a['item'])
            edges.update(arc)
        c.update(any_failure=int(bool(failures)),any_bound=int(bool(items)),
            observed_edges=len(edges),common_hit=int(tuple(p['common'] or []) in edges),
            common_first=int(p['common'] is not None and p['common'] in (h[0]['arcs'] or [])))

def drive(rows,bank,j,t):
    pins();parent=source(spec['parent'])
    use=[r for r in rows if r['active'] and eligible(r)]
    assert len(use)==N and len({r['group'] for r in use})==44 and set(parent)=={r['pid'] for r in use}
    if j is None:
        def init(r):return parent[r['pid']]['initial']['graph']
        return preflight(use,init,t)
    proc=Proc(j,spec['max_new_processes']);out={};counts=defaultdict(Counter)
    def request(key,q,memo):
        ids=enc(t,q);assert len(ids)+LIMIT<=8192
        token=dig([ids,42,LIMIT])
        if token not in memo:
            raw=j.ask(key,q,LIMIT)
            memo[token]=(raw,j.limited,key)
        return memo[token]
    for r in use:
        k=r['pid']
        out[k]=program(r,parent[k]['initial']['graph'],request,proc)
    processes=proc.finish()
    for r in use:metrics(r,out[r['pid']],counts)
    assert counts['all']['calls']==j.cost['calls']<=spec['max_calls']
    return out,dict(arms=counts,processes=processes,unique_pairs=processes//2)

def preflight(use,init,t):
    plan=[];longest=0
    for r in use:
        lead,opts,options,_=context(r,init(r))
        first=choose(opts,[],lead,True)
        records=[]
        for arm in (*ARMS,'TypedFirst'):
            for base in ([first] if arm=='TypedFirst' else opts):
                p=descriptor(r,base,options,arm if arm!='TypedFirst' else 'FlatOld')
                q=v.message(r,p,lead,[],'typed' if arm=='TypedFirst' else 'flat',arm in ('Full','NoRepair'))
                ids=enc(t,q)
                size=len(ids)+LIMIT+(0 if arm=='TypedFirst' else 4*1152+32)
                longest=max(longest,size)
                records.append([arm,p['id'],dig(ids)])
        plan.append([r['pid'],dig(lead),dig(first),dig(records)])
    assert longest<=8192
    return dict(order=dig(plan),n=len(use),max_bound=longest,clusters=len({r['group'] for r in use}))

def config(h):
    return dict(parent=h,gate=GATE,arms=['TypedFirst',*ARMS],max_calls=N*21,
        max_generated=N*21*LIMIT,max_new_processes=N*4*5*2,
        design='All 109 eligible blind programs / 44 clusters. Same frozen R100 graph Lead. Greedy seed 42, 96 tokens. TypedFirst vs first FlatOld: same base, input-only. FlatOld vs FlatTied: tie break; FlatTied vs Full: snippet + branch; Full vs NoRepair: one immediate invalid repair within 5 proposals. Each arm stops on explicit stop, exhaustion or limit.',
        endpoints='Paired in-scope first input; common first target edge by 1 and 5; new distinct edges after round 1; reproducible failed inputs; conservative universal-item scope separate. Unknown is not failure. Edges not root cause. No accuracy claims.',
        costs='Logical and physical separately. Memoize identical encoding+seed per program, double execution per distinct in-range input. TypedFirst diagnostic is not executed.')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='watch':
        inspect_run(NAME,sys.argv[2],None);sys.exit()
    assert len(sys.argv)==(3 if mode=='plan' else 5 if mode in ('resume','seal') else 4)
    assert mode=='verify' or thermal(GPU[1])[1]
    assert shutil.disk_usage(ROOT).free>MINFREE+256*1024**2
    spec=config(sys.argv[-1])
    modules=sorted(set(gate109g1.MODULES+['exec100','secure99','worker99','review96','watch96',
               'policy100','score101g1b','cards101','test108s']))
    dispatch100(NAME,1,spec,drive,['redo96/'+k+'.py' for k in modules]+['shared95.py','score94.py','review91.py'])
