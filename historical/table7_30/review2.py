"""Reviewer and Controller for bounded Python list/pair contracts.
Only observed test answers enter the transcript. No pair labels, hidden mutant or score target."""
import json,re,hashlib
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def dig(x):return hashlib.sha256(dump(x).encode()).hexdigest()
def legal(x):
    return type(x)==list and 1<=len(x)<=4 and all(type(i)==int and -1<=i<=1 for i in x)
def parse(s,base):
    s=s.strip()
    if s=='STOP':return 'stop',None
    if s.startswith('RAW '):s=s[4:].strip()
    try:
        if s.startswith('['):x=json.loads(s)
        else:
            bits=s.split()
            if not bits or base is None:return 'format',None
            op=bits[0];x=base.copy()
            if op not in ('SET','INS','DEL') or len(bits)!=(2 if op=='DEL' else 3):return 'format',None
            i=int(bits[1])-1
            if i<0 or i>=len(x)+(op=='INS'):return 'index',None
            if op=='SET':x[i]=int(bits[2])
            elif op=='DEL':x.pop(i)
            else:x.insert(i,int(bits[2]))
    except (ValueError,TypeError):return 'format',None
    return ('candidate',x) if legal(x) else ('domain',None)
def contrast(a,b):
    if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))==1
    if len(a)>len(b):a,b=b,a
    return len(b)==len(a)+1 and any(b[:j]+b[j+1:]==a for j in range(len(b)))
def submit(r,bank,history,action,raw,base=None):
    st,x=parse(raw,base)
    if st=='candidate' and any(x==a.get('input') for a in history):st='duplicate'
    if st!='candidate':return dict(status=st,round=action)
    k=dig([r['pid'],x])
    if k not in bank:return dict(status='unknown',round=action)
    got,expected=bank[k]
    assert len(got)==len(expected)==2
    bind=[]
    for j,q in enumerate(r['checks']):
        part=0 if q.startswith('Is the first component always correct: ') else 1 if q=='Does the second component always equal the input length?' else None
        if part is not None and dump(got[part])!=dump(expected[part]):bind.append(j)
    return dict(round=action,input=x,observed=got,expected=expected,
          status='pass' if dump(got)==dump(expected) else 'fail',refuted=bind)
def proposal(r):
    return dict(task=r['question'],python=r['code'],criteria=r['checks'],ranked_lines=r['focus'])
def explore(r,bank,ask,mode,lead):
    h=[]
    if mode=='single':
        s=ask('single','Independently design up to 5 different legal inputs to expose a faulty implementation. Each must be a list of 1 to 4 values from -1,0,1 only. Return one compact list per line. No feedback or explanations.\n'+dump(proposal(r)),160)
        try:batch=[json.loads(z) for z in s.splitlines()]
        except ValueError:batch=None
        if type(batch)!=list or not 1<=len(batch)<=5:return [dict(status='format',round=1)]
        for j,x in enumerate(batch,1):h.append(submit(r,bank,h,j,dump(x)))
        return h
    for turn in range(1,6):
        if any(a.get('refuted') for a in h) and any(a['status']=='pass' for a in h):break
        base=next((a['input'] for a in reversed(h) if a['status']=='pass'),None)
        if base is None:base=next((a['input'] for a in reversed(h) if 'input' in a),None)
        data=dict(proposal(r),lead_hypothesis_not_evidence=lead,independent_checks=h)
        task='Try a new program region or a different condition not covered by earlier tests. Return one complete list.'
        if mode=='full':
            task=('Find the smallest legal input that distinguishes the required behavior from a plausible alternative consistent with earlier checks. '
                  'Vary values, equality, multiplicity or order. A pass proves only that example. If a failure exists, seek a passing control. '
                  'Prefer one edit to the anchor, or write a new list.')
            if base is not None:
                data['anchor']=base
                task+=' For one edit, use SET i v, INS i v (insert before), or DEL i. Indices start at 1.'
        q=('Independent reviewer. '+task+' Never repeat an input. Use only values -1,0,1, length 1 to 4. '
           'Reply with the test only, as a compact list or an edit when allowed, or STOP if no useful test remains. No explanation.\n'+dump(data))
        raw=ask(mode+str(turn),q,32)
        a=submit(r,bank,h,turn,raw,base if mode=='full' else None)
        h.append(a)
        if a['status']=='stop':break
    return h
def evidence(h,j,scoped):
    def card(a):
        return {k:a[k] for k in ('input','expected','observed')}
    blocked=[];seen=set()
    for a in h:
        if a['status']!='fail' or not a['refuted'] or (scoped and j not in a['refuted']):continue
        key=dig(card(a))
        if key in seen:continue
        seen.add(key)
        row={'counterexample':card(a)}
        if scoped:row['verdict']='REFUTED for the requested property'
        controls=[b for b in h if b['status']=='pass']
        if controls:
            b=min(controls,key=lambda b:(not contrast(a['input'],b['input']),b['round']))
            row['local_pass']=card(b);row['one_edit']=contrast(a['input'],b['input'])
        blocked.append(row)
    return blocked
def run(r,bank,ask):
    # Identical lead across multi-review arms. Single is deliberately non-interactive.
    lead=ask('lead','Interpret the code using the ranked lines. In under 25 words state one concrete contrast: what is required versus what the code may do. No examples.\n'+dump(proposal(r)),144)
    histories={m:explore(r,bank,ask,m,lead) for m in ('single','old','full')}
    views={'direct':[],'single':histories['single'],'old':histories['old'],'full':histories['full'],
           'no_scope':histories['full'],'first':histories['full'][:1]}
    scores={}
    for name,h in views.items():
        scores[name]=[]
        for j,item in enumerate(r['checks']):
            cards=evidence(h,j,name!='no_scope')
            args=dict(task=r['question'],python=r['code'],criterion=item,verified=cards)
            q=('Grade only the requested criterion from 1 (fully incorrect) to 10 (fully satisfied). '
                'Check the criterion against the implementation and applicable observations. A local pass is not a proof. '
                'Ignore observations unrelated to this criterion. Use the full scale. Return one integer only.\n'+dump(args)+'\nScore:')
            first=score=ask(name+str(j),q,0)
            if cards and first==10:
                score=ask(name+str(j)+'check',q.split('\nScore:')[0]+'\nA first reading gave 10. Independently check whether the observed output contradicts this exact property. Regrade only this property.\nScore:',0)
            scores[name].append(dict(first=first,score=score,shown=len(cards),paired=sum('local_pass' in x for x in cards),prompt=dig(q)))
    return dict(pid=r['pid'],history=histories,scores=scores)
