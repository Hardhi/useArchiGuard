"""Development-only Reviewer transport. No scorer, no automatic proposal or execution.
Anchors come only from the Controller's same-item attested records.
Grammar: STOP | SET field integer | SUB field character value |
INS field gap value | DEL field character | RAW complete-input. All 1-based.
RAW is separate, never counted as a minimal edit. A valid parse is not a verified event.
"""
import re
VALID={'PASS','EXCEPTION','OUTPUT_MISMATCH'}

def env(history,it,base,f,wire):
    assert 0<len(history)<5 and type(it)==int
    assert all(o['round']==j and o['status']!='stop' for j,o in enumerate(history,1))
    usable=[o for o in history if o['event']['state'] in VALID]
    seen=[o['input'] for o in usable]
    if base is None:return seen,None
    match=[o for o in usable if o['item']==it and o['event']['key']==base]
    if len(match)!=1:raise ValueError('unavailable base')
    return seen,wire.describe(f,match[0]['input'])

def decode(text,cut,ctx,f,wire,parse):
    seen,anchor=ctx
    if cut:return 'cut',None
    if type(text)!=str or not text.isascii() or len(text)>120:return 'format',None
    if text=='STOP':return 'stop',None
    if text.startswith('RAW '):
        raw=text[4:]
        if not raw or raw=='<STOP>' or ' '.join(raw.split())!=raw:return 'format',None
        edit=False
    else:
        if anchor is None:return 'unavailable',None
        orig,types=anchor;fields=list(orig)
        match=re.fullmatch(r'(SET|SUB|INS|DEL) ([1-9][0-9]?) (\S+)(?: ([A-Za-z0-9?:-]))?',text)
        if not match:return 'format',None
        op,j,x,new=match.groups();i=int(j)-1
        if i>=len(orig):return 'index',None
        k=orig[i];word=types[i] in ('text','suffix')
        if op=='SET':
            if word or new or not re.fullmatch('0|-?[1-9][0-9]{0,5}',x):return 'format',None
            fields[i]=x
        else:
            if not word or not re.fullmatch('[1-9][0-9]?',x) or (op=='DEL')!=(new is None):return 'format',None
            pos=int(x)-1
            if pos>=len(k)+int(op=='INS'):return 'index',None
            fields[i]=k[:pos]+(new or '')+k[pos+int(op!='INS'):]
            if not fields[i]:return 'domain',None
        raw=' '.join(fields);edit=True
    status,value=parse(f,None,raw,False,'flat')
    if status!='ok':return status,None
    tokens,tags=wire.describe(f,value)
    if ' '.join(tokens)!=raw or (edit and tags!=types):return 'domain',None
    if value in seen:return 'duplicate',None
    return ('edit' if edit else 'raw'),value

def inverse(anchor,observed):
    """Audit only: canonical instruction for a known input, never generate a new one."""
    after,tags=observed
    if anchor and tags==anchor[1]:
        before=anchor[0]
        diff=[(i,x,y) for i,(x,y) in enumerate(zip(before,after,strict=True),1) if x!=y]
        if len(diff)==1:
            i,x,y=diff[0]
            if tags[i-1] not in ('text','suffix'):return 'SET %d %s'%(i,y)
            if len(x)==len(y):
                edits=[(j,b) for j,(a,b) in enumerate(zip(x,y),1) if a!=b]
                if len(edits)==1:return 'SUB %d %d %s'%(i,*edits[0])
            if len(y)==len(x)+1:
                for j,b in enumerate(y):
                    if y[:j]+y[j+1:]==x:return 'INS %d %d %s'%(i,j+1,b)
            if len(x)==len(y)+1:
                for j in range(len(x)):
                    if x[:j]+x[j+1:]==y:return 'DEL %d %d'%(i,j+1)
    return 'RAW '+' '.join(after)
