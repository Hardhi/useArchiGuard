"""R344: new proposals only; replay frozen R340 lead and first test. No label access."""
from method340 import *
from stats340 import data340
import functools
R='776c8ce80d687c2312b0d1b602ca6a4cbe400c938a541cb915771cd04c3552b0'
def open_prior(rows):
    source,active,c=data340(R)
    cache={};prior={}
    for z,r in zip(source,rows,strict=True):
        assert z['pid']==r['pid'] and z['group']==r['group']
        if not r['fn']:continue
        prior[r['pid']]=z
        for h in z['arms'].values():
            for a in h:
                if 'event' not in a or a['event']['state']=='OUT_OF_DOMAIN':continue
                e=dict(a['event'],reused=False)
                packet,y=ex.box.compile_probe(r,a['input'])
                assert e['key']==dig([packet,y]) and e['expected']==y
                assert cache.setdefault(e['key'],e)==e
    assert len(cache)==519 and len(prior)==109
    return prior,cache
class Reuse:
    def __init__(self,proc,cache):self.proc=proc;self.cache=cache
    def run(self,r,x,commit):
        pkt=ex.box.compile_probe(r,x)
        if pkt and dig(list(pkt)) in self.cache:
            return dict(self.cache[dig(list(pkt))],reused=True,prior=R)
        return self.proc.run(r,x,commit)
class Unique(typed.Language):
    def raw_tokens(self,f,x):
        text=flat.encode(f,x);tokens=self.enc('RAW ')
        if f in ('reverse','strings','word','hello','insert','abba','qaq','clearDigits','minimizeStringValue','lucky','findLatestTime'):
            for ch in text:tokens+=self.enc(ch)
        else:
            for i,field in enumerate(text.split()):tokens+=self.enc((' ' if i else '')+field)
        return tokens
    def options(self,f,anchor,seen,edit_required):
        raw=self.grammar(f,None)
        excluded={self.raw_tokens(f,x) for x in seen}
        prefixes={z[:i] for z in excluded for i in range(len(z)+1)}
        trie={}
        def insert(tokens):
            b=trie
            for u in tokens:b=b.setdefault(u,{})
            b[128009]={}
        if anchor is not None:
            for v in typed.edits(f,anchor):
                ctx=(seen,typed.wire.describe(f,anchor))
                status,y=typed.edit.decode(v,False,ctx,f,typed.wire,typed.parse)
                if status=='edit':insert(self.enc(v))
        forced=edit_required and bool(trie)
        insert(self.enc('STOP'))
        @functools.lru_cache(200)
        def possible(prefix):
            # Legal RAW continuations are pruned if all possible completions are repeats.
            if forced or (prefix and prefix[0]!=self.enc('RAW ')[0]):return ()
            return tuple(a for a in raw(prefix) if
                (a==128009 and prefix not in excluded) or
                (a!=128009 and (prefix+(a,) not in prefixes or possible(prefix+(a,)))))
        def fn(prefix):
            b=trie
            for u in prefix:b=b.get(u,{})
            usable=sorted(set(b).union(possible(prefix)))
            assert usable
            return usable
        return fn,forced
def experiment(r,ask,proc,prior,language):
    f=r['fn']
    body=facts(r)
    lead=prior['lead'];out={}
    formatting='Use RAW followed by a space and the complete flat input: '+flat.describe(f)+' No explanation.\n'
    first=prior['arms']['contrast'][0]
    assert first['round']==1 and first['state'] in typed.edit.VALID and first['status']=='raw'
    for arm in ('unique','paired'):
        h=[first];out[arm]=h
        for j in range(2,6):
            valid=attested(h)
            success=[a for a in valid if a['state']=='PASS']
            bound={int(i) for a in valid for i in a['links']}
            unresolved=[i+1 for i in r['cv'] if i+1 not in bound]
            if success and not unresolved:break
            anchor=(success or valid or [{}])[-1].get('input')
            info=dict(body,lead_unverified=lead,verified_history=[view(a) for a in valid],pending=unresolved,
                      last_issue=h[-1]['state'] if h and h[-1]['state'] not in typed.edit.VALID else None)
            prompt='Independent Reviewer. Use one new legal test. A pass is local. '
            if arm in ('unique','paired'):
                prompt+=('Distinguish the intended behavior from the competing explanation. Change a boundary, order, equality, or multiplicity. '
                         'After a failure search for a closely matched passing control. After a pass try to falsify the pending claim. ')
                if anchor is not None:
                    info['anchor_fields']=list(typed.wire.describe(f,anchor)[0])
                    prompt+='You can instead edit the anchor with SET field integer, SUB field position char, INS field position char, or DEL field position. All indices start at 1. '
            seen=[a['input'] for a in h if a.get('input') is not None]
            paired=arm=='paired'
            mask,forced=language.options(f,anchor,seen,paired and j in (2,4))
            if paired:
                if forced:prompt+='For this turn isolate one factor with a single edit to the anchor; no RAW. '
                else:prompt+='Try a different input size, cardinality, or inversion if earlier values could not separate the hypotheses. Use RAW to change length or multiple fields. '
            prompt+='Do not repeat. STOP only if no useful test remains. '+('Respond only with the edit or STOP. Domain: '+flat.describe(f)+'\n' if forced else formatting)+stable(dump(info))
            raw=ask(arm+str(j),prompt,64,mask)
            a=submit(r,raw,h,anchor,proc,arm);assert a["status"]!="duplicate";h.append(a)
            if a['status']=='stop':break
    return dict(pid=r['pid'],group=r['group'],lead=lead,arms=out)
