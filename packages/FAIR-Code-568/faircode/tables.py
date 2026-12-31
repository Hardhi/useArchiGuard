"""Pure projection shared by dry-run, model generation and deterministic replay."""
from . import controller as ctl, r98

T5=('NO_ROUTING','CODEBERT_K1','CODEBERT_K5','LLAMA3_K1','LLAMA3_K5','HRSG_K1','HRSG_K5')
T6=('lexical','full','matched_without')
BUDGETS=(5,0,1)  # primary first; later views cannot affect it

def project(tok,tag,original,row,ask,emit):
    assert row['index']==tag['index'] and row['prompt']==tag['prompt_sha256']
    assert r98.dig(r98.ids(tok,original))==tag['encoded']
    def score(name,notes):
        message,n=ctl.render(tok,tag,original,notes)
        emit(name,message,dict(proposed=len(notes),visible=n))
    assert ('main' in row) != ('five' in row or 'six' in row)
    assert 'eight' not in row
    # NO_ROUTING is the single evaluator: one intact official prompt, no prior turns.
    if 'five' in row:
        assert set(row['five'])==set(T5)
        for name in T5:
            spans=row['five'][name]
            assert len(spans)<= (0 if name=='NO_ROUTING' else int(name[-1]))
            for lo,hi in spans:
                assert 1<=lo<=hi<=len(ctl.section(original,'Code').splitlines())
            score('T5/'+name, ['Inspect these one-based source line ranges: '+ctl.compact(spans)] if spans else [])
    traces={}
    def arm(name,spans,budgets):
        trace=ctl.explore(original,spans,lambda stage,msg,lim:ask(name,stage,msg,lim),
                          lambda s:len(r98.ids(tok,s)), max(budgets))
        traces[name]=trace
        for b in budgets:
            label=name if b==5 else 'T8/'+str(b)
            score(label,ctl.pointers(original,spans,trace,b))
    if 'six' in row:
        assert set(row['six'])==set(T6)
        for k in T6:arm('T6/'+k,row['six'][k],(5,))
    if 'main' in row:
        # Full is a direct reference to T3; there is no T8 review job.
        arm('T3',row['main'],BUDGETS if row['paper_a'] else (5,))
    return traces
