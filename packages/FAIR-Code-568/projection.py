from faircode import tables

def project(tok,t,q,m,ask,emit):
    if "main" not in m:return tables.project(tok,t,q,m,ask,emit)
    # Only the ledger names change; T3 is the internal full-depth alias in RC1.
    def draft(arm,step,msg,lim):
        assert arm=='T3' and lim==128
        return ask('T8/5',step,msg,lim)
    def score(name,msg,meta):
        assert name in ('T3','T8/0','T8/1')
        return emit('T8/5' if name=='T3' else name,msg,meta)
    traces=tables.project(tok,t,q,m,draft,score)
    assert set(traces)=={'T3'}
    return {'T8/5':traces['T3']}
