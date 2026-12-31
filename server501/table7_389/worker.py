"""One restricted candidate per disposable namespace. Only JSON/typed literals out."""
import sys,ast,io,resource,typing,json,math,contextlib
def main():
    for k,v in dict(CPU=3,AS=512*1024**2,CORE=0,FSIZE=65536,NOFILE=48,NPROC=0).items():
        resource.setrlimit(getattr(resource,'RLIMIT_'+k),(v,v))
    pack=json.load(sys.stdin)
    sys.stdin=io.StringIO('')
    def valid(v,d=0):
        return d<8 and (type(v) in (bool,int,str,type(None)) or type(v)==float and math.isfinite(v) or type(v) in (list,tuple) and all(valid(x,d+1) for x in v))
    code=compile(pack['code'],'<candidate>','exec')
    buf=io.StringIO();rows=[]
    with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
        for x in pack['xs']:
            seen=set()
            def trace(f,k,v):
                if k=='line' and f.f_code.co_filename=='<candidate>':seen.add(f.f_lineno)
                return trace
            try:
                g={k:getattr(typing,k) for k in ('List','Tuple','Set','Dict','Optional')}
                g['__name__']='candidate'
                exec(code,g,g)
                a=ast.literal_eval(x)
                sys.settrace(trace)
                v=g[pack['fn']](*a)
                sys.settrace(None)
                assert valid(v) and len(repr(v))<=150 and seen
                rows.append([repr(v),sorted(seen)])
            except BaseException:
                sys.settrace(None)
                rows.append(None)
    print(json.dumps(rows,allow_nan=False))
if __name__=='__main__' and sys.flags.isolated and sys.argv[0]=='/worker.py':main()
