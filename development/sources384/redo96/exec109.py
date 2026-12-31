"""Deterministic stream of double runs. Commit before execution, never retry an outstanding intent."""
from runner96 import *
import secure109 as box
class Proc:
    def __init__(self,j,limit):
        self.j=j;self.limit=limit;self.seen={};self.count=0;self.handles={}
    def stream(self):
        part=Path(self.j.j.f.name).parent
        if part not in self.handles:
            self.handles[part]=(part/'verified.jsonl').open('x' if self.j.j.live else 'r')
        return self.handles[part]
    def run(self,r,x,commit):
        pair=[];p=box.compile_probe(r,x)
        if p is None:return dict(state='OUT_OF_DOMAIN')
        packet,y=p;key=dig([packet,y])
        if key in self.seen:return dict(self.seen[key],reused=True)
        stream=self.stream()
        for i in range(2):
            tag=dict(key=key,commit=commit,ordinal=self.count,replica=i,
                     model_ordinal=self.j.cost['calls']-1)
            assert self.count<self.limit
            intent=dict(tag,status='intent')
            if self.j.j.live:
                log(stream,intent)
                result=box.once(packet)
                log(stream,dict(tag,status='done',result=result))
            else:
                assert json.loads(next(stream))==intent
                row=json.loads(next(stream));result=row.pop('result')
                assert row==dict(tag,status='done')
            assert result['packet_sha256']==hashlib.sha256(json.dumps(packet,sort_keys=True).encode()).hexdigest()
            pair.append(result);self.count+=1
        state=box.compare(x,y,pair)
        v=dict(state=state,key=key,actual=pair[0].get('actual','') if state!='UNKNOWN' else '',
               expected=y,edges=pair[0].get('edges',[]) if state!='UNKNOWN' else [],lines=pair[0].get('lines',[]) if state!='UNKNOWN' else [],reused=False)
        self.seen[key]=v
        return v
    def finish(self):
        for part,h in self.handles.items():
            if h.mode=='r':assert next(h,None) is None
            h.close()
        assert self.count==len(self.seen)*2
        for part in self.j.parts:
            if (part/'verified.jsonl').exists():assert part in self.handles
        return self.count

def safe_prefix(out):
    # Do not call the model while a prior probe is unresolved, including after an interrupted pair.
    n=0
    for f in sorted(out.glob('part_*/verified.jsonl')):
        with f.open() as h:
            for row in h:
                assert row.endswith('\n')
                a=json.loads(row);b=json.loads(next(h))
                assert a.pop('status')=='intent' and b.pop('status')=='done' and 'result' in b
                b.pop('result');assert a==b and a['ordinal']==n and a['replica']==n%2
                n+=1
        assert n%2==0
    return n
