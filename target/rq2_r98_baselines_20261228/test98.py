"""Synthetic generation only; test interruption within a debate, recovery and tamper rejection."""
import os,torch,tempfile,shutil,json
from pathlib import Path
from unittest.mock import patch
import run98 as r

def rejected(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('accepted tamper')

def test():
    # Test the actual device state serializer without loading model weights.
    r.n.g.idle()
    torch.manual_seed(42);initial=r.rng()
    expected=torch.rand(20,device='cuda');torch.rand(77,device='cuda');r.restore(initial)
    assert torch.equal(expected,torch.rand(20,device='cuda'))
    assert r.n.GPU==os.environ['CUDA_VISIBLE_DEVICES']
    t,rows,cfg=r.a.setup();rows=rows[:2]
    methods={r.N:dict(cfg,max_input_tokens=sum(p['input_tokens'] for p,q in rows))}
    for arm in r.a.ARMS:methods[arm]=r.a.config(arm,cfg)
    doc=dict(methods=methods,max_calls=34);ph=r.digest(doc);calls=[]
    def synthetic(model,msg,tag):
        # Invalid debate votes force all three rounds. Draft limits are tested as well.
        if type(tag)==int:seq=[55]*tag
        else:seq=[int(torch.randint(1000,10000,(1,),device='cuda').item()),128009]
        calls.append(len(seq))
        return dict(ids=seq,output_tokens=len(seq),generated=t.decode(seq,skip_special_tokens=True),
                    eos=seq[-1]==128009,elapsed=0.)
    with tempfile.TemporaryDirectory(dir=r.D,prefix='synthetic_') as tmp,patch.object(r.n,'generate',synthetic),patch.object(r.a,'draft',synthetic):
        root=Path(tmp)/'first';r.newroot(root,ph)
        original=r.replay(root,t,rows,doc,'run',True)
        assert len(calls)==34 and original==r.replay(root,t,rows,doc,'verify')
        torch.manual_seed(42)
        expected_ids=[torch.randint(1000,10000,(1,),device='cuda').item() for _ in rows]
        actual=[json.loads(l)['event']['ids'][0] for l in (root/r.N/'ledger.jsonl').read_text().splitlines()[1::2]]
        assert actual==expected_ids
        def copy(name):
            dest=Path(tmp)/name;shutil.copytree(root,dest);return dest
        d=copy('paused')
        for k in r.ARMS:
            for name,count in (('ledger',8 if k=='MAD' else 2*len([1] if k==r.N else [1,2,3])),('predictions',0 if k=='MAD' else 1)):
                f=d/k/(name+'.jsonl');b=f.read_bytes().splitlines(keepends=True)
                with f.open('r+b') as w:w.truncate(sum(map(len,b[:count])))
        pre=r.replay(d,t,rows,doc,'prefix');assert pre['steps']==11
        bad=Path(tmp)/'dangling';shutil.copytree(d,bad)
        with (bad/'MAD/ledger.jsonl').open('ab') as f:f.write((root/'MAD/ledger.jsonl').read_bytes().splitlines(keepends=True)[8])
        rejected(lambda:r.replay(bad,t,rows,doc,'prefix'))
        broken=copy('broken');p=broken/r.N/'ledger.jsonl'
        data=p.read_text().replace('"elapsed":0.0','"elapsed":0.1',1);p.write_text(data)
        rejected(lambda:r.replay(broken,t,rows,doc,'prefix'))
        gap=copy('gap');p=gap/'CheckEval/ledger.jsonl'
        with p.open('r+b') as f:f.truncate(0)
        rejected(lambda:r.replay(gap,t,rows,doc,'prefix'))
        assert len(calls)==34
        torch.manual_seed(777);calls.clear()
        assert r.replay(d,t,rows,doc,'run',True)==original and len(calls)==23
        assert r.replay(d,t,rows,doc,'verify')==original
        assert all(r.sha(f)==r.sha(d/f.relative_to(root)) for f in root.rglob('*.jsonl'))
        print('PASS rng-isolation cuda-restore exact-resume 11+23=34 dangling tamper gap; zero model calls, no targets')
if __name__=='__main__':test()
