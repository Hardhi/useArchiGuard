"""Python 3.10 compatibility: streaming SHA256 via the already pinned 501 utility."""
from pathlib import Path
import os,sys
import check as c
from check import hw,sha,ledger,rc,W,safe,OUT,save
assert sys.version_info[:2]==(3,10)
assert sha(hw.D/'common91.py')=='7fb83e81ebee31dba43749ccc560ab00b9724074bad189f90bcfc4329f8e79d4'
assert sha(W/'check.py')=='329abb16c44564d5bfa9027d5bc0a9caba82b55a83190352ec81669b62536cc8'
rc.sha=ledger.sha=sha
if __name__=='__main__':
    assert sys.argv[1:]==['pre'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    lease=hw.lock('paper363/check.lock')
    assert not OUT.exists() and not (W/'control.json').exists()
    rows,pack=c.inputs();print('BOUND',len(rows))
    res=c.test(rows,pack);safe()
    save(W/'control.json',dict(res,compat=sha(Path(__file__))))
    print('CHECKED',res,sha(W/'control.json'))
