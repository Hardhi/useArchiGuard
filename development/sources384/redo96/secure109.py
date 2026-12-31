"""Development only. Reuse the prior isolated worker, on a minimal system Python 3.8 mount.
The parent sends no expected outputs, labels, environment variables or file descriptors.
"""
import os,json,subprocess,tempfile,time,hashlib,sys
from pathlib import Path
from guard99 import digest,strict,safety
from contract99 import eligible,expected,equivalent,cx
B=Path(__file__).resolve().parent
WORKER=B/'worker109.py'
def identity():
    return {str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            (WORKER,'/usr/bin/python3.8','/usr/bin/bwrap')}
def once(packet):
    data=json.dumps(packet,sort_keys=True).encode()
    tag=hashlib.sha256(data).hexdigest()
    cmd=['/usr/bin/bwrap','--unshare-all','--new-session','--die-with-parent','--cap-drop','ALL']
    for p in ['/usr/bin/python3.8','/usr/lib/python3.8','/lib','/lib64']:
        cmd+=['--ro-bind',p,p]
    cmd+=['--ro-bind',str(WORKER),'/worker.py','--dev','/dev','--dir','/work','--chdir','/work',
         '--setenv','LC_ALL','C.UTF-8','--','/usr/bin/python3.8','-I','-S','-B','/worker.py']
    with tempfile.TemporaryFile(dir=B) as fp:
        try:
            rc=subprocess.run(cmd,input=data,env={},cwd='/',close_fds=True,timeout=4,
                              stdout=fp,stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:return dict(packet_sha256=tag,status='TIMEOUT')
        if rc<0:return dict(packet_sha256=tag,status='SIGNAL')
        if rc:raise RuntimeError('sandbox unavailable')
        fp.seek(0);v=strict(fp.read(65537))
        assert set(v)=={'packet_sha256','actual','lines','edges','status'} and v['packet_sha256']==tag
        assert v['status'] in ('RETURNED','EXCEPTION','UNKNOWN') and type(v['actual'])==str and len(v['actual'])<=4096
        assert v['lines']==sorted(set(v['lines'])) and all(type(i)==int and 1<=i<=len(packet['code'].splitlines()) for i in v['lines'])
        assert type(v['edges'])==list and len(v['edges'])<=1024
        assert all(type(e)==list and len(e)==2 and all(type(n)==int and n in v['lines'] for n in e) for e in v['edges'])
        assert v['edges']==[list(e) for e in sorted(set(map(tuple,v['edges'])))]
        return v

def compile_probe(r,x):
    f=eligible(r)
    y=expected(f,x)
    if y is None:return
    mode='stdin' if f in cx.STD_MAPPING.values() else 'solution'
    assert not safety(r['answer'],mode) and (mode=='stdin')==(type(x)==str)
    return dict(case=r['pid'],mode=mode,code=r['answer'],input=x),y

def compare(x,y,pair):
    a,b=pair
    if a!=b or not a.get('lines') or a['status'] not in ('RETURNED','EXCEPTION'):return 'UNKNOWN'
    if a['status']=='EXCEPTION':return 'EXCEPTION'
    return 'PASS' if equivalent(x,y,a['actual']) else 'OUTPUT_MISMATCH'

def sandboxcheck():
    # Fixed synthetic fixture only. No submissions, no model.
    for q,v in [(dict(code='print(int(input()) + 1)',input='2\n',mode='stdin'),'3'),
                (dict(code='class Solution:\n def tmp(self,a): return a+1',input=['tmp','[4]'],mode='solution'),'5')]:
        pair=[once(q),once(q)]
        assert compare(q['input'],v,pair)=='PASS'
        assert compare(q['input'],'9',pair)=='OUTPUT_MISMATCH'
        assert compare(q['input'],v,[pair[0],dict(pair[1],lines=[])])=='UNKNOWN'
    return 4
