"""A callback starts a fresh network-isolated interpreter; no model-proposed code."""
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from checks import catalog, digest, strict, text_hash


def packet(row, test):
    return json.dumps(dict(code=row['code'], mode=test['mode'], input=test['input'],
                           case_id=row['case_id'], fact=row['fact_package_sha256'],
                           test_ref=test['test_ref']), sort_keys=True).encode()


def outcome(test, status, actual):
    if status=='EXCEPTION' and test['mode']=='assert' and actual in {
            'ZeroDivisionError','IndexError','KeyError','TypeError','ValueError','AssertionError','AttributeError','NameError'}:
        return 'EXCEPTION'
    if status!='RETURNED':
        return 'UNKNOWN'
    if test['mode']=='stdin':
        tokens = actual.split()
        if not tokens or not all(re.fullmatch(r'[+-]?[0-9]{1,80}', t) for t in tokens):
            return 'UNKNOWN'
        same = list(map(int,tokens)) == list(map(int,test['expected'].split()))
    else:
        try:
            same = ast.literal_eval(actual)==ast.literal_eval(test['expected'])
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return 'UNKNOWN'
    return 'PASS' if same else 'OUTPUT_MISMATCH'


def once(row, test):
    if test not in catalog(row)[0] or text_hash(row['code'])!=row['artifact_sha256']:
        raise ValueError('unbound execution input')
    pkg = packet(row,test)
    binding = hashlib.sha256(pkg).hexdigest()
    python = Path(sys.executable).resolve()
    if python.name!='python3.11' or python.parent.parent.name!='cpython-3.11.17-linux-x86_64-gnu':
        raise RuntimeError('unexpected sandbox interpreter')
    worker = Path(__file__).resolve().with_name('worker.py')
    cmd = ['/usr/bin/bwrap','--die-with-parent','--unshare-all','--new-session','--clearenv',
           '--cap-drop','ALL','--ro-bind',str(python.parent.parent),'/opt/python',
           '--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
           '--ro-bind',str(worker),'/worker.py','--dev','/dev','--dir','/work',
           '--chdir','/work','--setenv','LC_ALL','C.UTF-8','--',
           '/opt/python/bin/python3.11','-I','-S','-B','/worker.py']
    start=time.monotonic()
    result=dict(packet_sha256=binding, worker_status='UNKNOWN', actual='', lines=[],
                status='UNKNOWN', worker_confirmed=False, cause='NO_WORKER_RESULT')
    with tempfile.TemporaryFile() as out:
        try:
            p=subprocess.run(cmd,input=pkg,stdout=out,stderr=subprocess.DEVNULL,
                             env={'PATH':'/usr/bin:/bin'},timeout=4, cwd='/')
            if p.returncode>0:
                raise RuntimeError('sandbox nonzero exit; inspect infrastructure before proceeding')
            if p.returncode<0:
                result['cause']='SIGNAL_'+str(-p.returncode)
            else:
                out.seek(0)
                message = strict(out.read(65537))
                if (set(message)!={'packet_sha256','status','actual','lines'} or message['packet_sha256']!=binding
                        or not isinstance(message['actual'],str) or len(message['actual'])>4096
                        or not isinstance(message['lines'],list) or message['lines']!=sorted(set(message['lines']))
                        or any(type(i)!=int or not 1<=i<=len(row['code'].splitlines()) for i in message['lines'])):
                    raise RuntimeError('executor echo mismatch')
                state = outcome(test,message['status'],message['actual'])
                result.update(worker_status=message['status'],actual=message['actual'],lines=message['lines'],
                              status=state,worker_confirmed=True,cause='OK' if state!='UNKNOWN' else 'UNRESOLVED')
        except subprocess.TimeoutExpired:
            result['cause']='TIMEOUT'
    result.update(seconds=time.monotonic()-start,invocations=1)
    return result


def validate_pair(row, test, pair):
    if (len(pair)!=2 or test not in catalog(row)[0] or text_hash(row['code'])!=row['artifact_sha256']):
        raise ValueError('invalid pair or artifact')
    binding=hashlib.sha256(packet(row,test)).hexdigest()
    for r in pair:
        if (r['packet_sha256']!=binding or r['invocations']!=1 or
                r['status']!=outcome(test,r['worker_status'],r['actual'])):
            raise ValueError('result binding mismatch')
    a,b=pair
    if not all(r['worker_confirmed'] is True and r['cause']=='OK' and r['lines'] for r in pair):
        return 'UNKNOWN'
    if any(a[k]!=b[k] for k in ('worker_status','actual','status','lines')):
        return 'UNSTABLE'
    return a['status']
