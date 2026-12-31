"""Rebuild the private code-only research bundle from pinned sources. Never package raw data or admissions."""
from pathlib import Path
import sys,hashlib,json,zipfile,ast
N=Path(__file__).resolve().parent
P=N.parent
BASE=P/'FAIRCode_v1_rc1'
RESEARCH=BASE/'reference/enhanced'
HRSG=BASE/'reference/hrsg'
def sha(data):return hashlib.sha256(data).hexdigest()
def collect():
    files={}
    for plan in sorted(N.glob('*.plan.json')):
        v=json.loads(plan.read_bytes())
        if isinstance(v['code'],dict):
            for name,h in v['code'].items():
                assert name.endswith('.py') and not Path(name).is_absolute() and '..' not in Path(name).parts
                paths=[RESEARCH/name,P/name]
                if name=='enhanced364/r98.py':paths.append(BASE/'faircode/r98.py')
                data=next((p.read_bytes() for p in paths if p.is_file() and sha(p.read_bytes())==h),None)
                assert data is not None,name
                assert files.setdefault(name,data)==data
        else:
            num=plan.name[6:9]
            sources=[N/('build'+num+'.py'),N/('routing'+num+'.py'),HRSG/'hrsg_paper333/rank333.py',next((HRSG/'runtime').glob('v148a*.py'))]
            for f,h in zip(sources,v['code'],strict=True):
                payload=f.read_bytes()
                assert sha(payload)==h,(f.name,h)
                files['hrsg_paper333/rank333.py' if f.name=='rank333.py' else 'enhanced364/'+f.name]=payload
        files['enhanced364/'+plan.name]=plan.read_bytes()
    for p in N.glob('*.py'):
        assert files.setdefault('enhanced364/'+p.name,p.read_bytes())==p.read_bytes()
    files['enhanced364/r98.py']=(BASE/'faircode/r98.py').read_bytes()
    for p in RESEARCH.rglob('*.py'):
        files.setdefault(p.relative_to(RESEARCH).as_posix(),p.read_bytes())
    for p in (BASE/'inference',HRSG):
        for f in p.rglob('*.py'):files['v76/'+f.relative_to(BASE).as_posix()]=f.read_bytes()
    for n,a in files.items():
        if n.endswith('.py'):ast.parse(a,n)
    return files

def main():
    files=collect()
    print('Source checks passed',len(files))
    if sys.argv[1:]==['check']:return
    assert sys.argv[1:]==['archive']
    files['README.md']=(N/'四项验证_R384.md').read_bytes()
    files['R364-373.md']=(N/'研发结果.md').read_bytes()
    hashes=''.join(sha(data)+'  '+n+'\n' for n,data in sorted(files.items()))
    files['SHA256SUMS']=hashes.encode()
    dest=P/'FAIRCode_R347_R350_R384_dev_sources.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in sorted(files.items()):z.writestr(n,b)
    with zipfile.ZipFile(dest) as z:
        assert set(z.namelist())==set(files) and not z.testzip()
        assert all(z.read(n)==v for n,v in files.items())
    print(dest.name,len(files),sha(dest.read_bytes()))
if __name__=='__main__':main()
