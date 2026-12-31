"""R108 GPU preparation. Only predeclared synthetic tests run here."""
from runner100 import *
import secure109 as box, domain109,review108
from interface99 import signature
from contract99 import eligible,expected
from guard99 import digest
from exec109 import safe_prefix
import targets105
MODULES=['targets105','flat107','review108','domain109','worker109','secure109','exec109',
         'domain109','interface99','contract99','guard99','domains99','policy100','gate109g1']
TESTS=[('1','PASS',[3,4],[3,6]),('0','PASS',[3,6],[3,4]),('-1','EXCEPTION',[3,4],[3,6])]
CODE='def f(x):\n y=x\n if y != 0:\n  return 2 // (y+1)\n else:\n  return 9\nprint(f(int(input())))'
def validate(events):
    assert len(events)==len(TESTS)
    for (x,st,want,avoid),pair in zip(TESTS,events):
        assert len(pair)==2 and pair[0]==pair[1]
        assert box.compare(x,'1' if x=='1' else '9',pair)==st
        assert want in pair[0]['edges'] and avoid not in pair[0]['edges']
        assert [7,2] not in pair[0]['edges']
        assert box.compare(x,'1',[pair[0],dict(pair[1],edges=[])])=='UNKNOWN'
    return True
def design():
    root=ROOT/'gate99g1'
    assert sha(root/'receipt.json')=='760d17544a91a9cd9d4c641fd4c57ff154bd1417119c5de0597e75a024f45cb0'
    p=read(root/'protocol.json');verify(root,dig(p))
    assert all(sha(ROOT/(k+'.py'))==h for k,h in p['code'].items())
    check=box.identity()
    assert all(check[k]==v for k,v in p['system'].items() if not k.endswith('worker99.py'))
    assert sha(ROOT/'domain109.py')=='8b5c8f0caef42ce02373ca33e078b2ad4179bea9b146ca85d509bc6e7a8baaab'
    return dict(code={k:sha(ROOT/(k+'.py')) for k in MODULES},data=RECEIPT,system=check,
        parent=sha(root/'receipt.json'),cpu_audit='1ddb28ab08fafb9966e4af7ae5742dcba12e29ec7fbaf6abec421387aed5a0b5',
        tests=TESTS,synthetic=6,model=0,candidates=0,paths='candidate-line edge in same frame, reset at exception, return and call')

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    os.nice(8);lease=lock('cpu.lock')
    m=sys.argv[1];o=ROOT/'gate109g1'
    assert m in ('check','run','verify') and shutil.disk_usage(ROOT).free>MINFREE+128*1024**2
    p=design();ph=dig(p)
    rows=[r for r in data()[0] if r['active'] and eligible(r)]
    assert len(rows)==109 and len({r['group'] for r in rows})==44
    assert len({eligible(r) for r in rows})==26 and targets105.test()
    if m=='check':print('CHECK',ph);return
    assert sys.argv[2]==ph
    if m=='run':
        assert not os.path.lexists(o) and thermal(GPU[1])[1]
        o.mkdir(mode=0o700);save(o/'protocol.json',p)
        try:
            events=[]
            for x,*_ in TESTS:
                events.append([box.once(dict(code=CODE,input=x+'\n',mode='stdin')) for _ in range(2)])
            save(o/'fixtures.json',events)
            assert validate(events)
            save(o/'summary.json',dict(oracle_families=26,programs=109,clusters=44,paired_fixtures=3))
            bind(o,ph,['protocol.json','fixtures.json','summary.json'],dict(calls=0,executions=0,synthetic=6))
        except BaseException as exc:
            save(o/'STOP.json',dict(error=type(exc).__name__));raise
    assert verify(o,ph)['cost']==dict(calls=0,executions=0,synthetic=6)
    assert validate(read(o/'fixtures.json'))
    print(m,sha(o/'receipt.json'))
if __name__=='__main__':main()
