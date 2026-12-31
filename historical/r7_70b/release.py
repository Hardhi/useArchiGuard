"""Rebuild a public projection of the archived 70B R7 comparison; never run inference."""
from pathlib import Path
from collections import Counter
import sys, gzip, json, hashlib, re
root=Path(__file__).resolve().parent
raw_hash='878e7e3701e41e655dde921ec7daa709aa6f61d40a7d48127dcc941c4fd20c9a'
file=root/'paired_changes.json.gz'
mask='[field withheld from public copy]'
pattern=re.compile(r'password\s*[:=]|BEGIN.{0,32}PRIVATE KEY|/home/|\b[A-Z]:[/\\]|/Users/|github_pat_|ghp_|sk-[A-Za-z0-9]{14}|bearer |ssh-ed25519|@|https?://|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b|\b(?:api[_ -]?key|secret|token)\s*[:=]',re.I)
def validate(records):
    count=Counter()
    seen=set()
    for row in records:
        key=(tuple(row['key']),row['setting'])
        assert key not in seen
        seen.add(key)
        t=row['target']
        assert row['absolute_error_delta']==abs(row['system_score']-t)-abs(row['baseline_score']-t)
        count[row['setting']]+=1
        for k in ('baseline_reasoning','system_reasoning','checklist'):
            if row[k]==mask:count['masked_fields']+=1
    assert len(records)==33315 and count['CoT']==16642 and count['Direct']==16673
    print('R7 paired rows:',len(records),dict(count))
assert __debug__
if len(sys.argv)==2:
    raw=Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==raw_hash
    data=json.loads(raw)
    for r in data:
        for k in ('baseline_reasoning','system_reasoning','checklist'):
            if pattern.search(str(r[k])):r[k]=mask
    validate(data)
    with gzip.GzipFile(str(file),'xb',mtime=0,compresslevel=6) as f:
        f.write(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
with gzip.open(file,'rb') as f:
    published=json.load(f)
validate(published)
def check_fields(obj):
    # Match decoded fields: an escaped newline after "A:" isn't a drive path.
    if isinstance(obj,dict):
        for k,v in obj.items():
            assert not pattern.search(k)
            check_fields(v)
    elif isinstance(obj,list):
        for v in obj:check_fields(v)
    elif isinstance(obj,str):
        assert not pattern.search(obj)
check_fields(published)
