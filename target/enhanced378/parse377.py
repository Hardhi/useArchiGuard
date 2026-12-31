"""Blind response diagnostics only. Upstream coarse extraction, including lowercase fallback and odd boundary values."""
import re,math
UPSTREAM='95a2b54606bf899a91704c19f82444ba16ebc61b9f889fd03be4f6c426702e7d'
def coarse(text):
    matches=list(re.finditer(r'Score:[\s\S]*?(\d+)',text))
    n=int(matches[-1][1]) if matches else 0
    kind='comprehensive' if matches and re.search(r'(?i)\bcomprehensive\s+$',text[:matches[-1].start()]) else 'other'
    if 10<n<20:n=10
    elif 20<n<=100:n=int(n/10)
    elif n>100:n=int(n/10**(int(math.log10(n))-1))
    if not n:
        kind='fallback'
        suffix=text[text.find('comprehensive score')+len('comprehensive score'):]
        m=re.search(r'\d+',suffix)
        n=int(m[0]) if m else 0
        if 20<n<=100:n=int(n/10)
        elif n>100:n=int(n/10**int(math.log10(n)))
    return n,kind
def selftest():
    for t,n in [('Score: 3\nComprehensive Score: 10',10),('Score: 15',10),('Score: 20',20),('Score: 99',9),('Score: 133',13),
                ('score: 8',0),('comprehensive score: 81',8),('Score: 5\ncomprehensive score: 9',5),
                ('Score: 0\ncomprehensive score: 222',2),('Score: 7.9',7)]:
        assert coarse(t)[0]==n
    return True
