"""R381: retention only, with the original Lead token budget and downstream prompt."""
from method375 import experiment as original_review
from method372 import *
import salvage380
def salvage(s):
    # Ignore the preamble where an explicit section exists. Discard incomplete final sentences.
    m=re.search(r'(?i)\*\*specification behavior',s)
    if m:s=s[m.start():]
    ends=[a.end() for a in re.finditer(r'[.!?](?=\s)',s)]
    if not ends:return ''
    s=s[:ends[-1]].strip()
    if s.count('**')%2 or '\ufffd' in s:return ''
    return s
def experiment(r,ask,proc,language,base,raw):
    if base['hypothesis'] or not salvage(raw):
        return dict(pid=r['pid'],group=r['group'],hypothesis=base['hypothesis'],lead_status='intact' if base['hypothesis'] else 'abstain',
                    arms=dict(deep=base['arms']['deep']),replay=True)
    def fixed(role,q,limit,mask):
        if role=='hypothesis_short':
            assert mask is None and limit==128
            return salvage(raw),'prefix'
        return ask(role,q,limit,mask)
    z=original_review(r,fixed,proc,language)
    return dict(z,replay=False)
