"""No pool lookup, ratings or oracle output in the policy. Public text + committed action history."""
import re,ast
from guard99 import digest
from collections import Counter
FEATURES={
 'boundary':(r'bound|range|small|large|limit|maximum|minimum|edge|index|length|zero','near a legal limit or minimal size'),
 'equality':(r'equal|repeat|duplicate|same|distinct|unique|tie|match','tie, repetition or exact equality if legal'),
 'order':(r'first|last|order|sort|reverse|permut|sequence','change order or put the decisive element last'),
 'update':(r'change|update|count|loop|sum|calculat|iterat|operation|query|jump','a dependent update after a previous step'),
 'format':(r'string|format|case|print|digit|character','legal case or representation distinctions'),
 'parity':(r'even|odd|parity','odd versus even size or value'),
 'contrast':(r'.','small ordinary control differing from a previous input')}
def tasks(r,graph):
    choices=[]
    for i in r['cv']:
        text=r['checks'][i].lower()
        for k,(rx,description) in FEATURES.items():
            relevance=int(bool(re.search(rx,text)))
            problem=int(bool(re.search(rx,r['problem'].lower())))
            nodes=[(w*(1 if k in tags else .5),line) for line,tags,nb,w,_ in r['graph']
                  if graph and (k in tags or k in nb)]
            w,line=max(nodes,default=(0,None))
            if not (relevance or problem or nodes):continue
            priority=2*relevance+problem+(1+w if nodes else 0)-4*(k=='contrast')
            choices.append(dict(item=i+1,kind=k,probe=description,line=line,prior=priority))
    return choices

def choose(options,history,lead,feedback):
    used={(a['item'],a['kind']) for a in history}
    left=[o for o in options if (o['item'],o['kind']) not in used]
    if not left:return
    known=history if feedback else []
    solved={a['item'] for a in known if a['link']=='VIOLATION'}
    covered={i for a in known for i in a['event'].get('lines',[])}
    def rank(o):
        i,k=o['item'],o['kind']
        extra=bool(re.search(FEATURES[k][0],lead.lower())) and k!='contrast'
        # An executed line is not a verified behavior. Only small tie-breaking credit.
        return (int(i not in solved),int(bool(known) and known[-1]['link']=='UNATTRIBUTED_FAILURE' and k=='contrast'),
                o['prior']+1.25*extra+.25*(o['line'] is not None and o['line'] not in covered),
                digest([42,i,k]))
    return max(left,key=rank)

def link(item,state):
    if state=='PASS':return 'LOCAL_PASS'
    if state not in ('OUTPUT_MISMATCH','EXCEPTION'):return 'UNKNOWN'
    # A counterexample to an explicit universal output claim, not a proof of internal cause.
    t=' '.join(item.lower().split())
    if re.match(r'^(can|does|will|is) (the|this) (code|program|solution|algorithm) (correctly handle|capable of (correctly )?handling|handle) all (possible |valid |given )?(input (scenarios|values|cases)|inputs|test cases)\b',t):
        if not re.search(r'\bonly\b|complexity|efficien|time limit|memory|performance|optimi|given test cases|without (errors|exceptions)',t):
            return 'VIOLATION'
    return 'UNATTRIBUTED_FAILURE'

def describe(a,own=False):
    state=a['event']['state']
    d=dict(item=a['item'],attempted=a['kind'],status=state,scope=a['link'])
    if a['input'] is not None:d['input']=a['input']
    if state in ('OUTPUT_MISMATCH','EXCEPTION','PASS'):
        d.update(observed=a['event']['actual'][:90],required=a['event']['expected'][:90])
    if own:d['my_previous_proposal']=a['raw'][:100]
    return d
