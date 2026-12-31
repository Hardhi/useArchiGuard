"""Bounded independent development contracts extracted verbatim from propose73, contracts81, contracts83, contracts87. No model expectations."""
import itertools,math,ast,re,string,itertools as it
METHODS={
 'countSubarrays':('d28ffac4c602','[[positive ints], k>=1]'),
 'maximumJumps':('c456fbe2f492 223797bcd7f5 e61ffb7bdf01','[[ints, length>=2], target>=0]'),
 'maximumHappinessSum':('237d38572cfa dfd1f4bdba3b','[[positive ints], k between 1 and length]'),
 'numberOfGoodSubarraySplits':('1c24004246e1','[[binary ints]]'),
 'accountBalanceAfterPurchase':('9465783549a7 64981c3fcf03','[one integer 0..100]'),
 'minAbsoluteDifference':('85ad46828f7e 449fc13287f4','[[positive ints], x between 0 and length-1]'),
 'isArraySpecial':('e8ad589b831e','[[positive ints]]'),
 'medianOfUniquenessArray':('796870f68bf8','[[positive ints]]'),
 'maxSum':('da3ca2bf2daa cd8586ef782b','[[positive ints, length>=2]]'),
 'findMaximumScore':('131778c932b3','[[positive ints]]')}

def value(f,args):
    if type(args)!=list:return
    if f=='accountBalanceAfterPurchase':
        if len(args)==1 and type(args[0])==int and 0<=args[0]<=100:return 100-10*((args[0]+5)//10)
        return
    pair=f in ('countSubarrays','maximumJumps','maximumHappinessSum','minAbsoluteDifference')
    if len(args)!=1+pair or type(args[0])!=list:return
    a=args[0];n=len(a)
    if not 1<=n<=7 or any(type(x)!=int or abs(x)>99 for x in a):return
    if f not in ('numberOfGoodSubarraySplits','maximumJumps') and min(a)<=0:return
    if pair:
        k=args[1]
        if type(k)!=int or not 0<=k<=99:return
    if f=='countSubarrays' and k>0:return sum(a[u:v].count(max(a))>=k for u in range(n) for v in range(u+1,n+1))
    if f=='maximumHappinessSum' and 1<=k<=n:return max(sum(max(0,x-i) for i,x in enumerate(t)) for t in itertools.permutations(a,k))
    if f=='minAbsoluteDifference' and k<n:return min(abs(a[u]-a[v]) for u in range(n) for v in range(u+k,n))
    if f=='numberOfGoodSubarraySplits' and set(a)<={0,1}:
        ones=[i for i,v in enumerate(a) if v];return math.prod(v-u for u,v in zip(ones,ones[1:])) if ones else 0
    if f=='maxSum' and n>=2:return max((x+y for x,y in itertools.combinations(a,2) if max(str(x))==max(str(y))),default=-1)
    if f=='isArraySpecial':return all((x+y)%2==1 for x,y in zip(a,a[1:]))
    if f=='medianOfUniquenessArray':
        vals=sorted(len(set(a[u:v])) for u in range(n) for v in range(u+1,n+1))
        return vals[(len(vals)-1)//2]
    if f=='maximumJumps' and n>=2 or f=='findMaximumScore':
        best=[0]+[-1]*(n-1)
        for v in range(1,n):
            for u in range(v):
                if best[u]<0:continue
                if f=='maximumJumps':
                    if abs(a[v]-a[u])<=k:best[v]=max(best[v],best[u]+1)
                else:best[v]=max(best[v],best[u]+(v-u)*a[u])
        return best[-1]

STD_MAPPING=dict(zip("1bae5ecf30b0 4e81f8b534ab 104b63c204f3 89555bca3748 872a7fe7f099 67e095ce1b8c 20b92dd512ce df9ac4975c8e 6c6dd482f7b7 4688ee976e2b afde24d5ef39 f2db38be158f a4cef89c539b 2e17919135dd 99d42d01ff6e 731b14ada8c7 2f9d99a703ec".split(),
 "reverse games lucky paintings cards solitaire strings socks pins digits ring plates insert qaq hello abba word".split()))
FUN=dict(zip("88bb5f5a308f c15487f404c6 2002c4e5a080 09e59beefe37 609da664c3a3 8769c4f6d566 bda7144991b8 d61ce3e61ed1 0fa41d7a75f7 b6adaaaf8208".split(),
 "shortestDistanceAfterQueries minimizeStringValue minGroupsForValidAssignment maximumSumSubsequence minNumberOfSeconds minSizeSubarray maxBalancedSubsequenceSum maximumOr minDamage maxPossibleScore".split()))
for hs,f in [("1972efae3997 10c56c4c3845 0f3702b0f101 99c6e78e6427 34e855097ca9 cb93ebda165a","numberOfPowerfulInt"),("466b091769bb 5612df944c7c f86ff2eb1b0d","clearDigits"),("2b5f84af2b44 870a591a26c5 0793d4fa916c e52ac4f06cf5","findLatestTime"),("6f131cbc42a9 eb49c404ff0d","minimizeStringValue")]:
 for h in hs.split():FUN[h]=f

def new_args(f,x):
    if f=="triangle":
        if len(x)==3 and all(type(i)==int and -10<=i<=10 for i in x):
            a,b,c0=sorted(x)
            return a>0 and a+b>c0
    elif f=="minimizeStringValue":
        if len(x)==1 and isinstance(x[0],str) and re.fullmatch("[a-z?]{1,16}",x[0]) and x[0].count("?")<=2:
            def options():
                for chars in it.product(string.ascii_lowercase,repeat=x[0].count("?")):
                    q=iter(chars);s="".join(next(q) if z=="?" else z for z in x[0])
                    yield sum(n*(n-1)//2 for n in Counter(s).values()),s
            return min(options())[1]
    elif f in METHODS:return value(f,x)
    elif f in ("qaq","hello","abba","word","insert") and len(x)==1 and type(x[0])==str:
        s=x[0]
        if not re.fullmatch("[A-Za-z]{1,20}",s):return
        if f=="qaq" and s.isupper():return sum("".join(p)=="QAQ" for p in it.combinations(s,3))
        if f=="hello" and s.islower():return "YES" if re.search("h.*e.*l.*l.*o",s) else "NO"
        if f=="abba" and s.isupper():return "YES" if re.search("AB.*BA|BA.*AB",s) else "NO"
        if f=="word":return s.upper() if sum(ch.isupper() for ch in s)*2>len(s) else s.lower()
        if f=="insert" and s.islower():return len({s[:i]+ch+s[i:] for i in range(len(s)+1) for ch in string.ascii_lowercase})

"""Bounded additional VR development input contracts. No reference solution access."""
import re
from collections import Counter,deque
from itertools import permutations

SCHEMAS={
    "findLatestTime":"HH:MM with digits or ?; some time from 00:00 through 11:59 must match.",
    "clearDigits":"One word of 1..20 lowercase letters and digits. Every digit must have a removable letter on its left.",
    "numberOfPowerfulInt":"Four space-separated fields: start finish limit suffix. 1<=start<=finish<=9999, 1<=limit<=9; suffix is positive without leading zeros, no digit above limit, at most as many digits as finish.",
    "reverse":"Two lowercase words of length 1..16 separated by one space.",
    "strings":"Two English alphabetic strings of equal length 1..16, separated by a space.",
    "lucky":"One word of 1..9 digits from 4 and 7 only.",
    "cards":"1..7 distinct integers between 1 and 999 separated by spaces, omit count.",
    "paintings":"1..7 integers between 1 and 999 separated by spaces, omit count.",
    "minGroupsForValidAssignment":"1..10 integers between 1 and 99 separated by spaces, omit count.",
    "shortestDistanceAfterQueries":"n and one to four unique pairs of endpoints u v, all space-separated; 3<=n<=12, 0<=u<u+1<v<n."
}
STD={'reverse','strings','lucky','cards','paintings'}
EXAMPLES={'findLatestTime':'?1:5?', 'clearDigits':'ab1c2','numberOfPowerfulInt':'2 99 2 2',
          'reverse':'abba abba','strings':'Ab aB','lucky':'77','cards':'6 1 4 5',
          'paintings':'3 4 3 5','minGroupsForValidAssignment':'1 2 2 1 2',
          'shortestDistanceAfterQueries':'5 1 4 0 3'}


def parse(f,raw):
    if f not in SCHEMAS or not isinstance(raw,str) or not raw.isascii() or not 1<=len(raw)<=100:
        return None
    if not re.fullmatch('[0-9a-zA-Z ?:]+',raw):
        return None
    t=raw.split()
    if not t:return None
    if f=='findLatestTime':
        if not re.fullmatch('[0-9?]{2}:[0-9?]{2}',raw):return None
        for minute in range(719,-1,-1):
            clock='%02d:%02d'%divmod(minute,60)
            if all(a=='?' or a==b for a,b in zip(raw,clock)):
                return [raw],clock
        return None
    if f=='clearDigits':
        if not re.fullmatch('[a-z0-9]{1,20}',raw):return None
        buf=[]
        for x in raw:
            if x.isdigit():
                if not buf:return None
                buf.pop()
            else:buf.append(x)
        return [raw],''.join(buf)
    if f=='reverse':
        if len(t)!=2 or not all(re.fullmatch('[a-z]{1,16}',x) for x in t):return None
        return '\n'.join(t)+'\n',('YES' if t[0]==t[1][::-1] else 'NO')
    if f=='strings':
        if len(t)!=2 or len(t[0])!=len(t[1]) or not all(re.fullmatch('[a-zA-Z]{1,16}',x) for x in t):return None
        x,y=(w.lower() for w in t)
        return '\n'.join(t)+'\n',str(int(x>y)-int(x<y))
    if f=='lucky':
        if not re.fullmatch('[47]{1,9}',raw):return None
        rank=0
        for d in raw:rank=rank*2+(1 if d=='4' else 2)
        return raw+'\n',str(rank)
    if not all(re.fullmatch('0|[1-9][0-9]{0,3}',w) for w in t):return None
    v=list(map(int,t))
    if f=='numberOfPowerfulInt':
        if len(t)!=4:return None
        lo,hi,lim,s=v;end=t[-1]
        if not (1<=lo<=hi<=9999 and 1<=lim<=9 and s>=1 and len(end)<=len(str(hi)) and int(max(end))<=lim):return None
        step=10**len(end)
        return [lo,hi,lim,end],sum(max(str(i))<=str(lim) for i in range(s,hi+1,step) if i>=lo)
    if f in ('paintings','cards'):
        if len(v)>7 or min(v)<1 or max(v)>999:return None
        x=str(len(v))+'\n'+' '.join(t)+'\n'
        if f=='paintings':
            return x,str(max(sum(a<b for a,b in zip(p,p[1:])) for p in permutations(v)))
        if len(v)!=len(set(v)):return None
        queue=deque(v);points=[0,0]
        for i in range(len(v)):
            points[i%2]+=queue.popleft() if queue[0]>queue[-1] else queue.pop()
        return x,'%s %s'%tuple(points)
    if f=='minGroupsForValidAssignment':
        if len(v)>10 or not 1<=min(v)<=max(v)<=99:return None
        counts=list(Counter(v).values())
        for width in range(min(counts),0,-1):
            sizes=[(c+width)//(width+1) for c in counts]
            if all(s*width<=c for s,c in zip(sizes,counts)):return [v],sum(sizes)
    if f=='shortestDistanceAfterQueries':
        if len(v) not in (3,5,7,9) or not 3<=v[0]<=12:return None
        n=v[0];qs=list(zip(v[1::2],v[2::2]))
        if len(qs)!=len(set(qs)) or any(not 0<=i<i+1<j<n for i,j in qs):return None
        edges=[[i+1] for i in range(n-1)]+[[]];dist=[]
        for u,w in qs:
            edges[u].append(w)
            seen={0};todo=deque([(0,0)])
            while todo:
                i,d=todo.popleft()
                if i==n-1:
                    dist.append(d);break
                for j in edges[i]:
                    if j not in seen:seen.add(j);todo.append((j,d+1))
        return [n,[list(p) for p in qs]],dist
    return None

def wire(f,args):
    if f in STD:
        return ' '.join(args.split()[int(f in ('paintings','cards')):])
    if f=='shortestDistanceAfterQueries':
        return ' '.join(map(str,[args[0]]+[n for xy in args[1] for n in xy]))
    if f=='minGroupsForValidAssignment':
        return ' '.join(map(str,args[0]))
    return ' '.join(map(str,args))


def selftest():
    bad=('12:00','a12','1 11 2 03','a B','aaa aa','4748','1 1','0','100','5 0 1')
    for f,v in zip(SCHEMAS,bad):
        assert parse(f,v) is None,(f,v)
        assert parse(f,'NOT A TEST; 3') is None
        x,y=parse(f,EXAMPLES[f])
        assert wire(f,x)==EXAMPLES[f]
    assert parse('shortestDistanceAfterQueries','5 2 4 0 2 0 4')[1]==[3,2,1]
    assert parse('findLatestTime','?9:??')[1]=='09:59'
    assert parse('numberOfPowerfulInt','1 6000 4 124')[1]==5
    assert parse('clearDigits','cb34')[1]==''
    assert parse('cards','5 7 6 4')[1]=='11 11'
    assert parse('paintings','200 100 100 200')[1]=='2'
    assert parse('minGroupsForValidAssignment','3 2 3 2 3')[1]==2
    assert parse('reverse','code edoc')[1]=='YES'
    assert parse('strings','aaa aaA')[1]=='0'
    assert parse('lucky','77')[1]=='6'
    return len(SCHEMAS)

if __name__=='__main__':print(selftest())
