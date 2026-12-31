"""Private synthetic microbenchmark. Only these constant expressions are executable.
The third expression is an independent specification, not provided in the model input.
"""
from itertools import product
import json, hashlib, os, sys, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def hashval(x):return hashlib.sha256(dump(x).encode()).hexdigest()
def save(p,x):
    with p.open('x',encoding='utf8') as f:
        f.write(dump(x)+'\n');f.flush();os.fsync(f.fileno())
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
X=[list(y) for n in range(1,5) for y in product((-1,0,1),repeat=n)]
B=[
('the number of nonnegative entries','sum(v>=0 for v in xs)','sum(v>0 for v in xs)','len(xs)-xs.count(-1)'),
('whether the total is at most zero','sum(xs)<=0','sum(xs)<0','xs.count(1)<=xs.count(-1)'),
('all nonpositive entries in their original order','[v for v in xs if v<=0]','[v for v in xs if v<0]','list(filter(lambda z:z!=1,xs))'),
('whether every entry is nonnegative','min(xs)>=0','min(xs)>0','-1 not in xs'),
('whether at least one entry is nonpositive','min(xs)<=0','min(xs)<0','xs.count(1)!=len(xs)'),
('the number of indices i with xs[i] no less than its immediate predecessor, for i from 1 onward','sum(a<=b for a,b in zip(xs,xs[1:]))','sum(a<b for a,b in zip(xs,xs[1:]))','len(xs)-1-sum(xs[i]<xs[i-1] for i in range(1,len(xs)))'),
('whether the number of ones is at least half the list length','2*xs.count(1)>=len(xs)','2*xs.count(1)>len(xs)','xs.count(1)>=xs.count(-1)+xs.count(0)'),
('the length of the longest prefix with nonnegative entries','next((i for i,v in enumerate(xs) if v<0),len(xs))','next((i for i,v in enumerate(xs) if v<=0),len(xs))','(xs+[-1]).index(-1)'),
('whether the largest minus the smallest entry is at most one','max(xs)-min(xs)<=1','max(xs)-min(xs)<1','not (1 in xs and -1 in xs)'),
('the indices i>0 of entries at least as large as the first entry (zero-based)','[i for i,v in enumerate(xs) if i and v>=xs[0]]','[i for i,v in enumerate(xs) if i and v>xs[0]]','[i for i in range(1,len(xs)) if not xs[i]<xs[0]]'),
('whether the list length is at least three','len(xs)>=3','len(xs)>3','bool(xs[2:])')]
M=[
('the number of occurrences of 1','xs.count(1)','int(1 in xs)','sum(v>0 for v in xs)'),
('the sum of all entries including repeats','sum(xs)','sum(set(xs))','xs.count(1)-xs.count(-1)'),
('the number of distinct values','len(set(xs))','len(xs)','sum(i in xs for i in [-1,0,1])'),
('the number of unordered equal-index-value pairs i<j, i.e. xs[i]==xs[j]','sum(xs.count(v)*(xs.count(v)-1)//2 for v in set(xs))','sum(xs.count(v)>1 for v in set(xs))','sum(xs[i]==xs[j] for j in range(len(xs)) for i in range(j))'),
('the highest frequency of any value','max(xs.count(v) for v in xs)','max(int(v in xs) for v in xs)','max([xs.count(-1),xs.count(0),xs.count(1)])'),
('all entries sorted ascending, preserving duplicates','sorted(xs)','sorted(set(xs))','[-1]*xs.count(-1)+[0]*xs.count(0)+[1]*xs.count(1)'),
('the number of entries whose value occurs exactly once','sum(xs.count(v)==1 for v in xs)','sum(v in xs for v in set(xs))','sum(xs.count(i)==1 for i in (-1,0,1))'),
('the number of values that occur more than once, counted once per value','sum(xs.count(v)>1 for v in set(xs))','sum(xs.count(v)>1 for v in xs)','len(set(xs))-sum(xs.count(i)==1 for i in (-1,0,1))'),
('whether there are at least two zeros','xs.count(0)>=2','int(0 in xs)>=2','len([x for x in xs if x==0])>1'),
('the total number of entries left after deleting one occurrence of each distinct value','len(xs)-len(set(xs))','len(xs)-len(xs)','sum(max(0,xs.count(i)-1) for i in (-1,0,1))'),
('the frequency of -1, 0 and 1 in that order as a list','[xs.count(v) for v in (-1,0,1)]','[int(v in xs) for v in (-1,0,1)]','[sum(x==k for x in xs) for k in range(-1,2)]')]
O=[
('the last index of a minimum (zero-based)','len(xs)-1-xs[::-1].index(min(xs))','xs.index(min(xs))','max(i for i,x in enumerate(xs) if x==min(xs))'),
('the input in descending order','sorted(xs,reverse=True)','sorted(xs,reverse=False)','[1]*xs.count(1)+[0]*xs.count(0)+[-1]*xs.count(-1)'),
('the first entry','xs[0]','xs[-1]','next(iter(xs))'),
('the index of the first maximum, counting from zero','xs.index(max(xs))','len(xs)-1-xs[::-1].index(max(xs))','min(i for i,x in enumerate(xs) if x==max(xs))'),
('the entries in reverse input order','xs[::-1]','xs[::1]','list(reversed(xs))'),
('the input rotated one place to the left','xs[1:]+xs[:1]','xs[-1:]+xs[:-1]','[xs[(i+1)%len(xs)] for i in range(len(xs))]'),
('the distinct values in order of first appearance','list(dict.fromkeys(xs))','sorted(dict.fromkeys(xs))','[v for i,v in enumerate(xs) if v not in xs[:i]]'),
('all nonzero entries in original order','[v for v in xs if v]','[v for v in sorted(xs) if v]','list(filter(bool,xs))'),
('a list of zero-based indices of maxima, in ascending order','[i for i in range(len(xs)) if xs[i]==max(xs)]','[i for i in reversed(range(len(xs))) if xs[i]==max(xs)]','[i for i,x in enumerate(xs) if x==max(xs)]'),
('the upper median after ascending sorting (index length//2)','sorted(xs)[len(xs)//2]','list(xs)[len(xs)//2]','next(v for v in (-1,0,1) if sum(x<=v for x in xs)>len(xs)//2)'),
('whether the input is nondecreasing','xs==sorted(xs)','xs==sorted(xs,reverse=True)','all(a<=b for a,b in zip(xs,xs[1:]))')]
FAMILIES={'boundary':B,'multiplicity':M,'ordering':O}
def code(expr,rewrite):
    name='result' if not rewrite else 'value'
    return f'def solve(xs):\n    {name} = {expr}\n    size = len(xs)\n    return {name}, size'
