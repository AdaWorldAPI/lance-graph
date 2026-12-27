"""S1: horizon by the shape of the sources. Refinement: a state is the answers after every set of <= h withdrawals."""
import numpy as np, sys, random
from collections import Counter
def setup(n):
    E=[(u,v) for u in range(n) for v in range(1,n) if u!=v]; m=len(E); G=np.arange(1<<m,dtype=np.int64); L=np.ones(1<<m,np.int64)
    for _ in range(n-1):
        for i,(u,v) in enumerate(E): L|=((G>>i)&(L>>u)&1)<<v
    return E,G,np.unique(L,return_inverse=True)[1]
def horizon(G,s,blocks,rng):
    """states at h+1 = own state plus the state of every one-event successor; stops when nothing splits"""
    c=s.max()+1; h=0
    while True:
        mix=rng.integers(1,1<<63,size=c,dtype=np.uint64); k=mix[s]*np.uint64(0x9E3779B97F4A7C15)
        for b in blocks: k=k+mix[s[G&~b]]*(rng.integers(1<<62,1<<63,dtype=np.uint64)|np.uint64(1))
        s=np.unique(k,return_inverse=True)[1]; d=s.max()+1
        if d==c: return h
        c=d; h+=1
def parts(xs):
    if not xs: yield (); return
    for p in parts(xs[1:]):
        for j in range(len(p)): yield p[:j]+(p[j]|1<<xs[0],)+p[j+1:]
        yield p+(1<<xs[0],)
def product(gs):
    if not gs: yield (); return
    for r in product(gs[1:]):
        for g in gs[0]: yield g+r
rng=np.random.default_rng(1); pr=random.Random(int(sys.argv[2]))
n=int(sys.argv[1]); E,G,s=setup(n)
for name,key in (('each source states edges leaving one node',0),('each source states edges entering one node',1)):
    if len(sys.argv)>3 and sys.argv[3]!=str(key): continue
    groups=[list(parts([i for i,e in enumerate(E) if e[key]==x])) for x in range(n) if any(e[key]==x for e in E)]
    if n==4: it=list(product(groups))
    else: it=[sum((pr.choice(g) for g in groups),()) for _ in range(int(sys.argv[4]))]
    print(n,'nodes,',name,':',len(it),'partitions, horizon -> how many',dict(sorted(Counter(horizon(G,s,p,rng) for p in it).items())),'| n-2 =',n-2,flush=True)
# one source per node: a file owns all its imports
own=[sum(1<<i for i,e in enumerate(E) if e[0]==u) for u in range(n)]
print(n,'nodes, one source per node (all its outgoing edges): horizon',horizon(G,s,own,rng))
