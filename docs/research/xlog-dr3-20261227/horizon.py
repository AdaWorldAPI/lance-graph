"""H1, H2: horizons on 3..6 nodes, edges into the root left out (they never matter).  H3: chain count, rank per horizon."""
import numpy as np, itertools, sys, time
def reach(n):
    E=[(u,v) for u in range(n) for v in range(1,n) if u!=v]; m=len(E); G=np.arange(1<<m,dtype=np.int64)
    L=np.ones(1<<m,np.int64)
    for _ in range(n-1):
        for i,(u,v) in enumerate(E): L|=((G>>i)&(L>>u)&1)<<v
    return E,m,L
def horizon(n,modes):
    E,m,L=reach(n); G=np.arange(1<<m); rng=np.random.default_rng(1)
    for name in modes:
        s=np.unique(L,return_inverse=True)[1].astype(np.uint64); out=[int(s.max())+1]
        while True:
            h=s*np.uint64(0x9E3779B97F4A7C15)                 # 64-bit hash of (own state, neighbours' states in order)
            mix=rng.integers(1,1<<63,size=int(s.max())+1,dtype=np.uint64)
            mul=rng.integers(1<<62,1<<63,size=2*m,dtype=np.uint64)|np.uint64(1)
            for i in range(m):
                if name!='withdraw': h+=mix[s[G|(1<<i)]]*mul[2*i]
                if name!='add': h+=mix[s[G&~(1<<i)]]*mul[2*i+1]
            s=np.unique(h,return_inverse=True)[1].astype(np.uint64); c=int(s.max())+1
            if c==out[-1]: break
            out.append(c)
        print(f"{n} nodes, {name:8s}",out,"stops at horizon",len(out)-1,f"of {1<<m} graphs",flush=True)
for n in (3,4,5): horizon(n,('add','withdraw','both'))
# additions: live set + reachability among the others = number of preorders
pre={0:1,1:1,2:4,3:29,4:355}; from math import comb
print("predicted for additions, n=3,4,5:",[sum(comb(n-1,k)*pre[n-1-k] for k in range(n)) for n in (3,4,5)])
# H3
K=4; r=np.random.default_rng(2)
def rank(h,mov):
    X=[]
    for q in range(3):     # Jacobian of "all counts after at most h changes" at a random point; rank = numbers needed locally
        n=r.uniform(1,5,K); S=r.uniform(0,3,(K,K)); p=r.uniform(1,5,K); z=np.concatenate([n,S.ravel(),p])
        steps=[(0,b) for b in range(K)]*('r' in mov)+[(1,i) for i in range(K*K)]*('s' in mov)+[(2,c) for c in range(K)]*('t' in mov)
        rows=[]
        for j in range(h+1):
            for combo in itertools.combinations_with_replacement(steps,j):
                a,s,c=n.copy(),S.copy(),p.copy()
                for t,i in combo:
                    if t==0:a[i]+=1
                    elif t==1:s.flat[i]+=1
                    else:c[i]+=1
                rows.append(np.concatenate([s@c,np.outer(a,c).ravel(),a@s]))
        X.append(np.linalg.matrix_rank(np.array(rows),tol=1e-7))
    return max(X)
for mov in ('r','s','rs','rt','rst'): print("chain count, may change",mov,": numbers per horizon 0..3",[rank(h,mov) for h in range(4)])
